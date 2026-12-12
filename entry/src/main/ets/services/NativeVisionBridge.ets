import carpalNative from 'libcarpal_native.so';
import { hilog } from '@kit.PerformanceAnalysisKit';
import { BoundingBox, DetectionResult, ModelClassSchema, VehicleCategory } from '../models/CarPalTypes';
import { CompactOcrCrop, extractCompactOcrRgba } from '../utils/OcrImagePreprocessor';
import { computeLetterboxTransform, preprocessPixelsToYoloInput } from '../utils/VisionGeometry';
import {
  analyzeYoloOutput,
  analyzeYoloRawHeads,
  decodeYoloOutput,
  decodeYoloOutputBuffer,
  decodeYoloRawHeads,
  encodeFloat32ToFloat16,
  RawYoloHeadTensor,
  YoloDecodeOptions,
  YoloOutputDiagnostics
} from '../utils/YoloPostProcessor';

const DOMAIN = 0x0001;
const TAG = 'CarPalNativeBridge';

/** C++ 预处理返回的张量缓冲结果 */
export interface NativePreparedTensor {
  buffer: ArrayBuffer;
  usedNative: boolean;
}

/** C++ 或 ArkTS 统一输出的检测结果与健康诊断 */
export interface NativeDecodeResult {
  detections: DetectionResult[];
  diagnostics: YoloOutputDiagnostics;
  usedNative: boolean;
}

function modelSchemaToCode(schema: ModelClassSchema): number {
  if (schema === ModelClassSchema.JOINT_2) {
    return 1;
  }
  if (schema === ModelClassSchema.JOINT_5) {
    return 2;
  }
  if (schema === ModelClassSchema.PLATE_1) {
    return 3;
  }
  return 0;
}

function codeToCategory(code: number): VehicleCategory {
  if (code === 1) {
    return VehicleCategory.BUS;
  }
  if (code === 2) {
    return VehicleCategory.TRUCK;
  }
  if (code === 3) {
    return VehicleCategory.MOTORCYCLE;
  }
  if (code === 4) {
    return VehicleCategory.LICENSE_PLATE;
  }
  return VehicleCategory.CAR;
}

function reasonCodeToText(reasonCode: number): string {
  switch (reasonCode) {
    case 0:
      return 'ok';
    case 1:
      return '输出张量维度不匹配';
    case 2:
      return '输出张量长度不足';
    case 3:
      return '输出包含NaN/Inf';
    case 4:
      return '输出分值超出概率区间';
    case 5:
      return '输出全零或置信度过低';
    case 6:
      return 'RawHead张量形状不匹配';
    default:
      return '未知诊断异常';
  }
}

function unpackNativeDecodeArray(packed: Float32Array): NativeDecodeResult {
  const valid = packed.length >= 6 && packed[0] >= 0.5;
  const isDegenerate = packed.length < 6 || packed[1] >= 0.5;
  const reasonCode = packed.length >= 3 ? Math.round(packed[2]) : 1;
  const maxAnyScore = packed.length >= 4 ? packed[3] : 0;
  const maxVehicleScore = packed.length >= 5 ? packed[4] : 0;
  const detCount = packed.length >= 6 ? Math.max(0, Math.floor(packed[5])) : 0;

  const detections: DetectionResult[] = [];
  for (let i = 0; i < detCount; i++) {
    const base = 6 + i * 6;
    if (base + 5 >= packed.length) {
      break;
    }
    detections.push({
      trackId: i + 1,
      category: codeToCategory(Math.round(packed[base])),
      confidence: packed[base + 1],
      boundingBox: {
        left: packed[base + 2],
        top: packed[base + 3],
        right: packed[base + 4],
        bottom: packed[base + 5]
      },
      rawOcrTexts: []
    });
  }

  return {
    detections: detections,
    diagnostics: {
      valid: valid,
      isDegenerate: isDegenerate,
      maxAnyScore: maxAnyScore,
      maxVehicleScore: maxVehicleScore,
      reason: reasonCodeToText(reasonCode)
    },
    usedNative: true
  };
}

/**
 * C++ NDK (`libcarpal_native.so`) 桥接层：
 * 优先调用 Native C++ 加速实现；若运行在无 `.so` 的 Previewer/单测环境或遇到异常，则无缝回退至纯 ArkTS 实现。
 */
export class NativeVisionBridge {
  private static nativeFailed: boolean = false;
  private static ocrMetaScratch: Float32Array = new Float32Array(5);

  static isNativeAvailable(): boolean {
    if (NativeVisionBridge.nativeFailed) {
      return false;
    }
    try {
      return (
        carpalNative !== undefined &&
        carpalNative !== null &&
        typeof carpalNative.preprocessBgraToYolo === 'function' &&
        typeof carpalNative.decodeYoloRawHeads === 'function'
      );
    } catch (_err) {
      NativeVisionBridge.nativeFailed = true;
      return false;
    }
  }

  static preprocessBgraToYoloInput(
    pixels: Uint8Array,
    srcWidth: number,
    srcHeight: number,
    inputWidth: number,
    inputHeight: number,
    isBgra: boolean,
    isNhwc: boolean,
    outputFp16: boolean,
    reusableBuffer?: ArrayBuffer
  ): NativePreparedTensor {
    if (NativeVisionBridge.isNativeAvailable()) {
      try {
        const nativeBuf = carpalNative.preprocessBgraToYolo(
          pixels,
          srcWidth,
          srcHeight,
          inputWidth,
          inputHeight,
          isBgra,
          isNhwc,
          outputFp16,
          reusableBuffer
        );
        if (nativeBuf && nativeBuf.byteLength > 0) {
          return {
            buffer: nativeBuf,
            usedNative: true
          };
        }
      } catch (err) {
        NativeVisionBridge.markNativeFallback('preprocessBgraToYolo', err as Error);
      }
    }

    const prepared = preprocessPixelsToYoloInput(
      pixels,
      srcWidth,
      srcHeight,
      inputWidth,
      inputHeight,
      isBgra,
      isNhwc
    );
    if (outputFp16) {
      const fp16 = encodeFloat32ToFloat16(prepared.data);
      const res: NativePreparedTensor = {
        buffer: fp16.buffer.slice(fp16.byteOffset, fp16.byteOffset + fp16.byteLength),
        usedNative: false
      };
      return res;
    }
    const res: NativePreparedTensor = {
      buffer: prepared.data.buffer.slice(
        prepared.data.byteOffset,
        prepared.data.byteOffset + prepared.data.byteLength
      ),
      usedNative: false
    };
    return res;
  }

  static decodeRawHeadsWithDiagnostics(
    headBuffers: ArrayBuffer[],
    headShapes: number[][],
    srcWidth: number,
    srcHeight: number,
    inputWidth: number,
    inputHeight: number,
    schema: ModelClassSchema,
    options: YoloDecodeOptions
  ): NativeDecodeResult {
    const confThreshold = options.confThreshold ?? 0.28;
    const iouThreshold = options.iouThreshold ?? 0.45;
    const minVehicleWidthPx = options.minVehicleWidthPx ?? 48;
    const minPlateHeightPx = options.minPlateHeightPx ?? 16;
    const maxDetections = options.maxDetections ?? 20;

    if (NativeVisionBridge.isNativeAvailable()) {
      try {
        const packed = carpalNative.decodeYoloRawHeads(
          headBuffers,
          headShapes,
          srcWidth,
          srcHeight,
          inputWidth,
          inputHeight,
          modelSchemaToCode(schema),
          confThreshold,
          iouThreshold,
          minVehicleWidthPx,
          minPlateHeightPx,
          maxDetections
        );
        if (packed && packed.length >= 6) {
          return unpackNativeDecodeArray(packed);
        }
      } catch (err) {
        NativeVisionBridge.markNativeFallback('decodeYoloRawHeads', err as Error);
      }
    }

    const rawHeads: RawYoloHeadTensor[] = [];
    for (let i = 0; i < headBuffers.length; i++) {
      const shape = headShapes[i];
      rawHeads.push({
        data: decodeYoloOutputBuffer(headBuffers[i], shape),
        shape: shape
      });
    }
    const transform = computeLetterboxTransform(srcWidth, srcHeight, inputWidth, inputHeight);
    const diagnostics = analyzeYoloRawHeads(rawHeads, schema);
    const detections = decodeYoloRawHeads(rawHeads, transform, {
      confThreshold: confThreshold,
      iouThreshold: iouThreshold,
      minVehicleWidthPx: minVehicleWidthPx,
      minPlateHeightPx: minPlateHeightPx,
      maxDetections: maxDetections,
      modelSchema: schema
    });
    return {
      detections: detections,
      diagnostics: diagnostics,
      usedNative: false
    };
  }

  static decodeSingleHeadWithDiagnostics(
    outputBuffer: ArrayBuffer,
    outputShape: number[],
    srcWidth: number,
    srcHeight: number,
    inputWidth: number,
    inputHeight: number,
    schema: ModelClassSchema,
    options: YoloDecodeOptions
  ): NativeDecodeResult {
    const confThreshold = options.confThreshold ?? 0.28;
    const iouThreshold = options.iouThreshold ?? 0.45;
    const minVehicleWidthPx = options.minVehicleWidthPx ?? 48;
    const minPlateHeightPx = options.minPlateHeightPx ?? 16;
    const maxDetections = options.maxDetections ?? 20;

    if (NativeVisionBridge.isNativeAvailable()) {
      try {
        const packed = carpalNative.decodeYoloSingleHead(
          outputBuffer,
          outputShape,
          srcWidth,
          srcHeight,
          inputWidth,
          inputHeight,
          modelSchemaToCode(schema),
          confThreshold,
          iouThreshold,
          minVehicleWidthPx,
          minPlateHeightPx,
          maxDetections
        );
        if (packed && packed.length >= 6) {
          return unpackNativeDecodeArray(packed);
        }
      } catch (err) {
        NativeVisionBridge.markNativeFallback('decodeYoloSingleHead', err as Error);
      }
    }

    const outputFloat = decodeYoloOutputBuffer(outputBuffer, outputShape);
    const transform = computeLetterboxTransform(srcWidth, srcHeight, inputWidth, inputHeight);
    const diagnostics = analyzeYoloOutput(outputFloat, outputShape, schema);
    const detections = decodeYoloOutput(outputFloat, outputShape, transform, {
      confThreshold: confThreshold,
      iouThreshold: iouThreshold,
      minVehicleWidthPx: minVehicleWidthPx,
      minPlateHeightPx: minPlateHeightPx,
      maxDetections: maxDetections,
      modelSchema: schema
    });
    return {
      detections: detections,
      diagnostics: diagnostics,
      usedNative: false
    };
  }

  static extractCompactOcrRgbaFast(
    bgraPixels: Uint8Array,
    frameWidth: number,
    frameHeight: number,
    cropBox: BoundingBox,
    maxRawSide: number = 320,
    padPx: number = 10,
    targetMinW: number = 320,
    targetMinH: number = 130,
    maxOutSide: number = 960,
    enhanceContrast: boolean = true
  ): CompactOcrCrop | null {
    if (NativeVisionBridge.isNativeAvailable()) {
      try {
        const meta = NativeVisionBridge.ocrMetaScratch;
        meta.fill(0);
        const pixels = carpalNative.extractCompactOcrRgba(
          bgraPixels,
          frameWidth,
          frameHeight,
          cropBox.left,
          cropBox.top,
          cropBox.right,
          cropBox.bottom,
          maxRawSide,
          padPx,
          targetMinW,
          targetMinH,
          maxOutSide,
          enhanceContrast,
          meta
        );
        if (pixels === null) {
          return null;
        }
        if (pixels.length > 0 && meta[0] > 0 && meta[1] > 0) {
          return {
            pixels: pixels,
            width: Math.round(meta[0]),
            height: Math.round(meta[1]),
            cropWidth: Math.round(meta[2]),
            cropHeight: Math.round(meta[3]),
            recommendedScale: meta[4]
          };
        }
      } catch (err) {
        NativeVisionBridge.markNativeFallback('extractCompactOcrRgba', err as Error);
      }
    }

    return extractCompactOcrRgba(
      bgraPixels,
      frameWidth,
      frameHeight,
      cropBox,
      maxRawSide,
      padPx,
      targetMinW,
      targetMinH,
      maxOutSide,
      enhanceContrast
    );
  }

  private static markNativeFallback(opName: string, err: Error): void {
    NativeVisionBridge.nativeFailed = true;
    hilog.warn(
      DOMAIN,
      TAG,
      'C++ Native %{public}s 调用不可用，自动回退 ArkTS: %{public}s',
      opName,
      err ? err.message : 'unknown'
    );
  }
}
