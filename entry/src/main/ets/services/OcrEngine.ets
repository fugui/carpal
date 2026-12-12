import { BusinessError } from '@kit.BasicServicesKit';
import { textRecognition } from '@kit.CoreVisionKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  BoundingBox,
  CarPalError,
  CarPalErrorCode,
  LicensePlateInfo,
  OcrVehicleMeta
} from '../models/CarPalTypes';
import { matchBrandModel } from '../utils/BrandMatcher';
import { detectPlateColorHintInBgra, expandPlateBoxForOcr } from '../utils/JointDetectionUtils';
import { parseLicensePlate } from '../utils/LicensePlateParser';
import {
  CompactOcrCrop,
  locatePlateRoiInBgra
} from '../utils/OcrImagePreprocessor';
import { clampBoundingBox, computeTailCropBox } from '../utils/VisionGeometry';
import { NativeVisionBridge } from './NativeVisionBridge';
import { IOcrEngine } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalOcrEngine';
const MIN_CROP_SIZE_PX = 24;
const MIN_OCR_SIDE_PX = 160;
const MAX_OCR_SIDE_PX = 1280;
const CORE_VISION_MIN_SIDE_PX = 100;
const MAX_NATIVE_OCR_SIDE_PX = 960;

/** 单辆车双阶段 OCR 识别结果 */
export interface VehicleOcrRunResult {
  meta: OcrVehicleMeta;
  rawLines: string[];
  sourceTag: string;
  cropDesc: string;
  ocrCallsUsed: number;
}

interface NativeTailOcrResult {
  lines: string[];
  cropDesc: string;
}

/**
 * 端侧离线 OCR 与结构化车辆信息提取引擎（M1 基于 CoreVisionKit）。
 */
export class OcrEngine implements IOcrEngine {
  private initialized: boolean = false;
  private lastError: string = '';

  getLastError(): string {
    return this.lastError;
  }

  async init(): Promise<void> {
    if (this.initialized) {
      return;
    }
    try {
      await textRecognition.init();
      this.initialized = true;
      this.lastError = '';
      hilog.info(DOMAIN, TAG, 'CoreVisionKit OCR 引擎初始化成功');
    } catch (error) {
      const err = error as BusinessError;
      this.lastError = `init(${err.code}):${err.message}`;
      throw new CarPalError(
        CarPalErrorCode.ERR_OCR_UNAVAILABLE,
        `CoreVisionKit OCR 初始化失败 (${err.code}): ${err.message}`
      );
    }
  }

  async recognizeCrop(cropPixelMap: image.PixelMap): Promise<string[]> {
    if (!this.initialized) {
      await this.init();
    }

    const imgInfo = await cropPixelMap.getImageInfo();
    const cropW = imgInfo.size.width;
    const cropH = imgInfo.size.height;
    if (cropW < CORE_VISION_MIN_SIDE_PX || cropH < CORE_VISION_MIN_SIDE_PX) {
      this.lastError = `skip(${cropW}x${cropH}<100)`;
      return [];
    }

    const visionInfo: textRecognition.VisionInfo = {
      pixelMap: cropPixelMap
    };
    const config: textRecognition.TextRecognitionConfiguration = {
      isDirectionDetectionSupported: false
    };

    for (let attempt = 0; attempt < 2; attempt++) {
      try {
        const result = await textRecognition.recognizeText(visionInfo, config);
        this.lastError = '';
        const rawValue = result?.value ?? '';
        if (!rawValue || rawValue.trim().length === 0) {
          return [];
        }
        const splitLines = rawValue.split(/\r?\n/);
        const cleanedLines: string[] = [];
        for (let i = 0; i < splitLines.length; i++) {
          const line = splitLines[i].trim();
          if (line.length > 0) {
            cleanedLines.push(line);
          }
        }
        return cleanedLines;
      } catch (error) {
        const err = error as BusinessError;
        if (err.code === 1001400001 && attempt === 0) {
          await this.sleepMs(15);
          continue;
        }
        this.lastError = `ocr(${err.code},${cropW}x${cropH}):${err.message}`;
        hilog.warn(
          DOMAIN,
          TAG,
          'OCR 识别失败 code=%{public}d size=%{public}dx%{public}d msg=%{public}s',
          err.code,
          cropW,
          cropH,
          err.message
        );
        return [];
      }
    }
    return [];
  }

  /**
   * 联合模型独立车牌框单次识别（无父车辆框场景，如画面边缘半截车辆）。
   */
  async recognizeStandalonePlateFromBgra(
    bgraPixels: Uint8Array,
    frameW: number,
    frameH: number,
    plateBox: BoundingBox
  ): Promise<VehicleOcrRunResult> {
    const expanded = expandPlateBoxForOcr(plateBox, frameW, frameH);
    if (!expanded) {
      return {
        meta: {},
        rawLines: [],
        sourceTag: '',
        cropDesc: '',
        ocrCallsUsed: 0
      };
    }

    const colorHint = detectPlateColorHintInBgra(bgraPixels, frameW, frameH, expanded);
    const isGreenEvHint = colorHint === 'GREEN_EV';
    const compactCrop = NativeVisionBridge.extractCompactOcrRgbaFast(
      bgraPixels,
      frameW,
      frameH,
      expanded,
      320,
      10,
      320,
      130,
      MAX_NATIVE_OCR_SIDE_PX,
      true
    );
    if (!compactCrop) {
      return {
        meta: {},
        rawLines: [],
        sourceTag: '',
        cropDesc: '',
        ocrCallsUsed: 0
      };
    }

    const cropDesc = `${compactCrop.cropWidth}x${compactCrop.cropHeight}->x${compactCrop.recommendedScale.toFixed(1)}`;
    const lines = await this.recognizeCompactCrop(compactCrop);
    const meta = this.extractVehicleMeta(lines, isGreenEvHint);
    return {
      meta: meta,
      rawLines: lines,
      sourceTag: meta.plateInfo ? '联合车牌' : '',
      cropDesc: cropDesc,
      ocrCallsUsed: 1
    };
  }

  /**
   * 三阶段车牌识别（JS 仅处理极小 ROI 缓冲，放大与大车尾兜底全部下沉原生 C++）：
   * - 阶段 0：若联合检测已提供精确车牌子框，直接裁剪识别并跳过颜色 ROI 扫描，命中即刻返回；
   * - 阶段 A：在车尾区域定位车牌底色 ROI，提取紧凑缓冲后由原生 C++ scale 放大识别，命中即刻返回；
   * - 阶段 B：仅在未命中 ROI 或大框近景允许兜底时，直接调用原生 C++ readPixels + scale 识别车尾区域。
   */
  async recognizeVehicleFromBgra(
    framePixelMap: image.PixelMap,
    bgraPixels: Uint8Array,
    frameW: number,
    frameH: number,
    vehicleBox: BoundingBox,
    allowTailFallback: boolean = true,
    maxOcrCalls: number = 2,
    detectedPlateBox?: BoundingBox
  ): Promise<VehicleOcrRunResult> {
    if (maxOcrCalls <= 0) {
      return {
        meta: {},
        rawLines: [],
        sourceTag: '',
        cropDesc: '',
        ocrCallsUsed: 0
      };
    }

    const mergedLines: string[] = [];
    let bestMeta: OcrVehicleMeta = {};
    let sourceTag = '';
    let cropDesc = '';
    let ranPlateFocusOcr = false;
    let ocrCallsUsed = 0;
    let isGreenEvHint = false;

    // 阶段 0：联合模型精确车牌子框直出路径（跳过耗时颜色 ROI 扫描）
    if (detectedPlateBox) {
      const expandedPlate = expandPlateBoxForOcr(detectedPlateBox, frameW, frameH);
      if (expandedPlate) {
        isGreenEvHint =
          detectPlateColorHintInBgra(bgraPixels, frameW, frameH, expandedPlate) === 'GREEN_EV';
        const compactCrop = NativeVisionBridge.extractCompactOcrRgbaFast(
          bgraPixels,
          frameW,
          frameH,
          expandedPlate,
          320,
          10,
          320,
          130,
          MAX_NATIVE_OCR_SIDE_PX,
          true
        );
        if (compactCrop) {
          ranPlateFocusOcr = true;
          ocrCallsUsed += 1;
          cropDesc = `${compactCrop.cropWidth}x${compactCrop.cropHeight}->x${compactCrop.recommendedScale.toFixed(1)}`;
          const plateLines = await this.recognizeCompactCrop(compactCrop);
          for (let i = 0; i < plateLines.length; i++) {
            mergedLines.push(plateLines[i]);
          }
          const plateMeta = this.extractVehicleMeta(plateLines, isGreenEvHint);
          if (plateMeta.brandModel) {
            bestMeta.brandModel = plateMeta.brandModel;
          }
          if (plateMeta.plateInfo) {
            bestMeta.plateInfo = plateMeta.plateInfo;
            sourceTag = '联合车牌';
            return {
              meta: bestMeta,
              rawLines: mergedLines,
              sourceTag: sourceTag,
              cropDesc: cropDesc,
              ocrCallsUsed: ocrCallsUsed
            };
          }
        }
      }
    }

    const tailBox = computeTailCropBox(vehicleBox, frameW, frameH, 0.35, 24);
    if (!tailBox) {
      return {
        meta: bestMeta,
        rawLines: mergedLines,
        sourceTag: sourceTag,
        cropDesc: cropDesc,
        ocrCallsUsed: ocrCallsUsed
      };
    }

    // 阶段 A：未经过阶段 0 时，使用车牌颜色 ROI 精裁增强
    if (!ranPlateFocusOcr && ocrCallsUsed < maxOcrCalls) {
      const roiCandidate = locatePlateRoiInBgra(bgraPixels, frameW, frameH, tailBox);
      isGreenEvHint = roiCandidate !== null && roiCandidate.colorKind === 'GREEN_EV';
      if (roiCandidate) {
        const compactCrop = NativeVisionBridge.extractCompactOcrRgbaFast(
          bgraPixels,
          frameW,
          frameH,
          roiCandidate.box,
          320,
          10,
          320,
          130,
          MAX_NATIVE_OCR_SIDE_PX,
          true
        );
        if (compactCrop) {
          ranPlateFocusOcr = true;
          ocrCallsUsed += 1;
          cropDesc = `${compactCrop.cropWidth}x${compactCrop.cropHeight}->x${compactCrop.recommendedScale.toFixed(1)}`;
          const roiLines = await this.recognizeCompactCrop(compactCrop);
          for (let i = 0; i < roiLines.length; i++) {
            mergedLines.push(roiLines[i]);
          }
          const roiMeta = this.extractVehicleMeta(roiLines, isGreenEvHint);
          if (roiMeta.brandModel) {
            bestMeta.brandModel = roiMeta.brandModel;
          }
          if (roiMeta.plateInfo) {
            bestMeta.plateInfo = roiMeta.plateInfo;
            sourceTag = 'ROI';
            return {
              meta: bestMeta,
              rawLines: mergedLines,
              sourceTag: sourceTag,
              cropDesc: cropDesc,
              ocrCallsUsed: ocrCallsUsed
            };
          }
        }
      }
    }

    // 若已耗尽本车调用配额，或已执行精框/ROI OCR 却未识别出车牌且不允许二次兜底，则直接返回
    if (ocrCallsUsed >= maxOcrCalls || (ranPlateFocusOcr && !allowTailFallback)) {
      return {
        meta: bestMeta,
        rawLines: mergedLines,
        sourceTag: sourceTag,
        cropDesc: cropDesc,
        ocrCallsUsed: ocrCallsUsed
      };
    }

    // 阶段 B：大车尾或未命中 ROI 时走原生 C++ 裁剪 + 原生 C++ scale（零 JS 大图像素循环）
    const tailResult = await this.cropTailWithNativeScale(framePixelMap, tailBox, frameW, frameH);
    if (tailResult) {
      ocrCallsUsed += 1;
      cropDesc = tailResult.cropDesc;
      const tailLines = tailResult.lines;
      for (let i = 0; i < tailLines.length; i++) {
        mergedLines.push(tailLines[i]);
      }
      const tailMeta = this.extractVehicleMeta(tailLines, isGreenEvHint);
      if (!tailMeta.plateInfo && mergedLines.length > tailLines.length) {
        const combinedMeta = this.extractVehicleMeta(mergedLines, isGreenEvHint);
        if (combinedMeta.plateInfo) {
          tailMeta.plateInfo = combinedMeta.plateInfo;
        }
        if (!tailMeta.brandModel && combinedMeta.brandModel) {
          tailMeta.brandModel = combinedMeta.brandModel;
        }
      }
      if (tailMeta.plateInfo) {
        bestMeta.plateInfo = tailMeta.plateInfo;
        sourceTag = '车尾';
      }
      if (!bestMeta.brandModel && tailMeta.brandModel) {
        bestMeta.brandModel = tailMeta.brandModel;
      }
    }

    return {
      meta: bestMeta,
      rawLines: mergedLines,
      sourceTag: sourceTag,
      cropDesc: cropDesc,
      ocrCallsUsed: ocrCallsUsed
    };
  }

  private async recognizeCompactCrop(compactCrop: CompactOcrCrop): Promise<string[]> {
    let pixelMap: image.PixelMap | null = null;
    try {
      const options: image.InitializationOptions = {
        editable: true,
        srcPixelFormat: image.PixelMapFormat.RGBA_8888,
        pixelFormat: image.PixelMapFormat.RGBA_8888,
        size: {
          width: compactCrop.width,
          height: compactCrop.height
        }
      };
      const bufferCopy = compactCrop.pixels.buffer.slice(
        compactCrop.pixels.byteOffset,
        compactCrop.pixels.byteOffset + compactCrop.pixels.byteLength
      );
      pixelMap = await image.createPixelMap(bufferCopy, options);
      if (compactCrop.recommendedScale > 1.05) {
        try {
          await pixelMap.scale(compactCrop.recommendedScale, compactCrop.recommendedScale);
        } catch (_scaleErr) {
          // 忽略原生缩放异常，保留紧凑尺寸继续识别
        }
      }
      return await this.recognizeCrop(pixelMap);
    } catch (error) {
      const err = error as BusinessError;
      this.lastError = `prep(${err.code},${compactCrop.width}x${compactCrop.height}):${err.message}`;
      hilog.warn(DOMAIN, TAG, '构建 ROI OCR 图失败 code=%{public}d msg=%{public}s', err.code, err.message);
      return [];
    } finally {
      if (pixelMap) {
        try {
          await pixelMap.release();
        } catch (_ignore) {
          // 忽略释放异常
        }
      }
    }
  }

  private async cropTailWithNativeScale(
    framePixelMap: image.PixelMap,
    tailBox: BoundingBox,
    frameW: number,
    frameH: number
  ): Promise<NativeTailOcrResult | null> {
    let safeBox = clampBoundingBox(tailBox, frameW, frameH);
    let boxW = Math.floor(safeBox.right) - Math.floor(safeBox.left);
    let boxH = Math.floor(safeBox.bottom) - Math.floor(safeBox.top);
    if (boxW < MIN_CROP_SIZE_PX || boxH < MIN_CROP_SIZE_PX) {
      return null;
    }

    // 避免极端宽扁车尾（长宽比 > 6.0）在原生缩放后触发 CoreVisionKit 长宽比限制
    if (boxW / Math.max(1, boxH) > 6.0) {
      const targetMinH = Math.ceil(boxW / 6.0);
      const extraH = Math.max(0, targetMinH - boxH);
      safeBox = clampBoundingBox(
        {
          left: safeBox.left,
          top: safeBox.top - Math.ceil(extraH * 0.6),
          right: safeBox.right,
          bottom: safeBox.bottom + Math.floor(extraH * 0.4)
        },
        frameW,
        frameH
      );
      boxW = Math.floor(safeBox.right) - Math.floor(safeBox.left);
      boxH = Math.floor(safeBox.bottom) - Math.floor(safeBox.top);
    }

    let cropPixelMap: image.PixelMap | null = null;
    try {
      cropPixelMap = await this.cropPixelMapSafely(framePixelMap, safeBox);
      if (!cropPixelMap) {
        return null;
      }
      const info = await cropPixelMap.getImageInfo();
      const curW = info.size.width;
      const curH = info.size.height;
      // 若原始车尾过大（>960px）用原生 C++ 降采样至 960px 内，加速 CoreVisionKit 推理
      if (curW > MAX_NATIVE_OCR_SIDE_PX || curH > MAX_NATIVE_OCR_SIDE_PX) {
        const downScale = Math.min(
          MAX_NATIVE_OCR_SIDE_PX / curW,
          MAX_NATIVE_OCR_SIDE_PX / curH
        );
        if (downScale < 0.98) {
          try {
            await cropPixelMap.scale(downScale, downScale);
          } catch (_ignore) {
            // 忽略降采样异常
          }
        }
      }
      const finalInfo = await cropPixelMap.getImageInfo();
      const desc = `${boxW}x${boxH}->${finalInfo.size.width}x${finalInfo.size.height}`;
      const lines = await this.recognizeCrop(cropPixelMap);
      return {
        lines: lines,
        cropDesc: desc
      };
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '原生车尾裁剪 OCR 异常 code=%{public}d msg=%{public}s', err.code, err.message);
      return null;
    } finally {
      if (cropPixelMap) {
        try {
          await cropPixelMap.release();
        } catch (_ignore) {
          // 忽略释放异常
        }
      }
    }
  }

  extractVehicleMeta(lines: string[], preferNewEnergy: boolean = false): OcrVehicleMeta {
    let plateInfo: LicensePlateInfo | undefined = undefined;

    for (let i = 0; i < lines.length; i++) {
      const parsed = parseLicensePlate(lines[i], preferNewEnergy);
      if (parsed) {
        plateInfo = parsed;
        break;
      }
    }

    // 处理车牌省份与后半段被 OCR 断行拆成相邻两行的场景
    if (!plateInfo && lines.length >= 2) {
      for (let i = 0; i < lines.length - 1; i++) {
        const combined = `${lines[i]}${lines[i + 1]}`;
        const parsed = parseLicensePlate(combined, preferNewEnergy);
        if (parsed) {
          plateInfo = parsed;
          break;
        }
      }
    }

    // 处理车牌字符被拆分成连续 3 行的极端断行场景
    if (!plateInfo && lines.length >= 3) {
      for (let i = 0; i < lines.length - 2; i++) {
        const combined = `${lines[i]}${lines[i + 1]}${lines[i + 2]}`;
        const parsed = parseLicensePlate(combined, preferNewEnergy);
        if (parsed) {
          plateInfo = parsed;
          break;
        }
      }
    }

    const brandModel = matchBrandModel(lines);
    return {
      plateInfo: plateInfo,
      brandModel: brandModel
    };
  }

  private sleepMs(delayMs: number): Promise<void> {
    return new Promise<void>((resolve) => {
      setTimeout(() => {
        resolve();
      }, delayMs);
    });
  }

  /**
   * 非破坏性安全裁剪：将边界框截断至原图范围并读取像素创建独立子 PixelMap。
   * 调用方负责在使用完毕后释放返回的子 PixelMap。
   */
  async cropPixelMapSafely(
    source: image.PixelMap,
    box: BoundingBox
  ): Promise<image.PixelMap | null> {
    const info = await source.getImageInfo();
    const imgW = info.size.width;
    const imgH = info.size.height;
    if (imgW <= 0 || imgH <= 0) {
      return null;
    }

    const clamped = clampBoundingBox(box, imgW, imgH);
    const cropX = Math.floor(clamped.left);
    const cropY = Math.floor(clamped.top);
    const cropW = Math.floor(clamped.right) - cropX;
    const cropH = Math.floor(clamped.bottom) - cropY;

    if (cropW < MIN_CROP_SIZE_PX || cropH < MIN_CROP_SIZE_PX) {
      return null;
    }
    if (cropX + cropW > imgW || cropY + cropH > imgH) {
      return null;
    }

    const bytesPerPixel = 4;
    const area: image.PositionArea = {
      pixels: new ArrayBuffer(cropW * cropH * bytesPerPixel),
      offset: 0,
      stride: cropW * bytesPerPixel,
      region: {
        x: cropX,
        y: cropY,
        size: {
          width: cropW,
          height: cropH
        }
      }
    };

    await source.readPixels(area);
    const options: image.InitializationOptions = {
      editable: true,
      srcPixelFormat: image.PixelMapFormat.BGRA_8888,
      pixelFormat: image.PixelMapFormat.RGBA_8888,
      size: {
        width: cropW,
        height: cropH
      }
    };
    const cropPixelMap = await image.createPixelMap(area.pixels, options);

    // CoreVisionKit textRecognition 要求宽高均 >= 100px，对小车尾裁剪图自动放大提升识别率
    if (cropW < MIN_OCR_SIDE_PX || cropH < MIN_OCR_SIDE_PX) {
      const neededScale = Math.max(MIN_OCR_SIDE_PX / cropW, MIN_OCR_SIDE_PX / cropH);
      const maxScaleByLimit = Math.min(MAX_OCR_SIDE_PX / cropW, MAX_OCR_SIDE_PX / cropH, 4.0);
      const scaleFactor = Math.min(neededScale, maxScaleByLimit);
      if (scaleFactor > 1.05) {
        try {
          await cropPixelMap.scale(scaleFactor, scaleFactor);
        } catch (_scaleErr) {
          // 忽略放大异常，保留原尺寸子图
        }
      }
    }

    return cropPixelMap;
  }

  async release(): Promise<void> {
    if (!this.initialized) {
      return;
    }
    this.initialized = false;
    try {
      await textRecognition.release();
    } catch (_ignore) {
      // 忽略释放异常
    }
  }
}
