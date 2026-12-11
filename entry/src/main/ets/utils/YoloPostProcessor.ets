import { DetectionResult, VehicleCategory } from '../models/CarPalTypes';
import {
  clampBoundingBox,
  computeIoU,
  LetterboxTransform
} from './VisionGeometry';

/** YOLO 张量解码与后处理配置 */
export interface YoloDecodeOptions {
  confThreshold?: number;
  iouThreshold?: number;
  minVehicleWidthPx?: number;
  minPlateHeightPx?: number;
  maxDetections?: number;
  isJointModel?: boolean;
  isChannelFirst?: boolean;
}

/** YOLO 输出张量健康度诊断结果 */
export interface YoloOutputDiagnostics {
  valid: boolean;
  isDegenerate: boolean;
  maxAnyScore: number;
  maxVehicleScore: number;
  reason: string;
}

/**
 * 将 IEEE-754 半精度浮点（FP16）字节缓冲解码为 Float32Array。
 */
export function decodeFloat16ToFloat32(buffer: ArrayBuffer): Float32Array {
  const count = Math.floor(buffer.byteLength / 2);
  const src = new Uint16Array(buffer, 0, count);
  const out = new Float32Array(count);

  for (let i = 0; i < count; i++) {
    const h = src[i];
    const sign = (h & 0x8000) !== 0 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x03ff;

    if (exp === 0) {
      if (frac === 0) {
        out[i] = sign === -1 ? -0 : 0;
      } else {
        out[i] = sign * Math.pow(2, -14) * (frac / 1024);
      }
    } else if (exp === 31) {
      out[i] = frac === 0 ? sign * Infinity : NaN;
    } else {
      out[i] = sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
    }
  }

  return out;
}

/**
 * 将 Float32Array 编码为 IEEE-754 半精度浮点（FP16）Uint16Array，用于适配 NPU/FP16 模型输入张量。
 */
export function encodeFloat32ToFloat16(input: Float32Array): Uint16Array {
  const count = input.length;
  const out = new Uint16Array(count);

  for (let i = 0; i < count; i++) {
    const val = input[i];
    if (Number.isNaN(val)) {
      out[i] = 0x7e00;
      continue;
    }
    const signBit = val < 0 || (val === 0 && 1 / val < 0) ? 0x8000 : 0;
    const absVal = Math.abs(val);
    if (absVal === 0) {
      out[i] = signBit;
      continue;
    }
    if (!Number.isFinite(absVal) || absVal >= 65504) {
      out[i] = signBit | 0x7c00;
      continue;
    }

    const exp = Math.floor(Math.log2(absVal));
    if (exp < -14) {
      const subMantissa = Math.round(absVal * Math.pow(2, 24));
      out[i] = signBit | Math.min(1023, Math.max(0, subMantissa));
    } else {
      let biasedExp = exp + 15;
      let mantissa = Math.round((absVal / Math.pow(2, exp) - 1) * 1024);
      if (mantissa >= 1024) {
        mantissa = 0;
        biasedExp += 1;
      }
      if (biasedExp >= 31) {
        out[i] = signBit | 0x7c00;
      } else {
        out[i] = signBit | (biasedExp << 10) | (mantissa & 0x03ff);
      }
    }
  }

  return out;
}

/**
 * 根据输出张量形状与原始字节长度自动区分 FP16 / FP32 并返回 Float32Array。
 */
export function decodeYoloOutputBuffer(buffer: ArrayBuffer, outputShape: number[]): Float32Array {
  let expectedElements = outputShape.length > 0 ? 1 : 0;
  for (let i = 0; i < outputShape.length; i++) {
    expectedElements *= outputShape[i];
  }
  if (expectedElements > 0 && buffer.byteLength === expectedElements * 2) {
    return decodeFloat16ToFloat32(buffer);
  }
  return new Float32Array(buffer);
}

/**
 * 检查 YOLO 输出张量是否退化（全零、NaN/Inf 或越界垃圾数值），辅助运行时 NNRt→CPU 回退判断。
 */
export function analyzeYoloOutput(
  outputData: Float32Array,
  outputShape: number[],
  isJointModel: boolean = false
): YoloOutputDiagnostics {
  const dims = extractMatrixDimensions(outputShape);
  if (dims === null) {
    return {
      valid: false,
      isDegenerate: true,
      maxAnyScore: 0,
      maxVehicleScore: 0,
      reason: '输出张量维度不匹配'
    };
  }

  const dim1 = dims[0];
  const dim2 = dims[1];
  const isChannelFirst = inferIsChannelFirst(dim1, dim2, isJointModel);
  const numChannels = isChannelFirst ? dim1 : dim2;
  const numAnchors = isChannelFirst ? dim2 : dim1;
  if (numChannels <= 4 || numAnchors <= 0 || outputData.length < numChannels * numAnchors) {
    return {
      valid: false,
      isDegenerate: true,
      maxAnyScore: 0,
      maxVehicleScore: 0,
      reason: '输出张量长度不足'
    };
  }

  const numClasses = numChannels - 4;
  const targetClasses = getTargetClassIds(isJointModel);
  const sampleStride = Math.max(1, Math.floor(numAnchors / 128));
  let maxAnyScore = 0;
  let maxVehicleScore = 0;
  let hasAnyScore = false;
  let hasVehicleScore = false;

  // 1. 全量扫描目标车辆/车牌类别通道，精确统计车辆最高置信度
  for (let anchorIdx = 0; anchorIdx < numAnchors; anchorIdx++) {
    const baseOffset = isChannelFirst ? anchorIdx : anchorIdx * numChannels;
    for (let t = 0; t < targetClasses.length; t++) {
      const cls = targetClasses[t];
      if (cls >= numClasses) {
        continue;
      }
      const ch = 4 + cls;
      const score = isChannelFirst
        ? outputData[ch * numAnchors + baseOffset]
        : outputData[baseOffset + ch];
      if (!Number.isFinite(score)) {
        return {
          valid: true,
          isDegenerate: true,
          maxAnyScore: hasAnyScore ? maxAnyScore : 0,
          maxVehicleScore: hasVehicleScore ? maxVehicleScore : 0,
          reason: '输出分值包含 NaN/Inf'
        };
      }
      if (score < -0.5 || score > 1.5) {
        return {
          valid: true,
          isDegenerate: true,
          maxAnyScore: hasAnyScore ? maxAnyScore : 0,
          maxVehicleScore: hasVehicleScore ? maxVehicleScore : 0,
          reason: '输出分值超出概率区间'
        };
      }
      if (!hasVehicleScore || score > maxVehicleScore) {
        maxVehicleScore = score;
        hasVehicleScore = true;
      }
      if (!hasAnyScore || score > maxAnyScore) {
        maxAnyScore = score;
        hasAnyScore = true;
      }
    }
  }

  // 2. 按步长抽样扫描坐标通道与全类别，检查 NaN/Inf、越界及全零退化
  for (let anchorIdx = 0; anchorIdx < numAnchors; anchorIdx += sampleStride) {
    const baseOffset = isChannelFirst ? anchorIdx : anchorIdx * numChannels;
    for (let c = 0; c < 4; c++) {
      const coord = isChannelFirst
        ? outputData[c * numAnchors + baseOffset]
        : outputData[baseOffset + c];
      if (!Number.isFinite(coord)) {
        return {
          valid: true,
          isDegenerate: true,
          maxAnyScore: hasAnyScore ? maxAnyScore : 0,
          maxVehicleScore: hasVehicleScore ? maxVehicleScore : 0,
          reason: '输出坐标包含 NaN/Inf'
        };
      }
    }

    for (let cls = 0; cls < numClasses; cls++) {
      const ch = 4 + cls;
      const score = isChannelFirst
        ? outputData[ch * numAnchors + baseOffset]
        : outputData[baseOffset + ch];
      if (!Number.isFinite(score)) {
        return {
          valid: true,
          isDegenerate: true,
          maxAnyScore: hasAnyScore ? maxAnyScore : 0,
          maxVehicleScore: hasVehicleScore ? maxVehicleScore : 0,
          reason: '输出分值包含 NaN/Inf'
        };
      }
      if (score < -0.5 || score > 1.5) {
        return {
          valid: true,
          isDegenerate: true,
          maxAnyScore: hasAnyScore ? maxAnyScore : 0,
          maxVehicleScore: hasVehicleScore ? maxVehicleScore : 0,
          reason: '输出分值超出概率区间'
        };
      }
      if (!hasAnyScore || score > maxAnyScore) {
        maxAnyScore = score;
        hasAnyScore = true;
      }
    }
  }

  if (!hasAnyScore || maxAnyScore <= 0.0001) {
    return {
      valid: true,
      isDegenerate: true,
      maxAnyScore: hasAnyScore ? maxAnyScore : 0,
      maxVehicleScore: hasVehicleScore ? maxVehicleScore : 0,
      reason: '输出全零或置信度过低'
    };
  }

  return {
    valid: true,
    isDegenerate: false,
    maxAnyScore: maxAnyScore,
    maxVehicleScore: hasVehicleScore ? maxVehicleScore : 0,
    reason: 'ok'
  };
}

/**
 * 将模型类别 ID 映射为 CarPal 车辆/车牌领域枚举。
 * - 通用 COCO 模型（isJointModel=false）：仅保留 car(2), motorcycle(3), bus(5), truck(7)
 * - 双类联合模型（isJointModel=true）：vehicle(0) -> CAR, license_plate(1) -> LICENSE_PLATE
 */
export function mapClassIdToVehicleCategory(
  classId: number,
  isJointModel: boolean = false
): VehicleCategory | null {
  if (isJointModel) {
    if (classId === 0) {
      return VehicleCategory.CAR;
    }
    if (classId === 1) {
      return VehicleCategory.LICENSE_PLATE;
    }
    return null;
  }

  switch (classId) {
    case 2:
      return VehicleCategory.CAR;
    case 3:
      return VehicleCategory.MOTORCYCLE;
    case 5:
      return VehicleCategory.BUS;
    case 7:
      return VehicleCategory.TRUCK;
    default:
      return null;
  }
}

/**
 * 按类别分别执行贪心非极大值抑制（NMS）。
 */
export function applyClassWiseNms(
  candidates: DetectionResult[],
  iouThreshold: number = 0.45
): DetectionResult[] {
  if (candidates.length <= 1) {
    return candidates.slice();
  }

  const sorted = candidates.slice().sort(
    (a: DetectionResult, b: DetectionResult) => b.confidence - a.confidence
  );
  const suppressed: boolean[] = [];
  for (let i = 0; i < sorted.length; i++) {
    suppressed.push(false);
  }

  const kept: DetectionResult[] = [];
  for (let i = 0; i < sorted.length; i++) {
    if (suppressed[i]) {
      continue;
    }
    const current = sorted[i];
    kept.push(current);

    for (let j = i + 1; j < sorted.length; j++) {
      if (suppressed[j]) {
        continue;
      }
      if (sorted[j].category !== current.category) {
        continue;
      }
      if (computeIoU(current.boundingBox, sorted[j].boundingBox) > iouThreshold) {
        suppressed[j] = true;
      }
    }
  }
  return kept;
}

/**
 * 解析 YOLOv8 / YOLO11 导出输出张量（无内置 NMS），过滤远景目标并还原到原图坐标系。
 * 兼容 `[1, C, N]`（如 `[1, 84, 8400]`）与 `[1, N, C]`（如 `[1, 8400, 84]`）两种常见布局。
 */
export function decodeYoloOutput(
  outputData: Float32Array,
  outputShape: number[],
  transform: LetterboxTransform,
  options?: YoloDecodeOptions
): DetectionResult[] {
  const confThreshold = options?.confThreshold ?? 0.35;
  const iouThreshold = options?.iouThreshold ?? 0.45;
  const minVehicleWidthPx = options?.minVehicleWidthPx ?? 100;
  const minPlateHeightPx = options?.minPlateHeightPx ?? 16;
  const maxDetections = options?.maxDetections ?? 20;
  const isJointModel = options?.isJointModel ?? false;

  const dims = extractMatrixDimensions(outputShape);
  if (dims === null) {
    return [];
  }

  const dim1 = dims[0];
  const dim2 = dims[1];
  const isChannelFirst = options?.isChannelFirst ?? inferIsChannelFirst(dim1, dim2, isJointModel);
  const numChannels = isChannelFirst ? dim1 : dim2;
  const numAnchors = isChannelFirst ? dim2 : dim1;
  if (numChannels <= 4 || numAnchors <= 0 || outputData.length < numChannels * numAnchors) {
    return [];
  }

  const numClasses = numChannels - 4;
  const targetClasses = getTargetClassIds(isJointModel);
  const rawCandidates: DetectionResult[] = [];
  const ch1Offset = numAnchors;
  const ch2Offset = numAnchors * 2;
  const ch3Offset = numAnchors * 3;

  for (let anchorIdx = 0; anchorIdx < numAnchors; anchorIdx++) {
    let bestClass = -1;
    let bestScore = confThreshold;
    const baseOffset = isChannelFirst ? anchorIdx : anchorIdx * numChannels;

    // 仅扫描目标车辆/车牌类别通道，跳过无关 COCO 类别
    for (let t = 0; t < targetClasses.length; t++) {
      const cls = targetClasses[t];
      if (cls >= numClasses) {
        continue;
      }
      const ch = 4 + cls;
      const score = isChannelFirst
        ? outputData[ch * numAnchors + baseOffset]
        : outputData[baseOffset + ch];
      if (score >= bestScore) {
        bestScore = score;
        bestClass = cls;
      }
    }

    if (bestClass < 0) {
      continue;
    }

    const category = mapClassIdToVehicleCategory(bestClass, isJointModel);
    if (category === null) {
      continue;
    }

    let cx = isChannelFirst ? outputData[baseOffset] : outputData[baseOffset];
    let cy = isChannelFirst ? outputData[ch1Offset + baseOffset] : outputData[baseOffset + 1];
    let boxW = isChannelFirst ? outputData[ch2Offset + baseOffset] : outputData[baseOffset + 2];
    let boxH = isChannelFirst ? outputData[ch3Offset + baseOffset] : outputData[baseOffset + 3];

    // 兼容某些导出配置下坐标被归一化至 [0, 1] 的情况
    if (cx <= 2.0 && cy <= 2.0 && boxW <= 1.5 && boxH <= 1.5) {
      cx *= transform.inputWidth;
      cy *= transform.inputHeight;
      boxW *= transform.inputWidth;
      boxH *= transform.inputHeight;
    }

    if (boxW <= 0 || boxH <= 0) {
      continue;
    }

    const inputLeft = cx - boxW / 2;
    const inputTop = cy - boxH / 2;
    const inputRight = cx + boxW / 2;
    const inputBottom = cy + boxH / 2;

    const srcLeft = (inputLeft - transform.padX) / transform.scale;
    const srcTop = (inputTop - transform.padY) / transform.scale;
    const srcRight = (inputRight - transform.padX) / transform.scale;
    const srcBottom = (inputBottom - transform.padY) / transform.scale;

    const clampedBox = clampBoundingBox(
      {
        left: srcLeft,
        top: srcTop,
        right: srcRight,
        bottom: srcBottom
      },
      transform.srcWidth,
      transform.srcHeight
    );

    const outWidth = clampedBox.right - clampedBox.left;
    const outHeight = clampedBox.bottom - clampedBox.top;

    if (category === VehicleCategory.LICENSE_PLATE) {
      if (outHeight < minPlateHeightPx || outWidth < 24) {
        continue;
      }
    } else if (outWidth < minVehicleWidthPx || outHeight < 32) {
      continue;
    }

    rawCandidates.push({
      trackId: 0,
      category: category,
      confidence: bestScore,
      boundingBox: clampedBox,
      rawOcrTexts: []
    });
  }

  const nmsResults = applyClassWiseNms(rawCandidates, iouThreshold);
  const limitedResults =
    nmsResults.length > maxDetections ? nmsResults.slice(0, maxDetections) : nmsResults;

  for (let i = 0; i < limitedResults.length; i++) {
    limitedResults[i].trackId = i + 1;
  }
  return limitedResults;
}

function inferIsChannelFirst(dim1: number, dim2: number, isJointModel: boolean): boolean {
  const expectedChannels = isJointModel ? 6 : 84;
  if (dim1 === expectedChannels && dim2 !== expectedChannels) {
    return true;
  }
  if (dim2 === expectedChannels && dim1 !== expectedChannels) {
    return false;
  }
  return dim1 < dim2;
}

function extractMatrixDimensions(outputShape: number[]): number[] | null {
  const nonUnitDims: number[] = [];
  for (let i = 0; i < outputShape.length; i++) {
    if (outputShape[i] !== 1) {
      nonUnitDims.push(outputShape[i]);
    }
  }
  if (nonUnitDims.length === 2) {
    return [nonUnitDims[0], nonUnitDims[1]];
  }
  return null;
}

function getTargetClassIds(isJointModel: boolean): number[] {
  return isJointModel ? [0, 1] : [2, 3, 5, 7];
}
