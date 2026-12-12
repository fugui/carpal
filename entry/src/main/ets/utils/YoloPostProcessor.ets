import { DetectionResult, ModelClassSchema, VehicleCategory } from '../models/CarPalTypes';
import { inferModelClassSchemaFromChannelCount } from './JointDetectionUtils';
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
  modelSchema?: ModelClassSchema;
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

/** YOLOv8/YOLO11 多尺度 Raw-Head 输出张量项 */
export interface RawYoloHeadTensor {
  data: Float32Array;
  shape: number[];
}

interface ParsedRawHeadLayout {
  data: Float32Array;
  isNhwc: boolean;
  gridH: number;
  gridW: number;
  channels: number;
  anchors: number;
}

interface PairedRawHeadScale {
  reg: ParsedRawHeadLayout;
  cls: ParsedRawHeadLayout;
  gridH: number;
  gridW: number;
  anchors: number;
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
 * 将 `ModelClassSchema | boolean` 统一规范化为 `ModelClassSchema`。
 */
export function resolveModelSchema(schemaOrJoint?: ModelClassSchema | boolean): ModelClassSchema {
  if (typeof schemaOrJoint === 'string') {
    return schemaOrJoint;
  }
  if (schemaOrJoint === true) {
    return ModelClassSchema.JOINT_2;
  }
  return ModelClassSchema.COCO_80;
}

/**
 * 检查 YOLO 输出张量是否退化（全零、NaN/Inf 或越界垃圾数值），辅助运行时 NNRt→CPU 回退判断。
 */
export function analyzeYoloOutput(
  outputData: Float32Array,
  outputShape: number[],
  schemaOrJoint: ModelClassSchema | boolean = false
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

  const schema = resolveModelSchema(schemaOrJoint);
  const dim1 = dims[0];
  const dim2 = dims[1];
  const isChannelFirst = inferIsChannelFirst(dim1, dim2, schema);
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
  const targetClasses = getTargetClassIds(schema);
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
 * - `COCO_80`：car(2), motorcycle(3), bus(5), truck(7)
 * - `JOINT_2`：vehicle(0)->CAR, license_plate(1)->LICENSE_PLATE
 * - `JOINT_5`：car(0), motorcycle(1), bus(2), truck(3), license_plate(4)
 * - `PLATE_1`：license_plate(0)
 */
export function mapClassIdToVehicleCategory(
  classId: number,
  schemaOrJoint: ModelClassSchema | boolean = false
): VehicleCategory | null {
  const schema = resolveModelSchema(schemaOrJoint);
  if (schema === ModelClassSchema.PLATE_1) {
    return classId === 0 ? VehicleCategory.LICENSE_PLATE : null;
  }
  if (schema === ModelClassSchema.JOINT_2) {
    if (classId === 0) {
      return VehicleCategory.CAR;
    }
    if (classId === 1) {
      return VehicleCategory.LICENSE_PLATE;
    }
    return null;
  }
  if (schema === ModelClassSchema.JOINT_5) {
    switch (classId) {
      case 0:
        return VehicleCategory.CAR;
      case 1:
        return VehicleCategory.MOTORCYCLE;
      case 2:
        return VehicleCategory.BUS;
      case 3:
        return VehicleCategory.TRUCK;
      case 4:
        return VehicleCategory.LICENSE_PLATE;
      default:
        return null;
    }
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
  const schema = options?.modelSchema ?? resolveModelSchema(options?.isJointModel);

  const dims = extractMatrixDimensions(outputShape);
  if (dims === null) {
    return [];
  }

  const dim1 = dims[0];
  const dim2 = dims[1];
  const isChannelFirst = options?.isChannelFirst ?? inferIsChannelFirst(dim1, dim2, schema);
  const numChannels = isChannelFirst ? dim1 : dim2;
  const numAnchors = isChannelFirst ? dim2 : dim1;
  if (numChannels <= 4 || numAnchors <= 0 || outputData.length < numChannels * numAnchors) {
    return [];
  }

  const numClasses = numChannels - 4;
  const targetClasses = getTargetClassIds(schema);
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

    const category = mapClassIdToVehicleCategory(bestClass, schema);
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

function inferIsChannelFirst(dim1: number, dim2: number, schema: ModelClassSchema): boolean {
  let expectedChannels = 84;
  if (schema === ModelClassSchema.JOINT_2) {
    expectedChannels = 6;
  } else if (schema === ModelClassSchema.JOINT_5) {
    expectedChannels = 9;
  } else if (schema === ModelClassSchema.PLATE_1) {
    expectedChannels = 5;
  }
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

function getTargetClassIds(schema: ModelClassSchema): number[] {
  if (schema === ModelClassSchema.PLATE_1) {
    return [0];
  }
  if (schema === ModelClassSchema.JOINT_2) {
    return [0, 1];
  }
  if (schema === ModelClassSchema.JOINT_5) {
    return [0, 1, 2, 3, 4];
  }
  return [2, 3, 5, 7];
}

function sigmoid(x: number): number {
  if (x >= 20) {
    return 1.0;
  }
  if (x <= -20) {
    return 0.0;
  }
  return 1.0 / (1.0 + Math.exp(-x));
}

function parseRawHeadLayout(head: RawYoloHeadTensor): ParsedRawHeadLayout | null {
  const s = head.shape;
  if (!s || s.length !== 4 || s[0] !== 1) {
    return null;
  }
  const d1 = s[1];
  const d2 = s[2];
  const d3 = s[3];
  if (d1 <= 0 || d2 <= 0 || d3 <= 0) {
    return null;
  }

  // 优先依据空间网格对称性判断：
  // NHWC 为 [1, H, W, C]（通常 H === W 且与 C 不同）；
  // NCHW 为 [1, C, H, W]（通常 H === W 且与 C 不同）。
  let isNhwc = false;
  if (d1 === d2 && d2 !== d3) {
    isNhwc = true;
  } else if (d2 === d3 && d1 !== d2) {
    isNhwc = false;
  } else if (
    (d3 === 64 || d3 === 80 || d3 === 5 || d3 === 2 || d3 === 1) &&
    d1 !== 64 &&
    d1 !== 80
  ) {
    isNhwc = true;
  } else if (
    (d1 === 64 || d1 === 80 || d1 === 5 || d1 === 2 || d1 === 1) &&
    d3 !== 64 &&
    d3 !== 80
  ) {
    isNhwc = false;
  } else {
    isNhwc = d3 > d1;
  }

  const gridH = isNhwc ? d1 : d2;
  const gridW = isNhwc ? d2 : d3;
  const channels = isNhwc ? d3 : d1;
  const anchors = gridH * gridW;
  if (head.data.length < anchors * channels) {
    return null;
  }

  return {
    data: head.data,
    isNhwc: isNhwc,
    gridH: gridH,
    gridW: gridW,
    channels: channels,
    anchors: anchors
  };
}

function getExpectedClassChannelCount(schema: ModelClassSchema): number {
  if (schema === ModelClassSchema.PLATE_1) {
    return 1;
  }
  if (schema === ModelClassSchema.JOINT_2) {
    return 2;
  }
  if (schema === ModelClassSchema.JOINT_5) {
    return 5;
  }
  return 80;
}

function pairRawHeadScales(
  heads: RawYoloHeadTensor[],
  schema: ModelClassSchema
): PairedRawHeadScale[] | null {
  if (!heads || heads.length < 6) {
    return null;
  }

  const regs: ParsedRawHeadLayout[] = [];
  const clss: ParsedRawHeadLayout[] = [];
  const expectedClsChannels = getExpectedClassChannelCount(schema);

  for (let i = 0; i < heads.length; i++) {
    const parsed = parseRawHeadLayout(heads[i]);
    if (!parsed) {
      return null;
    }
    if (parsed.channels === 64) {
      regs.push(parsed);
    } else if (parsed.channels === expectedClsChannels || parsed.channels >= 1) {
      clss.push(parsed);
    }
  }

  if (regs.length === 0 || regs.length !== clss.length) {
    return null;
  }

  const paired: PairedRawHeadScale[] = [];
  const usedCls: boolean[] = [];
  for (let i = 0; i < clss.length; i++) {
    usedCls.push(false);
  }

  for (let i = 0; i < regs.length; i++) {
    const r = regs[i];
    let matchedCls: ParsedRawHeadLayout | undefined = undefined;
    for (let j = 0; j < clss.length; j++) {
      if (!usedCls[j] && clss[j].gridH === r.gridH && clss[j].gridW === r.gridW) {
        usedCls[j] = true;
        matchedCls = clss[j];
        break;
      }
    }
    if (!matchedCls) {
      return null;
    }
    paired.push({
      reg: r,
      cls: matchedCls,
      gridH: r.gridH,
      gridW: r.gridW,
      anchors: r.anchors
    });
  }

  return paired;
}

function readRawHeadValue(
  layout: ParsedRawHeadLayout,
  anchorIdx: number,
  channelIdx: number
): number {
  if (layout.isNhwc) {
    return layout.data[anchorIdx * layout.channels + channelIdx];
  }
  return layout.data[channelIdx * layout.anchors + anchorIdx];
}

function computeDflDistance(
  reg: ParsedRawHeadLayout,
  anchorIdx: number,
  binOffset: number
): number {
  let maxVal = -Infinity;
  for (let b = 0; b < 16; b++) {
    const v = readRawHeadValue(reg, anchorIdx, binOffset + b);
    if (v > maxVal) {
      maxVal = v;
    }
  }
  let sumExp = 0;
  let weightedSum = 0;
  for (let b = 0; b < 16; b++) {
    const v = readRawHeadValue(reg, anchorIdx, binOffset + b);
    const e = Math.exp(v - maxVal);
    sumExp += e;
    weightedSum += e * b;
  }
  if (sumExp <= 0) {
    return 0;
  }
  return weightedSum / sumExp;
}

/**
 * 从 6 头 Raw-Head 输出形状自动推断模型的类别 Schema。
 */
export function inferSchemaFromRawHeadShapes(shapes: number[][]): ModelClassSchema {
  for (let i = 0; i < shapes.length; i++) {
    const s = shapes[i];
    if (!s || s.length !== 4 || s[0] !== 1) {
      continue;
    }
    const d1 = s[1];
    const d2 = s[2];
    const d3 = s[3];
    let channels = -1;
    if (d1 === d2 && d2 !== d3) {
      channels = d3;
    } else if (d2 === d3 && d1 !== d2) {
      channels = d1;
    } else {
      channels = d1 === 64 ? d1 : d3;
    }
    if (channels > 0 && channels !== 64) {
      return inferModelClassSchemaFromChannelCount(channels);
    }
  }
  return ModelClassSchema.COCO_80;
}

/**
 * 从 6 头 Raw-Head 张量数组推断模型类别 Schema。
 */
export function inferSchemaFromRawHeads(heads: RawYoloHeadTensor[]): ModelClassSchema {
  const shapes: number[][] = [];
  for (let i = 0; i < heads.length; i++) {
    shapes.push(heads[i].shape);
  }
  return inferSchemaFromRawHeadShapes(shapes);
}

/**
 * 从单头 YOLO 输出形状自动推断模型类别 Schema（如 [1, 6, 8400] -> JOINT_2）。
 */
export function inferSchemaFromSingleHeadShape(outputShape: number[]): ModelClassSchema {
  const dims = extractMatrixDimensions(outputShape);
  if (dims === null) {
    return ModelClassSchema.COCO_80;
  }
  const minDim = Math.min(dims[0], dims[1]);
  const numClasses = minDim - 4;
  if (numClasses <= 0) {
    return ModelClassSchema.COCO_80;
  }
  return inferModelClassSchemaFromChannelCount(numClasses);
}

/**
 * 检查 6 输出纯 CNN Raw-Head 张量健康度（原始 logit 未过 Sigmoid，通过最大绝对值判断是否全零退化）。
 */
export function analyzeYoloRawHeads(
  heads: RawYoloHeadTensor[],
  schemaOrJoint: ModelClassSchema | boolean = false
): YoloOutputDiagnostics {
  const schema = resolveModelSchema(schemaOrJoint);
  const scales = pairRawHeadScales(heads, schema);
  if (!scales) {
    return {
      valid: false,
      isDegenerate: true,
      maxAnyScore: 0,
      maxVehicleScore: 0,
      reason: 'RawHead张量形状不匹配'
    };
  }

  const targetClasses = getTargetClassIds(schema);
  let maxAbsVal = 0;
  let maxVehicleProb = 0;
  let maxAnyProb = 0;

  for (let s = 0; s < scales.length; s++) {
    const scale = scales[s];
    const cls = scale.cls;
    const reg = scale.reg;
    const anchors = scale.anchors;
    const numClasses = cls.channels;

    // 1. 全量扫描目标车辆/车牌类别通道 logit，准确统计最高概率并排查 NaN/Inf
    for (let anchorIdx = 0; anchorIdx < anchors; anchorIdx++) {
      for (let t = 0; t < targetClasses.length; t++) {
        const clsId = targetClasses[t];
        if (clsId >= numClasses) {
          continue;
        }
        const logit = readRawHeadValue(cls, anchorIdx, clsId);
        if (!Number.isFinite(logit)) {
          return {
            valid: true,
            isDegenerate: true,
            maxAnyScore: maxAnyProb,
            maxVehicleScore: maxVehicleProb,
            reason: 'RawHead包含NaN/Inf'
          };
        }
        const absLogit = Math.abs(logit);
        if (absLogit > maxAbsVal) {
          maxAbsVal = absLogit;
        }
        const prob = sigmoid(logit);
        if (prob > maxVehicleProb) {
          maxVehicleProb = prob;
        }
        if (prob > maxAnyProb) {
          maxAnyProb = prob;
        }
      }
    }

    // 2. 按步长抽样检查 reg/cls 张量是否全零退化或含 NaN/Inf
    const strideStep = Math.max(1, Math.floor(anchors / 64));
    for (let anchorIdx = 0; anchorIdx < anchors; anchorIdx += strideStep) {
      for (let b = 0; b < 64; b += 8) {
        const rv = readRawHeadValue(reg, anchorIdx, b);
        if (!Number.isFinite(rv)) {
          return {
            valid: true,
            isDegenerate: true,
            maxAnyScore: maxAnyProb,
            maxVehicleScore: maxVehicleProb,
            reason: 'RawHead回归包含NaN/Inf'
          };
        }
        const absR = Math.abs(rv);
        if (absR > maxAbsVal) {
          maxAbsVal = absR;
        }
      }
    }
  }

  if (maxAbsVal <= 1e-6) {
    return {
      valid: true,
      isDegenerate: true,
      maxAnyScore: 0,
      maxVehicleScore: 0,
      reason: '输出全零或退化'
    };
  }

  return {
    valid: true,
    isDegenerate: false,
    maxAnyScore: maxAnyProb,
    maxVehicleScore: maxVehicleProb,
    reason: 'ok'
  };
}

/**
 * 在 ArkTS 侧对纯 CNN 6 输出 Raw-Head 执行超轻量 DFL + 阈值剪枝解码（99.7% 背景格子不执行 Math.exp）。
 */
export function decodeYoloRawHeads(
  heads: RawYoloHeadTensor[],
  transform: LetterboxTransform,
  options?: YoloDecodeOptions
): DetectionResult[] {
  const confThreshold = options?.confThreshold ?? 0.28;
  const iouThreshold = options?.iouThreshold ?? 0.45;
  const minVehicleWidthPx = options?.minVehicleWidthPx ?? 48;
  const minPlateHeightPx = options?.minPlateHeightPx ?? 16;
  const maxDetections = options?.maxDetections ?? 20;
  const schema = options?.modelSchema ?? resolveModelSchema(options?.isJointModel);

  const scales = pairRawHeadScales(heads, schema);
  if (!scales) {
    return [];
  }

  const safeConf = Math.min(0.999, Math.max(0.001, confThreshold));
  const logitThreshold = Math.log(safeConf / (1.0 - safeConf));
  const targetClasses = getTargetClassIds(schema);
  const rawCandidates: DetectionResult[] = [];

  for (let s = 0; s < scales.length; s++) {
    const scale = scales[s];
    const reg = scale.reg;
    const cls = scale.cls;
    const gridH = scale.gridH;
    const gridW = scale.gridW;
    const strideX = transform.inputWidth / Math.max(1, gridW);
    const strideY = transform.inputHeight / Math.max(1, gridH);
    const numClasses = cls.channels;

    for (let gy = 0; gy < gridH; gy++) {
      const rowOffset = gy * gridW;
      for (let gx = 0; gx < gridW; gx++) {
        const anchorIdx = rowOffset + gx;
        let bestClass = -1;
        let bestLogit = logitThreshold;

        for (let t = 0; t < targetClasses.length; t++) {
          const clsId = targetClasses[t];
          if (clsId >= numClasses) {
            continue;
          }
          const logit = readRawHeadValue(cls, anchorIdx, clsId);
          if (logit >= bestLogit) {
            bestLogit = logit;
            bestClass = clsId;
          }
        }

        if (bestClass < 0) {
          continue;
        }

        const category = mapClassIdToVehicleCategory(bestClass, schema);
        if (category === null) {
          continue;
        }

        const dl = computeDflDistance(reg, anchorIdx, 0);
        const dt = computeDflDistance(reg, anchorIdx, 16);
        const dr = computeDflDistance(reg, anchorIdx, 32);
        const db = computeDflDistance(reg, anchorIdx, 48);

        const cxGrid = gx + 0.5;
        const cyGrid = gy + 0.5;
        const inputLeft = (cxGrid - dl) * strideX;
        const inputTop = (cyGrid - dt) * strideY;
        const inputRight = (cxGrid + dr) * strideX;
        const inputBottom = (cyGrid + db) * strideY;

        if (inputRight <= inputLeft || inputBottom <= inputTop) {
          continue;
        }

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
          confidence: sigmoid(bestLogit),
          boundingBox: clampedBox,
          rawOcrTexts: []
        });
      }
    }
  }

  const nmsResults = applyClassWiseNms(rawCandidates, iouThreshold);
  const limitedResults =
    nmsResults.length > maxDetections ? nmsResults.slice(0, maxDetections) : nmsResults;

  for (let i = 0; i < limitedResults.length; i++) {
    limitedResults[i].trackId = i + 1;
  }
  return limitedResults;
}
