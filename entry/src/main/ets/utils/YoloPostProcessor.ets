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
  const rawCandidates: DetectionResult[] = [];

  for (let anchorIdx = 0; anchorIdx < numAnchors; anchorIdx++) {
    let bestClass = -1;
    let bestScore = confThreshold;

    for (let cls = 0; cls < numClasses; cls++) {
      const score = readTensorValue(
        outputData,
        4 + cls,
        anchorIdx,
        numChannels,
        numAnchors,
        isChannelFirst
      );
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

    let cx = readTensorValue(outputData, 0, anchorIdx, numChannels, numAnchors, isChannelFirst);
    let cy = readTensorValue(outputData, 1, anchorIdx, numChannels, numAnchors, isChannelFirst);
    let boxW = readTensorValue(outputData, 2, anchorIdx, numChannels, numAnchors, isChannelFirst);
    let boxH = readTensorValue(outputData, 3, anchorIdx, numChannels, numAnchors, isChannelFirst);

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
  if (outputShape.length === 2) {
    return [outputShape[0], outputShape[1]];
  }
  if (outputShape.length === 3 && outputShape[0] === 1) {
    return [outputShape[1], outputShape[2]];
  }
  return null;
}

function readTensorValue(
  data: Float32Array,
  channelIdx: number,
  anchorIdx: number,
  numChannels: number,
  numAnchors: number,
  isChannelFirst: boolean
): number {
  if (isChannelFirst) {
    return data[channelIdx * numAnchors + anchorIdx];
  }
  return data[anchorIdx * numChannels + channelIdx];
}
