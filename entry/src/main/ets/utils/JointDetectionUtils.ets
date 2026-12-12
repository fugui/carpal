import { BoundingBox, DetectionResult, ModelClassSchema, VehicleCategory } from '../models/CarPalTypes';
import { clampBoundingBox, isVehicleEntityCategory } from './VisionGeometry';

/** 车牌底色快速提示类别 */
export type PlateColorHint = 'BLUE' | 'GREEN_EV' | 'YELLOW' | 'UNKNOWN';

/**
 * 根据模型分类头通道数推断类别 Schema：
 * - 1 -> PLATE_1（纯车牌单类）
 * - 2 -> JOINT_2（0=vehicle, 1=license_plate）
 * - 5 -> JOINT_5（0=car, 1=motorcycle, 2=bus, 3=truck, 4=license_plate）
 * - 其余 -> COCO_80
 */
export function inferModelClassSchemaFromChannelCount(numClasses: number): ModelClassSchema {
  if (numClasses === 1) {
    return ModelClassSchema.PLATE_1;
  }
  if (numClasses === 2) {
    return ModelClassSchema.JOINT_2;
  }
  if (numClasses === 5) {
    return ModelClassSchema.JOINT_5;
  }
  return ModelClassSchema.COCO_80;
}

function boxArea(box: BoundingBox): number {
  return Math.max(0, box.right - box.left) * Math.max(0, box.bottom - box.top);
}

function intersectionArea(a: BoundingBox, b: BoundingBox): number {
  const il = Math.max(a.left, b.left);
  const it = Math.max(a.top, b.top);
  const ir = Math.min(a.right, b.right);
  const ib = Math.min(a.bottom, b.bottom);
  return Math.max(0, ir - il) * Math.max(0, ib - it);
}

function expandVehicleToleranceBox(vehicleBox: BoundingBox): BoundingBox {
  const vw = Math.max(1, vehicleBox.right - vehicleBox.left);
  const vh = Math.max(1, vehicleBox.bottom - vehicleBox.top);
  const tolX = vw * 0.05;
  const tolY = vh * 0.05;
  return {
    left: vehicleBox.left - tolX,
    top: vehicleBox.top - tolY,
    right: vehicleBox.right + tolX,
    bottom: vehicleBox.bottom + tolY
  };
}

/**
 * 将联合检测输出的 `LICENSE_PLATE` 子框挂接到所属车辆的 `plateBox` / `plateConfidence`。
 * - 已挂接的车牌子框不再作为独立元素重复输出；
 * - 未匹配到任何车辆的孤立高置信车牌（如画面边缘半截车尾）保留输出以便直接触发 OCR。
 */
export function associatePlatesToVehicles(detections: DetectionResult[]): DetectionResult[] {
  if (detections.length === 0) {
    return [];
  }

  const vehicles: DetectionResult[] = [];
  const plates: DetectionResult[] = [];

  for (let i = 0; i < detections.length; i++) {
    const det = detections[i];
    if (det.category === VehicleCategory.LICENSE_PLATE) {
      plates.push(det);
    } else if (isVehicleEntityCategory(det.category)) {
      vehicles.push(det);
    }
  }

  if (plates.length === 0) {
    return detections.slice();
  }

  const clonedVehicles: DetectionResult[] = [];
  const bestMatchScores: number[] = [];
  for (let i = 0; i < vehicles.length; i++) {
    const v = vehicles[i];
    clonedVehicles.push({
      trackId: v.trackId,
      category: v.category,
      confidence: v.confidence,
      boundingBox: v.boundingBox,
      plateBox: v.plateBox,
      plateConfidence: v.plateConfidence,
      plateInfo: v.plateInfo,
      brandModel: v.brandModel,
      rawOcrTexts: v.rawOcrTexts
    });
    bestMatchScores.push(-1);
  }

  const standalonePlates: DetectionResult[] = [];

  for (let pIdx = 0; pIdx < plates.length; pIdx++) {
    const plate = plates[pIdx];
    const pArea = boxArea(plate.boundingBox);
    if (pArea <= 0) {
      continue;
    }

    const pCenterX = (plate.boundingBox.left + plate.boundingBox.right) * 0.5;
    const pCenterY = (plate.boundingBox.top + plate.boundingBox.bottom) * 0.5;

    let bestVehicleIdx = -1;
    let bestScore = -1;

    for (let vIdx = 0; vIdx < clonedVehicles.length; vIdx++) {
      const vBox = clonedVehicles[vIdx].boundingBox;
      const vArea = boxArea(vBox);
      if (vArea <= 0 || pArea > vArea * 0.35) {
        continue;
      }

      const tolBox = expandVehicleToleranceBox(vBox);
      const inter = intersectionArea(plate.boundingBox, tolBox);
      const containment = inter / pArea;
      const centerInside =
        pCenterX >= tolBox.left &&
        pCenterX <= tolBox.right &&
        pCenterY >= tolBox.top &&
        pCenterY <= tolBox.bottom;

      if (containment < 0.5 && !centerInside) {
        continue;
      }

      const vWidth = Math.max(1, vBox.right - vBox.left);
      const vHeight = Math.max(1, vBox.bottom - vBox.top);
      const relY = (pCenterY - vBox.top) / vHeight;
      // 车牌通常位于车辆纵向中下部（40%~95%）
      const lowerHalfBonus = relY >= 0.35 ? Math.min(1.0, (relY - 0.35) / 0.45) : 0.0;
      const vCenterX = (vBox.left + vBox.right) * 0.5;
      const horizontalCenterBonus = Math.max(
        0.0,
        1.0 - Math.abs(pCenterX - vCenterX) / (vWidth * 0.5)
      );

      const score =
        containment * 0.60 +
        lowerHalfBonus * 0.25 +
        horizontalCenterBonus * 0.15;

      if (score > bestScore) {
        bestScore = score;
        bestVehicleIdx = vIdx;
      }
    }

    if (bestVehicleIdx >= 0) {
      const compositeScore = bestScore * 0.7 + plate.confidence * 0.3;
      if (compositeScore > bestMatchScores[bestVehicleIdx]) {
        bestMatchScores[bestVehicleIdx] = compositeScore;
        clonedVehicles[bestVehicleIdx].plateBox = plate.boundingBox;
        clonedVehicles[bestVehicleIdx].plateConfidence = plate.confidence;
      }
    } else {
      standalonePlates.push(plate);
    }
  }

  const merged: DetectionResult[] = [];
  for (let i = 0; i < clonedVehicles.length; i++) {
    merged.push(clonedVehicles[i]);
  }
  for (let i = 0; i < standalonePlates.length; i++) {
    merged.push(standalonePlates[i]);
  }
  return merged;
}

/**
 * 在联合模型检测出的车牌框基础上适度外扩安全留白并执行边界截断，保障汉字首字不被切边。
 */
export function expandPlateBoxForOcr(
  plateBox: BoundingBox,
  frameW: number,
  frameH: number
): BoundingBox | null {
  if (frameW <= 0 || frameH <= 0) {
    return null;
  }
  const baseClamped = clampBoundingBox(plateBox, frameW, frameH);
  const w = baseClamped.right - baseClamped.left;
  const h = baseClamped.bottom - baseClamped.top;
  if (w < 16 || h < 8) {
    return null;
  }

  const padX = Math.max(6, Math.round(w * 0.12));
  const padY = Math.max(4, Math.round(h * 0.18));
  const expanded = clampBoundingBox(
    {
      left: baseClamped.left - padX,
      top: baseClamped.top - padY,
      right: baseClamped.right + padX,
      bottom: baseClamped.bottom + padY
    },
    frameW,
    frameH
  );

  if (expanded.right - expanded.left < 16 || expanded.bottom - expanded.top < 8) {
    return null;
  }
  return expanded;
}

/**
 * 在已知车牌框内快速抽样判断蓝/绿/黄底色，辅助区分新能源绿牌（最多抽样约 400 点，零内存分配）。
 */
export function detectPlateColorHintInBgra(
  bgraPixels: Uint8Array,
  frameW: number,
  frameH: number,
  plateBox: BoundingBox
): PlateColorHint {
  if (frameW <= 0 || frameH <= 0 || bgraPixels.length < frameW * frameH * 4) {
    return 'UNKNOWN';
  }
  const clamped = clampBoundingBox(plateBox, frameW, frameH);
  const x0 = Math.floor(clamped.left);
  const y0 = Math.floor(clamped.top);
  const w = Math.floor(clamped.right) - x0;
  const h = Math.floor(clamped.bottom) - y0;
  if (w < 8 || h < 4) {
    return 'UNKNOWN';
  }

  const stepX = Math.max(1, Math.ceil(w / 25));
  const stepY = Math.max(1, Math.ceil(h / 16));
  const rowStride = frameW * 4;
  const maxByteIdx = bgraPixels.length - 4;

  let total = 0;
  let blueCount = 0;
  let greenCount = 0;
  let yellowCount = 0;

  for (let y = y0; y < y0 + h; y += stepY) {
    const rowBase = y * rowStride;
    for (let x = x0; x < x0 + w; x += stepX) {
      const idx = rowBase + x * 4;
      if (idx < 0 || idx > maxByteIdx) {
        continue;
      }
      const b = bgraPixels[idx];
      const g = bgraPixels[idx + 1];
      const r = bgraPixels[idx + 2];
      total += 1;

      if (b >= 60 && (b - r) >= 22 && (b - g) >= 6 && b * 100 >= r * 128) {
        blueCount += 1;
      } else if (g >= 85 && (g - r) >= 16 && (g - b) >= 10 && r <= 200) {
        greenCount += 1;
      } else if (r >= 115 && g >= 95 && (r - b) >= 42 && (g - b) >= 32 && Math.abs(r - g) <= 60) {
        yellowCount += 1;
      }
    }
  }

  if (total === 0) {
    return 'UNKNOWN';
  }

  let bestKind: PlateColorHint = 'UNKNOWN';
  let bestCount = 0;
  if (blueCount > bestCount) {
    bestCount = blueCount;
    bestKind = 'BLUE';
  }
  if (greenCount > bestCount) {
    bestCount = greenCount;
    bestKind = 'GREEN_EV';
  }
  if (yellowCount > bestCount) {
    bestCount = yellowCount;
    bestKind = 'YELLOW';
  }

  if (bestCount / total < 0.12) {
    return 'UNKNOWN';
  }
  return bestKind;
}
