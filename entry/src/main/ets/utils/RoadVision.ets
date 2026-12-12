import { BoundingBox, DetectionResult, ThermalPolicyState, VehicleCategory } from '../models/CarPalTypes';
import { clampBoundingBox, isVehicleEntityCategory } from './VisionGeometry';

export function filterRoadDetections(input: DetectionResult[], w: number, h: number): DetectionResult[] {
  if (w <= 0 || h <= 0) {
    return [];
  }
  return input.filter((det: DetectionResult) => {
    const box = clampBoundingBox(det.boundingBox, w, h);
    if (!(box.right > box.left && box.bottom > box.top)) {
      return false;
    }
    // 路测机盖横跨整个画面，顶部位于高度的 62%~65%。保留占据画面中部的近车。
    const hood = det.category === VehicleCategory.CAR && !det.plateBox && !det.plateInfo &&
      box.left <= w * 0.04 && box.right >= w * 0.96 && box.bottom >= h * 0.975 && box.top >= h * 0.58;
    return !hood;
  });
}

export function countVehicles(detections: DetectionResult[]): number {
  return detections.filter((d: DetectionResult) => isVehicleEntityCategory(d.category)).length;
}

/** 近景低位车牌漏读时，缩小背景范围，仍保留保险杠下沿。 */
export function focusedTailBox(vehicle: BoundingBox, w: number, h: number): BoundingBox {
  const box = clampBoundingBox(vehicle, w, h);
  const inset = (box.right - box.left) * 0.12;
  return clampBoundingBox({
    left: box.left + inset, right: box.right - inset,
    top: box.top + (box.bottom - box.top) * 0.38, bottom: box.bottom
  }, w, h);
}

export function thermalStateFor(level: number): ThermalPolicyState {
  if (level >= 3) {
    return ThermalPolicyState.HOT_SUSPENDED;
  }
  return level >= 2 ? ThermalPolicyState.WARM_THROTTLED : ThermalPolicyState.NORMAL;
}

export function ocrLimit(state: ThermalPolicyState, live: boolean, elapsedMs: number): number {
  if (state === ThermalPolicyState.HOT_SUSPENDED) {
    return 0;
  }
  return state === ThermalPolicyState.WARM_THROTTLED || (live && elapsedMs >= 150) ? 1 : 2;
}
