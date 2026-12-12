import { BoundingBox } from '../models/CarPalTypes';
import { clampValue, computeIoU } from './VisionGeometry';

export interface FitRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/**
 * 计算分析帧需顺时针旋转的角度（0/90/180/270），使其与屏幕上看到的预览同向（正向）。
 * 公式（后置相机）：(传感器方向 - 显示旋转×90 + 360) % 360。
 * @param cameraOrientation 相机传感器安装方向（CameraDevice.cameraOrientation）
 * @param displayRotation 屏幕旋转索引 0/1/2/3 对应 0/90/180/270
 */
export function computeUprightRotationDeg(cameraOrientation: number, displayRotation: number): number {
  if (!isFinite(cameraOrientation)) {
    return 0;
  }
  if (displayRotation !== 0 && displayRotation !== 1 && displayRotation !== 2 && displayRotation !== 3) {
    // 未知旋转值：负数按竖屏处理，其余无效值不旋转
    return displayRotation < 0 ? normalizeDeg(cameraOrientation) : 0;
  }
  return normalizeDeg(cameraOrientation - displayRotation * 90);
}

function normalizeDeg(deg: number): number {
  return ((Math.round(deg / 90) * 90) % 360 + 360) % 360;
}

/**
 * 在容器内按宽高比 aspect（宽/高）居中等比适配（letterbox），保证预览不被拉伸压缩。
 */
export function computePreviewFitRect(containerW: number, containerH: number, aspect: number): FitRect {
  if (containerW <= 0 || containerH <= 0 || aspect <= 0 || !isFinite(aspect)) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  let w = containerW;
  let h = w / aspect;
  if (h > containerH) {
    h = containerH;
    w = h * aspect;
  }
  return { x: (containerW - w) / 2, y: (containerH - h) / 2, width: w, height: h };
}

/** CameraKit 返回的是角度，display.rotation 是四分之一圈的序号。 */
export function resolveCameraRotation(sensor: number, rotation: number, output?: number): number {
  if (output === 0 || output === 90 || output === 180 || output === 270) {
    return output;
  }
  return computeUprightRotationDeg(sensor, rotation);
}

/** 从车顶向上逐行尝试，再试车底。空间不足时舍弃标签。 */
export function placeLabel(box: BoundingBox, width: number, bounds: BoundingBox,
  occupied: BoundingBox[]): BoundingBox | null {
  if (!(width > 0 && width <= bounds.right - bounds.left)) {
    return null;
  }
  const x = clampValue(box.left, bounds.left, bounds.right - width);
  for (const y of [box.top - 20, box.top - 40, box.top - 60, box.bottom + 2, box.bottom + 22]) {
    if (y < bounds.top || y + 18 > bounds.bottom) {
      continue;
    }
    const label: BoundingBox = { left: x, right: x + width, top: y, bottom: y + 18 };
    if (!occupied.some((rect: BoundingBox) => computeIoU(rect, label) > 0)) {
      return label;
    }
  }
  return null;
}
