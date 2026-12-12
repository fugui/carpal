import { BoundingBox } from '../models/CarPalTypes';
import { clampBoundingBox } from './VisionGeometry';

const MIN_CROP_SIDE_PX = 8;
const DAY_MS = 86400000;

export interface CroppedBgra {
  pixels: Uint8Array;
  width: number;
  height: number;
}

export interface SnapshotFileInfo {
  path: string;
  modifiedAt: number;
}

/**
 * 从整帧 BGRA 中裁剪车辆框，并按整数步长最近邻降采样至长边 <= maxSidePx。
 * 裁剪前先 clamp 到图像范围；退化框或像素缓冲不足时返回 null。
 */
export function cropAndDownscaleBgra(
  bgra: Uint8Array,
  frameW: number,
  frameH: number,
  box: BoundingBox,
  maxSidePx: number
): CroppedBgra | null {
  if (frameW <= 0 || frameH <= 0 || bgra.length < frameW * frameH * 4) {
    return null;
  }
  const clamped = clampBoundingBox(box, frameW, frameH);
  const left = Math.floor(clamped.left);
  const top = Math.floor(clamped.top);
  const cropW = Math.floor(clamped.right) - left;
  const cropH = Math.floor(clamped.bottom) - top;
  if (cropW < MIN_CROP_SIDE_PX || cropH < MIN_CROP_SIDE_PX) {
    return null;
  }
  const step = Math.max(1, Math.ceil(Math.max(cropW, cropH) / Math.max(1, maxSidePx)));
  const outW = Math.floor(cropW / step);
  const outH = Math.floor(cropH / step);
  const out = new Uint8Array(outW * outH * 4);
  for (let y = 0; y < outH; y++) {
    const srcRow = (top + y * step) * frameW;
    for (let x = 0; x < outW; x++) {
      const src = (srcRow + left + x * step) * 4;
      const dst = (y * outW + x) * 4;
      out[dst] = bgra[src];
      out[dst + 1] = bgra[src + 1];
      out[dst + 2] = bgra[src + 2];
      out[dst + 3] = bgra[src + 3];
    }
  }
  return { pixels: out, width: outW, height: outH };
}

/**
 * 缩略图淘汰计划：先删除超过 maxAgeDays 的文件，再按时间从旧到新淘汰超出 maxCount 的部分。
 */
export function planSnapshotEviction(
  files: SnapshotFileInfo[],
  now: number,
  maxAgeDays: number,
  maxCount: number
): string[] {
  const evict: string[] = [];
  const kept: SnapshotFileInfo[] = [];
  for (let i = 0; i < files.length; i++) {
    if (now - files[i].modifiedAt > maxAgeDays * DAY_MS) {
      evict.push(files[i].path);
    } else {
      kept.push(files[i]);
    }
  }
  kept.sort((a: SnapshotFileInfo, b: SnapshotFileInfo) => a.modifiedAt - b.modifiedAt);
  const overflow = kept.length - Math.max(0, maxCount);
  for (let i = 0; i < overflow; i++) {
    evict.push(kept[i].path);
  }
  return evict;
}
