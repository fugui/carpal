import { BoundingBox } from '../models/CarPalTypes';
import { clampBoundingBox, clampValue } from './VisionGeometry';

/** 支持的车牌底色类别 */
export type PlateColorKind = 'BLUE' | 'GREEN_EV' | 'YELLOW';

/** 车牌颜色 ROI 定位结果 */
export interface PlateRoiCandidate {
  box: BoundingBox;
  colorKind: PlateColorKind;
  score: number;
}

/** OCR 图像增强与安全尺寸规范化参数 */
export interface OcrImagePrepOptions {
  targetMinContentWidth: number;
  targetMinContentHeight: number;
  maxScale: number;
  maxOutputSide: number;
  minCanvasWidth: number;
  minCanvasHeight: number;
  borderPadPx: number;
  enhanceContrast: boolean;
  sharpenStrength: number;
}

/** 预处理后的紧凑像素缓冲区与几何元信息 */
export interface PreparedPixelBuffer {
  pixels: Uint8Array;
  width: number;
  height: number;
  cropWidth: number;
  cropHeight: number;
  scale: number;
}

/** 轻量紧凑 OCR 裁剪缓冲（仅做整数步长下采样、小幅补边与 LUT 对比度拉伸，放大交由原生 C++ pixelMap.scale 执行） */
export interface CompactOcrCrop {
  pixels: Uint8Array;
  width: number;
  height: number;
  cropWidth: number;
  cropHeight: number;
  recommendedScale: number;
}

interface ColorGridInfo {
  gridW: number;
  gridH: number;
  stepX: number;
  stepY: number;
  startX: number;
  startY: number;
  searchW: number;
  searchH: number;
  blueMask: Uint8Array;
  greenMask: Uint8Array;
  yellowMask: Uint8Array;
}

const MAX_GRID_WIDTH = 140;
const MAX_GRID_HEIGHT = 70;
const MAX_ASPECT_RATIO = 7.5;
const MIN_CORE_VISION_WIDTH = 160;
const MIN_CORE_VISION_HEIGHT = 120;
const MAX_CORE_VISION_SIDE = 1280;

export function isPlateColorPixel(
  r: number,
  g: number,
  b: number,
  colorKind: PlateColorKind
): boolean {
  if (colorKind === 'BLUE') {
    // 暗部降低绝对色差门槛，同时提高蓝红比例要求，避免把灰色车漆当成蓝牌。
    if (b < 60) {
      return b >= 36 && b - r >= 16 && b - g >= 6 && b * 100 >= r * 160;
    }
    return b - r >= 22 && b - g >= 6 && b * 100 >= r * 128;
  }
  if (colorKind === 'GREEN_EV') {
    return g >= 85 && (g - r) >= 16 && (g - b) >= 10 && r <= 200;
  }
  return r >= 115 && g >= 95 && (r - b) >= 42 && (g - b) >= 32 && Math.abs(r - g) <= 60;
}

function buildColorMasksGrid(
  bgraPixels: Uint8Array,
  frameWidth: number,
  frameHeight: number,
  clampedSearch: BoundingBox
): ColorGridInfo | null {
  const startX = Math.floor(clampedSearch.left);
  const startY = Math.floor(clampedSearch.top);
  const searchW = Math.floor(clampedSearch.right) - startX;
  const searchH = Math.floor(clampedSearch.bottom) - startY;
  if (searchW < 20 || searchH < 10) {
    return null;
  }

  const stepX = Math.max(1, Math.ceil(searchW / MAX_GRID_WIDTH));
  const stepY = Math.max(1, Math.ceil(searchH / MAX_GRID_HEIGHT));
  const gridW = Math.max(1, Math.ceil(searchW / stepX));
  const gridH = Math.max(1, Math.ceil(searchH / stepY));
  const cellCount = gridW * gridH;

  const blueMask = new Uint8Array(cellCount);
  const greenMask = new Uint8Array(cellCount);
  const yellowMask = new Uint8Array(cellCount);
  const maxByteIdx = bgraPixels.length - 4;

  for (let gy = 0; gy < gridH; gy++) {
    const sy = Math.min(frameHeight - 1, startY + gy * stepY);
    const rowBase = sy * frameWidth * 4;
    const gridRow = gy * gridW;
    for (let gx = 0; gx < gridW; gx++) {
      const sx = Math.min(frameWidth - 1, startX + gx * stepX);
      const byteIdx = rowBase + sx * 4;
      if (byteIdx < 0 || byteIdx > maxByteIdx) {
        continue;
      }
      const b = bgraPixels[byteIdx];
      const g = bgraPixels[byteIdx + 1];
      const r = bgraPixels[byteIdx + 2];
      const cellIdx = gridRow + gx;
      if (isPlateColorPixel(r, g, b, 'BLUE')) {
        blueMask[cellIdx] = 1;
      }
      if (isPlateColorPixel(r, g, b, 'GREEN_EV')) {
        greenMask[cellIdx] = 1;
      }
      if (isPlateColorPixel(r, g, b, 'YELLOW')) {
        yellowMask[cellIdx] = 1;
      }
    }
  }

  return {
    gridW: gridW,
    gridH: gridH,
    stepX: stepX,
    stepY: stepY,
    startX: startX,
    startY: startY,
    searchW: searchW,
    searchH: searchH,
    blueMask: blueMask,
    greenMask: greenMask,
    yellowMask: yellowMask
  };
}

function dilateHorizontalMask(
  rawMask: Uint8Array,
  gridW: number,
  gridH: number,
  radius: number
): Uint8Array {
  const dilated = new Uint8Array(gridW * gridH);
  for (let gy = 0; gy < gridH; gy++) {
    const rowBase = gy * gridW;
    for (let gx = 0; gx < gridW; gx++) {
      if (rawMask[rowBase + gx] === 0) {
        continue;
      }
      const left = Math.max(0, gx - radius);
      const right = Math.min(gridW - 1, gx + radius);
      for (let x = left; x <= right; x++) {
        dilated[rowBase + x] = 1;
      }
    }
  }
  return dilated;
}

function evaluateMaskComponents(
  grid: ColorGridInfo,
  rawMask: Uint8Array,
  colorKind: PlateColorKind,
  frameWidth: number,
  frameHeight: number
): PlateRoiCandidate | null {
  const dilated = dilateHorizontalMask(rawMask, grid.gridW, grid.gridH, 2);
  const totalCells = grid.gridW * grid.gridH;
  const visited = new Uint8Array(totalCells);
  const queue = new Int32Array(totalCells);

  let bestCandidate: PlateRoiCandidate | null = null;
  const minAspect = colorKind === 'GREEN_EV' ? 1.8 : 1.5;
  const maxAspect = colorKind === 'GREEN_EV' ? 7.5 : 6.5;

  for (let idx = 0; idx < totalCells; idx++) {
    if (dilated[idx] === 0 || visited[idx] === 1) {
      continue;
    }

    let head = 0;
    let tail = 0;
    queue[tail] = idx;
    tail += 1;
    visited[idx] = 1;

    let minGx = grid.gridW;
    let maxGx = 0;
    let minGy = grid.gridH;
    let maxGy = 0;

    while (head < tail) {
      const cur = queue[head];
      head += 1;
      const gy = Math.floor(cur / grid.gridW);
      const gx = cur - gy * grid.gridW;

      if (gx < minGx) {
        minGx = gx;
      }
      if (gx > maxGx) {
        maxGx = gx;
      }
      if (gy < minGy) {
        minGy = gy;
      }
      if (gy > maxGy) {
        maxGy = gy;
      }

      if (gx > 0) {
        const leftIdx = cur - 1;
        if (dilated[leftIdx] === 1 && visited[leftIdx] === 0) {
          visited[leftIdx] = 1;
          queue[tail] = leftIdx;
          tail += 1;
        }
      }
      if (gx + 1 < grid.gridW) {
        const rightIdx = cur + 1;
        if (dilated[rightIdx] === 1 && visited[rightIdx] === 0) {
          visited[rightIdx] = 1;
          queue[tail] = rightIdx;
          tail += 1;
        }
      }
      if (gy > 0) {
        const topIdx = cur - grid.gridW;
        if (dilated[topIdx] === 1 && visited[topIdx] === 0) {
          visited[topIdx] = 1;
          queue[tail] = topIdx;
          tail += 1;
        }
      }
      if (gy + 1 < grid.gridH) {
        const bottomIdx = cur + grid.gridW;
        if (dilated[bottomIdx] === 1 && visited[bottomIdx] === 0) {
          visited[bottomIdx] = 1;
          queue[tail] = bottomIdx;
          tail += 1;
        }
      }
    }

    const compW = (maxGx - minGx + 1) * grid.stepX;
    const compH = (maxGy - minGy + 1) * grid.stepY;
    if (compW < 20 || compH < 8) {
      continue;
    }
    if (compW > grid.searchW * 0.82 && compH > grid.searchH * 0.62) {
      continue;
    }

    const aspect = compW / Math.max(1, compH);
    if (aspect < minAspect || aspect > maxAspect) {
      continue;
    }

    let boxCellCount = 0;
    let rawColorCells = 0;
    for (let gy = minGy; gy <= maxGy; gy++) {
      const rowBase = gy * grid.gridW;
      for (let gx = minGx; gx <= maxGx; gx++) {
        boxCellCount += 1;
        if (rawMask[rowBase + gx] === 1) {
          rawColorCells += 1;
        }
      }
    }

    if (boxCellCount <= 0) {
      continue;
    }
    const fillRatio = rawColorCells / boxCellCount;
    if (fillRatio < 0.16 || fillRatio > 0.92) {
      continue;
    }

    // 字符笔画造成一定比例非车牌背景孔洞，填充率接近 0.45~0.75 时纹理最丰富
    const charContrastScore = 1 - Math.min(1, Math.abs(fillRatio - 0.56) / 0.44);
    const aspectScore = Math.max(0, 1 - Math.abs(aspect - 3.2) / 3.5);
    const areaRatio = (compW * compH) / Math.max(1, grid.searchW * grid.searchH);
    const sizeScore = Math.min(1, areaRatio / 0.12);

    const compCenterX = grid.startX + ((minGx + maxGx + 1) * 0.5) * grid.stepX;
    // 车尾侧边小块琥珀色转向灯很容易被当成黄色车牌。
    const relativeX = (compCenterX - grid.startX) / grid.searchW;
    if (colorKind === 'YELLOW' && compW < grid.searchW * 0.17 && (relativeX < 0.15 || relativeX > 0.85)) {
      continue;
    }
    const searchCenterX = grid.startX + grid.searchW * 0.5;
    const centerScore = Math.max(
      0,
      1 - Math.abs(compCenterX - searchCenterX) / Math.max(1, grid.searchW * 0.5)
    );

    const score =
      aspectScore * 0.35 + charContrastScore * 0.30 + sizeScore * 0.20 + centerScore * 0.15;

    if (!bestCandidate || score > bestCandidate.score) {
      const padX = Math.max(12, Math.round(compW * 0.35));
      const padBottom = Math.max(8, Math.round(compH * 0.65));
      const padTop =
        colorKind === 'GREEN_EV'
          ? Math.max(12, Math.round(compH * 1.05))
          : Math.max(8, Math.round(compH * 0.65));

      const rawLeft = grid.startX + minGx * grid.stepX - padX;
      const rawTop = grid.startY + minGy * grid.stepY - padTop;
      const rawRight = grid.startX + (maxGx + 1) * grid.stepX + padX;
      const rawBottom = grid.startY + (maxGy + 1) * grid.stepY + padBottom;

      const expandedBox = clampBoundingBox(
        {
          left: rawLeft,
          top: rawTop,
          right: rawRight,
          bottom: rawBottom
        },
        frameWidth,
        frameHeight
      );

      if (expandedBox.right - expandedBox.left >= 24 && expandedBox.bottom - expandedBox.top >= 12) {
        bestCandidate = {
          box: expandedBox,
          colorKind: colorKind,
          score: score
        };
      }
    }
  }

  return bestCandidate;
}

/**
 * 在车尾搜索区域（BGRA_8888 缓冲）内通过蓝/绿/黄车牌色块与字符孔洞密度定位车牌 ROI。
 */
export function locatePlateRoiInBgra(
  bgraPixels: Uint8Array,
  frameWidth: number,
  frameHeight: number,
  searchBox: BoundingBox
): PlateRoiCandidate | null {
  if (frameWidth <= 0 || frameHeight <= 0 || bgraPixels.length < frameWidth * frameHeight * 4) {
    return null;
  }

  const clampedSearch = clampBoundingBox(searchBox, frameWidth, frameHeight);
  const grid = buildColorMasksGrid(bgraPixels, frameWidth, frameHeight, clampedSearch);
  if (!grid) {
    return null;
  }

  const candidates: PlateRoiCandidate[] = [];
  const blueCandidate = evaluateMaskComponents(grid, grid.blueMask, 'BLUE', frameWidth, frameHeight);
  if (blueCandidate) {
    candidates.push(blueCandidate);
  }
  const greenCandidate = evaluateMaskComponents(
    grid,
    grid.greenMask,
    'GREEN_EV',
    frameWidth,
    frameHeight
  );
  if (greenCandidate) {
    candidates.push(greenCandidate);
  }
  const yellowCandidate = evaluateMaskComponents(
    grid,
    grid.yellowMask,
    'YELLOW',
    frameWidth,
    frameHeight
  );
  if (yellowCandidate) {
    candidates.push(yellowCandidate);
  }

  if (candidates.length === 0) {
    return null;
  }

  candidates.sort((a: PlateRoiCandidate, b: PlateRoiCandidate) => b.score - a.score);
  return candidates[0];
}

function applyContrastStretchInPlace(
  rgbaPixels: Uint8Array,
  canvasWidth: number,
  offsetX: number,
  offsetY: number,
  contentW: number,
  contentH: number
): void {
  const hist = new Int32Array(256);
  let sampleCount = 0;

  for (let y = 0; y < contentH; y++) {
    const rowBase = ((offsetY + y) * canvasWidth + offsetX) * 4;
    for (let x = 0; x < contentW; x++) {
      const p = rowBase + x * 4;
      const lum = (rgbaPixels[p] * 77 + rgbaPixels[p + 1] * 150 + rgbaPixels[p + 2] * 29) >> 8;
      hist[lum] += 1;
      sampleCount += 1;
    }
  }

  if (sampleCount <= 16) {
    return;
  }

  const lowTarget = Math.max(1, Math.floor(sampleCount * 0.02));
  const highTarget = Math.max(lowTarget + 1, Math.floor(sampleCount * 0.98));

  let acc = 0;
  let lowVal = 0;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= lowTarget) {
      lowVal = i;
      break;
    }
  }

  acc = 0;
  let highVal = 255;
  for (let i = 0; i < 256; i++) {
    acc += hist[i];
    if (acc >= highTarget) {
      highVal = i;
      break;
    }
  }

  const range = highVal - lowVal;
  if (range < 15 || range > 195) {
    return;
  }

  const rawGain = 255.0 / range;
  const gain = Math.min(2.4, rawGain);
  const center = (lowVal + highVal) * 0.5;

  const lut = new Uint8Array(256);
  for (let v = 0; v < 256; v++) {
    const stretched = Math.round((v - center) * gain + 127.5);
    lut[v] = clampValue(stretched, 0, 255);
  }

  for (let y = 0; y < contentH; y++) {
    const rowBase = ((offsetY + y) * canvasWidth + offsetX) * 4;
    for (let x = 0; x < contentW; x++) {
      const p = rowBase + x * 4;
      rgbaPixels[p] = lut[rgbaPixels[p]];
      rgbaPixels[p + 1] = lut[rgbaPixels[p + 1]];
      rgbaPixels[p + 2] = lut[rgbaPixels[p + 2]];
    }
  }
}

function applyUnsharpMaskInPlace(
  rgbaPixels: Uint8Array,
  canvasWidth: number,
  offsetX: number,
  offsetY: number,
  contentW: number,
  contentH: number,
  strength: number
): void {
  if (contentW < 3 || contentH < 3 || strength <= 0) {
    return;
  }

  const srcCopy = new Uint8Array(contentW * contentH * 3);
  for (let y = 0; y < contentH; y++) {
    const canvasRow = ((offsetY + y) * canvasWidth + offsetX) * 4;
    const copyRow = y * contentW * 3;
    for (let x = 0; x < contentW; x++) {
      const sp = canvasRow + x * 4;
      const cp = copyRow + x * 3;
      srcCopy[cp] = rgbaPixels[sp];
      srcCopy[cp + 1] = rgbaPixels[sp + 1];
      srcCopy[cp + 2] = rgbaPixels[sp + 2];
    }
  }

  const rowStride = contentW * 3;
  for (let y = 1; y < contentH - 1; y++) {
    const copyRow = y * rowStride;
    const canvasRow = ((offsetY + y) * canvasWidth + offsetX) * 4;
    for (let x = 1; x < contentW - 1; x++) {
      const cp = copyRow + x * 3;
      const dp = canvasRow + x * 4;
      for (let c = 0; c < 3; c++) {
        const cur = srcCopy[cp + c];
        const avg4 =
          (srcCopy[cp - 3 + c] +
            srcCopy[cp + 3 + c] +
            srcCopy[cp - rowStride + c] +
            srcCopy[cp + rowStride + c]) *
          0.25;
        const sharpened = Math.round(cur + strength * (cur - avg4));
        rgbaPixels[dp + c] = clampValue(sharpened, 0, 255);
      }
    }
  }
}

/**
 * 将 BGRA_8888 帧中的指定边界框裁剪、双线性等比放大、安全补边并增强为 RGBA_8888 缓冲，
 * 保证输出宽高与长宽比始终满足 CoreVisionKit 约束，杜绝 1001400001 小图失败。
 */
export function prepareOcrRgbaBuffer(
  bgraPixels: Uint8Array,
  frameWidth: number,
  frameHeight: number,
  cropBox: BoundingBox,
  options: OcrImagePrepOptions
): PreparedPixelBuffer | null {
  if (frameWidth <= 0 || frameHeight <= 0 || bgraPixels.length < frameWidth * frameHeight * 4) {
    return null;
  }

  const clamped = clampBoundingBox(cropBox, frameWidth, frameHeight);
  const cropX = Math.floor(clamped.left);
  const cropY = Math.floor(clamped.top);
  const cropW = Math.floor(clamped.right) - cropX;
  const cropH = Math.floor(clamped.bottom) - cropY;
  if (cropW < 16 || cropH < 8) {
    return null;
  }

  const pad = Math.max(0, Math.round(options.borderPadPx));
  const maxContentSide = Math.max(64, Math.min(MAX_CORE_VISION_SIDE, options.maxOutputSide) - pad * 2);
  const desiredScale = Math.max(
    1.0,
    options.targetMinContentWidth / cropW,
    options.targetMinContentHeight / cropH
  );
  const maxAllowedScale = Math.min(
    Math.max(1.0, options.maxScale),
    maxContentSide / cropW,
    maxContentSide / cropH
  );
  const scale = clampValue(desiredScale, 0.25, Math.max(0.25, maxAllowedScale));

  const contentW = Math.max(1, Math.min(maxContentSide, Math.round(cropW * scale)));
  const contentH = Math.max(1, Math.min(maxContentSide, Math.round(cropH * scale)));

  const minSafeW = Math.max(MIN_CORE_VISION_WIDTH, options.minCanvasWidth);
  const minSafeH = Math.max(MIN_CORE_VISION_HEIGHT, options.minCanvasHeight);

  let canvasW = Math.max(minSafeW, contentW + pad * 2);
  let canvasH = Math.max(minSafeH, contentH + pad * 2);

  if (canvasW / Math.max(1, canvasH) > MAX_ASPECT_RATIO) {
    canvasH = Math.ceil(canvasW / MAX_ASPECT_RATIO);
  }
  if (canvasH / Math.max(1, canvasW) > MAX_ASPECT_RATIO) {
    canvasW = Math.ceil(canvasH / MAX_ASPECT_RATIO);
  }

  const maxCanvasLimit = Math.min(MAX_CORE_VISION_SIDE, Math.max(minSafeW, options.maxOutputSide));
  canvasW = Math.min(maxCanvasLimit, canvasW);
  canvasH = Math.min(maxCanvasLimit, canvasH);

  const offsetX = Math.max(0, Math.floor((canvasW - contentW) / 2));
  const offsetY = Math.max(0, Math.floor((canvasH - contentH) / 2));

  const outPixels = new Uint8Array(canvasW * canvasH * 4);
  for (let i = 0; i < outPixels.length; i += 4) {
    outPixels[i] = 128;
    outPixels[i + 1] = 128;
    outPixels[i + 2] = 128;
    outPixels[i + 3] = 255;
  }

  const xScale = cropW / contentW;
  const yScale = cropH / contentH;
  const maxSrcX = cropX + cropW - 1;
  const maxSrcY = cropY + cropH - 1;

  for (let dy = 0; dy < contentH; dy++) {
    const syFloat = cropY + (dy + 0.5) * yScale - 0.5;
    const sy0 = clampValue(Math.floor(syFloat), cropY, maxSrcY);
    const sy1 = Math.min(maxSrcY, sy0 + 1);
    const wy = clampValue(syFloat - sy0, 0, 1);
    const invWy = 1 - wy;

    const row0Base = sy0 * frameWidth * 4;
    const row1Base = sy1 * frameWidth * 4;
    const dstRowBase = ((offsetY + dy) * canvasW + offsetX) * 4;

    for (let dx = 0; dx < contentW; dx++) {
      const sxFloat = cropX + (dx + 0.5) * xScale - 0.5;
      const sx0 = clampValue(Math.floor(sxFloat), cropX, maxSrcX);
      const sx1 = Math.min(maxSrcX, sx0 + 1);
      const wx = clampValue(sxFloat - sx0, 0, 1);
      const invWx = 1 - wx;

      const p00 = row0Base + sx0 * 4;
      const p01 = row0Base + sx1 * 4;
      const p10 = row1Base + sx0 * 4;
      const p11 = row1Base + sx1 * 4;

      const w00 = invWx * invWy;
      const w01 = wx * invWy;
      const w10 = invWx * wy;
      const w11 = wx * wy;

      // 源格式为 BGRA_8888，输出格式为 RGBA_8888
      const r = Math.round(
        bgraPixels[p00 + 2] * w00 +
          bgraPixels[p01 + 2] * w01 +
          bgraPixels[p10 + 2] * w10 +
          bgraPixels[p11 + 2] * w11
      );
      const g = Math.round(
        bgraPixels[p00 + 1] * w00 +
          bgraPixels[p01 + 1] * w01 +
          bgraPixels[p10 + 1] * w10 +
          bgraPixels[p11 + 1] * w11
      );
      const b = Math.round(
        bgraPixels[p00] * w00 +
          bgraPixels[p01] * w01 +
          bgraPixels[p10] * w10 +
          bgraPixels[p11] * w11
      );

      const dp = dstRowBase + dx * 4;
      outPixels[dp] = clampValue(r, 0, 255);
      outPixels[dp + 1] = clampValue(g, 0, 255);
      outPixels[dp + 2] = clampValue(b, 0, 255);
      outPixels[dp + 3] = 255;
    }
  }

  if (options.enhanceContrast) {
    applyContrastStretchInPlace(outPixels, canvasW, offsetX, offsetY, contentW, contentH);
  }
  if (options.sharpenStrength > 0) {
    applyUnsharpMaskInPlace(
      outPixels,
      canvasW,
      offsetX,
      offsetY,
      contentW,
      contentH,
      options.sharpenStrength
    );
  }

  return {
    pixels: outPixels,
    width: canvasW,
    height: canvasH,
    cropWidth: cropW,
    cropHeight: cropH,
    scale: scale
  };
}

/**
 * 从 BGRA_8888 整帧中提取紧凑型 RGBA_8888 裁剪图（仅对超限大图按整数步长抽样并补齐安全留白/长宽比），
 * 随后配合 2%~98% LUT 对比度拉伸并给出 recommendedScale，交由原生 C++ ImageKit.scale() 放大。
 */
export function extractCompactOcrRgba(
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
  if (frameWidth <= 0 || frameHeight <= 0 || bgraPixels.length < frameWidth * frameHeight * 4) {
    return null;
  }

  const clamped = clampBoundingBox(cropBox, frameWidth, frameHeight);
  const cropX = Math.floor(clamped.left);
  const cropY = Math.floor(clamped.top);
  const cropW = Math.floor(clamped.right) - cropX;
  const cropH = Math.floor(clamped.bottom) - cropY;
  if (cropW < 16 || cropH < 8) {
    return null;
  }

  const safeMaxRaw = Math.max(64, maxRawSide);
  const step = Math.max(1, Math.ceil(cropW / safeMaxRaw), Math.ceil(cropH / safeMaxRaw));
  const contentW = Math.max(1, Math.floor(cropW / step));
  const contentH = Math.max(1, Math.floor(cropH / step));

  const safePad = Math.max(0, Math.round(padPx));
  let canvasW = contentW + safePad * 2;
  let canvasH = contentH + safePad * 2;

  const maxCompactAspect = 6.5;
  if (canvasW / Math.max(1, canvasH) > maxCompactAspect) {
    canvasH = Math.ceil(canvasW / maxCompactAspect);
  }
  if (canvasH / Math.max(1, canvasW) > maxCompactAspect) {
    canvasW = Math.ceil(canvasH / maxCompactAspect);
  }

  const offsetX = Math.max(0, Math.floor((canvasW - contentW) / 2));
  const offsetY = Math.max(0, Math.floor((canvasH - contentH) / 2));

  const outPixels = new Uint8Array(canvasW * canvasH * 4);
  for (let i = 0; i < outPixels.length; i += 4) {
    outPixels[i] = 128;
    outPixels[i + 1] = 128;
    outPixels[i + 2] = 128;
    outPixels[i + 3] = 255;
  }

  const frameStride = frameWidth * 4;
  for (let dy = 0; dy < contentH; dy++) {
    const sy = Math.min(frameHeight - 1, cropY + dy * step);
    const srcRow = sy * frameStride;
    const dstRow = ((offsetY + dy) * canvasW + offsetX) * 4;
    for (let dx = 0; dx < contentW; dx++) {
      const sx = Math.min(frameWidth - 1, cropX + dx * step);
      const sp = srcRow + sx * 4;
      const dp = dstRow + dx * 4;
      outPixels[dp] = bgraPixels[sp + 2];
      outPixels[dp + 1] = bgraPixels[sp + 1];
      outPixels[dp + 2] = bgraPixels[sp];
      outPixels[dp + 3] = 255;
    }
  }

  if (enhanceContrast) {
    applyContrastStretchInPlace(outPixels, canvasW, offsetX, offsetY, contentW, contentH);
  }

  const safeTargetW = Math.max(MIN_CORE_VISION_WIDTH, targetMinW);
  const safeTargetH = Math.max(MIN_CORE_VISION_HEIGHT, targetMinH);
  const safeMaxOut = Math.min(MAX_CORE_VISION_SIDE, Math.max(safeTargetW, safeTargetH, maxOutSide));

  const desiredScale = Math.max(
    1.0,
    safeTargetW / Math.max(1, canvasW),
    safeTargetH / Math.max(1, canvasH)
  );
  const maxAllowedScale = Math.max(
    1.0,
    Math.min(safeMaxOut / Math.max(1, canvasW), safeMaxOut / Math.max(1, canvasH))
  );
  const recommendedScale = clampValue(desiredScale, 1.0, maxAllowedScale);

  return {
    pixels: outPixels,
    width: canvasW,
    height: canvasH,
    cropWidth: cropW,
    cropHeight: cropH,
    recommendedScale: recommendedScale
  };
}

/**
 * 为录像回放 UI 生成轻量级 BGRA_8888 预览图缓冲（宽度限制在 maxWidth 内，降低 1080p UI 拷贝开销）。
 */
export function downsampleBgraForPreview(
  bgraPixels: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  maxWidth: number = 960
): PreparedPixelBuffer | null {
  if (srcWidth <= 0 || srcHeight <= 0 || bgraPixels.length < srcWidth * srcHeight * 4) {
    return null;
  }
  const safeMaxW = Math.max(64, maxWidth);
  if (srcWidth <= safeMaxW) {
    return {
      pixels: bgraPixels.slice(0, srcWidth * srcHeight * 4),
      width: srcWidth,
      height: srcHeight,
      cropWidth: srcWidth,
      cropHeight: srcHeight,
      scale: 1.0
    };
  }

  const scale = safeMaxW / srcWidth;
  const dstW = safeMaxW;
  const dstH = Math.max(2, Math.round(srcHeight * scale));
  const outPixels = new Uint8Array(dstW * dstH * 4);
  const srcStride = srcWidth * 4;

  const srcXOffsets = new Int32Array(dstW);
  for (let dx = 0; dx < dstW; dx++) {
    const sx = Math.min(srcWidth - 1, Math.floor((dx + 0.5) / scale));
    srcXOffsets[dx] = sx * 4;
  }

  for (let dy = 0; dy < dstH; dy++) {
    const sy = Math.min(srcHeight - 1, Math.floor((dy + 0.5) / scale));
    const srcRow = sy * srcStride;
    const dstRow = dy * dstW * 4;
    for (let dx = 0; dx < dstW; dx++) {
      const sp = srcRow + srcXOffsets[dx];
      const dp = dstRow + dx * 4;
      outPixels[dp] = bgraPixels[sp];
      outPixels[dp + 1] = bgraPixels[sp + 1];
      outPixels[dp + 2] = bgraPixels[sp + 2];
      outPixels[dp + 3] = bgraPixels[sp + 3];
    }
  }

  return {
    pixels: outPixels,
    width: dstW,
    height: dstH,
    cropWidth: srcWidth,
    cropHeight: srcHeight,
    scale: scale
  };
}
