import { BoundingBox, DetectionResult, VehicleCategory } from '../models/CarPalTypes';

/** Letterbox 缩放与边距填充元信息 */
export interface LetterboxTransform {
  scale: number;
  padX: number;
  padY: number;
  inputWidth: number;
  inputHeight: number;
  srcWidth: number;
  srcHeight: number;
}

/** YOLO 模型输入张量与坐标反算变换 */
export interface YoloInputTensorData {
  data: Float32Array;
  transform: LetterboxTransform;
}

/** 数值区间截断 */
export function clampValue(val: number, min: number, max: number): number {
  if (max < min) {
    return min;
  }
  if (val < min) {
    return min;
  }
  if (val > max) {
    return max;
  }
  return val;
}

/**
 * 计算原图到模型静态输入尺寸的等比 Letterbox 变换参数。
 */
export function computeLetterboxTransform(
  srcWidth: number,
  srcHeight: number,
  inputWidth: number,
  inputHeight: number
): LetterboxTransform {
  const safeSrcW = Math.max(1, srcWidth);
  const safeSrcH = Math.max(1, srcHeight);
  const safeInW = Math.max(1, inputWidth);
  const safeInH = Math.max(1, inputHeight);

  const scale = Math.min(safeInW / safeSrcW, safeInH / safeSrcH);
  const resizedW = safeSrcW * scale;
  const resizedH = safeSrcH * scale;
  const padX = (safeInW - resizedW) / 2;
  const padY = (safeInH - resizedH) / 2;

  return {
    scale: scale,
    padX: padX,
    padY: padY,
    inputWidth: safeInW,
    inputHeight: safeInH,
    srcWidth: safeSrcW,
    srcHeight: safeSrcH
  };
}

/**
 * 对矩形边界框执行安全截断，保证坐标完全落在图像有效宽高范围内且不倒置。
 */
export function clampBoundingBox(
  box: BoundingBox,
  imgWidth: number,
  imgHeight: number
): BoundingBox {
  const safeW = Math.max(0, imgWidth);
  const safeH = Math.max(0, imgHeight);
  const rawLeft = Math.min(box.left, box.right);
  const rawRight = Math.max(box.left, box.right);
  const rawTop = Math.min(box.top, box.bottom);
  const rawBottom = Math.max(box.top, box.bottom);

  const left = clampValue(rawLeft, 0, safeW);
  const right = clampValue(rawRight, left, safeW);
  const top = clampValue(rawTop, 0, safeH);
  const bottom = clampValue(rawBottom, top, safeH);

  return {
    left: left,
    top: top,
    right: right,
    bottom: bottom
  };
}

/**
 * 基于整车框计算车尾下部（默认纵向 40%~100%）安全裁剪区域。
 * 若裁剪后宽高任一维小于 minSizePx，则返回 null 以跳过无效 OCR。
 */
export function computeTailCropBox(
  vehicleBox: BoundingBox,
  imgWidth: number,
  imgHeight: number,
  topRatio: number = 0.4,
  minSizePx: number = 24
): BoundingBox | null {
  const clamped = clampBoundingBox(vehicleBox, imgWidth, imgHeight);
  const boxHeight = clamped.bottom - clamped.top;
  const boxWidth = clamped.right - clamped.left;
  if (boxWidth < minSizePx || boxHeight < minSizePx) {
    return null;
  }

  const ratio = clampValue(topRatio, 0, 0.9);
  const tailTop = Math.floor(clamped.top + boxHeight * ratio);
  const tailLeft = Math.floor(clamped.left);
  const tailRight = Math.ceil(clamped.right);
  const tailBottom = Math.ceil(clamped.bottom);

  const safeCrop = clampBoundingBox(
    {
      left: tailLeft,
      top: tailTop,
      right: tailRight,
      bottom: tailBottom
    },
    Math.floor(imgWidth),
    Math.floor(imgHeight)
  );

  if (
    safeCrop.right - safeCrop.left < minSizePx ||
    safeCrop.bottom - safeCrop.top < minSizePx
  ) {
    return null;
  }
  return safeCrop;
}

/**
 * 计算两个矩形边界框的交并比（IoU）。
 */
export function computeIoU(a: BoundingBox, b: BoundingBox): number {
  const interLeft = Math.max(a.left, b.left);
  const interTop = Math.max(a.top, b.top);
  const interRight = Math.min(a.right, b.right);
  const interBottom = Math.min(a.bottom, b.bottom);

  const interW = Math.max(0, interRight - interLeft);
  const interH = Math.max(0, interBottom - interTop);
  const interArea = interW * interH;
  if (interArea <= 0) {
    return 0;
  }

  const areaA = Math.max(0, a.right - a.left) * Math.max(0, a.bottom - a.top);
  const areaB = Math.max(0, b.right - b.left) * Math.max(0, b.bottom - b.top);
  const unionArea = areaA + areaB - interArea;
  if (unionArea <= 0) {
    return 0;
  }
  return interArea / unionArea;
}

/**
 * 判断检测类别是否属于可进行车尾 OCR 的车辆实体。
 */
export function isVehicleEntityCategory(category: VehicleCategory): boolean {
  return (
    category === VehicleCategory.CAR ||
    category === VehicleCategory.BUS ||
    category === VehicleCategory.TRUCK ||
    category === VehicleCategory.MOTORCYCLE
  );
}

/**
 * 对单帧车辆检测结果按线性尺寸、画面纵向贴近度与居中度综合评分排序，
 * 优先选取近景清晰车辆送入 OCR，并支持过滤过小远景目标。
 */
export function selectTopKCandidates(
  detections: DetectionResult[],
  imgWidth: number,
  imgHeight: number,
  maxCount: number = 3,
  minWidthPx: number = 0,
  minHeightPx: number = 0
): DetectionResult[] {
  if (maxCount <= 0 || detections.length === 0) {
    return [];
  }

  const safeW = Math.max(1, imgWidth);
  const safeH = Math.max(1, imgHeight);
  const frameArea = safeW * safeH;
  const centerX = safeW / 2;

  const vehicles: DetectionResult[] = [];
  for (let i = 0; i < detections.length; i++) {
    const det = detections[i];
    if (!isVehicleEntityCategory(det.category)) {
      continue;
    }
    const width = Math.max(0, det.boundingBox.right - det.boundingBox.left);
    const height = Math.max(0, det.boundingBox.bottom - det.boundingBox.top);
    if (width < minWidthPx || height < minHeightPx) {
      continue;
    }
    vehicles.push(det);
  }

  vehicles.sort((a: DetectionResult, b: DetectionResult) => {
    const scoreA = computeCandidatePriority(a.boundingBox, frameArea, centerX, safeW, safeH);
    const scoreB = computeCandidatePriority(b.boundingBox, frameArea, centerX, safeW, safeH);
    return scoreB - scoreA;
  });

  if (vehicles.length <= maxCount) {
    return vehicles;
  }
  return vehicles.slice(0, maxCount);
}

function computeCandidatePriority(
  box: BoundingBox,
  frameArea: number,
  centerX: number,
  frameWidth: number,
  frameHeight: number
): number {
  const width = Math.max(0, box.right - box.left);
  const height = Math.max(0, box.bottom - box.top);
  const sizeScore = Math.min(1, Math.sqrt((width * height) / frameArea) / 0.35);
  const bottomScore = Math.min(1, Math.max(0, box.bottom) / frameHeight);
  const boxCenterX = (box.left + box.right) / 2;
  const centerScore = Math.max(0, 1 - Math.abs(boxCenterX - centerX) / (frameWidth / 2));
  return sizeScore * 0.75 + bottomScore * 0.15 + centerScore * 0.10;
}

/**
 * 将 4 通道像素缓冲（BGRA_8888 或 RGBA_8888）执行 Letterbox 等比缩放并归一化为 YOLO Float32 张量。
 */
export function preprocessPixelsToYoloInput(
  pixels: Uint8Array,
  srcWidth: number,
  srcHeight: number,
  inputWidth: number,
  inputHeight: number,
  isBgra: boolean,
  isNhwc: boolean
): YoloInputTensorData {
  const transform = computeLetterboxTransform(srcWidth, srcHeight, inputWidth, inputHeight);
  const planeSize = transform.inputWidth * transform.inputHeight;
  const tensorData = new Float32Array(planeSize * 3);
  const padNorm = 114.0 / 255.0;
  tensorData.fill(padNorm);

  const resizedW = Math.max(1, Math.round(transform.srcWidth * transform.scale));
  const resizedH = Math.max(1, Math.round(transform.srcHeight * transform.scale));
  const startX = Math.max(0, Math.floor(transform.padX));
  const startY = Math.max(0, Math.floor(transform.padY));
  const endX = Math.min(transform.inputWidth, startX + resizedW);
  const endY = Math.min(transform.inputHeight, startY + resizedH);
  const loopW = endX - startX;
  if (loopW <= 0 || endY <= startY) {
    return {
      data: tensorData,
      transform: transform
    };
  }

  const invScale = 1.0 / transform.scale;
  const inv255 = 1.0 / 255.0;
  const rOffset = isBgra ? 2 : 0;
  const gOffset = 1;
  const bOffset = isBgra ? 0 : 2;
  const maxSrcIdx = pixels.length - 4;
  const maxSrcX = transform.srcWidth - 1;
  const maxSrcY = transform.srcHeight - 1;

  // 预计算水平采样字节偏移，避免内层循环重复坐标反算
  const srcXByteOffsets = new Int32Array(loopW);
  for (let i = 0; i < loopW; i++) {
    const dstX = startX + i;
    const srcX = Math.min(maxSrcX, Math.max(0, Math.floor((dstX - transform.padX) * invScale)));
    srcXByteOffsets[i] = srcX * 4;
  }

  const srcRowBytes = transform.srcWidth * 4;
  const plane2Offset = planeSize * 2;

  if (isNhwc) {
    for (let dstY = startY; dstY < endY; dstY++) {
      const srcY = Math.min(maxSrcY, Math.max(0, Math.floor((dstY - transform.padY) * invScale)));
      const srcRowByteBase = srcY * srcRowBytes;
      let nhwcIdx = (dstY * transform.inputWidth + startX) * 3;

      for (let i = 0; i < loopW; i++) {
        const srcPixelOffset = srcRowByteBase + srcXByteOffsets[i];
        if (srcPixelOffset >= 0 && srcPixelOffset <= maxSrcIdx) {
          tensorData[nhwcIdx] = pixels[srcPixelOffset + rOffset] * inv255;
          tensorData[nhwcIdx + 1] = pixels[srcPixelOffset + gOffset] * inv255;
          tensorData[nhwcIdx + 2] = pixels[srcPixelOffset + bOffset] * inv255;
        }
        nhwcIdx += 3;
      }
    }
  } else {
    for (let dstY = startY; dstY < endY; dstY++) {
      const srcY = Math.min(maxSrcY, Math.max(0, Math.floor((dstY - transform.padY) * invScale)));
      const srcRowByteBase = srcY * srcRowBytes;
      let dstPixelIdx = dstY * transform.inputWidth + startX;

      for (let i = 0; i < loopW; i++) {
        const srcPixelOffset = srcRowByteBase + srcXByteOffsets[i];
        if (srcPixelOffset >= 0 && srcPixelOffset <= maxSrcIdx) {
          tensorData[dstPixelIdx] = pixels[srcPixelOffset + rOffset] * inv255;
          tensorData[planeSize + dstPixelIdx] = pixels[srcPixelOffset + gOffset] * inv255;
          tensorData[plane2Offset + dstPixelIdx] = pixels[srcPixelOffset + bOffset] * inv255;
        }
        dstPixelIdx += 1;
      }
    }
  }

  return {
    data: tensorData,
    transform: transform
  };
}
