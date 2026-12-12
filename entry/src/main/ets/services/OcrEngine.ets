import { taskpool } from '@kit.ArkTS';
import { BusinessError } from '@kit.BasicServicesKit';
import { textRecognition } from '@kit.CoreVisionKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  BoundingBox,
  DetectionResult,
  VehicleCategory,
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
import { focusedTailBox } from '../utils/RoadVision';
import { NativeVisionBridge } from './NativeVisionBridge';
import { IOcrEngine } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalOcrEngine';
const MIN_CROP_SIZE_PX = 24;
const MIN_OCR_SIDE_PX = 160;
const MAX_OCR_SIDE_PX = 1280;
const CORE_VISION_MIN_SIDE_PX = 100;
const MAX_NATIVE_OCR_SIDE_PX = 960;

/** 单目标 OCR 识别结果 */
export interface VehicleOcrRunResult {
  meta: OcrVehicleMeta;
  rawLines: string[];
  sourceTag: string;
  cropDesc: string;
}

interface NativeTailOcrResult {
  lines: string[];
  cropDesc: string;
}

interface PlateCrop {
  crop: CompactOcrCrop;
  green: boolean;
}

/** 只传入本次裁剪的独立缓冲，避免转移整帧或在界面线程扫描颜色。 */
@Concurrent
function preparePlateCrop(buffer: ArrayBuffer, width: number, height: number, exact: boolean): PlateCrop | null {
  const pixels = new Uint8Array(buffer);
  const region: BoundingBox = { left: 0, top: 0, right: width, bottom: height };
  const roi = exact ? null : locatePlateRoiInBgra(pixels, width, height, region);
  if (!exact && !roi) {
    return null;
  }
  const green = roi ? roi.colorKind === 'GREEN_EV' :
    detectPlateColorHintInBgra(pixels, width, height, region) === 'GREEN_EV';
  const crop = NativeVisionBridge.extractCompactOcrRgbaFast(pixels, width, height, roi ? roi.box : region);
  if (!crop) {
    return null;
  }
  return { crop: crop, green: green };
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

  /** 每个目标每帧只选一个识别区域，漏读后跨帧更换裁剪范围。 */
  async recognizeTarget(frame: image.PixelMap, w: number, h: number, target: DetectionResult,
    misses: number): Promise<VehicleOcrRunResult> {
    this.lastError = '';
    const standalone = target.category === VehicleCategory.LICENSE_PLATE;
    const plate = standalone ? target.boundingBox : target.plateBox;
    const exact = plate ? expandPlateBoxForOcr(plate, w, h) : null;
    const tail = computeTailCropBox(target.boundingBox, w, h, 0.35, MIN_CROP_SIZE_PX);
    const phase = standalone ? 0 : misses % 3;
    const search = exact ?? tail;
    if (phase === 0 && search) {
      const prepared = await this.prepareRegion(frame, search, exact !== null);
      if (prepared) {
        const crop = prepared.crop;
        const lines = await this.recognizeCompactCrop(crop);
        return {
          meta: this.extractVehicleMeta(lines, prepared.green), rawLines: lines,
          sourceTag: exact ? '精框' : '底色', cropDesc: `${crop.cropWidth}x${crop.cropHeight}`
        };
      }
    }

    const focus = phase === 1 && target.boundingBox.right - target.boundingBox.left >= 120;
    const box = standalone ? exact : (focus ? focusedTailBox(target.boundingBox, w, h) : tail);
    const result = box ? await this.cropTailWithNativeScale(frame, box, w, h) : null;
    const lines: string[] = result ? result.lines : [];
    return {
      meta: this.extractVehicleMeta(lines), rawLines: lines,
      sourceTag: standalone ? '精框' : (focus ? '中下' : '车尾'),
      cropDesc: result ? result.cropDesc : '无效框'
    };
  }

  private async prepareRegion(frame: image.PixelMap, box: BoundingBox, exact: boolean): Promise<PlateCrop | null> {
    const x = Math.floor(box.left);
    const y = Math.floor(box.top);
    const width = Math.floor(box.right) - x;
    const height = Math.floor(box.bottom) - y;
    if (width < 16 || height < 8) {
      return null;
    }
    try {
      const area: image.PositionArea = {
        pixels: new ArrayBuffer(width * height * 4), offset: 0, stride: width * 4,
        region: { x: x, y: y, size: { width: width, height: height } }
      };
      await frame.readPixels(area);
      const task = new taskpool.Task(preparePlateCrop, area.pixels, width, height, exact);
      return await taskpool.execute(task) as PlateCrop | null;
    } catch (error) {
      hilog.warn(DOMAIN, TAG, '车牌区域预处理失败: %{public}s', (error as Error).message);
      return null;
    }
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
