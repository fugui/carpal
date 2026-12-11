import { BusinessError } from '@kit.BasicServicesKit';
import { textRecognition } from '@kit.CoreVisionKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  BoundingBox,
  CarPalError,
  CarPalErrorCode,
  LicensePlateInfo,
  OcrVehicleMeta
} from '../models/CarPalTypes';
import { matchBrandModel } from '../utils/BrandMatcher';
import { parseLicensePlate } from '../utils/LicensePlateParser';
import { clampBoundingBox } from '../utils/VisionGeometry';
import { IOcrEngine } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalOcrEngine';
const MIN_CROP_SIZE_PX = 24;
const MIN_OCR_SIDE_PX = 160;
const MAX_OCR_SIDE_PX = 1280;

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

    const visionInfo: textRecognition.VisionInfo = {
      pixelMap: cropPixelMap
    };
    const config: textRecognition.TextRecognitionConfiguration = {
      isDirectionDetectionSupported: false
    };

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
      this.lastError = `ocr(${err.code}):${err.message}`;
      hilog.warn(DOMAIN, TAG, 'OCR 识别失败 code=%{public}d msg=%{public}s', err.code, err.message);
      return [];
    }
  }

  extractVehicleMeta(lines: string[]): OcrVehicleMeta {
    let plateInfo: LicensePlateInfo | undefined = undefined;

    for (let i = 0; i < lines.length; i++) {
      const parsed = parseLicensePlate(lines[i]);
      if (parsed) {
        plateInfo = parsed;
        break;
      }
    }

    // 处理车牌省份与后半段被 OCR 断行拆成相邻两行的场景
    if (!plateInfo && lines.length >= 2) {
      for (let i = 0; i < lines.length - 1; i++) {
        const combined = `${lines[i]}${lines[i + 1]}`;
        const parsed = parseLicensePlate(combined);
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
