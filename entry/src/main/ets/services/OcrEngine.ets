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
import {
  locatePlateRoiInBgra,
  OcrImagePrepOptions,
  prepareOcrRgbaBuffer
} from '../utils/OcrImagePreprocessor';
import { clampBoundingBox, computeTailCropBox } from '../utils/VisionGeometry';
import { IOcrEngine } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalOcrEngine';
const MIN_CROP_SIZE_PX = 24;
const MIN_OCR_SIDE_PX = 160;
const MAX_OCR_SIDE_PX = 1280;
const CORE_VISION_MIN_SIDE_PX = 100;

/** 单辆车双阶段 OCR 识别结果 */
export interface VehicleOcrRunResult {
  meta: OcrVehicleMeta;
  rawLines: string[];
  sourceTag: string;
  cropDesc: string;
}

const ROI_PREP_OPTIONS: OcrImagePrepOptions = {
  targetMinContentWidth: 360,
  targetMinContentHeight: 110,
  maxScale: 4.0,
  maxOutputSide: 960,
  minCanvasWidth: 180,
  minCanvasHeight: 120,
  borderPadPx: 20,
  enhanceContrast: true,
  sharpenStrength: 0.30
};

const TAIL_PREP_OPTIONS: OcrImagePrepOptions = {
  targetMinContentWidth: 360,
  targetMinContentHeight: 260,
  maxScale: 3.5,
  maxOutputSide: 1280,
  minCanvasWidth: 180,
  minCanvasHeight: 140,
  borderPadPx: 16,
  enhanceContrast: true,
  sharpenStrength: 0.25
};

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

  /**
   * 双阶段车牌识别（直接复用整帧 BGRA 缓冲）：
   * - 阶段 A：在车尾区域通过车牌底色聚类精裁并对比度增强，命中合法车牌即刻返回；
   * - 阶段 B：未命中时对完整车尾区域执行放大+对比度增强兜底识别。
   */
  async recognizeVehicleFromBgra(
    bgraPixels: Uint8Array,
    frameW: number,
    frameH: number,
    vehicleBox: BoundingBox
  ): Promise<VehicleOcrRunResult> {
    const tailBox = computeTailCropBox(vehicleBox, frameW, frameH, 0.35, 24);
    if (!tailBox) {
      return {
        meta: {},
        rawLines: [],
        sourceTag: '',
        cropDesc: ''
      };
    }

    const mergedLines: string[] = [];
    let bestMeta: OcrVehicleMeta = {};
    let sourceTag = '';
    let cropDesc = '';

    // 阶段 A：车牌颜色 ROI 精裁增强
    const roiCandidate = locatePlateRoiInBgra(bgraPixels, frameW, frameH, tailBox);
    if (roiCandidate) {
      const roiPrepared = prepareOcrRgbaBuffer(
        bgraPixels,
        frameW,
        frameH,
        roiCandidate.box,
        ROI_PREP_OPTIONS
      );
      if (roiPrepared) {
        cropDesc = `${roiPrepared.cropWidth}x${roiPrepared.cropHeight}->${roiPrepared.width}x${roiPrepared.height}`;
        const roiLines = await this.recognizeRgbaBuffer(
          roiPrepared.pixels,
          roiPrepared.width,
          roiPrepared.height
        );
        for (let i = 0; i < roiLines.length; i++) {
          mergedLines.push(roiLines[i]);
        }
        const roiMeta = this.extractVehicleMeta(roiLines);
        if (roiMeta.brandModel) {
          bestMeta.brandModel = roiMeta.brandModel;
        }
        if (roiMeta.plateInfo) {
          bestMeta.plateInfo = roiMeta.plateInfo;
          sourceTag = 'ROI';
          return {
            meta: bestMeta,
            rawLines: mergedLines,
            sourceTag: sourceTag,
            cropDesc: cropDesc
          };
        }
      }
    }

    // 阶段 B：车尾全区域安全放大+对比度增强兜底
    const tailPrepared = prepareOcrRgbaBuffer(
      bgraPixels,
      frameW,
      frameH,
      tailBox,
      TAIL_PREP_OPTIONS
    );
    if (tailPrepared) {
      cropDesc = `${tailPrepared.cropWidth}x${tailPrepared.cropHeight}->${tailPrepared.width}x${tailPrepared.height}`;
      const tailLines = await this.recognizeRgbaBuffer(
        tailPrepared.pixels,
        tailPrepared.width,
        tailPrepared.height
      );
      for (let i = 0; i < tailLines.length; i++) {
        mergedLines.push(tailLines[i]);
      }
      const tailMeta = this.extractVehicleMeta(tailLines);
      if (!tailMeta.plateInfo && mergedLines.length > tailLines.length) {
        const combinedMeta = this.extractVehicleMeta(mergedLines);
        if (combinedMeta.plateInfo) {
          tailMeta.plateInfo = combinedMeta.plateInfo;
        }
        if (!tailMeta.brandModel && combinedMeta.brandModel) {
          tailMeta.brandModel = combinedMeta.brandModel;
        }
      }
      if (tailMeta.plateInfo) {
        bestMeta.plateInfo = tailMeta.plateInfo;
        sourceTag = '车尾';
      }
      if (!bestMeta.brandModel && tailMeta.brandModel) {
        bestMeta.brandModel = tailMeta.brandModel;
      }
    }

    return {
      meta: bestMeta,
      rawLines: mergedLines,
      sourceTag: sourceTag,
      cropDesc: cropDesc
    };
  }

  private async recognizeRgbaBuffer(
    rgbaPixels: Uint8Array,
    width: number,
    height: number
  ): Promise<string[]> {
    let pixelMap: image.PixelMap | null = null;
    try {
      const options: image.InitializationOptions = {
        editable: false,
        srcPixelFormat: image.PixelMapFormat.RGBA_8888,
        pixelFormat: image.PixelMapFormat.RGBA_8888,
        size: {
          width: width,
          height: height
        }
      };
      const bufferCopy = rgbaPixels.buffer.slice(
        rgbaPixels.byteOffset,
        rgbaPixels.byteOffset + rgbaPixels.byteLength
      );
      pixelMap = await image.createPixelMap(bufferCopy, options);
      return await this.recognizeCrop(pixelMap);
    } catch (error) {
      const err = error as BusinessError;
      this.lastError = `prep(${err.code},${width}x${height}):${err.message}`;
      hilog.warn(DOMAIN, TAG, '构建 OCR 增强图失败 code=%{public}d msg=%{public}s', err.code, err.message);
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

    // 处理车牌字符被拆分成连续 3 行的极端断行场景
    if (!plateInfo && lines.length >= 3) {
      for (let i = 0; i < lines.length - 2; i++) {
        const combined = `${lines[i]}${lines[i + 1]}${lines[i + 2]}`;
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
