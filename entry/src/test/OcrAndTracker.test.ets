import { describe, it, expect } from '@ohos/hypium';
import { BoundingBox, DetectionResult, PlateType, VehicleCategory } from '../main/ets/models/CarPalTypes';
import {
  extractCompactOcrRgba,
  locatePlateRoiInBgra,
  OcrImagePrepOptions,
  prepareOcrRgbaBuffer
} from '../main/ets/utils/OcrImagePreprocessor';
import { findFuzzyEncounterKey, VehicleTracker } from '../main/ets/utils/VehicleTracker';

function drawSyntheticPlateOnBgra(
  pixels: Uint8Array,
  frameW: number,
  x0: number,
  y0: number,
  plateW: number,
  plateH: number,
  b: number,
  g: number,
  r: number,
  charB: number,
  charG: number,
  charR: number
): void {
  for (let y = y0; y < y0 + plateH; y++) {
    for (let x = x0; x < x0 + plateW; x++) {
      const idx = (y * frameW + x) * 4;
      const inCharBand = y >= y0 + Math.floor(plateH * 0.22) && y <= y0 + Math.floor(plateH * 0.78);
      const isStroke = inCharBand && ((x - x0) % 7 === 2 || (x - x0) % 7 === 3);
      pixels[idx] = isStroke ? charB : b;
      pixels[idx + 1] = isStroke ? charG : g;
      pixels[idx + 2] = isStroke ? charR : r;
      pixels[idx + 3] = 255;
    }
  }
}

export default function ocrAndTrackerTest(): void {
  describe('OcrAndTrackerTest', () => {
    it('dark_blue_plate_beats_amber_tail_light_and_ignores_gray_paint', 0, () => {
      const frame = new Uint8Array(260 * 160 * 4);
      const area: BoundingBox = { left: 0, top: 0, right: 260, bottom: 160 };
      drawSyntheticPlateOnBgra(frame, 260, 94, 92, 72, 22, 45, 35, 32, 60, 60, 60);
      expect(locatePlateRoiInBgra(frame, 260, 160, area)).assertNull();
      drawSyntheticPlateOnBgra(frame, 260, 14, 8, 22, 14, 32, 160, 230, 40, 40, 40);
      expect(locatePlateRoiInBgra(frame, 260, 160, area)).assertNull();
      drawSyntheticPlateOnBgra(frame, 260, 94, 92, 72, 22, 45, 35, 19, 60, 60, 60);
      const roi = locatePlateRoiInBgra(frame, 260, 160, area);
      expect(roi?.colorKind).assertEqual('BLUE');
      expect((roi?.box.left ?? 260) <= 94 && (roi?.box.right ?? 0) >= 166).assertTrue();
    });

    it('locate_plate_roi_detects_blue_green_and_yellow_plates_and_ignores_solid_body', 0, () => {
      const frameW = 320;
      const frameH = 200;

      // 1. 蓝牌测试（深色车尾内有蓝底白字车牌）
      const blueFrame = new Uint8Array(frameW * frameH * 4);
      for (let i = 0; i < blueFrame.length; i += 4) {
        blueFrame[i] = 35;
        blueFrame[i + 1] = 35;
        blueFrame[i + 2] = 35;
        blueFrame[i + 3] = 255;
      }
      drawSyntheticPlateOnBgra(blueFrame, frameW, 120, 110, 72, 22, 180, 95, 25, 240, 240, 240);
      const blueRoi = locatePlateRoiInBgra(blueFrame, frameW, frameH, {
        left: 20,
        top: 60,
        right: 280,
        bottom: 185
      });
      expect(blueRoi !== null).assertTrue();
      expect(blueRoi?.colorKind).assertEqual('BLUE');
      expect((blueRoi?.box.left ?? 999) <= 120).assertTrue();
      expect((blueRoi?.box.right ?? 0) >= 192).assertTrue();

      // 2. 新能源绿牌测试
      const greenFrame = new Uint8Array(frameW * frameH * 4);
      for (let i = 0; i < greenFrame.length; i += 4) {
        greenFrame[i] = 40;
        greenFrame[i + 1] = 40;
        greenFrame[i + 2] = 40;
        greenFrame[i + 3] = 255;
      }
      drawSyntheticPlateOnBgra(greenFrame, frameW, 110, 120, 82, 22, 70, 185, 55, 20, 20, 20);
      const greenRoi = locatePlateRoiInBgra(greenFrame, frameW, frameH, {
        left: 20,
        top: 70,
        right: 280,
        bottom: 185
      });
      expect(greenRoi !== null).assertTrue();
      expect(greenRoi?.colorKind).assertEqual('GREEN_EV');

      // 3. 黄牌测试
      const yellowFrame = new Uint8Array(frameW * frameH * 4);
      for (let i = 0; i < yellowFrame.length; i += 4) {
        yellowFrame[i] = 45;
        yellowFrame[i + 1] = 45;
        yellowFrame[i + 2] = 45;
        yellowFrame[i + 3] = 255;
      }
      drawSyntheticPlateOnBgra(yellowFrame, frameW, 115, 115, 76, 24, 30, 185, 220, 20, 20, 20);
      const yellowRoi = locatePlateRoiInBgra(yellowFrame, frameW, frameH, {
        left: 20,
        top: 70,
        right: 280,
        bottom: 185
      });
      expect(yellowRoi !== null).assertTrue();
      expect(yellowRoi?.colorKind).assertEqual('YELLOW');

      // 4. 纯蓝色大面积车身（无字符纹理且占比过大）应返回 null
      const solidBlueCar = new Uint8Array(frameW * frameH * 4);
      for (let i = 0; i < solidBlueCar.length; i += 4) {
        solidBlueCar[i] = 190;
        solidBlueCar[i + 1] = 90;
        solidBlueCar[i + 2] = 20;
        solidBlueCar[i + 3] = 255;
      }
      const noRoi = locatePlateRoiInBgra(solidBlueCar, frameW, frameH, {
        left: 20,
        top: 60,
        right: 280,
        bottom: 185
      });
      expect(noRoi).assertNull();
    });

    it('prepare_ocr_rgba_buffer_enforces_core_vision_dimensions_and_bgra_to_rgba', 0, () => {
      const frameW = 240;
      const frameH = 120;
      const bgra = new Uint8Array(frameW * frameH * 4);
      // 填充低对比度区域：B=50, G=100, R=180
      for (let i = 0; i < bgra.length; i += 4) {
        bgra[i] = 50;
        bgra[i + 1] = 100;
        bgra[i + 2] = 180;
        bgra[i + 3] = 255;
      }
      // 在小区域内部添加稍亮一点的文字笔画（R=210, G=140, B=80）
      for (let y = 45; y < 55; y++) {
        for (let x = 80; x < 120; x += 4) {
          const idx = (y * frameW + x) * 4;
          bgra[idx] = 80;
          bgra[idx + 1] = 140;
          bgra[idx + 2] = 210;
        }
      }

      const opts: OcrImagePrepOptions = {
        targetMinContentWidth: 360,
        targetMinContentHeight: 110,
        maxScale: 4.0,
        maxOutputSide: 960,
        minCanvasWidth: 180,
        minCanvasHeight: 120,
        borderPadPx: 20,
        enhanceContrast: true,
        sharpenStrength: 0.25
      };

      const prepared = prepareOcrRgbaBuffer(
        bgra,
        frameW,
        frameH,
        { left: 70, top: 40, right: 130, bottom: 60 },
        opts
      );
      expect(prepared !== null).assertTrue();
      expect((prepared?.width ?? 0) >= 160).assertTrue();
      expect((prepared?.height ?? 0) >= 120).assertTrue();
      const aspect = (prepared?.width ?? 1) / Math.max(1, prepared?.height ?? 1);
      expect(aspect <= 7.5 && aspect >= 1 / 7.5).assertTrue();

      // 检查中央内容区已转为 RGBA（R 通道 > B 通道）
      if (prepared !== null) {
        const centerPixel =
          (Math.floor(prepared.height / 2) * prepared.width + Math.floor(prepared.width / 2)) * 4;
        expect(prepared.pixels[centerPixel] > prepared.pixels[centerPixel + 2]).assertTrue();
      }

      // 校验极端细长图同样被补边至安全宽高比
      const extremeStrip = prepareOcrRgbaBuffer(
        bgra,
        frameW,
        frameH,
        { left: 10, top: 40, right: 230, bottom: 50 },
        opts
      );
      expect(extremeStrip !== null).assertTrue();
      const stripRatio = (extremeStrip?.width ?? 1) / Math.max(1, extremeStrip?.height ?? 1);
      expect(stripRatio <= 7.5).assertTrue();
      expect((extremeStrip?.height ?? 0) >= 120).assertTrue();
    });

    it('vehicle_tracker_votes_stabilizes_plates_and_schedules_ocr_budget', 0, () => {
      const tracker = new VehicleTracker(3000, 0.2, 2500);

      const frame1: DetectionResult[] = [
        {
          trackId: 0,
          category: VehicleCategory.CAR,
          confidence: 0.9,
          boundingBox: { left: 100, top: 200, right: 340, bottom: 420 },
          rawOcrTexts: []
        }
      ];
      tracker.updateDetections(frame1, 1000);
      expect(frame1[0].trackId).assertEqual(1);
      expect(tracker.shouldRunOcr(1, 1000)).assertTrue();

      // 第1帧识别略抖动成 粤B967ME
      tracker.recordOcrResult(1, 1000, {
        plateNo: '粤B967ME',
        plateType: PlateType.STANDARD_BLUE_YELLOW,
        confidence: 0.85
      });

      // 第2帧车框轻微移动，IoU 应匹配到同一 trackId=1
      const frame2: DetectionResult[] = [
        {
          trackId: 0,
          category: VehicleCategory.CAR,
          confidence: 0.91,
          boundingBox: { left: 112, top: 204, right: 350, bottom: 425 },
          rawOcrTexts: []
        }
      ];
      tracker.updateDetections(frame2, 1400);
      expect(frame2[0].trackId).assertEqual(1);
      expect(tracker.shouldRunOcr(1, 1400)).assertTrue();

      // 第2、3帧均识别为 粤B967MF，2票胜出并锁定跳过短期冗余 OCR
      tracker.recordOcrResult(1, 1400, {
        plateNo: '粤B967MF',
        plateType: PlateType.STANDARD_BLUE_YELLOW,
        confidence: 0.85
      });
      const frame3: DetectionResult[] = [
        {
          trackId: 0,
          category: VehicleCategory.CAR,
          confidence: 0.92,
          boundingBox: { left: 118, top: 206, right: 356, bottom: 428 },
          rawOcrTexts: []
        }
      ];
      tracker.updateDetections(frame3, 1800);
      const voted = tracker.recordOcrResult(1, 1800, {
        plateNo: '粤B967MF',
        plateType: PlateType.STANDARD_BLUE_YELLOW,
        confidence: 0.85
      });
      expect(voted?.plateNo).assertEqual('粤B967MF');

      // 已达 2 票确认，2200ms 时跳过冗余 OCR，回填车牌不断链
      expect(tracker.shouldRunOcr(1, 2200)).assertFalse();
      const frame4: DetectionResult[] = [
        {
          trackId: 0,
          category: VehicleCategory.CAR,
          confidence: 0.9,
          boundingBox: { left: 120, top: 208, right: 358, bottom: 430 },
          rawOcrTexts: []
        }
      ];
      tracker.updateDetections(frame4, 2200);
      tracker.applyTrackInfo(frame4);
      expect(frame4[0].plateInfo?.plateNo).assertEqual('粤B967MF');

      // 超过 2500ms 复核周期后重新允许复核
      expect(tracker.shouldRunOcr(1, 4400)).assertTrue();

      // 验证模糊同行车牌去重
      const lastSeenMap = new Map<string, number>();
      lastSeenMap.set('粤B967MF', 1800);
      const matched = findFuzzyEncounterKey(['粤B967MF'], lastSeenMap, '粤B967ME', 2500, 20000);
      expect(matched).assertEqual('粤B967MF');
      const diffProv = findFuzzyEncounterKey(['粤B967MF'], lastSeenMap, '京B967MF', 2500, 20000);
      expect(diffProv).assertNull();
    });

    it('extract_compact_ocr_rgba_caps_js_size_and_computes_native_scale', 0, () => {
      const frameW = 960;
      const frameH = 540;
      const bgra = new Uint8Array(frameW * frameH * 4);
      for (let i = 0; i < bgra.length; i += 4) {
        bgra[i] = 40;
        bgra[i + 1] = 80;
        bgra[i + 2] = 160;
        bgra[i + 3] = 255;
      }
      for (let y = 200; y < 230; y++) {
        for (let x = 300; x < 420; x += 4) {
          const idx = (y * frameW + x) * 4;
          bgra[idx] = 90;
          bgra[idx + 1] = 150;
          bgra[idx + 2] = 210;
        }
      }

      // 1. 小车牌 ROI：保持紧凑尺寸并计算 >= 120px 的原生放大倍率
      const smallCompact = extractCompactOcrRgba(
        bgra,
        frameW,
        frameH,
        { left: 290, top: 195, right: 430, bottom: 235 },
        320,
        10,
        320,
        130,
        960,
        true
      );
      expect(smallCompact !== null).assertTrue();
      if (smallCompact !== null) {
        expect(smallCompact.width).assertEqual(160);
        expect(smallCompact.height).assertEqual(60);
        expect(smallCompact.width * smallCompact.recommendedScale >= 300).assertTrue();
        expect(smallCompact.height * smallCompact.recommendedScale >= 120).assertTrue();
        // 校验 BGRA -> RGBA 转换
        const centerIdx =
          (Math.floor(smallCompact.height / 2) * smallCompact.width +
            Math.floor(smallCompact.width / 2)) *
          4;
        expect(smallCompact.pixels[centerIdx] > smallCompact.pixels[centerIdx + 2]).assertTrue();
      }

      // 2. 超大裁剪框：按整数步长降采样至 <= 320 像素边长
      const largeCompact = extractCompactOcrRgba(
        bgra,
        frameW,
        frameH,
        { left: 10, top: 10, right: 950, bottom: 520 },
        320,
        8,
        320,
        130,
        960,
        true
      );
      expect(largeCompact !== null).assertTrue();
      if (largeCompact !== null) {
        expect(largeCompact.width <= 340).assertTrue();
        expect(largeCompact.height <= 340).assertTrue();
      }
    });

    it('vehicle_tracker_applies_miss_backoff_and_resets_on_plate_hit', 0, () => {
      const tracker = new VehicleTracker(4000, 0.2, 2500);
      const det: DetectionResult[] = [
        {
          trackId: 0,
          category: VehicleCategory.CAR,
          confidence: 0.55,
          boundingBox: { left: 400, top: 280, right: 490, bottom: 350 },
          rawOcrTexts: []
        }
      ];

      tracker.updateDetections(det, 1000);
      expect(tracker.shouldRunOcr(1, 1000)).assertTrue();

      // 连续 2 次 OCR 未命中：第 2 次后触发 500ms 短退避（约 1 个采样帧），避免远车错过靠近窗口
      tracker.recordOcrResult(1, 1000);
      expect(tracker.shouldRunOcr(1, 1400)).assertTrue();
      tracker.recordOcrResult(1, 1400);
      expect(tracker.shouldRunOcr(1, 1700)).assertFalse();
      expect(tracker.shouldRunOcr(1, 1900)).assertTrue();

      // 第 3 次仍未命中：拉长至 1000ms 冷却
      tracker.recordOcrResult(1, 1900);
      expect(tracker.shouldRunOcr(1, 2500)).assertFalse();
      expect(tracker.shouldRunOcr(1, 2900)).assertTrue();

      // 一旦命中车牌，立即清零退避计数以便下一帧尽快拿到第 2 票确认
      tracker.recordOcrResult(1, 2900, {
        plateNo: '粤BFH3942',
        plateType: PlateType.NEW_ENERGY,
        confidence: 0.9
      });
      expect(tracker.shouldRunOcr(1, 3300)).assertTrue();

      // 拿到第 2 票确认后，进入 2500ms 间隔复核
      tracker.recordOcrResult(1, 3300, {
        plateNo: '粤BFH3942',
        plateType: PlateType.NEW_ENERGY,
        confidence: 0.9
      });
      expect(tracker.shouldRunOcr(1, 5000)).assertFalse();
      expect(tracker.shouldRunOcr(1, 5800)).assertTrue();
    });
  });
}
