import { describe, it, expect } from '@ohos/hypium';
import { BoundingBox, DetectionResult, VehicleCategory } from '../main/ets/models/CarPalTypes';
import { matchBrandModel } from '../main/ets/utils/BrandMatcher';
import {
  clampBoundingBox,
  computeIoU,
  computeLetterboxTransform,
  computeTailCropBox,
  preprocessPixelsToYoloInput,
  selectTopKCandidates
} from '../main/ets/utils/VisionGeometry';
import {
  applyClassWiseNms,
  decodeYoloOutput,
  mapClassIdToVehicleCategory
} from '../main/ets/utils/YoloPostProcessor';

export default function visionPostProcessTest(): void {
  describe('VisionPostProcessTest', () => {
    it('compute_letterbox_transform_landscape_and_portrait', 0, () => {
      const landscape = computeLetterboxTransform(1280, 720, 640, 640);
      expect(Math.abs(landscape.scale - 0.5) < 0.0001).assertTrue();
      expect(Math.abs(landscape.padX) < 0.0001).assertTrue();
      expect(Math.abs(landscape.padY - 140) < 0.0001).assertTrue();

      const portrait = computeLetterboxTransform(720, 1280, 640, 640);
      expect(Math.abs(portrait.scale - 0.5) < 0.0001).assertTrue();
      expect(Math.abs(portrait.padX - 140) < 0.0001).assertTrue();
      expect(Math.abs(portrait.padY) < 0.0001).assertTrue();
    });

    it('clamp_bounding_box_prevents_out_of_bounds_and_inverted_coords', 0, () => {
      const clamped = clampBoundingBox(
        { left: -25, top: 800, right: 1400, bottom: 700 },
        1280,
        720
      );
      expect(clamped.left).assertEqual(0);
      expect(clamped.right).assertEqual(1280);
      expect(clamped.top).assertEqual(700);
      expect(clamped.bottom).assertEqual(720);
    });

    it('compute_tail_crop_box_uses_lower_40_to_100_percent', 0, () => {
      const crop = computeTailCropBox(
        { left: 100, top: 100, right: 500, bottom: 500 },
        1280,
        720
      );
      expect(crop !== null).assertTrue();
      expect(crop?.left).assertEqual(100);
      expect(crop?.top).assertEqual(260);
      expect(crop?.right).assertEqual(500);
      expect(crop?.bottom).assertEqual(500);

      const tinyCrop = computeTailCropBox(
        { left: 10, top: 10, right: 40, bottom: 40 },
        1280,
        720
      );
      expect(tinyCrop).assertNull();
    });

    it('apply_class_wise_nms_merges_same_class_and_keeps_other_class', 0, () => {
      const boxA: BoundingBox = { left: 100, top: 100, right: 300, bottom: 300 };
      const boxB: BoundingBox = { left: 110, top: 105, right: 305, bottom: 305 };
      expect(computeIoU(boxA, boxB) > 0.85).assertTrue();

      const candidates: DetectionResult[] = [
        {
          trackId: 0,
          category: VehicleCategory.CAR,
          confidence: 0.9,
          boundingBox: boxA,
          rawOcrTexts: []
        },
        {
          trackId: 0,
          category: VehicleCategory.CAR,
          confidence: 0.7,
          boundingBox: boxB,
          rawOcrTexts: []
        },
        {
          trackId: 0,
          category: VehicleCategory.TRUCK,
          confidence: 0.8,
          boundingBox: boxB,
          rawOcrTexts: []
        }
      ];

      const kept = applyClassWiseNms(candidates, 0.45);
      expect(kept.length).assertEqual(2);
      expect(kept[0].category).assertEqual(VehicleCategory.CAR);
      expect(kept[1].category).assertEqual(VehicleCategory.TRUCK);
    });

    it('decode_yolo_output_filters_non_vehicle_distant_and_applies_nms', 0, () => {
      expect(mapClassIdToVehicleCategory(0, false)).assertNull();
      expect(mapClassIdToVehicleCategory(2, false)).assertEqual(VehicleCategory.CAR);
      expect(mapClassIdToVehicleCategory(1, true)).assertEqual(VehicleCategory.LICENSE_PLATE);

      const transform = computeLetterboxTransform(1280, 720, 640, 640);
      const numChannels = 84;
      const numAnchors = 4;
      const tensor = new Float32Array(numChannels * numAnchors);

      // Anchor 0: person (class 0), 应被过滤
      tensor[0 * numAnchors + 0] = 320;
      tensor[1 * numAnchors + 0] = 320;
      tensor[2 * numAnchors + 0] = 120;
      tensor[3 * numAnchors + 0] = 200;
      tensor[(4 + 0) * numAnchors + 0] = 0.95;

      // Anchor 1: car (class 2), 远景小框 (宽 30px -> 原图 60px < 100px), 应被过滤
      tensor[0 * numAnchors + 1] = 200;
      tensor[1 * numAnchors + 1] = 280;
      tensor[2 * numAnchors + 1] = 30;
      tensor[3 * numAnchors + 1] = 25;
      tensor[(4 + 2) * numAnchors + 1] = 0.9;

      // Anchor 2: car (class 2), 近景大框 (640尺度 200x120 -> 原图 400x240)
      tensor[0 * numAnchors + 2] = 320;
      tensor[1 * numAnchors + 2] = 320;
      tensor[2 * numAnchors + 2] = 200;
      tensor[3 * numAnchors + 2] = 120;
      tensor[(4 + 2) * numAnchors + 2] = 0.88;

      // Anchor 3: 与 Anchor 2 高度重叠的 car，低置信度应被 NMS 抑制
      tensor[0 * numAnchors + 3] = 325;
      tensor[1 * numAnchors + 3] = 322;
      tensor[2 * numAnchors + 3] = 196;
      tensor[3 * numAnchors + 3] = 118;
      tensor[(4 + 2) * numAnchors + 3] = 0.65;

      const results = decodeYoloOutput(tensor, [1, numChannels, numAnchors], transform);
      expect(results.length).assertEqual(1);
      expect(results[0].category).assertEqual(VehicleCategory.CAR);
      expect(results[0].trackId).assertEqual(1);
      expect(Math.abs(results[0].boundingBox.left - 440) < 2).assertTrue();
      expect(Math.abs(results[0].boundingBox.top - 240) < 2).assertTrue();
      expect(Math.abs(results[0].boundingBox.right - 840) < 2).assertTrue();
      expect(Math.abs(results[0].boundingBox.bottom - 480) < 2).assertTrue();

      // 验证 [1, N, C] 布局同样正常解码
      const rowMajor = new Float32Array(numAnchors * numChannels);
      rowMajor[2 * numChannels + 0] = 320;
      rowMajor[2 * numChannels + 1] = 320;
      rowMajor[2 * numChannels + 2] = 200;
      rowMajor[2 * numChannels + 3] = 120;
      rowMajor[2 * numChannels + (4 + 2)] = 0.88;

      const rowMajorResults = decodeYoloOutput(
        rowMajor,
        [1, numAnchors, numChannels],
        transform
      );
      expect(rowMajorResults.length).assertEqual(1);
      expect(Math.abs(rowMajorResults[0].boundingBox.left - 440) < 2).assertTrue();
    });

    it('select_top_k_candidates_prioritizes_large_centered_vehicles', 0, () => {
      const detections: DetectionResult[] = [
        {
          trackId: 1,
          category: VehicleCategory.CAR,
          confidence: 0.9,
          boundingBox: { left: 20, top: 300, right: 160, bottom: 420 },
          rawOcrTexts: []
        },
        {
          trackId: 2,
          category: VehicleCategory.CAR,
          confidence: 0.85,
          boundingBox: { left: 480, top: 260, right: 800, bottom: 520 },
          rawOcrTexts: []
        },
        {
          trackId: 3,
          category: VehicleCategory.BUS,
          confidence: 0.8,
          boundingBox: { left: 880, top: 240, right: 1120, bottom: 480 },
          rawOcrTexts: []
        },
        {
          trackId: 4,
          category: VehicleCategory.TRUCK,
          confidence: 0.78,
          boundingBox: { left: 200, top: 260, right: 440, bottom: 480 },
          rawOcrTexts: []
        }
      ];

      const top3 = selectTopKCandidates(detections, 1280, 720, 3);
      expect(top3.length).assertEqual(3);
      expect(top3[0].trackId).assertEqual(2);
    });

    it('preprocess_pixels_handles_bgra_letterbox_padding_and_layouts', 0, () => {
      // 4x2 图像（BGRA），B=10, G=120, R=255, A=255
      const pixels = new Uint8Array(4 * 2 * 4);
      for (let i = 0; i < pixels.length; i += 4) {
        pixels[i] = 10;
        pixels[i + 1] = 120;
        pixels[i + 2] = 255;
        pixels[i + 3] = 255;
      }

      const nchw = preprocessPixelsToYoloInput(pixels, 4, 2, 4, 4, true, false);
      const nhwc = preprocessPixelsToYoloInput(pixels, 4, 2, 4, 4, true, true);

      // 上下各 1 行 pad（114/255），第 1 行第 0 列是有效图像像素
      const padVal = 114.0 / 255.0;
      expect(Math.abs(nchw.data[0] - padVal) < 0.001).assertTrue();
      expect(Math.abs(nchw.data[4] - 1.0) < 0.001).assertTrue();
      expect(Math.abs(nchw.data[16 + 4] - 120.0 / 255.0) < 0.001).assertTrue();
      expect(Math.abs(nchw.data[32 + 4] - 10.0 / 255.0) < 0.001).assertTrue();

      expect(Math.abs(nhwc.data[4 * 3] - 1.0) < 0.001).assertTrue();
      expect(Math.abs(nhwc.data[4 * 3 + 1] - 120.0 / 255.0) < 0.001).assertTrue();
      expect(Math.abs(nhwc.data[4 * 3 + 2] - 10.0 / 255.0) < 0.001).assertTrue();
    });

    it('match_brand_model_extracts_brand_without_plate_false_positive', 0, () => {
      expect(matchBrandModel(['沪AD12345', '比亚迪 汉'])).assertEqual('比亚迪');
      expect(matchBrandModel(['粤B·5V985', 'MODEL Y'])).assertEqual('Model Y');
      expect(matchBrandModel(['一汽奥迪 Q5L'])).assertEqual('一汽奥迪');
      expect(matchBrandModel(['粤B·5V985'])).assertUndefined();
    });
  });
}
