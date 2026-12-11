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
  analyzeYoloOutput,
  analyzeYoloRawHeads,
  applyClassWiseNms,
  decodeFloat16ToFloat32,
  decodeYoloOutput,
  decodeYoloOutputBuffer,
  decodeYoloRawHeads,
  encodeFloat32ToFloat16,
  mapClassIdToVehicleCategory,
  RawYoloHeadTensor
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

    it('select_top_k_prefers_large_foreground_left_car_over_tiny_centered_distant_car', 0, () => {
      const detections: DetectionResult[] = [
        {
          trackId: 1,
          category: VehicleCategory.CAR,
          confidence: 0.89,
          boundingBox: { left: 20, top: 380, right: 460, bottom: 600 },
          rawOcrTexts: []
        },
        {
          trackId: 2,
          category: VehicleCategory.CAR,
          confidence: 0.72,
          boundingBox: { left: 605, top: 360, right: 675, bottom: 400 },
          rawOcrTexts: []
        },
        {
          trackId: 3,
          category: VehicleCategory.TRUCK,
          confidence: 0.54,
          boundingBox: { left: 540, top: 350, right: 610, bottom: 405 },
          rawOcrTexts: []
        },
        {
          trackId: 4,
          category: VehicleCategory.CAR,
          confidence: 0.69,
          boundingBox: { left: 860, top: 375, right: 945, bottom: 425 },
          rawOcrTexts: []
        }
      ];

      const ordered = selectTopKCandidates(detections, 1280, 720, 4);
      expect(ordered.length).assertEqual(4);
      expect(ordered[0].trackId).assertEqual(1);

      const filtered = selectTopKCandidates(detections, 1280, 720, 4, 80, 45);
      expect(filtered.length).assertEqual(2);
      expect(filtered[0].trackId).assertEqual(1);
      expect(filtered[1].trackId).assertEqual(4);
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

    it('decode_yolo_output_handles_4d_squeezed_shapes', 0, () => {
      const transform = computeLetterboxTransform(1280, 720, 640, 640);
      const numChannels = 84;
      const numAnchors = 4;

      const colMajor = new Float32Array(numChannels * numAnchors);
      colMajor[0 * numAnchors + 1] = 320;
      colMajor[1 * numAnchors + 1] = 320;
      colMajor[2 * numAnchors + 1] = 200;
      colMajor[3 * numAnchors + 1] = 120;
      colMajor[(4 + 2) * numAnchors + 1] = 0.85;

      const res4dChannelFirst = decodeYoloOutput(colMajor, [1, numChannels, numAnchors, 1], transform);
      expect(res4dChannelFirst.length).assertEqual(1);
      expect(res4dChannelFirst[0].category).assertEqual(VehicleCategory.CAR);

      const rowMajor = new Float32Array(numAnchors * numChannels);
      rowMajor[1 * numChannels + 0] = 320;
      rowMajor[1 * numChannels + 1] = 320;
      rowMajor[1 * numChannels + 2] = 200;
      rowMajor[1 * numChannels + 3] = 120;
      rowMajor[1 * numChannels + (4 + 2)] = 0.82;

      const res4dRowMajor = decodeYoloOutput(rowMajor, [1, 1, numAnchors, numChannels], transform);
      expect(res4dRowMajor.length).assertEqual(1);
      expect(res4dRowMajor[0].category).assertEqual(VehicleCategory.CAR);
    });

    it('decode_float16_buffer_converts_half_precision_accurately', 0, () => {
      // IEEE-754 FP16: 0.0 (0x0000), 0.5 (0x3800), 1.0 (0x3C00), -1.5 (0xBE00), 320.0 (0x5D00)
      const fp16 = new Uint16Array([0x0000, 0x3800, 0x3c00, 0xbe00, 0x5d00]);
      const decoded = decodeFloat16ToFloat32(fp16.buffer);
      expect(decoded.length).assertEqual(5);
      expect(Math.abs(decoded[0] - 0.0) < 0.0001).assertTrue();
      expect(Math.abs(decoded[1] - 0.5) < 0.0001).assertTrue();
      expect(Math.abs(decoded[2] - 1.0) < 0.0001).assertTrue();
      expect(Math.abs(decoded[3] + 1.5) < 0.0001).assertTrue();
      expect(Math.abs(decoded[4] - 320.0) < 0.01).assertTrue();

      const autoFp16 = decodeYoloOutputBuffer(fp16.buffer, [1, 5, 1]);
      expect(Math.abs(autoFp16[4] - 320.0) < 0.01).assertTrue();

      const fp32 = new Float32Array([0.0, 0.5, 1.0, -1.5, 320.0]);
      const autoFp32 = decodeYoloOutputBuffer(fp32.buffer, [1, 5, 1]);
      expect(Math.abs(autoFp32[4] - 320.0) < 0.0001).assertTrue();
    });

    it('analyze_yolo_output_detects_normal_zero_nan_and_out_of_range', 0, () => {
      const numChannels = 84;
      const numAnchors = 2;

      const normal = new Float32Array(numChannels * numAnchors);
      normal[0 * numAnchors + 0] = 320;
      normal[1 * numAnchors + 0] = 320;
      normal[2 * numAnchors + 0] = 160;
      normal[3 * numAnchors + 0] = 100;
      normal[(4 + 2) * numAnchors + 0] = 0.72;
      const normalDiag = analyzeYoloOutput(normal, [1, numChannels, numAnchors], false);
      expect(normalDiag.valid).assertTrue();
      expect(normalDiag.isDegenerate).assertFalse();
      expect(Math.abs(normalDiag.maxVehicleScore - 0.72) < 0.001).assertTrue();

      const allZero = new Float32Array(numChannels * numAnchors);
      const zeroDiag = analyzeYoloOutput(allZero, [1, numChannels, numAnchors], false);
      expect(zeroDiag.isDegenerate).assertTrue();

      const withNan = new Float32Array(numChannels * numAnchors);
      withNan[(4 + 2) * numAnchors + 0] = Number.NaN;
      const nanDiag = analyzeYoloOutput(withNan, [1, numChannels, numAnchors], false);
      expect(nanDiag.isDegenerate).assertTrue();

      const garbage = new Float32Array(numChannels * numAnchors);
      garbage[(4 + 2) * numAnchors + 0] = 12.5;
      const garbageDiag = analyzeYoloOutput(garbage, [1, numChannels, numAnchors], false);
      expect(garbageDiag.isDegenerate).assertTrue();
    });

    it('encode_float32_to_float16_roundtrips_normalized_tensor_values', 0, () => {
      const input = new Float32Array([0.0, 0.5, 1.0, -1.5, 114.0 / 255.0, 0.0001]);
      const fp16 = encodeFloat32ToFloat16(input);
      const decoded = decodeFloat16ToFloat32(fp16.buffer);

      expect(decoded.length).assertEqual(input.length);
      expect(Math.abs(decoded[0] - 0.0) < 0.0001).assertTrue();
      expect(Math.abs(decoded[1] - 0.5) < 0.0001).assertTrue();
      expect(Math.abs(decoded[2] - 1.0) < 0.0001).assertTrue();
      expect(Math.abs(decoded[3] + 1.5) < 0.0001).assertTrue();
      expect(Math.abs(decoded[4] - 114.0 / 255.0) < 0.001).assertTrue();
      expect(Math.abs(decoded[5] - 0.0001) < 0.0001).assertTrue();
    });

    it('decode_yolo_raw_heads_supports_nhwc_and_nchw_and_detects_degeneration', 0, () => {
      const transform = computeLetterboxTransform(1280, 720, 480, 480);

      // 构造 3 尺度 6 头 NHWC [1, H, W, C]（strides = 8, 16, 32 -> grids 60, 30, 15）
      const nhwcHeads: RawYoloHeadTensor[] = [
        { data: new Float32Array(60 * 60 * 64), shape: [1, 60, 60, 64] },
        { data: new Float32Array(60 * 60 * 80).fill(-8.0), shape: [1, 60, 60, 80] },
        { data: new Float32Array(30 * 30 * 64), shape: [1, 30, 30, 64] },
        { data: new Float32Array(30 * 30 * 80).fill(-8.0), shape: [1, 30, 30, 80] },
        { data: new Float32Array(15 * 15 * 64), shape: [1, 15, 15, 64] },
        { data: new Float32Array(15 * 15 * 80).fill(-8.0), shape: [1, 15, 15, 80] }
      ];

      // 在 stride=32 (grid=15) 的 (gy=7, gx=7) 放置一辆 car (class 2)，logit=2.0 -> prob~0.88
      const anchor = 7 * 15 + 7;
      nhwcHeads[5].data[anchor * 80 + 2] = 2.0;
      // DFL bin 5 置高分使 l=t=r=b≈5 grid（即半宽 160px -> 在 1280x720 原图约 853x853 裁剪为 853x720）
      nhwcHeads[4].data[anchor * 64 + 0 + 5] = 10.0;
      nhwcHeads[4].data[anchor * 64 + 16 + 3] = 10.0;
      nhwcHeads[4].data[anchor * 64 + 32 + 5] = 10.0;
      nhwcHeads[4].data[anchor * 64 + 48 + 3] = 10.0;

      // 在 stride=16 (grid=30) 放置一个 person (class 0)，高置信度但应被类别过滤忽略
      const personAnchor = 15 * 30 + 15;
      nhwcHeads[3].data[personAnchor * 80 + 0] = 5.0;

      const nhwcDiag = analyzeYoloRawHeads(nhwcHeads, false);
      expect(nhwcDiag.valid).assertTrue();
      expect(nhwcDiag.isDegenerate).assertFalse();
      expect(nhwcDiag.maxVehicleScore > 0.85).assertTrue();

      const nhwcRes = decodeYoloRawHeads(nhwcHeads, transform, {
        confThreshold: 0.28,
        iouThreshold: 0.45,
        minVehicleWidthPx: 48,
        maxDetections: 20,
        isJointModel: false
      });
      expect(nhwcRes.length).assertEqual(1);
      expect(nhwcRes[0].category).assertEqual(VehicleCategory.CAR);
      expect(nhwcRes[0].confidence > 0.85).assertTrue();
      expect(nhwcRes[0].boundingBox.right - nhwcRes[0].boundingBox.left > 400).assertTrue();

      // 构造 NCHW [1, C, H, W] 6 头并验证同位置解码一致
      const nchwHeads: RawYoloHeadTensor[] = [
        { data: new Float32Array(60 * 60 * 64), shape: [1, 64, 60, 60] },
        { data: new Float32Array(60 * 60 * 80).fill(-8.0), shape: [1, 80, 60, 60] },
        { data: new Float32Array(30 * 30 * 64), shape: [1, 64, 30, 30] },
        { data: new Float32Array(30 * 30 * 80).fill(-8.0), shape: [1, 80, 30, 30] },
        { data: new Float32Array(15 * 15 * 64), shape: [1, 64, 15, 15] },
        { data: new Float32Array(15 * 15 * 80).fill(-8.0), shape: [1, 80, 15, 15] }
      ];
      const anchors15 = 15 * 15;
      nchwHeads[5].data[2 * anchors15 + anchor] = 2.0;
      nchwHeads[4].data[(0 + 5) * anchors15 + anchor] = 10.0;
      nchwHeads[4].data[(16 + 3) * anchors15 + anchor] = 10.0;
      nchwHeads[4].data[(32 + 5) * anchors15 + anchor] = 10.0;
      nchwHeads[4].data[(48 + 3) * anchors15 + anchor] = 10.0;

      const nchwRes = decodeYoloRawHeads(nchwHeads, transform, {
        confThreshold: 0.28,
        iouThreshold: 0.45,
        minVehicleWidthPx: 48,
        maxDetections: 20,
        isJointModel: false
      });
      expect(nchwRes.length).assertEqual(1);
      expect(Math.abs(nchwRes[0].boundingBox.left - nhwcRes[0].boundingBox.left) < 1).assertTrue();

      // 全零张量应识别为退化
      const allZeroHeads: RawYoloHeadTensor[] = [
        { data: new Float32Array(60 * 60 * 64), shape: [1, 60, 60, 64] },
        { data: new Float32Array(60 * 60 * 80), shape: [1, 60, 60, 80] },
        { data: new Float32Array(30 * 30 * 64), shape: [1, 30, 30, 64] },
        { data: new Float32Array(30 * 30 * 80), shape: [1, 30, 30, 80] },
        { data: new Float32Array(15 * 15 * 64), shape: [1, 15, 15, 64] },
        { data: new Float32Array(15 * 15 * 80), shape: [1, 15, 15, 80] }
      ];
      expect(analyzeYoloRawHeads(allZeroHeads, false).isDegenerate).assertTrue();

      // 含 NaN 应识别为退化
      allZeroHeads[5].data[0] = Number.NaN;
      expect(analyzeYoloRawHeads(allZeroHeads, false).isDegenerate).assertTrue();
    });
  });
}
