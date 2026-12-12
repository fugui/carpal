import { describe, it, expect } from '@ohos/hypium';
import { DetectionResult, ModelClassSchema, VehicleCategory } from '../main/ets/models/CarPalTypes';
import {
  associatePlatesToVehicles,
  detectPlateColorHintInBgra,
  expandPlateBoxForOcr,
  inferModelClassSchemaFromChannelCount
} from '../main/ets/utils/JointDetectionUtils';
import { computeLetterboxTransform } from '../main/ets/utils/VisionGeometry';
import {
  analyzeYoloRawHeads,
  decodeYoloOutput,
  decodeYoloRawHeads,
  inferSchemaFromRawHeads,
  inferSchemaFromSingleHeadShape,
  RawYoloHeadTensor
} from '../main/ets/utils/YoloPostProcessor';

function fillPlateRegion(
  pixels: Uint8Array,
  frameW: number,
  left: number,
  top: number,
  right: number,
  bottom: number,
  b: number,
  g: number,
  r: number
): void {
  for (let y = top; y < bottom; y++) {
    for (let x = left; x < right; x++) {
      const idx = (y * frameW + x) * 4;
      pixels[idx] = b;
      pixels[idx + 1] = g;
      pixels[idx + 2] = r;
      pixels[idx + 3] = 255;
    }
  }
}

export default function jointDetectionTest(): void {
  describe('JointDetectionTest', () => {
    it('infer_model_class_schema_maps_channel_counts_accurately', 0, () => {
      expect(inferModelClassSchemaFromChannelCount(1)).assertEqual(ModelClassSchema.PLATE_1);
      expect(inferModelClassSchemaFromChannelCount(2)).assertEqual(ModelClassSchema.JOINT_2);
      expect(inferModelClassSchemaFromChannelCount(5)).assertEqual(ModelClassSchema.JOINT_5);
      expect(inferModelClassSchemaFromChannelCount(80)).assertEqual(ModelClassSchema.COCO_80);
      expect(inferModelClassSchemaFromChannelCount(12)).assertEqual(ModelClassSchema.COCO_80);

      expect(inferSchemaFromSingleHeadShape([1, 5, 8400])).assertEqual(ModelClassSchema.PLATE_1);
      expect(inferSchemaFromSingleHeadShape([1, 8400, 6])).assertEqual(ModelClassSchema.JOINT_2);
      expect(inferSchemaFromSingleHeadShape([1, 9, 4725])).assertEqual(ModelClassSchema.JOINT_5);
      expect(inferSchemaFromSingleHeadShape([1, 84, 8400])).assertEqual(ModelClassSchema.COCO_80);
    });

    it('decode_yolo_output_and_raw_heads_support_joint2_joint5_and_plate1', 0, () => {
      const transform = computeLetterboxTransform(1280, 720, 480, 480);

      // 1. 单头 JOINT_5: [1, 9, 2]，anchor 0 为 bus(class 2)，anchor 1 为 license_plate(class 4)
      const joint5Single = new Float32Array(9 * 2);
      joint5Single[0 * 2 + 0] = 240;
      joint5Single[1 * 2 + 0] = 240;
      joint5Single[2 * 2 + 0] = 150;
      joint5Single[3 * 2 + 0] = 120;
      joint5Single[(4 + 2) * 2 + 0] = 0.86;

      joint5Single[0 * 2 + 1] = 240;
      joint5Single[1 * 2 + 1] = 280;
      joint5Single[2 * 2 + 1] = 48;
      joint5Single[3 * 2 + 1] = 18;
      joint5Single[(4 + 4) * 2 + 1] = 0.91;

      const singleRes = decodeYoloOutput(joint5Single, [1, 9, 2], transform, {
        confThreshold: 0.3,
        modelSchema: ModelClassSchema.JOINT_5
      });
      expect(singleRes.length).assertEqual(2);
      expect(singleRes[0].category).assertEqual(VehicleCategory.LICENSE_PLATE);
      expect(singleRes[1].category).assertEqual(VehicleCategory.BUS);

      // 2. 6 头 Raw-Head JOINT_2 NHWC: [1, H, W, 2]
      const joint2Heads: RawYoloHeadTensor[] = [
        { data: new Float32Array(60 * 60 * 64), shape: [1, 60, 60, 64] },
        { data: new Float32Array(60 * 60 * 2).fill(-8.0), shape: [1, 60, 60, 2] },
        { data: new Float32Array(30 * 30 * 64), shape: [1, 30, 30, 64] },
        { data: new Float32Array(30 * 30 * 2).fill(-8.0), shape: [1, 30, 30, 2] },
        { data: new Float32Array(15 * 15 * 64), shape: [1, 15, 15, 64] },
        { data: new Float32Array(15 * 15 * 2).fill(-8.0), shape: [1, 15, 15, 2] }
      ];
      expect(inferSchemaFromRawHeads(joint2Heads)).assertEqual(ModelClassSchema.JOINT_2);

      // stride=32 放置车辆 (class 0)
      const carAnchor = 7 * 15 + 7;
      joint2Heads[5].data[carAnchor * 2 + 0] = 2.2;
      joint2Heads[4].data[carAnchor * 64 + 0 + 4] = 10.0;
      joint2Heads[4].data[carAnchor * 64 + 16 + 3] = 10.0;
      joint2Heads[4].data[carAnchor * 64 + 32 + 4] = 10.0;
      joint2Heads[4].data[carAnchor * 64 + 48 + 3] = 10.0;

      // stride=8 (grid=60) 放置车牌 (class 1)
      const plateAnchor = 35 * 60 + 30;
      joint2Heads[1].data[plateAnchor * 2 + 1] = 2.5;
      joint2Heads[0].data[plateAnchor * 64 + 0 + 3] = 10.0;
      joint2Heads[0].data[plateAnchor * 64 + 16 + 1] = 10.0;
      joint2Heads[0].data[plateAnchor * 64 + 32 + 3] = 10.0;
      joint2Heads[0].data[plateAnchor * 64 + 48 + 1] = 10.0;

      const j2Diag = analyzeYoloRawHeads(joint2Heads, ModelClassSchema.JOINT_2);
      expect(j2Diag.isDegenerate).assertFalse();
      const j2Res = decodeYoloRawHeads(joint2Heads, transform, {
        confThreshold: 0.28,
        minVehicleWidthPx: 48,
        minPlateHeightPx: 12,
        modelSchema: ModelClassSchema.JOINT_2
      });
      expect(j2Res.length).assertEqual(2);

      // 3. 6 头 Raw-Head PLATE_1 NCHW: [1, 1, H, W]
      const plate1Heads: RawYoloHeadTensor[] = [
        { data: new Float32Array(60 * 60 * 64), shape: [1, 64, 60, 60] },
        { data: new Float32Array(60 * 60).fill(-8.0), shape: [1, 1, 60, 60] },
        { data: new Float32Array(30 * 30 * 64), shape: [1, 64, 30, 30] },
        { data: new Float32Array(30 * 30).fill(-8.0), shape: [1, 1, 30, 30] },
        { data: new Float32Array(15 * 15 * 64), shape: [1, 64, 15, 15] },
        { data: new Float32Array(15 * 15).fill(-8.0), shape: [1, 1, 15, 15] }
      ];
      expect(inferSchemaFromRawHeads(plate1Heads)).assertEqual(ModelClassSchema.PLATE_1);
      plate1Heads[1].data[plateAnchor] = 2.4;
      const anchors60 = 60 * 60;
      plate1Heads[0].data[(0 + 3) * anchors60 + plateAnchor] = 10.0;
      plate1Heads[0].data[(16 + 1) * anchors60 + plateAnchor] = 10.0;
      plate1Heads[0].data[(32 + 3) * anchors60 + plateAnchor] = 10.0;
      plate1Heads[0].data[(48 + 1) * anchors60 + plateAnchor] = 10.0;

      const p1Res = decodeYoloRawHeads(plate1Heads, transform, {
        confThreshold: 0.28,
        minPlateHeightPx: 12,
        modelSchema: ModelClassSchema.PLATE_1
      });
      expect(p1Res.length).assertEqual(1);
      expect(p1Res[0].category).assertEqual(VehicleCategory.LICENSE_PLATE);
    });

    it('associate_plates_to_vehicles_attaches_best_plate_rejects_huge_and_keeps_standalone', 0, () => {
      const detections: DetectionResult[] = [
        // 车辆 A（左侧主车）
        {
          trackId: 1,
          category: VehicleCategory.CAR,
          confidence: 0.92,
          boundingBox: { left: 100, top: 200, right: 420, bottom: 480 },
          rawOcrTexts: []
        },
        // 车辆 B（与车辆 A 右边略微重叠）
        {
          trackId: 2,
          category: VehicleCategory.CAR,
          confidence: 0.88,
          boundingBox: { left: 380, top: 220, right: 680, bottom: 500 },
          rawOcrTexts: []
        },
        // 车辆 A 上方错误高位小框（非车牌位置，较低分）
        {
          trackId: 3,
          category: VehicleCategory.LICENSE_PLATE,
          confidence: 0.55,
          boundingBox: { left: 220, top: 230, right: 300, bottom: 260 },
          rawOcrTexts: []
        },
        // 车辆 A 正下方车牌（应胜出挂接给车辆 A）
        {
          trackId: 4,
          category: VehicleCategory.LICENSE_PLATE,
          confidence: 0.94,
          boundingBox: { left: 210, top: 380, right: 310, bottom: 412 },
          rawOcrTexts: []
        },
        // 车辆 B 面积过大伪车牌（> 35% 车面积，不应挂接，按孤立输出）
        {
          trackId: 5,
          category: VehicleCategory.LICENSE_PLATE,
          confidence: 0.60,
          boundingBox: { left: 400, top: 240, right: 660, bottom: 480 },
          rawOcrTexts: []
        },
        // 画面边缘孤立车牌（无父车辆，应保留）
        {
          trackId: 6,
          category: VehicleCategory.LICENSE_PLATE,
          confidence: 0.89,
          boundingBox: { left: 1120, top: 410, right: 1230, bottom: 446 },
          rawOcrTexts: []
        }
      ];

      const merged = associatePlatesToVehicles(detections);
      // 2 辆车 + 2 个未挂接车牌（超大框 + 边缘孤立框）= 4
      expect(merged.length).assertEqual(4);
      expect(merged[0].trackId).assertEqual(1);
      expect(merged[0].plateBox !== undefined).assertTrue();
      expect(merged[0].plateBox?.top).assertEqual(380);
      expect(Math.abs((merged[0].plateConfidence ?? 0) - 0.94) < 0.001).assertTrue();

      expect(merged[1].trackId).assertEqual(2);
      expect(merged[1].plateBox === undefined).assertTrue();

      // 边缘孤立车牌保留
      const hasStandaloneEdge = merged.some(
        (d: DetectionResult) =>
          d.category === VehicleCategory.LICENSE_PLATE && d.boundingBox.left === 1120
      );
      expect(hasStandaloneEdge).assertTrue();
    });

    it('expand_plate_box_and_detect_plate_color_hint_work_for_all_plate_colors', 0, () => {
      const expanded = expandPlateBoxForOcr(
        { left: 2, top: 3, right: 82, bottom: 27 },
        100,
        50
      );
      expect(expanded !== null).assertTrue();
      expect(expanded?.left).assertEqual(0);
      expect(expanded?.top).assertEqual(0);
      expect((expanded?.right ?? 0) > 82).assertTrue();
      expect((expanded?.bottom ?? 0) > 27).assertTrue();

      // 过小车牌框返回 null
      expect(
        expandPlateBoxForOcr({ left: 10, top: 10, right: 20, bottom: 16 }, 200, 200)
      ).assertNull();

      const w = 160;
      const h = 80;
      const bgra = new Uint8Array(w * h * 4);
      // 蓝牌
      fillPlateRegion(bgra, w, 20, 20, 120, 50, 190, 95, 25);
      expect(
        detectPlateColorHintInBgra(bgra, w, h, { left: 20, top: 20, right: 120, bottom: 50 })
      ).assertEqual('BLUE');

      // 绿牌
      fillPlateRegion(bgra, w, 20, 20, 120, 50, 70, 190, 50);
      expect(
        detectPlateColorHintInBgra(bgra, w, h, { left: 20, top: 20, right: 120, bottom: 50 })
      ).assertEqual('GREEN_EV');

      // 黄牌
      fillPlateRegion(bgra, w, 20, 20, 120, 50, 30, 185, 220);
      expect(
        detectPlateColorHintInBgra(bgra, w, h, { left: 20, top: 20, right: 120, bottom: 50 })
      ).assertEqual('YELLOW');
    });
  });
}
