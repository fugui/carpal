import { describe, it, expect } from '@ohos/hypium';
import { BoundingBox, DetectionResult, ThermalPolicyState, VehicleCategory } from '../main/ets/models/CarPalTypes';
import { VehicleTracker } from '../main/ets/utils/VehicleTracker';
import { countVehicles, filterRoadDetections, focusedTailBox, ocrLimit, thermalStateFor } from '../main/ets/utils/RoadVision';
import { placeLabel, resolveCameraRotation } from '../main/ets/utils/CameraOrientation';
import { computeIoU } from '../main/ets/utils/VisionGeometry';

function car(left: number, top: number, right: number, bottom: number): DetectionResult {
  return {
    trackId: 0, category: VehicleCategory.CAR, confidence: 0.87, rawOcrTexts: [],
    boundingBox: { left: left, top: top, right: right, bottom: bottom }
  };
}

export default function roadVisionTest(): void {
  describe('RoadVisionTest', () => {
    it('reject_five_dashboard_boxes_keep_near_and_plated_vehicles', 0, () => {
      // 由五张竖屏图的预览坐标换算至分析帧，保留边缘误差。
      for (const top of [1250, 1226, 1248, 1225, 1184]) {
        expect(filterRoadDetections([car(3, top, 1078, 1916)], 1080, 1920).length).assertEqual(0);
      }
      const plated = car(-2, 1200, 1090, 1930);
      plated.plateBox = { left: 440, top: 1430, right: 540, bottom: 1460 };
      const truck = car(0, 1200, 1080, 1920);
      truck.category = VehicleCategory.TRUCK;
      const plate = car(40, 850, 140, 882);
      plate.category = VehicleCategory.LICENSE_PLATE;
      const kept = filterRoadDetections([plated, truck, plate, car(0, 500, 1080, 1920),
        car(220, 860, 660, 1250), car(0, 1200, 1080, 1750), car(0, Number.NaN, 900, 1800)], 1080, 1920);
      expect(kept.length).assertEqual(6);
      expect(countVehicles(kept)).assertEqual(5);
      expect(filterRoadDetections([truck], 0, 0).length).assertEqual(0);
    });

    it('prioritize_plate_and_center_then_rotate_across_slow_frames', 0, () => {
      const tracker = new VehicleTracker();
      const side = car(760, 820, 1079, 1200);
      const near = car(250, 820, 680, 1220);
      const exact = car(50, 810, 200, 915);
      exact.plateBox = { left: 100, top: 863, right: 155, bottom: 881 };
      const frame = [side, near, exact, car(400, 500, 431, 522)];
      tracker.updateDetections(frame, 0, 4000);
      const first = tracker.pickOcrTargets(frame, 1080, 1920, 0);
      expect(first.length).assertEqual(3);
      expect(first[0].trackId).assertEqual(exact.trackId);
      expect(first[1].trackId).assertEqual(near.trackId);
      tracker.recordOcrResult(first[0].trackId, 0);
      tracker.recordOcrResult(first[1].trackId, 0);
      tracker.updateDetections(frame, 4000, 4000);
      expect(tracker.pickOcrTargets(frame, 1080, 1920, 4000)[0].trackId).assertEqual(side.trackId);
      expect(tracker.misses(near.trackId)).assertEqual(1);
      tracker.updateDetections(frame, 15000, 4000);
      expect(tracker.misses(near.trackId)).assertEqual(0);
    });

    it('standalone_plate_has_own_track_and_does_not_steal_vehicle_votes', 0, () => {
      const tracker = new VehicleTracker();
      const vehicle = car(10, 10, 250, 220);
      const plate = car(20, 20, 120, 60);
      plate.category = VehicleCategory.LICENSE_PLATE;
      tracker.updateDetections([vehicle, plate], 100);
      expect(vehicle.trackId !== plate.trackId).assertTrue();
      expect(tracker.pickOcrTargets([plate], 1080, 1920, 100).length).assertEqual(1);
      plate.confidence = 0.1;
      expect(tracker.pickOcrTargets([plate], 1080, 1920, 100).length).assertEqual(0);
    });

    it('focus_keeps_low_plate_inside_frame', 0, () => {
      const box = focusedTailBox(car(220, 850, 660, 1250).boundingBox, 1080, 1920);
      expect(box.left < 390 && box.right > 510 && box.top < 1130 && box.bottom > 1180).assertTrue();
      const angled = focusedTailBox(car(709, 674, 882, 801).boundingBox, 1276, 2848);
      expect(angled.right >= 859 && angled.top <= 743).assertTrue();
      const center = focusedTailBox(car(540, 649, 801, 884).boundingBox, 1276, 2848);
      expect(center.left <= 628 && center.top <= 749).assertTrue();
      const edge = focusedTailBox(car(-70, 600, 470, 980).boundingBox, 400, 800);
      expect(edge.left >= 0 && edge.right <= 400 && edge.bottom <= 800).assertTrue();
    });

    it('bound_real_time_work_and_recover_from_heat', 0, () => {
      expect(thermalStateFor(2)).assertEqual(ThermalPolicyState.WARM_THROTTLED);
      expect(ocrLimit(thermalStateFor(1), true, 149)).assertEqual(2);
      expect(ocrLimit(thermalStateFor(0), true, 150)).assertEqual(1);
      expect(ocrLimit(thermalStateFor(1), false, 300)).assertEqual(2);
      expect(ocrLimit(thermalStateFor(2), true, 0)).assertEqual(1);
      expect(ocrLimit(thermalStateFor(3), true, 0)).assertEqual(0);
      expect(ocrLimit(thermalStateFor(4), false, 0)).assertEqual(0);
    });

    it('camera_rotation_uses_output_angle_with_sensor_fallback', 0, () => {
      expect(resolveCameraRotation(90, 1, 180)).assertEqual(180);
      expect(resolveCameraRotation(90, 1, 0)).assertEqual(0);
      expect(resolveCameraRotation(90, 3, undefined)).assertEqual(180);
      expect(resolveCameraRotation(90, 0, 13)).assertEqual(90);
    });

    it('labels_avoid_content_edges_and_each_other', 0, () => {
      const bounds: BoundingBox = { left: 60, top: 40, right: 260, bottom: 320 };
      const vehicle: BoundingBox = { left: 190, top: 150, right: 260, bottom: 250 };
      const a = placeLabel(vehicle, 90, bounds, [vehicle]);
      expect(a !== null).assertTrue();
      if (a) {
        expect(a.right <= 260 && a.left >= 60).assertTrue();
        expect(computeIoU(a, vehicle)).assertEqual(0);
        const b = placeLabel(vehicle, 90, bounds, [vehicle, a]);
        expect(b !== null).assertTrue();
        if (b) {
          expect(computeIoU(a, b)).assertEqual(0);
        }
      }
      expect(placeLabel(vehicle, 260, bounds, [])).assertNull();
      expect(placeLabel(vehicle, 80, bounds, [bounds])).assertNull();
    });
  });
}
