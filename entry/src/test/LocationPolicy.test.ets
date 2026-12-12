import { describe, it, expect } from '@ohos/hypium';
import {
  computeSamplingIntervalMs,
  haversineMeters,
  mpsToKmh,
  shouldReverseGeocode
} from '../main/ets/utils/LocationPolicy';

export default function locationPolicyTest() {
  describe('LocationPolicyTest', () => {
    it('sampling_interval_slows_down_when_nearly_stopped', 0, () => {
      expect(computeSamplingIntervalMs(0, 500)).assertEqual(4000);
      expect(computeSamplingIntervalMs(2.9, 500)).assertEqual(4000);
      expect(computeSamplingIntervalMs(3, 500)).assertEqual(500);
      expect(computeSamplingIntervalMs(60, 500)).assertEqual(500);
      // 基础间隔本身大于慢速间隔时不缩短
      expect(computeSamplingIntervalMs(0, 5000)).assertEqual(5000);
    });

    it('sampling_interval_keeps_base_for_unknown_speed', 0, () => {
      expect(computeSamplingIntervalMs(-1, 500)).assertEqual(500);
      expect(computeSamplingIntervalMs(Number.NaN, 500)).assertEqual(500);
    });

    it('speed_conversion_and_invalid_input', 0, () => {
      expect(Math.abs(mpsToKmh(10) - 36) < 1e-6).assertTrue();
      expect(mpsToKmh(-1)).assertEqual(-1);
      expect(mpsToKmh(Number.NaN)).assertEqual(-1);
    });

    it('haversine_distance_is_reasonable', 0, () => {
      expect(haversineMeters(22.5, 114.0, 22.5, 114.0)).assertEqual(0);
      // 纬度差 0.001 度约 111m
      const d = haversineMeters(22.5, 114.0, 22.501, 114.0);
      expect(d > 105 && d < 117).assertTrue();
    });

    it('reverse_geocode_throttled_by_distance_or_interval', 0, () => {
      // 首次必触发
      expect(shouldReverseGeocode(null, 22.5, 114.0, 1000)).assertTrue();
      const prev = { latitude: 22.5, longitude: 114.0, timestamp: 1000 };
      // 近距离且时间不足：不触发
      expect(shouldReverseGeocode(prev, 22.5005, 114.0, 10000)).assertFalse();
      // 移动超过 200m：触发
      expect(shouldReverseGeocode(prev, 22.503, 114.0, 10000)).assertTrue();
      // 未移动但超过 45s：触发
      expect(shouldReverseGeocode(prev, 22.5, 114.0, 46000)).assertTrue();
      // 时间回退不触发
      expect(shouldReverseGeocode(prev, 22.5, 114.0, 500)).assertFalse();
    });
  });
}
