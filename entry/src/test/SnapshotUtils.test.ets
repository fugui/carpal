import { describe, it, expect } from '@ohos/hypium';
import { cropAndDownscaleBgra, planSnapshotEviction, SnapshotFileInfo } from '../main/ets/utils/SnapshotUtils';

export default function snapshotUtilsTest() {
  describe('SnapshotUtilsTest', () => {
    it('crop_clamps_out_of_bounds_box_and_copies_pixels', 0, () => {
      const w = 100;
      const h = 80;
      const bgra = new Uint8Array(w * h * 4);
      const idx = (20 * w + 30) * 4;
      bgra[idx] = 7;
      const out = cropAndDownscaleBgra(bgra, w, h, { left: 30, top: 20, right: 150, bottom: 120 }, 480);
      expect(out !== null).assertTrue();
      if (out !== null) {
        expect(out.width).assertEqual(70);
        expect(out.height).assertEqual(60);
        expect(out.pixels.length).assertEqual(70 * 60 * 4);
        expect(out.pixels[0]).assertEqual(7);
      }
    });

    it('crop_downscales_by_integer_step_to_max_side', 0, () => {
      const w = 1920;
      const h = 1080;
      const bgra = new Uint8Array(w * h * 4);
      const out = cropAndDownscaleBgra(bgra, w, h, { left: 0, top: 0, right: 1920, bottom: 1080 }, 480);
      expect(out !== null).assertTrue();
      if (out !== null) {
        expect(Math.max(out.width, out.height) <= 480).assertTrue();
        expect(out.width).assertEqual(480);
        expect(out.height).assertEqual(270);
      }
    });

    it('crop_returns_null_for_degenerate_or_invalid_input', 0, () => {
      const bgra = new Uint8Array(10 * 10 * 4);
      expect(cropAndDownscaleBgra(bgra, 10, 10, { left: 5, top: 5, right: 5, bottom: 9 }, 480) === null).assertTrue();
      expect(cropAndDownscaleBgra(bgra, 10, 10, { left: 50, top: 50, right: 90, bottom: 90 }, 480) === null).assertTrue();
      expect(cropAndDownscaleBgra(new Uint8Array(4), 10, 10, { left: 0, top: 0, right: 10, bottom: 10 }, 480) === null)
        .assertTrue();
    });

    it('eviction_removes_expired_then_oldest_over_limit', 0, () => {
      const day = 86400000;
      const now = 100 * day;
      const files: SnapshotFileInfo[] = [
        { path: 'a', modifiedAt: now - 40 * day },
        { path: 'b', modifiedAt: now - 3 * day },
        { path: 'c', modifiedAt: now - 2 * day },
        { path: 'd', modifiedAt: now - 1 * day }
      ];
      // 30 天过期：a；再限制最多 2 张：删最旧的 b
      const plan = planSnapshotEviction(files, now, 30, 2);
      expect(plan.length).assertEqual(2);
      expect(plan.indexOf('a') >= 0).assertTrue();
      expect(plan.indexOf('b') >= 0).assertTrue();
      expect(planSnapshotEviction(files, now, 30, 500).length).assertEqual(1);
      expect(planSnapshotEviction([], now, 30, 500).length).assertEqual(0);
    });
  });
}
