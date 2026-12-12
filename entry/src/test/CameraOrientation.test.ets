import { describe, it, expect } from '@ohos/hypium';
import { computePreviewFitRect, computeUprightRotationDeg } from '../main/ets/utils/CameraOrientation';

export default function cameraOrientationTest() {
  describe('CameraOrientationTest', () => {
    it('upright_rotation_for_back_camera_follows_display_rotation', 0, () => {
      // 手机后置相机传感器方向通常为 90：竖屏需顺时针转 90°，横屏(显示旋转1)无需旋转
      expect(computeUprightRotationDeg(90, 0)).assertEqual(90);
      expect(computeUprightRotationDeg(90, 1)).assertEqual(0);
      expect(computeUprightRotationDeg(90, 2)).assertEqual(270);
      expect(computeUprightRotationDeg(90, 3)).assertEqual(180);
    });

    it('upright_rotation_handles_invalid_inputs', 0, () => {
      expect(computeUprightRotationDeg(Number.NaN, 0)).assertEqual(0);
      expect(computeUprightRotationDeg(90, -1)).assertEqual(90);
      expect(computeUprightRotationDeg(90, 5)).assertEqual(0);
      expect(computeUprightRotationDeg(-90, 0)).assertEqual(270);
    });

    it('preview_fit_rect_letterboxes_and_keeps_aspect', 0, () => {
      // 竖屏 9:16 预览放入 896x825：高度受限，左右留边
      const r1 = computePreviewFitRect(896, 825, 9 / 16);
      expect(Math.abs(r1.height - 825) < 1e-6).assertTrue();
      expect(Math.abs(r1.width - 825 * 9 / 16) < 1e-6).assertTrue();
      expect(Math.abs(r1.x - (896 - r1.width) / 2) < 1e-6).assertTrue();
      expect(r1.y).assertEqual(0);
      // 16:9 预览放入 800x600：宽度受限，上下留边
      const r2 = computePreviewFitRect(800, 600, 16 / 9);
      expect(r2.width).assertEqual(800);
      expect(Math.abs(r2.height - 450) < 1e-6).assertTrue();
      expect(Math.abs(r2.y - 75) < 1e-6).assertTrue();
    });

    it('preview_fit_rect_degenerate_inputs_return_zero_rect', 0, () => {
      const r = computePreviewFitRect(0, 100, 1.5);
      expect(r.width).assertEqual(0);
      const r2 = computePreviewFitRect(100, 100, 0);
      expect(r2.height).assertEqual(0);
    });
  });
}
