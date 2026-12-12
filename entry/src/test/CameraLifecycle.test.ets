import { describe, it, expect } from '@ohos/hypium';
import { CameraLifecycle, cameraTarget } from '../main/ets/utils/CameraLifecycle';

export default function cameraLifecycleTest() {
  describe('CameraLifecycleTest', () => {
    it('only_visible_authorized_live_preview_can_start', 0, () => {
      expect(cameraTarget(true, true, true, 'LIVE_CAMERA', 'A')).assertEqual('A');
      expect(cameraTarget(false, true, true, 'LIVE_CAMERA', 'A')).assertEqual('');
      expect(cameraTarget(true, false, true, 'LIVE_CAMERA', 'A')).assertEqual('');
      expect(cameraTarget(true, true, false, 'LIVE_CAMERA', 'A')).assertEqual('');
      expect(cameraTarget(true, true, true, 'VIDEO_FILE', 'A')).assertEqual('');
      expect(cameraTarget(true, true, true, 'LIVE_CAMERA', '')).assertEqual('');
    });

    it('rapid_unlock_reopens_same_surface_after_stop', 0, async () => {
      const events: string[] = [];
      const life = new CameraLifecycle(async (id: string) => {
        events.push(id);
      }, async () => {
        await Promise.resolve();
        events.push('停');
      });
      await life.update('A');
      await life.update('A');
      const hide = life.update('');
      const show = life.update('A');
      await Promise.all([hide, show]);
      expect(events.join(',')).assertEqual('A,停,A');
    });

    it('skip_stale_start_and_replace_active_surface', 0, async () => {
      const events: string[] = [];
      const life = new CameraLifecycle(async (id: string) => {
        events.push(id);
      }, async () => {
        events.push('停');
      });
      const stale = life.update('A');
      await life.update('');
      await stale;
      await life.update('B');
      await life.update('C');
      await life.update('');
      await life.update('');
      expect(events.join(',')).assertEqual('B,停,C,停');
    });

    it('hide_during_start_waits_for_open_before_stop', 0, async () => {
      const events: string[] = [];
      const life = new CameraLifecycle(async (id: string) => {
        events.push('启动');
        await Promise.resolve();
        events.push(id);
      }, async () => {
        events.push('停');
      });
      const opening = life.update('A');
      await Promise.resolve();
      await life.update('');
      await opening;
      expect(events.join(',')).assertEqual('启动,A,停');
    });

    it('skip_open_queued_before_lock_even_if_same_id_returns', 0, async () => {
      const events: string[] = [];
      const life = new CameraLifecycle(async (id: string) => {
        events.push(id);
      }, async () => {
        events.push('停');
      });
      const open = life.update('A');
      const hide = life.update('');
      const show = life.update('A');
      await Promise.all([open, hide, show]);
      expect(events.join(',')).assertEqual('A');
    });

    it('failed_open_does_not_block_retry', 0, async () => {
      let calls = 0;
      const life = new CameraLifecycle(async (id: string) => {
        calls++;
        if (calls === 1) {
          throw new Error('相机占用');
        }
      }, async () => {});
      let failed = false;
      try {
        await life.update('A');
      } catch (_err) {
        failed = true;
      }
      expect(failed).assertTrue();
      await life.update('A');
      expect(calls).assertEqual(2);
    });
  });
}
