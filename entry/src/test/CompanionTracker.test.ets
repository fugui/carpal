import { describe, it, expect } from '@ohos/hypium';
import { CompanionTracker } from '../main/ets/utils/CompanionTracker';

export default function companionTrackerTest() {
  describe('CompanionTrackerTest', () => {
    it('companion_creates_session_and_accumulates_duration', 0, () => {
      const t = new CompanionTracker();
      const first = t.observe('粤B967MF', undefined, 1000, 'trip1', '录像回放');
      expect(first.isNewSession).assertTrue();
      expect(first.record.brandModel).assertEqual('未知车型');
      const second = t.observe('粤B967MF', '奔驰', 16000, 'trip1', '录像回放');
      expect(second.isNewSession).assertFalse();
      expect(second.record.durationSec).assertEqual(15);
      expect(second.record.brandModel).assertEqual('奔驰');
      expect(t.getSnapshot().length).assertEqual(1);
      expect(t.getSessionCount('粤B967MF')).assertEqual(1);
    });

    it('companion_merges_fuzzy_plate_within_window', 0, () => {
      const t = new CompanionTracker();
      t.observe('粤B967MF', undefined, 1000, 'trip1', 'r');
      const r = t.observe('粤B967ME', undefined, 5000, 'trip1', 'r');
      expect(r.isNewSession).assertFalse();
      expect(t.getSnapshot().length).assertEqual(1);
      // 超出模糊窗口则不归并
      const far = t.observe('粤B967MG', undefined, 40000, 'trip1', 'r');
      expect(far.isNewSession).assertTrue();
      // 不同省份不归并
      const diff = t.observe('京B967MF', undefined, 41000, 'trip1', 'r');
      expect(diff.isNewSession).assertTrue();
    });

    it('companion_reentry_within_gap_keeps_same_session', 0, () => {
      const t = new CompanionTracker(240000, 20000);
      t.observe('粤BNJ531', undefined, 0, 'trip1', 'r');
      // 消失 2 分钟后再次入画：仍为同一次同行，时长累加，不重复 +1
      const again = t.observe('粤BNJ531', undefined, 120000, 'trip1', 'r');
      expect(again.isNewSession).assertFalse();
      expect(again.record.durationSec).assertEqual(120);
      expect(t.getSessionCount('粤BNJ531')).assertEqual(1);
    });

    it('companion_reentry_after_gap_starts_new_session', 0, () => {
      const t = new CompanionTracker(240000, 20000);
      const a = t.observe('粤BNJ531', undefined, 0, 'trip1', 'r');
      const b = t.observe('粤BNJ531', undefined, 300000, 'trip1', 'r');
      expect(b.isNewSession).assertTrue();
      expect(b.record.id !== a.record.id).assertTrue();
      expect(b.record.durationSec).assertEqual(0);
      expect(t.getSessionCount('粤BNJ531')).assertEqual(2);
      expect(t.getSnapshot().length).assertEqual(2);
      // 恰好等于 gapMs 视为同一会话（边界）
      const c = t.observe('粤BNJ531', undefined, 300000 + 240000, 'trip1', 'r');
      expect(c.isNewSession).assertFalse();
    });

    it('companion_snapshot_is_sorted_copy_and_clear_resets', 0, () => {
      const t = new CompanionTracker();
      t.observe('粤BAAAAA', undefined, 1000, 'trip1', 'r');
      t.observe('粤BCCCCC', undefined, 90000, 'trip1', 'r');
      const snap = t.getSnapshot();
      expect(snap[0].plateNo).assertEqual('粤BCCCCC');
      snap[0].durationSec = 999;
      expect(t.getSnapshot()[0].durationSec).assertEqual(0);
      t.clear();
      expect(t.getSnapshot().length).assertEqual(0);
      expect(t.getSessionCount('粤BAAAAA')).assertEqual(0);
    });

    it('companion_records_location_on_new_session_only', 0, () => {
      const t = new CompanionTracker();
      const a = t.observe('粤BAAAAA', undefined, 1000, 'trip1', '深南大道', 22.5, 114.0);
      expect(a.record.roadName).assertEqual('深南大道');
      expect(a.record.latitude).assertEqual(22.5);
      const b = t.observe('粤BAAAAA', undefined, 2000, 'trip1', '北环大道', 22.6, 114.1);
      expect(b.record.roadName).assertEqual('深南大道');
      expect(b.record.longitude).assertEqual(114.0);
    });

    it('companion_set_snapshot_path_updates_matching_session', 0, () => {
      const t = new CompanionTracker();
      const a = t.observe('粤BAAAAA', undefined, 1000, 'trip1', 'r');
      t.setSnapshotPath(a.record.id, '/x/a.jpg');
      t.setSnapshotPath(999, '/x/none.jpg');
      expect(t.getSnapshot()[0].snapshotPath).assertEqual('/x/a.jpg');
    });

    it('companion_ignores_out_of_order_timestamp', 0, () => {
      const t = new CompanionTracker();
      t.observe('粤BAAAAA', undefined, 10000, 'trip1', 'r');
      const r = t.observe('粤BAAAAA', undefined, 5000, 'trip1', 'r');
      expect(r.record.lastSeenAt).assertEqual(10000);
      expect(r.record.durationSec).assertEqual(0);
    });
  });
}
