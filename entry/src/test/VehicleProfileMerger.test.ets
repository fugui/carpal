import { describe, it, expect } from '@ohos/hypium';
import { EncounterRecord, VehicleCategory, VehicleProfile } from '../main/ets/models/CarPalTypes';
import { mergeVehicleProfile } from '../main/ets/utils/VehicleProfileMerger';

function makeEncounter(plateNo: string, brand: string, first: number, last: number): EncounterRecord {
  return {
    id: 1, tripId: 't1', plateNo: plateNo, brandModel: brand,
    firstSeenAt: first, lastSeenAt: last, durationSec: 0,
    roadName: '', latitude: 0, longitude: 0, snapshotPath: ''
  };
}

export default function vehicleProfileMergerTest() {
  describe('VehicleProfileMergerTest', () => {
    it('merge_creates_profile_for_first_encounter', 0, () => {
      const p = mergeVehicleProfile(null, makeEncounter('粤B967MF', '未知车型', 1000, 1000), VehicleCategory.CAR, true);
      expect(p.encounterCount).assertEqual(1);
      expect(p.firstSeenAt).assertEqual(1000);
      expect(p.brandModel).assertEqual('');
      expect(p.isFavorite).assertFalse();
    });

    it('merge_increments_only_for_new_encounter_and_keeps_user_fields', 0, () => {
      const existing: VehicleProfile = {
        plateNo: '粤B967MF', vehicleType: VehicleCategory.CAR, brandModel: '奔驰',
        firstSeenAt: 500, lastSeenAt: 900, encounterCount: 2, isFavorite: true, note: '常见'
      };
      const same = mergeVehicleProfile(existing, makeEncounter('粤B967MF', '未知车型', 1000, 2000), VehicleCategory.CAR, false);
      expect(same.encounterCount).assertEqual(2);
      expect(same.lastSeenAt).assertEqual(2000);
      expect(same.firstSeenAt).assertEqual(500);
      expect(same.brandModel).assertEqual('奔驰');
      expect(same.isFavorite).assertTrue();
      expect(same.note).assertEqual('常见');
      const fresh = mergeVehicleProfile(existing, makeEncounter('粤B967MF', '宝马', 3000, 3000), VehicleCategory.CAR, true);
      expect(fresh.encounterCount).assertEqual(3);
      expect(fresh.brandModel).assertEqual('宝马');
    });

    it('merge_does_not_move_last_seen_backwards', 0, () => {
      const existing: VehicleProfile = {
        plateNo: 'x', vehicleType: VehicleCategory.CAR, brandModel: '',
        firstSeenAt: 500, lastSeenAt: 9000, encounterCount: 1, isFavorite: false, note: ''
      };
      const p = mergeVehicleProfile(existing, makeEncounter('x', '', 100, 200), VehicleCategory.CAR, false);
      expect(p.lastSeenAt).assertEqual(9000);
      expect(p.firstSeenAt).assertEqual(100);
    });
  });
}
