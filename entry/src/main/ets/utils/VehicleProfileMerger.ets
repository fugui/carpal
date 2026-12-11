import { EncounterRecord, VehicleCategory, VehicleProfile } from '../models/CarPalTypes';

const UNKNOWN_BRAND = '未知车型';

/**
 * 将一次同行记录合并进车辆历史档案（纯函数，不修改入参）：
 * - 仅在新同行会话时 encounterCount +1；
 * - 首见/末见时间取极值；非占位车型才覆盖已有车型；收藏与备注保持用户设置。
 */
export function mergeVehicleProfile(
  existing: VehicleProfile | null,
  encounter: EncounterRecord,
  vehicleType: VehicleCategory,
  isNewEncounter: boolean
): VehicleProfile {
  const brand = encounter.brandModel === UNKNOWN_BRAND ? '' : encounter.brandModel;
  if (!existing) {
    return {
      plateNo: encounter.plateNo,
      vehicleType: vehicleType,
      brandModel: brand,
      firstSeenAt: encounter.firstSeenAt,
      lastSeenAt: encounter.lastSeenAt,
      encounterCount: 1,
      isFavorite: false,
      note: ''
    };
  }
  return {
    plateNo: existing.plateNo,
    vehicleType: existing.vehicleType,
    brandModel: brand.length > 0 ? brand : existing.brandModel,
    firstSeenAt: Math.min(existing.firstSeenAt, encounter.firstSeenAt),
    lastSeenAt: Math.max(existing.lastSeenAt, encounter.lastSeenAt),
    encounterCount: existing.encounterCount + (isNewEncounter ? 1 : 0),
    isFavorite: existing.isFavorite,
    note: existing.note
  };
}
