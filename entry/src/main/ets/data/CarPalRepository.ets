import { relationalStore } from '@kit.ArkData';
import { common } from '@kit.AbilityKit';
import {
  CarPalError,
  CarPalErrorCode,
  EncounterRecord,
  TripRecord,
  VehicleCategory,
  VehicleProfile
} from '../models/CarPalTypes';
import { mergeVehicleProfile } from '../utils/VehicleProfileMerger';
import { DDL_STATEMENTS, RDB_NAME } from './CarPalSchema';

/**
 * 本地 RDB 仓储（100% 离线）。所有方法均为异步，禁止在 UI 线程做同步大批量读写。
 */
export class CarPalRepository {
  private store: relationalStore.RdbStore | undefined = undefined;

  async init(context: common.Context): Promise<void> {
    const config: relationalStore.StoreConfig = {
      name: RDB_NAME,
      securityLevel: relationalStore.SecurityLevel.S1
    };
    try {
      const store = await relationalStore.getRdbStore(context, config);
      for (let i = 0; i < DDL_STATEMENTS.length; i++) {
        await store.executeSql(DDL_STATEMENTS[i]);
      }
      this.store = store;
    } catch (err) {
      throw new CarPalError(
        CarPalErrorCode.ERR_RDB_INIT_FAILED,
        `RDB 初始化失败: ${(err as Error).message}`
      );
    }
  }

  isReady(): boolean {
    return this.store !== undefined;
  }

  async createTrip(trip: TripRecord): Promise<void> {
    const store = this.requireStore();
    const bucket: relationalStore.ValuesBucket = {
      'trip_id': trip.tripId,
      'start_time': trip.startTime,
      'end_time': trip.endTime,
      'start_road': trip.startRoad,
      'end_road': trip.endRoad
    };
    try {
      await store.insert('trips', bucket, relationalStore.ConflictResolution.ON_CONFLICT_IGNORE);
    } catch (err) {
      throw err as Error;
    }
  }

  async closeTrip(tripId: string, endTime: number, endRoad: string): Promise<void> {
    const store = this.requireStore();
    const predicates = new relationalStore.RdbPredicates('trips');
    predicates.equalTo('trip_id', tripId);
    const bucket: relationalStore.ValuesBucket = { 'end_time': endTime, 'end_road': endRoad };
    try {
      await store.update(bucket, predicates);
    } catch (err) {
      throw err as Error;
    }
  }

  /**
   * 幂等写入同行记录：按 (trip_id, plate_no, first_seen_at) 判定是否为新会话，
   * 仅新会话使车辆历史 encounter_count +1。返回合并后的车辆档案。
   */
  async upsertEncounter(encounter: EncounterRecord, vehicleType: VehicleCategory): Promise<VehicleProfile> {
    const store = this.requireStore();
    let profile: VehicleProfile | null = null;
    let txStarted = false;
    try {
      store.beginTransaction();
      txStarted = true;
      // 兜底确保所属行程存在（外键约束），已存在则忽略
      const tripStub: relationalStore.ValuesBucket = {
        'trip_id': encounter.tripId,
        'start_time': encounter.firstSeenAt,
        'end_time': 0,
        'start_road': encounter.roadName,
        'end_road': ''
      };
      await store.insert('trips', tripStub, relationalStore.ConflictResolution.ON_CONFLICT_IGNORE);
      const existingProfile = await this.queryProfile(store, encounter.plateNo);
      const encPredicates = new relationalStore.RdbPredicates('encounters');
      encPredicates.equalTo('trip_id', encounter.tripId)
        .and().equalTo('plate_no', encounter.plateNo)
        .and().equalTo('first_seen_at', encounter.firstSeenAt);
      const isNew = (await this.countRows(store, encPredicates)) === 0;

      profile = mergeVehicleProfile(existingProfile, encounter, vehicleType, isNew);
      const profileBucket: relationalStore.ValuesBucket = {
        'plate_no': profile.plateNo,
        'vehicle_type': profile.vehicleType,
        'brand_model': profile.brandModel,
        'first_seen_at': profile.firstSeenAt,
        'last_seen_at': profile.lastSeenAt,
        'encounter_count': profile.encounterCount,
        'is_favorite': profile.isFavorite ? 1 : 0,
        'note': profile.note
      };
      if (existingProfile) {
        // 避免 REPLACE 触发外键级联删除已有同行记录，存在时走 update
        const profilePredicates = new relationalStore.RdbPredicates('vehicles');
        profilePredicates.equalTo('plate_no', profile.plateNo);
        await store.update(profileBucket, profilePredicates);
      } else {
        await store.insert('vehicles', profileBucket);
      }

      const encBucket: relationalStore.ValuesBucket = {
        'trip_id': encounter.tripId,
        'plate_no': encounter.plateNo,
        'brand_model': encounter.brandModel,
        'first_seen_at': encounter.firstSeenAt,
        'last_seen_at': encounter.lastSeenAt,
        'duration_sec': encounter.durationSec,
        'road_name': encounter.roadName,
        'latitude': encounter.latitude,
        'longitude': encounter.longitude,
        'snapshot_path': encounter.snapshotPath
      };
      if (isNew) {
        await store.insert('encounters', encBucket);
      } else {
        await store.update(encBucket, encPredicates);
      }
      store.commit();
    } catch (err) {
      if (txStarted) {
        this.safeRollback(store);
      }
      throw err as Error;
    }
    return profile as VehicleProfile;
  }

  async getVehicleHistory(plateNo: string): Promise<VehicleHistory> {
    const store = this.requireStore();
    const profile = await this.queryProfile(store, plateNo);
    const predicates = new relationalStore.RdbPredicates('encounters');
    predicates.equalTo('plate_no', plateNo).orderByDesc('first_seen_at');
    const list: EncounterRecord[] = [];
    let rs: relationalStore.ResultSet | undefined = undefined;
    try {
      rs = await store.query(predicates);
      while (rs.goToNextRow()) {
        list.push({
          id: rs.getLong(rs.getColumnIndex('id')),
          tripId: rs.getString(rs.getColumnIndex('trip_id')),
          plateNo: rs.getString(rs.getColumnIndex('plate_no')),
          brandModel: rs.getString(rs.getColumnIndex('brand_model')),
          firstSeenAt: rs.getLong(rs.getColumnIndex('first_seen_at')),
          lastSeenAt: rs.getLong(rs.getColumnIndex('last_seen_at')),
          durationSec: rs.getLong(rs.getColumnIndex('duration_sec')),
          roadName: rs.getString(rs.getColumnIndex('road_name')),
          latitude: rs.getDouble(rs.getColumnIndex('latitude')),
          longitude: rs.getDouble(rs.getColumnIndex('longitude')),
          snapshotPath: rs.getString(rs.getColumnIndex('snapshot_path'))
        });
      }
    } catch (err) {
      throw err as Error;
    } finally {
      this.safeCloseResultSet(rs);
    }
    return { profile: profile, encounters: list };
  }

  /** 批量查询车牌的历史同行次数（不存在的车牌不返回） */
  async getEncounterCounts(plateNos: string[]): Promise<Map<string, number>> {
    const result = new Map<string, number>();
    if (plateNos.length === 0) {
      return result;
    }
    const store = this.requireStore();
    const predicates = new relationalStore.RdbPredicates('vehicles');
    predicates.in('plate_no', plateNos);
    let rs: relationalStore.ResultSet | undefined = undefined;
    try {
      rs = await store.query(predicates, ['plate_no', 'encounter_count']);
      while (rs.goToNextRow()) {
        result.set(
          rs.getString(rs.getColumnIndex('plate_no')),
          rs.getLong(rs.getColumnIndex('encounter_count'))
        );
      }
    } catch (err) {
      throw err as Error;
    } finally {
      this.safeCloseResultSet(rs);
    }
    return result;
  }

  async updateVehicleNote(plateNo: string, isFavorite: boolean, note: string): Promise<void> {
    const store = this.requireStore();
    const predicates = new relationalStore.RdbPredicates('vehicles');
    predicates.equalTo('plate_no', plateNo);
    const bucket: relationalStore.ValuesBucket = { 'is_favorite': isFavorite ? 1 : 0, 'note': note };
    try {
      await store.update(bucket, predicates);
    } catch (err) {
      throw err as Error;
    }
  }

  /** 一键清空全部历史（同一事务内清空三表；缩略图目录清理由调用方负责） */
  async clearAllHistory(): Promise<void> {
    const store = this.requireStore();
    let txStarted = false;
    try {
      store.beginTransaction();
      txStarted = true;
      await store.executeSql('DELETE FROM encounters');
      await store.executeSql('DELETE FROM vehicles');
      await store.executeSql('DELETE FROM trips');
      store.commit();
    } catch (err) {
      if (txStarted) {
        this.safeRollback(store);
      }
      throw err as Error;
    }
  }

  private requireStore(): relationalStore.RdbStore {
    if (!this.store) {
      throw new Error('ERR_RDB_INIT_FAILED(3001): CarPalRepository 未初始化');
    }
    return this.store;
  }

  private async countRows(store: relationalStore.RdbStore, predicates: relationalStore.RdbPredicates): Promise<number> {
    let rs: relationalStore.ResultSet | undefined = undefined;
    try {
      rs = await store.query(predicates, ['id']);
      return rs.rowCount;
    } catch (err) {
      throw err as Error;
    } finally {
      this.safeCloseResultSet(rs);
    }
  }

  private async queryProfile(store: relationalStore.RdbStore, plateNo: string): Promise<VehicleProfile | null> {
    const predicates = new relationalStore.RdbPredicates('vehicles');
    predicates.equalTo('plate_no', plateNo);
    let rs: relationalStore.ResultSet | undefined = undefined;
    try {
      rs = await store.query(predicates);
      if (!rs.goToFirstRow()) {
        return null;
      }
      const typeText = rs.getString(rs.getColumnIndex('vehicle_type'));
      return {
        plateNo: rs.getString(rs.getColumnIndex('plate_no')),
        vehicleType: typeText as VehicleCategory,
        brandModel: rs.getString(rs.getColumnIndex('brand_model')),
        firstSeenAt: rs.getLong(rs.getColumnIndex('first_seen_at')),
        lastSeenAt: rs.getLong(rs.getColumnIndex('last_seen_at')),
        encounterCount: rs.getLong(rs.getColumnIndex('encounter_count')),
        isFavorite: rs.getLong(rs.getColumnIndex('is_favorite')) === 1,
        note: rs.getString(rs.getColumnIndex('note'))
      };
    } catch (err) {
      throw err as Error;
    } finally {
      this.safeCloseResultSet(rs);
    }
  }

  private safeCloseResultSet(rs: relationalStore.ResultSet | undefined): void {
    if (!rs) {
      return;
    }
    try {
      rs.close();
    } catch (_ignore) {
      // 忽略关闭异常，避免掩盖原始异常
    }
  }

  private safeRollback(store: relationalStore.RdbStore): void {
    try {
      store.rollBack();
    } catch (_ignore) {
      // 忽略回滚异常，避免掩盖原始异常
    }
  }
}

export interface VehicleHistory {
  profile: VehicleProfile | null;
  encounters: EncounterRecord[];
}
