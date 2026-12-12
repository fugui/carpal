import { EncounterRecord } from '../models/CarPalTypes';
import { findFuzzyEncounterKey } from './VehicleTracker';

const DEFAULT_GAP_MS = 240000;
const DEFAULT_FUZZY_WINDOW_MS = 20000;
const UNKNOWN_BRAND = '未知车型';

export interface CompanionObservation {
  record: EncounterRecord;
  isNewSession: boolean;
}

/**
 * 同行会话状态机：
 * - 以车牌为键归并会话，编辑距离 1 的近似车牌在窗口内视为同一辆车；
 * - 再次入画间隔不超过 gapMs 视为同一次同行（累加时长）；超过则开启新会话（历史次数 +1）。
 */
export class CompanionTracker {
  private readonly gapMs: number;
  private readonly fuzzyWindowMs: number;
  private nextId: number = 1;
  private sessions: EncounterRecord[] = [];
  private current: Map<string, EncounterRecord> = new Map<string, EncounterRecord>();
  private sessionCounts: Map<string, number> = new Map<string, number>();

  constructor(gapMs: number = DEFAULT_GAP_MS, fuzzyWindowMs: number = DEFAULT_FUZZY_WINDOW_MS) {
    this.gapMs = gapMs;
    this.fuzzyWindowMs = fuzzyWindowMs;
  }

  clear(): void {
    this.nextId = 1;
    this.sessions = [];
    this.current.clear();
    this.sessionCounts.clear();
  }

  observe(
    plateNo: string,
    brandModel: string | undefined,
    timestamp: number,
    tripId: string,
    roadName: string,
    latitude: number = 0,
    longitude: number = 0
  ): CompanionObservation {
    let record = this.current.get(plateNo);
    if (!record) {
      const keys: string[] = [];
      const lastSeen = new Map<string, number>();
      this.current.forEach((value: EncounterRecord, key: string) => {
        keys.push(key);
        lastSeen.set(key, value.lastSeenAt);
      });
      const fuzzyKey = findFuzzyEncounterKey(keys, lastSeen, plateNo, timestamp, this.fuzzyWindowMs);
      if (fuzzyKey) {
        record = this.current.get(fuzzyKey);
      }
    }

    if (record && timestamp - record.lastSeenAt <= this.gapMs) {
      record.lastSeenAt = Math.max(record.lastSeenAt, timestamp);
      record.durationSec = Math.max(0, Math.floor((record.lastSeenAt - record.firstSeenAt) / 1000));
      if (brandModel && brandModel.length > 0) {
        record.brandModel = brandModel;
      }
      return { record: record, isNewSession: false };
    }

    const created: EncounterRecord = {
      id: this.nextId,
      tripId: tripId,
      plateNo: plateNo,
      brandModel: brandModel && brandModel.length > 0 ? brandModel : UNKNOWN_BRAND,
      firstSeenAt: timestamp,
      lastSeenAt: timestamp,
      durationSec: 0,
      roadName: roadName,
      latitude: latitude,
      longitude: longitude,
      snapshotPath: ''
    };
    this.nextId += 1;
    this.sessions.push(created);
    this.current.set(plateNo, created);
    this.sessionCounts.set(plateNo, (this.sessionCounts.get(plateNo) ?? 0) + 1);
    return { record: created, isNewSession: true };
  }

  /** 回填会话缩略图路径（会话不存在则忽略） */
  setSnapshotPath(id: number, path: string): void {
    for (let i = 0; i < this.sessions.length; i++) {
      if (this.sessions[i].id === id) {
        this.sessions[i].snapshotPath = path;
        return;
      }
    }
  }

  getSessionCount(plateNo: string): number {
    return this.sessionCounts.get(plateNo) ?? 0;
  }

  getSnapshot(): EncounterRecord[] {
    const list: EncounterRecord[] = [];
    for (let i = 0; i < this.sessions.length; i++) {
      const v = this.sessions[i];
      list.push({
        id: v.id,
        tripId: v.tripId,
        plateNo: v.plateNo,
        brandModel: v.brandModel,
        firstSeenAt: v.firstSeenAt,
        lastSeenAt: v.lastSeenAt,
        durationSec: v.durationSec,
        roadName: v.roadName,
        latitude: v.latitude,
        longitude: v.longitude,
        snapshotPath: v.snapshotPath
      });
    }
    list.sort((a: EncounterRecord, b: EncounterRecord) => b.lastSeenAt - a.lastSeenAt);
    return list;
  }
}
