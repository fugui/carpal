import { BoundingBox, DetectionResult, LicensePlateInfo, VehicleCategory } from '../models/CarPalTypes';
import { levenshteinDistance } from './LicensePlateParser';
import { computeIoU, isVehicleEntityCategory } from './VisionGeometry';

interface TrackEntry {
  trackId: number;
  category: VehicleCategory;
  boundingBox: BoundingBox;
  lastSeenAt: number;
  lastOcrAt: number;
  consecutiveMisses: number;
  plateVotes: Map<string, number>;
  plateCandidates: Map<string, LicensePlateInfo>;
  confirmedPlate?: LicensePlateInfo;
  confirmedVoteCount: number;
  brandModel?: string;
}

const DEFAULT_MAX_STALE_MS = 3000;
const DEFAULT_MIN_MATCH_IOU = 0.20;
const DEFAULT_REVERIFY_INTERVAL_MS = 6000;
const MISS_BACKOFF_SHORT_MS = 1500;
const MISS_BACKOFF_LONG_MS = 3000;
const CONFIRMED_VOTE_THRESHOLD = 2;

/**
 * 跨帧车辆 IoU 跟踪与车牌投票器：
 * - 为连续帧中的车辆分配稳定 trackId，回填已确认车牌避免 HUD 闪烁与时长归零；
 * - 对同一车辆跨帧多候选进行投票，抑制单帧抖动误识；
 * - 调度 OCR 预算，已多次确认的车辆降低复核频率，将机会让给未识别车辆。
 */
export class VehicleTracker {
  private readonly maxStaleMs: number;
  private readonly minMatchIou: number;
  private readonly reverifyIntervalMs: number;
  private nextTrackId: number = 1;
  private tracks: Map<number, TrackEntry> = new Map<number, TrackEntry>();

  constructor(
    maxStaleMs: number = DEFAULT_MAX_STALE_MS,
    minMatchIou: number = DEFAULT_MIN_MATCH_IOU,
    reverifyIntervalMs: number = DEFAULT_REVERIFY_INTERVAL_MS
  ) {
    this.maxStaleMs = maxStaleMs;
    this.minMatchIou = minMatchIou;
    this.reverifyIntervalMs = reverifyIntervalMs;
  }

  reset(): void {
    this.tracks.clear();
    this.nextTrackId = 1;
  }

  /**
   * 将当前帧检测结果与历史活跃轨迹进行贪心 IoU 匹配，更新轨迹位置与 trackId。
   */
  updateDetections(detections: DetectionResult[], timestamp: number): void {
    this.pruneStaleTracks(timestamp);

    const activeTracks: TrackEntry[] = [];
    this.tracks.forEach((entry: TrackEntry) => {
      activeTracks.push(entry);
    });

    const usedTrackIds: Set<number> = new Set<number>();

    for (let i = 0; i < detections.length; i++) {
      const det = detections[i];
      if (!isVehicleEntityCategory(det.category)) {
        continue;
      }

      let bestTrack: TrackEntry | undefined = undefined;
      let bestIou = this.minMatchIou;

      for (let t = 0; t < activeTracks.length; t++) {
        const candidate = activeTracks[t];
        if (usedTrackIds.has(candidate.trackId)) {
          continue;
        }
        if (!isVehicleEntityCategory(candidate.category)) {
          continue;
        }
        const iou = computeIoU(det.boundingBox, candidate.boundingBox);
        if (iou >= bestIou) {
          bestIou = iou;
          bestTrack = candidate;
        }
      }

      if (bestTrack) {
        usedTrackIds.add(bestTrack.trackId);
        bestTrack.boundingBox = det.boundingBox;
        bestTrack.category = det.category;
        bestTrack.lastSeenAt = timestamp;
        det.trackId = bestTrack.trackId;
      } else {
        const newId = this.nextTrackId;
        this.nextTrackId += 1;
        const created: TrackEntry = {
          trackId: newId,
          category: det.category,
          boundingBox: det.boundingBox,
          lastSeenAt: timestamp,
          lastOcrAt: 0,
          consecutiveMisses: 0,
          plateVotes: new Map<string, number>(),
          plateCandidates: new Map<string, LicensePlateInfo>(),
          confirmedVoteCount: 0
        };
        this.tracks.set(newId, created);
        det.trackId = newId;
      }
    }
  }

  /**
   * 将轨迹已确认的车牌与车型回填到当前帧检测框，避免单帧 OCR 漏检造成闪框与中断。
   */
  applyTrackInfo(detections: DetectionResult[]): void {
    for (let i = 0; i < detections.length; i++) {
      const det = detections[i];
      const entry = this.tracks.get(det.trackId);
      if (!entry) {
        continue;
      }
      if (!det.plateInfo && entry.confirmedPlate) {
        det.plateInfo = entry.confirmedPlate;
      }
      if (!det.brandModel && entry.brandModel) {
        det.brandModel = entry.brandModel;
      }
    }
  }

  /**
   * 判断该轨迹在当前时间戳是否需要执行 OCR：
   * - 已稳定确认（>=2票）按长间隔复核；
   * - 连续多次未识别（如远景或被遮挡）执行退避冷却，释放算力给近景未识别车辆。
   */
  shouldRunOcr(trackId: number, timestamp: number): boolean {
    const entry = this.tracks.get(trackId);
    if (!entry) {
      return true;
    }
    if (entry.confirmedVoteCount >= CONFIRMED_VOTE_THRESHOLD) {
      return Math.abs(timestamp - entry.lastOcrAt) >= this.reverifyIntervalMs;
    }
    if (entry.consecutiveMisses >= 3) {
      return Math.abs(timestamp - entry.lastOcrAt) >= MISS_BACKOFF_LONG_MS;
    }
    if (entry.consecutiveMisses >= 2) {
      return Math.abs(timestamp - entry.lastOcrAt) >= MISS_BACKOFF_SHORT_MS;
    }
    return true;
  }

  hasConfirmedPlate(trackId: number): boolean {
    const entry = this.tracks.get(trackId);
    return entry ? entry.confirmedPlate !== undefined : false;
  }

  getPlateHitCount(trackId: number): number {
    const entry = this.tracks.get(trackId);
    return entry ? entry.confirmedVoteCount : 0;
  }

  /**
   * 记录单次 OCR 结果并执行同轨迹投票择优，返回择优后的车牌（若有）。
   */
  recordOcrResult(
    trackId: number,
    timestamp: number,
    plateInfo?: LicensePlateInfo,
    brandModel?: string
  ): LicensePlateInfo | undefined {
    const entry = this.tracks.get(trackId);
    if (!entry) {
      return plateInfo;
    }
    entry.lastOcrAt = timestamp;
    if (brandModel && brandModel.length > 0) {
      entry.brandModel = brandModel;
    }

    if (!plateInfo) {
      entry.consecutiveMisses += 1;
      return entry.confirmedPlate;
    }

    entry.consecutiveMisses = 0;

    const plateNo = plateInfo.plateNo;
    const prevVotes = entry.plateVotes.get(plateNo) ?? 0;
    entry.plateVotes.set(plateNo, prevVotes + 1);

    const existingMeta = entry.plateCandidates.get(plateNo);
    if (!existingMeta || plateInfo.confidence > existingMeta.confidence) {
      entry.plateCandidates.set(plateNo, plateInfo);
    }

    let bestPlate: LicensePlateInfo | undefined = undefined;
    let bestVotes = -1;
    let bestConfidence = -1;

    entry.plateVotes.forEach((votes: number, key: string) => {
      const meta = entry.plateCandidates.get(key);
      if (!meta) {
        return;
      }
      if (votes > bestVotes || (votes === bestVotes && meta.confidence > bestConfidence)) {
        bestVotes = votes;
        bestConfidence = meta.confidence;
        bestPlate = meta;
      }
    });

    if (bestPlate) {
      entry.confirmedPlate = bestPlate;
      entry.confirmedVoteCount = bestVotes;
    }
    return entry.confirmedPlate;
  }

  private pruneStaleTracks(timestamp: number): void {
    const staleIds: number[] = [];
    this.tracks.forEach((entry: TrackEntry, id: number) => {
      if (timestamp - entry.lastSeenAt > this.maxStaleMs) {
        staleIds.push(id);
      }
    });
    for (let i = 0; i < staleIds.length; i++) {
      this.tracks.delete(staleIds[i]);
    }
  }
}

/**
 * 在时间窗口内按同省份、同长度且编辑距离为 1 的规则查找可归并的已有同行车牌键名。
 */
export function findFuzzyEncounterKey(
  existingKeys: string[],
  existingLastSeen: Map<string, number>,
  candidatePlate: string,
  timestamp: number,
  windowMs: number = 20000
): string | null {
  if (!candidatePlate || candidatePlate.length < 7) {
    return null;
  }

  const candidateProv = candidatePlate.charAt(0);
  for (let i = 0; i < existingKeys.length; i++) {
    const key = existingKeys[i];
    if (key === candidatePlate) {
      return key;
    }
    if (key.length !== candidatePlate.length || key.charAt(0) !== candidateProv) {
      continue;
    }
    const lastSeen = existingLastSeen.get(key);
    if (lastSeen === undefined || Math.abs(timestamp - lastSeen) > windowMs) {
      continue;
    }
    if (levenshteinDistance(key, candidatePlate) === 1) {
      return key;
    }
  }
  return null;
}
