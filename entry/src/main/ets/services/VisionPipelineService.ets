import { common } from '@kit.AbilityKit';
import { BusinessError, thermal } from '@kit.BasicServicesKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  DetectionResult,
  ThermalPolicyState,
  EncounterRecord,
  LocationSnapshot,
  BoundingBox,
  VehicleCategory,
  VideoMetadataInfo,
  VideoPlaybackMode,
  VideoSourceType
} from '../models/CarPalTypes';
import { CarPalRepository, VehicleHistory } from '../data/CarPalRepository';
import { SettingsStore } from '../data/SettingsStore';
import { SnapshotStore } from './SnapshotStore';
import { LocationService } from './LocationService';
import { computeSamplingIntervalMs } from '../utils/LocationPolicy';
import { CompanionTracker } from '../utils/CompanionTracker';
import { VehicleTracker } from '../utils/VehicleTracker';
import { countVehicles, ocrLimit, thermalStateFor } from '../utils/RoadVision';
import { CameraService } from './CameraService';
import { OcrEngine } from './OcrEngine';
import { PipelineFrameResult, VideoProgressCallback } from './ServiceContracts';
import { VehicleDetector } from './VehicleDetector';
import { VideoFileFrameSource } from './VideoFileFrameSource';

const DOMAIN = 0x0001;
const TAG = 'CarPalVisionPipeline';
const JOINT_MODEL_PATH = 'models/vehicle_plate.ms';
const DEFAULT_MODEL_PATH = 'models/yolov8n.ms';
/** 同一同行会话的 RDB 更新节流间隔 */
const PERSIST_MIN_INTERVAL_MS = 2000;
/** 实时相机基础抽帧间隔 */
const CAMERA_BASE_SAMPLING_MS = 500;

export type PipelineResultListener = (result: PipelineFrameResult) => void;
export type PreviewPixelMapListener = (preview: image.PixelMap) => void;

/**
 * M1 视觉流水线编排服务：
 * 串联统一视频帧源（相机双流 / 本地录像）、MindSpore 车辆检测、车尾安全裁剪与 CoreVisionKit OCR。
 */
export class VisionPipelineService {
  private readonly context: common.UIAbilityContext;
  private readonly cameraService: CameraService;
  private readonly videoSource: VideoFileFrameSource;
  private readonly detector: VehicleDetector;
  private readonly ocrEngine: OcrEngine;

  private activeSourceType: VideoSourceType = 'LIVE_CAMERA';
  private modelStatusMessage: string = '模型未初始化';
  private ocrAvailable: boolean = false;
  private ocrInitError: string = '';

  private companionTracker: CompanionTracker = new CompanionTracker();
  private locationService: LocationService = new LocationService(false);
  private thermalState: ThermalPolicyState = ThermalPolicyState.NORMAL;
  private thermalSubscribed: boolean = false;
  private speedIntervalMs: number = CAMERA_BASE_SAMPLING_MS;
  private previousRotation: number = -1;
  private appliedCameraIntervalMs: number = CAMERA_BASE_SAMPLING_MS;
  private snapshotStore: SnapshotStore;
  private settingsStore: SettingsStore = new SettingsStore();
  private hasStartedTrip: boolean = false;
  private repository: CarPalRepository = new CarPalRepository();
  private persistChain: Promise<void> = Promise.resolve();
  private lastPersistAt: Map<number, number> = new Map<number, number>();
  private tracker: VehicleTracker = new VehicleTracker();
  private activeTripId: string = `trip_${Date.now()}`;

  private resultListener: PipelineResultListener | undefined = undefined;
  private previewPixelMapListener: PreviewPixelMapListener | undefined = undefined;

  constructor(context: common.UIAbilityContext) {
    this.context = context;
    this.snapshotStore = new SnapshotStore(context);
    this.cameraService = new CameraService(context);
    this.videoSource = new VideoFileFrameSource();
    this.detector = new VehicleDetector(context, false);
    this.ocrEngine = new OcrEngine();
  }

  setOnResultListener(listener: PipelineResultListener): void {
    this.resultListener = listener;
  }

  setOnPreviewPixelMapListener(listener: PreviewPixelMapListener): void {
    this.previewPixelMapListener = listener;
  }

  setOnVideoProgressListener(listener: VideoProgressCallback): void {
    this.videoSource.onProgress(listener);
  }

  isDetectorReady(): boolean {
    return this.detector.isReady();
  }

  getModelStatusMessage(): string {
    return this.modelStatusMessage;
  }

  getDetectorBackendLabel(): string {
    return this.detector.getBackendLabel();
  }

  async toggleDetectorBackend(): Promise<string> {
    if (!this.detector.isReady()) {
      return this.detector.getBackendLabel();
    }
    const targetNnrt = !this.detector.isUsingNnrt();
    try {
      await this.detector.switchBackend(targetNnrt);
      this.modelStatusMessage = `检测已就绪 (${this.detector.getBackendLabel()})`;
    } catch (error) {
      const err = error as Error;
      this.modelStatusMessage = `切换推理后端失败: ${err.message}`;
    }
    return this.detector.getBackendLabel();
  }

  async init(): Promise<void> {
    // 1. 优先加载车辆+车牌联合检测模型（models/vehicle_plate.ms）；若未部署则自动回退基线 yolov8n.ms
    try {
      await this.detector.init(JOINT_MODEL_PATH);
      this.modelStatusMessage = `联合检测已就绪 (${this.detector.getBackendLabel()})`;
    } catch (_jointErr) {
      try {
        await this.detector.init(DEFAULT_MODEL_PATH);
        this.modelStatusMessage = `检测已就绪 (${this.detector.getBackendLabel()})`;
      } catch (error) {
        const err = error as Error;
        this.modelStatusMessage = `未加载 ${DEFAULT_MODEL_PATH}，当前仅预览 (${err.message})`;
        hilog.warn(DOMAIN, TAG, '%{public}s', this.modelStatusMessage);
      }
    }

    // 读取隐私设置（是否保存缩略图）
    try {
      await this.settingsStore.init(this.context);
      this.snapshotStore.setEnabled(await this.settingsStore.getSnapshotEnabled());
    } catch (err) {
      hilog.warn(DOMAIN, TAG, '读取设置失败: %{public}s', (err as Error).message);
    }

    // 启动时异步淘汰过期缩略图（避免阻塞初始化链路）
    this.persistChain = this.persistChain.then(async () => {
      this.snapshotStore.evictOldSnapshots(Date.now());
    });

    // 2. 初始化 CoreVisionKit OCR
    try {
      await this.ocrEngine.init();
      this.ocrAvailable = true;
      this.ocrInitError = '';
    } catch (error) {
      const err = error as Error;
      this.ocrAvailable = false;
      this.ocrInitError = err.message;
      hilog.warn(DOMAIN, TAG, 'OCR 引擎初始化失败: %{public}s', err.message);
    }
  }

  watchThermal(listener: (state: ThermalPolicyState) => void): void {
    if (!canIUse('SystemCapability.PowerManager.ThermalManager') || this.thermalSubscribed) {
      return;
    }
    const update = (level: thermal.ThermalLevel): void => {
      this.thermalState = thermalStateFor(level);
      this.videoSource.setThermalPaused(this.thermalState === ThermalPolicyState.HOT_SUSPENDED);
      this.applyCameraInterval();
      listener(this.thermalState);
    };
    try {
      thermal.registerThermalLevelCallback(update);
      this.thermalSubscribed = true;
      update(thermal.getLevel());
    } catch (error) {
      hilog.warn(DOMAIN, TAG, '温控监测异常: %{public}s', (error as Error).message);
    }
  }

  private applyCameraInterval(): void {
    const minInterval = this.thermalState === ThermalPolicyState.NORMAL ? CAMERA_BASE_SAMPLING_MS : 1500;
    this.appliedCameraIntervalMs = Math.max(minInterval, this.speedIntervalMs);
    this.cameraService.setSamplingInterval(this.appliedCameraIntervalMs);
    this.cameraService.setAnalysisPaused(this.thermalState === ThermalPolicyState.HOT_SUSPENDED);
  }

  async bindCameraPreview(surfaceId: string): Promise<void> {
    await this.cameraService.bindPreviewSurface(surfaceId);
  }

  async startCamera(): Promise<void> {
    if (!this.hasStartedTrip || this.activeSourceType !== 'LIVE_CAMERA') {
      await this.stopActiveSource();
      this.clearSessionEncounters();
      this.activeSourceType = 'LIVE_CAMERA';
      this.activeTripId = `cam_${Date.now()}`;
      this.hasStartedTrip = true;
    }
    this.speedIntervalMs = CAMERA_BASE_SAMPLING_MS;
    this.applyCameraInterval();
    await this.cameraService.start(async (pixelMap: image.PixelMap, timestamp: number) => {
      await this.processFrame(pixelMap, timestamp, 'LIVE_CAMERA');
    });
    this.locationService.startTracking((snapshot: LocationSnapshot) => {
      // 车速驱动动态抽帧：红灯/堵车降频，起步后恢复
      const target = computeSamplingIntervalMs(snapshot.speedKmh, CAMERA_BASE_SAMPLING_MS);
      if (target !== this.speedIntervalMs) {
        this.speedIntervalMs = target;
        this.applyCameraInterval();
      }
    });
  }

  async setCameraZoom(ratio: number): Promise<void> {
    await this.cameraService.setZoomRatio(ratio);
  }

  async openAndStartVideo(
    uri: string,
    mode: VideoPlaybackMode
  ): Promise<VideoMetadataInfo> {
    await this.stopActiveSource();
    this.clearSessionEncounters();
    this.activeSourceType = 'VIDEO_FILE';
    this.hasStartedTrip = true;
    const baseEpoch = Date.now();
    this.activeTripId = `vid_${baseEpoch}`;
    this.videoSource.setSamplingInterval(mode === 'FAST_SCAN' ? 250 : 400);
    const meta = await this.videoSource.open(uri, mode, baseEpoch);
    await this.videoSource.start(async (pixelMap: image.PixelMap, timestamp: number) => {
      await this.processFrame(pixelMap, timestamp, 'VIDEO_FILE');
    });
    return meta;
  }

  setVideoPlaybackMode(mode: VideoPlaybackMode): void {
    this.videoSource.setMode(mode);
    this.videoSource.setSamplingInterval(mode === 'FAST_SCAN' ? 250 : 400);
  }

  pauseVideo(): void {
    this.videoSource.pause();
  }

  resumeVideo(): void {
    this.videoSource.resume();
  }

  stepVideoFrame(): void {
    this.videoSource.stepNextFrame();
  }

  async seekVideo(timeMs: number): Promise<void> {
    await this.videoSource.seekTo(timeMs);
  }

  async suspendCamera(): Promise<void> {
    this.locationService.stopTracking();
    await this.cameraService.stop();
    this.tracker.reset();
  }

  async stopActiveSource(): Promise<void> {
    await this.suspendCamera();
    await this.videoSource.stop();
    this.closeActiveTrip();
  }

  clearSessionEncounters(): void {
    this.companionTracker.clear();
    this.lastPersistAt.clear();
    this.tracker.reset();
  }

  async release(): Promise<void> {
    if (this.thermalSubscribed) {
      this.thermalSubscribed = false;
      try {
        thermal.unregisterThermalLevelCallback();
      } catch (_err) {
        hilog.warn(DOMAIN, TAG, '取消温控订阅失败');
      }
    }
    await this.stopActiveSource();
    await this.detector.release();
    await this.ocrEngine.release();
  }

  private async processFrame(
    pixelMap: image.PixelMap,
    timestamp: number,
    sourceType: VideoSourceType
  ): Promise<void> {
    const live = sourceType === 'LIVE_CAMERA';
    const rotation = live ? this.cameraService.getFrameRotation() : -1;
    if (rotation !== this.previousRotation) {
      this.tracker.reset();
      this.previousRotation = rotation;
    }
    const startMs = Date.now();
    const imgInfo = await pixelMap.getImageInfo();
    const frameW = imgInfo.size.width;
    const frameH = imgInfo.size.height;

    const readStartMs = Date.now();
    const bgraPixels = await this.readFrameBgraPixels(pixelMap, frameW, frameH);
    const readMs = Date.now() - readStartMs;

    // 本地录像模式下直接封装 BGRA 缓冲为不可变预览图交由 Image 组件 GPU 缩放（省去 8.3MB 拷贝与 CPU scale）
    let prevMs = 0;
    if (sourceType === 'VIDEO_FILE' && this.previewPixelMapListener && bgraPixels) {
      const prevStartMs = Date.now();
      const previewCopy = await this.createPreviewFromBgra(bgraPixels, frameW, frameH);
      if (previewCopy) {
        this.previewPixelMapListener(previewCopy);
      }
      prevMs = Date.now() - prevStartMs;
    }

    let detections: DetectionResult[] = [];
    let frameStatusMessage = this.modelStatusMessage;
    let detMs = 0;
    if (this.detector.isReady()) {
      const detStartMs = Date.now();
      try {
        detections = bgraPixels
          ? await this.detector.detectFromBgra(bgraPixels, frameW, frameH, imgInfo.pixelFormat)
          : await this.detector.detect(pixelMap);
        this.modelStatusMessage = `检测已就绪 (${this.detector.getBackendLabel()})`;
        frameStatusMessage = this.detector.getLastDiagnosticSummary();
      } catch (error) {
        const err = error as BusinessError;
        frameStatusMessage = `推理异常(${this.detector.getBackendLabel()}): ${err.message}`;
        hilog.warn(DOMAIN, TAG, '模型推理异常 code=%{public}d msg=%{public}s', err.code, err.message);
      }
      detMs = Date.now() - detStartMs;
    }

    let ocrMs = 0;
    if (detections.length > 0) {
      this.tracker.updateDetections(detections, timestamp, live ? this.appliedCameraIntervalMs : 0);
      if (!this.ocrAvailable) {
        frameStatusMessage += ` | OCR未就绪(${this.ocrInitError})`;
      } else {
        const ocrStartMs = Date.now();
        const targets = this.tracker.pickOcrTargets(detections, frameW, frameH, timestamp);
        const notes: string[] = [];
        for (let i = 0; i < targets.length; i++) {
          const begin = Date.now();
          if (i >= ocrLimit(this.thermalState, live, begin - ocrStartMs) ||
            (live && rotation !== this.cameraService.getFrameRotation())) {
            break;
          }
          const target = targets[i];
          const id = target.trackId;
          const outcome = await this.ocrEngine.recognizeTarget(pixelMap, frameW, frameH, target, this.tracker.misses(id));
          target.rawOcrTexts = outcome.rawLines;
          this.tracker.recordOcrResult(id, timestamp, outcome.meta.plateInfo, outcome.meta.brandModel);
          const status = outcome.meta.plateInfo ? '命中' : (this.ocrEngine.getLastError() ? '错误' :
            (outcome.rawLines.length > 0 ? '未匹配' : '空'));
          notes.push(`#${id}${outcome.sourceTag}${outcome.cropDesc} ${status} ${Date.now() - begin}ms`);
        }
        this.tracker.applyTrackInfo(detections);
        ocrMs = Date.now() - ocrStartMs;
        if (notes.length > 0) {
          frameStatusMessage += ` | ${notes.join(' ')}`;
        }
      }
    }

    if (live && rotation !== this.cameraService.getFrameRotation()) {
      return;
    }
    this.updateEncounterRecords(detections, timestamp, sourceType, bgraPixels, frameW, frameH);
    const latencyMs = Date.now() - startMs;
    frameStatusMessage = `${frameStatusMessage} | 读${readMs}+预${prevMs}+检${detMs}+OCR${ocrMs}ms`;

    if (this.resultListener) {
      this.resultListener({
        vehicleCount: countVehicles(detections),
        detections: detections,
        frameWidth: frameW,
        frameHeight: frameH,
        latencyMs: latencyMs,
        timestamp: timestamp,
        sourceType: sourceType,
        encounters: this.getSortedEncounters(),
        statusMessage: frameStatusMessage
      });
    }
  }

  private updateEncounterRecords(
    detections: DetectionResult[],
    timestamp: number,
    sourceType: VideoSourceType,
    bgraPixels: Uint8Array | null,
    frameW: number,
    frameH: number
  ): void {
    const fallbackLabel = sourceType === 'VIDEO_FILE' ? '录像回放' : '实时相机识别';
    const loc = sourceType === 'LIVE_CAMERA' && this.locationService.hasFix()
      ? this.locationService.getCurrentSnapshot()
      : undefined;
    const roadLabel = loc && loc.roadName.length > 0 ? loc.roadName : fallbackLabel;
    for (let i = 0; i < detections.length; i++) {
      const det = detections[i];
      if (!det.plateInfo) {
        continue;
      }
      const observation = this.companionTracker.observe(
        det.plateInfo.plateNo,
        det.brandModel,
        timestamp,
        this.activeTripId,
        roadLabel,
        loc ? loc.latitude : 0,
        loc ? loc.longitude : 0
      );
      if (observation.isNewSession && bgraPixels) {
        this.captureSnapshot(observation.record, det.boundingBox, bgraPixels, frameW, frameH);
      }
      const lastAt = this.lastPersistAt.get(observation.record.id) ?? -PERSIST_MIN_INTERVAL_MS;
      if (observation.isNewSession || timestamp - lastAt >= PERSIST_MIN_INTERVAL_MS) {
        this.lastPersistAt.set(observation.record.id, timestamp);
        this.persistEncounter(observation.record, det.category);
      }
    }
  }

  /** 结束当前行程：写入结束时间（异步串行，失败仅记日志） */
  private closeActiveTrip(): void {
    const tripId = this.activeTripId;
    if (!this.hasStartedTrip) {
      return;
    }
    this.hasStartedTrip = false;
    const endTime = Date.now();
    this.persistChain = this.persistChain.then(async () => {
      try {
        if (!this.repository.isReady()) {
          await this.repository.init(this.context);
        }
        await this.repository.closeTrip(tripId, endTime, '');
      } catch (err) {
        hilog.warn(DOMAIN, TAG, '关闭行程失败: %{public}s', (err as Error).message);
      }
    });
  }

  isSnapshotEnabled(): boolean {
    return this.snapshotStore.isEnabled();
  }

  async setSnapshotEnabled(enabled: boolean): Promise<void> {
    this.snapshotStore.setEnabled(enabled);
    try {
      await this.settingsStore.setSnapshotEnabled(enabled);
    } catch (err) {
      hilog.warn(DOMAIN, TAG, '保存设置失败: %{public}s', (err as Error).message);
    }
  }

  /** 批量查询历史同行次数（先等待在途落库完成） */
  async getHistoryCounts(plateNos: string[]): Promise<Map<string, number>> {
    await this.persistChain;
    if (!this.repository.isReady()) {
      await this.repository.init(this.context);
    }
    return this.repository.getEncounterCounts(plateNos);
  }

  /** 查询车辆历史档案与同行明细（先等待在途落库完成，保证读到最新数据） */
  async getVehicleHistory(plateNo: string): Promise<VehicleHistory> {
    await this.persistChain;
    if (!this.repository.isReady()) {
      await this.repository.init(this.context);
    }
    return this.repository.getVehicleHistory(plateNo);
  }

  async updateVehicleNote(plateNo: string, isFavorite: boolean, note: string): Promise<void> {
    await this.persistChain;
    if (!this.repository.isReady()) {
      await this.repository.init(this.context);
    }
    await this.repository.updateVehicleNote(plateNo, isFavorite, note);
  }

  /** 新同行会话抓拍 1 张低清缩略图（同步裁剪小图，异步编码落盘后回填路径并再次落库） */
  private captureSnapshot(
    record: EncounterRecord,
    box: BoundingBox,
    bgraPixels: Uint8Array,
    frameW: number,
    frameH: number
  ): void {
    const cropped = this.snapshotStore.crop(bgraPixels, frameW, frameH, box);
    if (!cropped) {
      return;
    }
    const sessionId = record.id;
    const tripId = record.tripId;
    const plateNo = record.plateNo;
    const firstSeenAt = record.firstSeenAt;
    this.persistChain = this.persistChain.then(async () => {
      const path = await this.snapshotStore.save(cropped, tripId, plateNo, firstSeenAt);
      if (path.length > 0) {
        this.companionTracker.setSnapshotPath(sessionId, path);
        this.lastPersistAt.set(sessionId, -PERSIST_MIN_INTERVAL_MS);
      }
    });
  }

  /** 一键清空全部本地历史（RDB 三表 + 缩略图目录），并重置当前会话列表 */
  async clearAllHistory(): Promise<void> {
    await this.persistChain;
    this.clearSessionEncounters();
    this.snapshotStore.clearAll();
    if (!this.repository.isReady()) {
      await this.repository.init(this.context);
    }
    await this.repository.clearAllHistory();
  }

  /** 串行异步落库（离线 RDB），失败仅记日志，不阻塞识别主流程 */
  private persistEncounter(record: EncounterRecord, category: VehicleCategory): void {
    const snapshot: EncounterRecord = {
      id: record.id,
      tripId: record.tripId,
      plateNo: record.plateNo,
      brandModel: record.brandModel,
      firstSeenAt: record.firstSeenAt,
      lastSeenAt: record.lastSeenAt,
      durationSec: record.durationSec,
      roadName: record.roadName,
      latitude: record.latitude,
      longitude: record.longitude,
      snapshotPath: record.snapshotPath
    };
    this.persistChain = this.persistChain.then(async () => {
      try {
        if (!this.repository.isReady()) {
          await this.repository.init(this.context);
        }
        await this.repository.upsertEncounter(snapshot, category);
      } catch (err) {
        hilog.warn(DOMAIN, TAG, 'RDB 落库失败: %{public}s', (err as Error).message);
      }
    });
  }

  private getSortedEncounters(): EncounterRecord[] {
    return this.companionTracker.getSnapshot();
  }

  private async readFrameBgraPixels(
    pixelMap: image.PixelMap,
    width: number,
    height: number
  ): Promise<Uint8Array | null> {
    if (width <= 0 || height <= 0) {
      return null;
    }
    try {
      const area: image.PositionArea = {
        pixels: new ArrayBuffer(width * height * 4),
        offset: 0,
        stride: width * 4,
        region: {
          x: 0,
          y: 0,
          size: { width: width, height: height }
        }
      };
      await pixelMap.readPixels(area);
      return new Uint8Array(area.pixels);
    } catch (_err) {
      return null;
    }
  }

  private async createPreviewFromBgra(
    bgraPixels: Uint8Array,
    width: number,
    height: number
  ): Promise<image.PixelMap | null> {
    if (width <= 0 || height <= 0) {
      return null;
    }
    try {
      const expectedBytes = width * height * 4;
      const previewBuffer =
        bgraPixels.byteOffset === 0 && bgraPixels.byteLength === expectedBytes &&
        bgraPixels.buffer.byteLength === expectedBytes
          ? bgraPixels.buffer
          : bgraPixels.buffer.slice(
              bgraPixels.byteOffset,
              bgraPixels.byteOffset + expectedBytes
            );
      return await image.createPixelMap(previewBuffer, {
        editable: false,
        srcPixelFormat: image.PixelMapFormat.BGRA_8888,
        pixelFormat: image.PixelMapFormat.BGRA_8888,
        size: { width: width, height: height }
      });
    } catch (_err) {
      return null;
    }
  }
}
