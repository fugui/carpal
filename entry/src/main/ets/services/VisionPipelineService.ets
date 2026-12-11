import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  DetectionResult,
  EncounterRecord,
  VideoMetadataInfo,
  VideoPlaybackMode,
  VideoSourceType
} from '../models/CarPalTypes';
import { computeTailCropBox, selectTopKCandidates } from '../utils/VisionGeometry';
import { CameraService } from './CameraService';
import { OcrEngine } from './OcrEngine';
import { PipelineFrameResult, VideoProgressCallback } from './ServiceContracts';
import { VehicleDetector } from './VehicleDetector';
import { VideoFileFrameSource } from './VideoFileFrameSource';

const DOMAIN = 0x0001;
const TAG = 'CarPalVisionPipeline';
const DEFAULT_MODEL_PATH = 'models/yolov8n.ms';
const MAX_OCR_VEHICLES_PER_FRAME = 3;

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

  private encounterMap: Map<string, EncounterRecord> = new Map<string, EncounterRecord>();
  private nextEncounterId: number = 1;
  private activeTripId: string = `trip_${Date.now()}`;

  private resultListener: PipelineResultListener | undefined = undefined;
  private previewPixelMapListener: PreviewPixelMapListener | undefined = undefined;

  constructor(context: common.UIAbilityContext) {
    this.context = context;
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
    // 1. 初始化车辆检测模型（若 rawfile 尚未放置 .ms 模型，不阻塞预览与录像调试）
    try {
      await this.detector.init(DEFAULT_MODEL_PATH);
      this.modelStatusMessage = `检测已就绪 (${this.detector.getBackendLabel()})`;
    } catch (error) {
      const err = error as Error;
      this.modelStatusMessage = `未加载 ${DEFAULT_MODEL_PATH}，当前仅预览 (${err.message})`;
      hilog.warn(DOMAIN, TAG, '%{public}s', this.modelStatusMessage);
    }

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

  async bindCameraPreview(surfaceId: string): Promise<void> {
    await this.cameraService.bindPreviewSurface(surfaceId);
  }

  async startCamera(): Promise<void> {
    await this.stopActiveSource();
    this.activeSourceType = 'LIVE_CAMERA';
    this.activeTripId = `cam_${Date.now()}`;
    await this.cameraService.start(async (pixelMap: image.PixelMap, timestamp: number) => {
      await this.processFrame(pixelMap, timestamp, 'LIVE_CAMERA');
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
    this.activeSourceType = 'VIDEO_FILE';
    const baseEpoch = Date.now();
    this.activeTripId = `vid_${baseEpoch}`;
    this.videoSource.setSamplingInterval(mode === 'FAST_SCAN' ? 500 : 1000);
    const meta = await this.videoSource.open(uri, mode, baseEpoch);
    await this.videoSource.start(async (pixelMap: image.PixelMap, timestamp: number) => {
      await this.processFrame(pixelMap, timestamp, 'VIDEO_FILE');
    });
    return meta;
  }

  setVideoPlaybackMode(mode: VideoPlaybackMode): void {
    this.videoSource.setMode(mode);
    this.videoSource.setSamplingInterval(mode === 'FAST_SCAN' ? 500 : 1000);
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

  async stopActiveSource(): Promise<void> {
    await this.cameraService.stop();
    await this.videoSource.stop();
  }

  clearSessionEncounters(): void {
    this.encounterMap.clear();
  }

  async release(): Promise<void> {
    await this.stopActiveSource();
    await this.detector.release();
    await this.ocrEngine.release();
  }

  private async processFrame(
    pixelMap: image.PixelMap,
    timestamp: number,
    sourceType: VideoSourceType
  ): Promise<void> {
    const startMs = Date.now();
    const imgInfo = await pixelMap.getImageInfo();
    const frameW = imgInfo.size.width;
    const frameH = imgInfo.size.height;

    // 本地录像模式下额外克隆一份展示用 PixelMap 给 UI（由 UI 接管并释放旧帧）
    if (sourceType === 'VIDEO_FILE' && this.previewPixelMapListener) {
      const previewCopy = await this.clonePixelMapForPreview(pixelMap, frameW, frameH);
      if (previewCopy) {
        this.previewPixelMapListener(previewCopy);
      }
    }

    let detections: DetectionResult[] = [];
    let frameStatusMessage = this.modelStatusMessage;
    if (this.detector.isReady()) {
      try {
        detections = await this.detector.detect(pixelMap);
        this.modelStatusMessage = `检测已就绪 (${this.detector.getBackendLabel()})`;
        frameStatusMessage = this.detector.getLastDiagnosticSummary();
      } catch (error) {
        const err = error as BusinessError;
        frameStatusMessage = `推理异常(${this.detector.getBackendLabel()}): ${err.message}`;
        hilog.warn(DOMAIN, TAG, '模型推理异常 code=%{public}d msg=%{public}s', err.code, err.message);
      }
    }

    if (detections.length > 0) {
      if (!this.ocrAvailable) {
        frameStatusMessage = `${frameStatusMessage} | OCR未就绪(${this.ocrInitError})`;
      } else {
        const topCandidates = selectTopKCandidates(
          detections,
          frameW,
          frameH,
          MAX_OCR_VEHICLES_PER_FRAME
        );
        let firstMatchedPlate = '';
        let firstRawOcrSnippet = '';
        let lastCropInfo = '';
        for (let i = 0; i < topCandidates.length; i++) {
          const cropInfo = await this.enrichDetectionWithOcr(
            pixelMap,
            topCandidates[i],
            frameW,
            frameH
          );
          if (cropInfo) {
            lastCropInfo = cropInfo;
          }
          const plateInfo = topCandidates[i].plateInfo;
          if (!firstMatchedPlate && plateInfo) {
            firstMatchedPlate = plateInfo.plateNo;
          } else if (!firstRawOcrSnippet && topCandidates[i].rawOcrTexts.length > 0) {
            firstRawOcrSnippet = topCandidates[i].rawOcrTexts.join(' ').slice(0, 24);
          }
        }
        const ocrErr = this.ocrEngine.getLastError();
        if (firstMatchedPlate) {
          frameStatusMessage = `${frameStatusMessage} | 车牌:${firstMatchedPlate}`;
        } else if (firstRawOcrSnippet) {
          frameStatusMessage = `${frameStatusMessage} | OCR:[${firstRawOcrSnippet}]`;
        } else if (ocrErr) {
          frameStatusMessage = `${frameStatusMessage} | OCR错:${ocrErr}`;
        } else if (lastCropInfo) {
          frameStatusMessage = `${frameStatusMessage} | OCR:空(${lastCropInfo})`;
        }
      }
    }

    this.updateEncounterRecords(detections, timestamp, sourceType);
    const latencyMs = Date.now() - startMs;

    if (this.resultListener) {
      this.resultListener({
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

  private async enrichDetectionWithOcr(
    framePixelMap: image.PixelMap,
    target: DetectionResult,
    frameW: number,
    frameH: number
  ): Promise<string> {
    const cropBox = computeTailCropBox(target.boundingBox, frameW, frameH, 0.4, 24);
    if (!cropBox) {
      return '';
    }

    let cropInfo = `${Math.floor(cropBox.right) - Math.floor(cropBox.left)}x${
      Math.floor(cropBox.bottom) - Math.floor(cropBox.top)
    }`;
    let cropPixelMap: image.PixelMap | null = null;
    try {
      cropPixelMap = await this.ocrEngine.cropPixelMapSafely(framePixelMap, cropBox);
      if (!cropPixelMap) {
        return '';
      }
      const cropImgInfo = await cropPixelMap.getImageInfo();
      cropInfo = `${cropImgInfo.size.width}x${cropImgInfo.size.height}`;
      const lines = await this.ocrEngine.recognizeCrop(cropPixelMap);
      target.rawOcrTexts = lines;
      const meta = this.ocrEngine.extractVehicleMeta(lines);
      if (meta.plateInfo) {
        target.plateInfo = meta.plateInfo;
      }
      if (meta.brandModel) {
        target.brandModel = meta.brandModel;
      }
      return cropInfo;
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '车尾裁剪 OCR 异常 code=%{public}d msg=%{public}s', err.code, err.message);
      return cropInfo;
    } finally {
      if (cropPixelMap) {
        try {
          await cropPixelMap.release();
        } catch (_ignore) {
          // 忽略释放异常
        }
      }
    }
  }

  private updateEncounterRecords(
    detections: DetectionResult[],
    timestamp: number,
    sourceType: VideoSourceType
  ): void {
    const roadLabel = sourceType === 'VIDEO_FILE' ? '录像回放' : '实时相机识别';
    for (let i = 0; i < detections.length; i++) {
      const det = detections[i];
      if (!det.plateInfo) {
        continue;
      }
      const plateNo = det.plateInfo.plateNo;
      const existing = this.encounterMap.get(plateNo);
      if (existing) {
        existing.lastSeenAt = Math.max(existing.lastSeenAt, timestamp);
        existing.durationSec = Math.max(
          0,
          Math.floor((existing.lastSeenAt - existing.firstSeenAt) / 1000)
        );
        if (det.brandModel && det.brandModel.length > 0) {
          existing.brandModel = det.brandModel;
        }
      } else {
        const record: EncounterRecord = {
          id: this.nextEncounterId,
          tripId: this.activeTripId,
          plateNo: plateNo,
          brandModel: det.brandModel ?? '未知车型',
          firstSeenAt: timestamp,
          lastSeenAt: timestamp,
          durationSec: 0,
          roadName: roadLabel,
          latitude: 0,
          longitude: 0,
          snapshotPath: ''
        };
        this.nextEncounterId += 1;
        this.encounterMap.set(plateNo, record);
      }
    }
  }

  private getSortedEncounters(): EncounterRecord[] {
    const list: EncounterRecord[] = [];
    this.encounterMap.forEach((value: EncounterRecord) => {
      list.push(value);
    });
    list.sort((a: EncounterRecord, b: EncounterRecord) => b.lastSeenAt - a.lastSeenAt);
    return list;
  }

  private async clonePixelMapForPreview(
    source: image.PixelMap,
    width: number,
    height: number
  ): Promise<image.PixelMap | null> {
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
      await source.readPixels(area);
      return await image.createPixelMap(area.pixels, {
        editable: false,
        pixelFormat: image.PixelMapFormat.BGRA_8888,
        size: { width: width, height: height }
      });
    } catch (_err) {
      return null;
    }
  }
}
