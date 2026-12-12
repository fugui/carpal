import { image } from '@kit.ImageKit';
import {
  CameraConnectionPreference,
  DetectionResult,
  EncounterRecord,
  OcrVehicleMeta,
  VideoMetadataInfo,
  VideoPlaybackMode,
  VideoSourceType
} from '../models/CarPalTypes';

/** 视频帧输出回调（由帧源统一调度，调用方处理期间持有 PixelMap 所有权） */
export type FrameCallback = (pixelMap: image.PixelMap, timestamp: number) => Promise<void> | void;

/** 录像进度通知回调 */
export type VideoProgressCallback = (currentTimeMs: number, durationMs: number) => void;

/** 统一视频帧源契约 */
export interface IVideoFrameSource {
  readonly sourceType: VideoSourceType;
  start(onFrame: FrameCallback): Promise<void>;
  setSamplingInterval(intervalMs: number): void;
  stop(): Promise<void>;
}

/** 实时相机双流控制契约 */
export interface ICameraService extends IVideoFrameSource {
  bindPreviewSurface(previewSurfaceId: string): Promise<void>;
  setZoomRatio(ratio: number): Promise<void>;
  selectCameraDevice(connectionType?: CameraConnectionPreference): Promise<void>;
}

/** 本地录像回放与离线扫描帧源契约 */
export interface IVideoFileFrameSource extends IVideoFrameSource {
  open(
    uri: string,
    mode: VideoPlaybackMode,
    startEpochMs?: number
  ): Promise<VideoMetadataInfo>;
  seekTo(timeMs: number): Promise<void>;
  pause(): void;
  resume(): void;
  stepNextFrame(): void;
  onProgress(cb: VideoProgressCallback): void;
}

/** 端侧车辆/车牌检测契约 */
export interface IVehicleDetector {
  init(modelRawfilePath: string): Promise<void>;
  detect(pixelMap: image.PixelMap): Promise<DetectionResult[]>;
  isReady(): boolean;
  release(): Promise<void>;
}

/** 离线文本识别与字段解析契约 */
export interface IOcrEngine {
  init(): Promise<void>;
  recognizeCrop(cropPixelMap: image.PixelMap): Promise<string[]>;
  extractVehicleMeta(lines: string[]): OcrVehicleMeta;
  release(): Promise<void>;
}

/** 单帧视觉流水线输出快照 */
export interface PipelineFrameResult {
  vehicleCount: number;
  detections: DetectionResult[];
  frameWidth: number;
  frameHeight: number;
  latencyMs: number;
  timestamp: number;
  sourceType: VideoSourceType;
  encounters: EncounterRecord[];
  statusMessage: string;
}
