import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { fileIo as fs, picker } from '@kit.CoreFileKit';
import { image } from '@kit.ImageKit';
import { media } from '@kit.MediaKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  CarPalError,
  CarPalErrorCode,
  VideoMetadataInfo,
  VideoPlaybackMode,
  VideoSourceType
} from '../models/CarPalTypes';
import { clampValue } from '../utils/VisionGeometry';
import { FrameCallback, IVideoFileFrameSource, VideoProgressCallback } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalVideoSource';
const MAX_TARGET_WIDTH = 1920;
const MAX_TARGET_HEIGHT = 1080;
const MIN_SAMPLING_INTERVAL_MS = 200;

/**
 * 本地行车录像回放与极速离线扫描帧源：
 * - 基于 AVMetadataExtractor 获取时长与宽高，随后释放再移交 AVImageGenerator 抽帧；
 * - 严格按视频时间轴 `startEpochMs + currentTimeMs` 输出时间戳，保证倍速扫描时长统计准确。
 */
export class VideoFileFrameSource implements IVideoFileFrameSource {
  readonly sourceType: VideoSourceType = 'VIDEO_FILE';

  private fileHandle: fs.File | undefined = undefined;
  private imageGenerator: media.AVImageGenerator | undefined = undefined;
  private metadata: VideoMetadataInfo = { durationMs: 0, width: 1280, height: 720 };
  private targetWidth: number = 1280;
  private targetHeight: number = 720;

  private mode: VideoPlaybackMode = 'REALTIME_DEBUG';
  private startEpochMs: number = 0;
  private currentTimeMs: number = 0;
  private samplingIntervalMs: number = 1000;

  private isRunning: boolean = false;
  private thermalPaused: boolean = false;
  private isPaused: boolean = false;
  private pendingStepFrames: number = 0;
  private loopToken: number = 0;
  private progressCallback: VideoProgressCallback | undefined = undefined;

  /**
   * 调起系统文件选择器选取本地 MP4/MOV/MKV 行车录像文件。
   */
  static async pickLocalVideoUri(context: common.UIAbilityContext): Promise<string | null> {
    try {
      const documentPicker = new picker.DocumentViewPicker(context);
      const options = new picker.DocumentSelectOptions();
      options.maxSelectNumber = 1;
      options.fileSuffixFilters = ['.mp4', '.MP4', '.mov', '.MOV', '.mkv'];
      const uris = await documentPicker.select(options);
      if (uris && uris.length > 0) {
        return uris[0];
      }
      return null;
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '选择录像文件取消或失败 code=%{public}d msg=%{public}s', err.code, err.message);
      return null;
    }
  }

  async open(
    uri: string,
    mode: VideoPlaybackMode,
    startEpochMs?: number
  ): Promise<VideoMetadataInfo> {
    await this.stop();

    this.mode = mode;
    this.startEpochMs = startEpochMs ?? Date.now();
    this.currentTimeMs = 0;
    this.isPaused = false;
    this.pendingStepFrames = 0;

    let openedFile: fs.File | undefined = undefined;
    let extractor: media.AVMetadataExtractor | undefined = undefined;

    try {
      openedFile = fs.openSync(uri, fs.OpenMode.READ_ONLY);
      this.fileHandle = openedFile;

      // 1. 提取元数据后必须立即释放 extractor，禁止与 AVImageGenerator 并发共用同一 fd
      if (
        canIUse('SystemCapability.Multimedia.Media.Core') &&
        canIUse('SystemCapability.Multimedia.Media.AVMetadataExtractor')
      ) {
        extractor = await media.createAVMetadataExtractor();
        extractor.fdSrc = { fd: openedFile.fd };
        const rawMeta = await extractor.fetchMetadata();
        await extractor.release();
        extractor = undefined;

        const durationMs = Math.max(0, Number(rawMeta.duration ?? 0));
        const videoWidth = Math.max(64, Number(rawMeta.videoWidth ?? 1280));
        const videoHeight = Math.max(64, Number(rawMeta.videoHeight ?? 720));

        this.metadata = {
          durationMs: durationMs,
          width: videoWidth,
          height: videoHeight
        };
        this.computeScaledFrameSize(videoWidth, videoHeight);
      } else {
        throw new CarPalError(
          CarPalErrorCode.ERR_VIDEO_FILE_UNSUPPORTED,
          '当前设备不支持视频元数据解析能力'
        );
      }

      // 2. 创建 AVImageGenerator 供后续连续按时间戳抽帧
      if (
        canIUse('SystemCapability.Multimedia.Media.Core') &&
        canIUse('SystemCapability.Multimedia.Media.AVImageGenerator')
      ) {
        const generator = await media.createAVImageGenerator();
        generator.fdSrc = { fd: openedFile.fd };
        this.imageGenerator = generator;
      } else {
        throw new CarPalError(
          CarPalErrorCode.ERR_VIDEO_FILE_UNSUPPORTED,
          '当前设备不支持视频抽帧能力'
        );
      }

      hilog.info(
        DOMAIN,
        TAG,
        '打开录像成功 duration=%{public}dms size=%{public}dx%{public}d target=%{public}dx%{public}d',
        this.metadata.durationMs,
        this.metadata.width,
        this.metadata.height,
        this.targetWidth,
        this.targetHeight
      );
      return this.metadata;
    } catch (error) {
      if (extractor) {
        try {
          await extractor.release();
        } catch (_ignore) {
          // 忽略释放异常
        }
      }
      await this.stop();
      if (error instanceof CarPalError) {
        throw error;
      }
      const err = error as BusinessError;
      throw new CarPalError(
        CarPalErrorCode.ERR_VIDEO_FILE_UNSUPPORTED,
        `打开本地录像失败 (${err.code}): ${err.message}`
      );
    }
  }

  async start(onFrame: FrameCallback): Promise<void> {
    if (!this.imageGenerator) {
      throw new CarPalError(
        CarPalErrorCode.ERR_VIDEO_FILE_UNSUPPORTED,
        '尚未打开有效的录像文件，无法开始抽帧'
      );
    }

    this.isRunning = true;
    this.loopToken += 1;
    const activeToken = this.loopToken;
    this.runFrameLoop(activeToken, onFrame);
  }

  setSamplingInterval(intervalMs: number): void {
    this.samplingIntervalMs = Math.max(MIN_SAMPLING_INTERVAL_MS, Math.round(intervalMs));
  }

  async seekTo(timeMs: number): Promise<void> {
    this.currentTimeMs = clampValue(Math.round(timeMs), 0, Math.max(0, this.metadata.durationMs));
    if (this.progressCallback) {
      this.progressCallback(this.currentTimeMs, this.metadata.durationMs);
    }
  }

  setThermalPaused(paused: boolean): void {
    this.thermalPaused = paused;
  }

  pause(): void {
    this.isPaused = true;
  }

  resume(): void {
    this.isPaused = false;
  }

  stepNextFrame(): void {
    this.isPaused = true;
    this.pendingStepFrames += 1;
  }

  onProgress(cb: VideoProgressCallback): void {
    this.progressCallback = cb;
  }

  getMode(): VideoPlaybackMode {
    return this.mode;
  }

  setMode(mode: VideoPlaybackMode): void {
    this.mode = mode;
  }

  async stop(): Promise<void> {
    this.isRunning = false;
    this.isPaused = false;
    this.pendingStepFrames = 0;
    this.loopToken += 1;

    if (this.imageGenerator) {
      try {
        await this.imageGenerator.release();
      } catch (_ignore) {
        // 忽略释放异常
      }
      this.imageGenerator = undefined;
    }

    if (this.fileHandle) {
      try {
        fs.closeSync(this.fileHandle);
      } catch (_ignore) {
        // 忽略关闭异常
      }
      this.fileHandle = undefined;
    }
  }

  private computeScaledFrameSize(videoWidth: number, videoHeight: number): void {
    const scale = Math.min(
      1.0,
      MAX_TARGET_WIDTH / Math.max(1, videoWidth),
      MAX_TARGET_HEIGHT / Math.max(1, videoHeight)
    );
    const rawW = Math.max(64, Math.round(videoWidth * scale));
    const rawH = Math.max(64, Math.round(videoHeight * scale));
    // 对齐至偶数宽高，减少底层视频解码缩放兼容性问题
    this.targetWidth = rawW - (rawW % 2);
    this.targetHeight = rawH - (rawH % 2);
  }

  private async runFrameLoop(activeToken: number, onFrame: FrameCallback): Promise<void> {
    const duration = this.metadata.durationMs;
    while (this.isRunning && this.loopToken === activeToken && this.imageGenerator) {
      if (this.thermalPaused || (this.isPaused && this.pendingStepFrames <= 0)) {
        await this.sleep(80);
        continue;
      }

      if (this.pendingStepFrames > 0) {
        this.pendingStepFrames -= 1;
      }

      if (duration > 0 && this.currentTimeMs > duration) {
        break;
      }

      const frameStartMs = Date.now();
      const timeUs = Math.max(0, Math.floor(this.currentTimeMs * 1000));
      let framePixelMap: image.PixelMap | undefined = undefined;

      try {
        if (
          canIUse('SystemCapability.Multimedia.Media.Core') &&
          canIUse('SystemCapability.Multimedia.Media.AVImageGenerator')
        ) {
          framePixelMap = await this.imageGenerator.fetchFrameByTime(
            timeUs,
            media.AVImageQueryOptions.AV_IMAGE_QUERY_CLOSEST,
            {
              width: this.targetWidth,
              height: this.targetHeight
            }
          );
        }
      } catch (error) {
        const err = error as BusinessError;
        hilog.warn(
          DOMAIN,
          TAG,
          '提取录像帧失败 t=%{public}dms code=%{public}d msg=%{public}s',
          this.currentTimeMs,
          err.code,
          err.message
        );
      }

      if (!this.isRunning || this.loopToken !== activeToken) {
        if (framePixelMap) {
          await this.safeReleasePixelMap(framePixelMap);
        }
        break;
      }

      if (this.progressCallback) {
        this.progressCallback(this.currentTimeMs, duration);
      }

      if (framePixelMap) {
        try {
          // 视频时间轴时间戳：保证快进/高速扫描时同行时长统计准确
          const timelineTimestamp = this.startEpochMs + this.currentTimeMs;
          await onFrame(framePixelMap, timelineTimestamp);
        } catch (error) {
          const err = error as BusinessError;
          hilog.error(DOMAIN, TAG, '录像帧推理异常 code=%{public}d msg=%{public}s', err.code, err.message);
        } finally {
          await this.safeReleasePixelMap(framePixelMap);
        }
      }

      const nextTime = this.currentTimeMs + this.samplingIntervalMs;
      if (duration > 0 && nextTime > duration) {
        this.currentTimeMs = duration;
        if (this.progressCallback) {
          this.progressCallback(this.currentTimeMs, duration);
        }
        break;
      }
      this.currentTimeMs = nextTime;

      if (this.mode === 'REALTIME_DEBUG' && !this.isPaused) {
        const elapsed = Date.now() - frameStartMs;
        const remain = this.samplingIntervalMs - elapsed;
        if (remain > 10) {
          await this.sleep(remain);
        }
      } else {
        // FAST_SCAN 模式让出事件循环，保持 UI 响应流畅
        await this.sleep(4);
      }
    }

    if (this.loopToken === activeToken) {
      this.isRunning = false;
    }
  }

  private sleep(delayMs: number): Promise<void> {
    return new Promise<void>((resolve) => {
      setTimeout(() => {
        resolve();
      }, delayMs);
    });
  }

  private async safeReleasePixelMap(pixelMap: image.PixelMap): Promise<void> {
    try {
      await pixelMap.release();
    } catch (_ignore) {
      // 忽略释放异常
    }
  }
}
