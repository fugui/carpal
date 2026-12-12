import { common } from '@kit.AbilityKit';
import { BusinessError } from '@kit.BasicServicesKit';
import { camera } from '@kit.CameraKit';
import { display } from '@kit.ArkUI';
import { image } from '@kit.ImageKit';
import { hilog } from '@kit.PerformanceAnalysisKit';
import {
  CameraConnectionPreference,
  CarPalError,
  CarPalErrorCode,
  VideoSourceType
} from '../models/CarPalTypes';
import { computeUprightRotationDeg } from '../utils/CameraOrientation';
import { clampValue } from '../utils/VisionGeometry';
import { FrameCallback, ICameraService } from './ServiceContracts';

const DOMAIN = 0x0001;
const TAG = 'CarPalCameraService';
const TARGET_ANALYSIS_WIDTH = 1920;
const TARGET_ANALYSIS_HEIGHT = 1080;
const MIN_SAMPLING_INTERVAL_MS = 200;

/**
 * 实时后置相机双流服务：
 * - PreviewOutput 1 绑定 XComponent 用于 30fps 流畅取景；
 * - PreviewOutput 2 绑定 ImageReceiver 获取 1280×720 NV21 分析流并带单并发背压保护。
 */
export class CameraService implements ICameraService {
  readonly sourceType: VideoSourceType = 'LIVE_CAMERA';

  private readonly context: common.UIAbilityContext;
  private previewSurfaceId: string = '';
  private connectionPreference: CameraConnectionPreference = 'BUILT_IN';
  private samplingIntervalMs: number = 500;

  private cameraManager: camera.CameraManager | undefined = undefined;
  private cameraInput: camera.CameraInput | undefined = undefined;
  private uiPreviewOutput: camera.PreviewOutput | undefined = undefined;
  private analysisPreviewOutput: camera.PreviewOutput | undefined = undefined;
  private videoSession: camera.VideoSession | undefined = undefined;
  private imageReceiver: image.ImageReceiver | undefined = undefined;

  private sensorOrientation: number = 90;
  private frameCallback: FrameCallback | undefined = undefined;
  private isRunning: boolean = false;
  private isFrameProcessing: boolean = false;
  private pendingFrames: Set<Promise<void>> = new Set<Promise<void>>();
  private lastProcessedTimeMs: number = 0;

  constructor(context: common.UIAbilityContext) {
    this.context = context;
  }

  async bindPreviewSurface(previewSurfaceId: string): Promise<void> {
    this.previewSurfaceId = previewSurfaceId;
  }

  async selectCameraDevice(connectionType?: CameraConnectionPreference): Promise<void> {
    this.connectionPreference = connectionType ?? 'BUILT_IN';
  }

  setSamplingInterval(intervalMs: number): void {
    this.samplingIntervalMs = Math.max(MIN_SAMPLING_INTERVAL_MS, Math.round(intervalMs));
  }

  async setZoomRatio(ratio: number): Promise<void> {
    if (!this.videoSession || !this.isRunning) {
      return;
    }
    try {
      const range = this.videoSession.getZoomRatioRange();
      if (range.length >= 2) {
        const clamped = clampValue(ratio, range[0], range[1]);
        this.videoSession.setZoomRatio(clamped);
        hilog.info(DOMAIN, TAG, '已设置相机变焦倍率: %{public}f', clamped);
      }
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '设置变焦失败 code=%{public}d msg=%{public}s', err.code, err.message);
    }
  }

  async start(onFrame: FrameCallback): Promise<void> {
    if (this.isRunning) {
      await this.stop();
    }
    if (!this.previewSurfaceId) {
      throw new CarPalError(
        CarPalErrorCode.ERR_CAMERA_SESSION_FAILED,
        '预览 SurfaceId 尚未就绪，无法启动相机'
      );
    }

    this.frameCallback = onFrame;
    this.isFrameProcessing = false;
    this.lastProcessedTimeMs = 0;

    try {
      const manager = camera.getCameraManager(this.context);
      this.cameraManager = manager;
      const devices = manager.getSupportedCameras();
      const selectedDevice = this.pickCameraDevice(devices);
      if (!selectedDevice) {
        throw new CarPalError(
          CarPalErrorCode.ERR_CAMERA_SESSION_FAILED,
          '未检测到可用的相机设备'
        );
      }

      this.sensorOrientation = selectedDevice.cameraOrientation;
      const capability = manager.getSupportedOutputCapability(
        selectedDevice,
        camera.SceneMode.NORMAL_VIDEO
      );
      const profile = this.pickBestPreviewProfile(capability.previewProfiles);
      if (!profile) {
        throw new CarPalError(
          CarPalErrorCode.ERR_CAMERA_SESSION_FAILED,
          '未找到匹配的相机 YUV 预览输出规格'
        );
      }

      // 创建 ImageReceiver 接收端分析流
      const receiverSize: image.Size = {
        width: profile.size.width,
        height: profile.size.height
      };
      const receiver = image.createImageReceiver(receiverSize, image.ImageFormat.JPEG, 4);
      this.imageReceiver = receiver;
      const receiverSurfaceId = await receiver.getReceivingSurfaceId();
      this.registerImageArrival(receiver);

      // 打开相机输入并创建双路 PreviewOutput
      const input = manager.createCameraInput(selectedDevice);
      this.cameraInput = input;
      await input.open();

      const uiPreview = manager.createPreviewOutput(profile, this.previewSurfaceId);
      this.uiPreviewOutput = uiPreview;
      const analysisPreview = manager.createPreviewOutput(profile, receiverSurfaceId);
      this.analysisPreviewOutput = analysisPreview;

      const session = manager.createSession(camera.SceneMode.NORMAL_VIDEO) as camera.VideoSession;
      this.videoSession = session;
      session.beginConfig();
      session.addInput(input);
      session.addOutput(uiPreview);
      session.addOutput(analysisPreview);
      await session.commitConfig();
      await session.start();

      this.isRunning = true;
      hilog.info(
        DOMAIN,
        TAG,
        '相机双流已启动: %{public}dx%{public}d',
        profile.size.width,
        profile.size.height
      );
    } catch (error) {
      await this.stop();
      if (error instanceof CarPalError) {
        throw error;
      }
      const err = error as BusinessError;
      throw new CarPalError(
        CarPalErrorCode.ERR_CAMERA_SESSION_FAILED,
        `相机会话启动失败 (${err.code}): ${err.message}`
      );
    }
  }

  async stop(): Promise<void> {
    const wasRunning = this.isRunning;
    this.isRunning = false;
    this.frameCallback = undefined;

    const receiver = this.imageReceiver;
    this.imageReceiver = undefined;
    if (receiver) {
      try {
        receiver.off('imageArrival');
      } catch (_ignore) {
        // 忽略注销监听时的状态异常
      }
    }

    if (this.videoSession) {
      try {
        await this.videoSession.stop();
      } catch (_ignore) {
        // 忽略停止异常
      }
      try {
        await this.videoSession.release();
      } catch (_ignore) {
        // 忽略释放异常
      }
      this.videoSession = undefined;
    }

    if (this.uiPreviewOutput) {
      try {
        await this.uiPreviewOutput.release();
      } catch (_ignore) {
        // 忽略释放异常
      }
      this.uiPreviewOutput = undefined;
    }

    if (this.analysisPreviewOutput) {
      try {
        await this.analysisPreviewOutput.release();
      } catch (_ignore) {
        // 忽略释放异常
      }
      this.analysisPreviewOutput = undefined;
    }

    // 停止生产帧后，等待读图、转换和识别回调归还资源，再销毁接收器。
    await Promise.all(Array.from(this.pendingFrames));
    if (receiver) {
      try {
        await receiver.release();
      } catch (_ignore) {
        // 忽略释放异常
      }
    }

    if (this.cameraInput) {
      try {
        await this.cameraInput.close();
      } catch (_ignore) {
        // 忽略关闭异常
      }
      this.cameraInput = undefined;
    }

    this.isFrameProcessing = false;
    if (wasRunning) {
      hilog.info(DOMAIN, TAG, '相机双流已停止');
    }
  }

  private pickCameraDevice(devices: camera.CameraDevice[]): camera.CameraDevice | undefined {
    if (!devices || devices.length === 0) {
      return undefined;
    }

    if (this.connectionPreference === 'USB_PLUGIN') {
      for (let i = 0; i < devices.length; i++) {
        if (devices[i].connectionType === camera.ConnectionType.CAMERA_CONNECTION_USB_PLUGIN) {
          return devices[i];
        }
      }
    }

    for (let i = 0; i < devices.length; i++) {
      if (devices[i].cameraPosition === camera.CameraPosition.CAMERA_POSITION_BACK) {
        return devices[i];
      }
    }
    return devices[0];
  }

  private pickBestPreviewProfile(profiles: camera.Profile[]): camera.Profile | undefined {
    if (!profiles || profiles.length === 0) {
      return undefined;
    }

    const yuvProfiles: camera.Profile[] = [];
    for (let i = 0; i < profiles.length; i++) {
      if (profiles[i].format === camera.CameraFormat.CAMERA_FORMAT_YUV_420_SP) {
        yuvProfiles.push(profiles[i]);
      }
    }

    const candidates = yuvProfiles.length > 0 ? yuvProfiles : profiles;
    let bestProfile = candidates[0];
    let bestScore = Number.MAX_SAFE_INTEGER;

    for (let i = 0; i < candidates.length; i++) {
      const p = candidates[i];
      const dw = Math.abs(p.size.width - TARGET_ANALYSIS_WIDTH);
      const dh = Math.abs(p.size.height - TARGET_ANALYSIS_HEIGHT);
      const ratioPenalty = Math.abs(p.size.width / Math.max(1, p.size.height) - 16 / 9) * 1000;
      const score = dw + dh + ratioPenalty;
      if (score < bestScore) {
        bestScore = score;
        bestProfile = p;
      }
    }
    return bestProfile;
  }

  private registerImageArrival(receiver: image.ImageReceiver): void {
    receiver.on('imageArrival', () => {
      if (receiver !== this.imageReceiver) {
        return;
      }
      const task = this.handleImageArrival(receiver).catch((err: Error) => {
        hilog.warn(DOMAIN, TAG, '相机帧处理异常: %{public}s', err.message);
      });
      this.pendingFrames.add(task);
      task.then(() => {
        this.pendingFrames.delete(task);
      });
    });
  }

  private async handleImageArrival(receiver: image.ImageReceiver): Promise<void> {
    let img: image.Image | undefined = undefined;
    try {
      img = await receiver.readNextImage();
    } catch (_err) {
      return;
    }
    if (!img) {
      return;
    }

    const now = Date.now();
    const shouldDrop =
      !this.isRunning ||
      !this.frameCallback ||
      this.isFrameProcessing ||
      now - this.lastProcessedTimeMs < this.samplingIntervalMs;

    if (shouldDrop) {
      await this.safeReleaseImage(img);
      return;
    }

    this.isFrameProcessing = true;
    if (this.lastProcessedTimeMs === 0) {
      hilog.info(DOMAIN, TAG, '收到相机首帧');
    }
    this.lastProcessedTimeMs = now;
    let pixelMap: image.PixelMap | undefined = undefined;

    try {
      const imgSize = img.size;
      const component = await img.getComponent(image.ComponentType.JPEG);
      if (component && component.byteBuffer) {
        const stridePixels =
          component.rowStride > imgSize.width ? component.rowStride : imgSize.width;
        const initOptions: image.InitializationOptions = {
          size: { width: stridePixels, height: imgSize.height },
          srcPixelFormat: image.PixelMapFormat.NV21,
          pixelFormat: image.PixelMapFormat.BGRA_8888,
          editable: true
        };
        pixelMap = await image.createPixelMap(component.byteBuffer, initOptions);
        if (stridePixels > imgSize.width) {
          pixelMap.cropSync({
            x: 0,
            y: 0,
            size: { width: imgSize.width, height: imgSize.height }
          });
        }
        // 相机分析帧始终为传感器方向（横向）；按屏幕旋转转为正向，保证检测/OCR/叠框与预览同向
        const uprightDeg = computeUprightRotationDeg(
          this.sensorOrientation,
          display.getDefaultDisplaySync().rotation
        );
        if (uprightDeg !== 0) {
          await pixelMap.rotate(uprightDeg);
        }
      }
    } catch (error) {
      const err = error as BusinessError;
      hilog.warn(DOMAIN, TAG, '转换相机帧失败 code=%{public}d msg=%{public}s', err.code, err.message);
    } finally {
      // 必须立即释放底层 Image 归还 Surface 缓冲区，避免堵塞相机预览流
      await this.safeReleaseImage(img);
    }

    if (pixelMap && this.frameCallback && this.isRunning) {
      try {
        await this.frameCallback(pixelMap, now);
      } catch (error) {
        const err = error as BusinessError;
        hilog.error(DOMAIN, TAG, '视觉回调执行异常 code=%{public}d msg=%{public}s', err.code, err.message);
      } finally {
        await this.safeReleasePixelMap(pixelMap);
      }
    } else if (pixelMap) {
      await this.safeReleasePixelMap(pixelMap);
    }

    this.isFrameProcessing = false;
  }

  private async safeReleaseImage(img: image.Image): Promise<void> {
    try {
      await img.release();
    } catch (_ignore) {
      // 忽略释放异常
    }
  }

  private async safeReleasePixelMap(pixelMap: image.PixelMap): Promise<void> {
    try {
      await pixelMap.release();
    } catch (_ignore) {
      // 忽略释放异常
    }
  }
}
