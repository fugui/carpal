import { common } from '@kit.AbilityKit';
import { image } from '@kit.ImageKit';
import {
  BoundingBox,
  DetectionResult,
  EncounterRecord,
  VehicleCategory,
  VehicleProfile,
  PlateType,
  ThermalPolicyState,
  VideoPlaybackMode,
  VideoSourceType
} from '../models/CarPalTypes';
import { CameraLifecycle, cameraTarget } from '../utils/CameraLifecycle';
import { clampBoundingBox } from '../utils/VisionGeometry';
import { computePreviewFitRect, FitRect, placeLabel } from '../utils/CameraOrientation';
import { checkAndRequestPermissions } from '../services/PermissionHelper';
import { PipelineFrameResult } from '../services/ServiceContracts';
import { VideoFileFrameSource } from '../services/VideoFileFrameSource';
import { VisionPipelineService } from '../services/VisionPipelineService';

/**
 * CarPal 车伴主界面（M1 视觉闭环版）：
 * - 竖屏上下分栏 / 横屏左右分栏响应式车载深色 HUD；
 * - 支持真实 CameraKit XComponent 双流预览 + Canvas 检测叠框 + 1x/2x 变焦；
 * - 支持导入本地 MP4 录像回放（1x 调试预览 / 极速扫描 / 暂停步进）。
 */
@Entry
@Component
struct Index {
  @State private debugMode: boolean = false;
  @State private frameDiagnostic: string = '';
  @State private cameraAspect: number = 0;
  @State private isLandscape: boolean = false;
  @State private thermalState: ThermalPolicyState = ThermalPolicyState.NORMAL;
  @State private activeSourceType: VideoSourceType = 'LIVE_CAMERA';
  @State private videoMode: VideoPlaybackMode = 'REALTIME_DEBUG';
  @State private cameraGranted: boolean = false;
  @State private isRunning: boolean = false;
  @State private isVideoPaused: boolean = false;
  @State private zoomRatio: number = 1.0;

  @State private currentRoad: string = '等待相机或录像启动...';
  @State private statusBanner: string = '正在初始化端侧视觉引擎...';
  @State private latencyMs: number = 0;
  @State private detectedCount: number = 0;
  @State private backendLabel: string = '加载中';
  @State private videoCurrentMs: number = 0;
  @State private videoDurationMs: number = 0;
  @State private encounters: EncounterRecord[] = [];
  @State private historyCounts: Map<string, number> = new Map<string, number>();
  @State private snapshotEnabled: boolean = true;
  private lastCountKey: string = '';
  @State private showDetailSheet: boolean = false;
  @State private detailPlate: string = '';
  @State private detailProfile: VehicleProfile | null = null;
  @State private detailEncounters: EncounterRecord[] = [];
  @State private detailFavorite: boolean = false;
  @State private detailNote: string = '';
  @State private videoPreviewPixelMap: image.PixelMap | undefined = undefined;

  private xComponentController: XComponentController = new XComponentController();
  private canvasSettings: RenderingContextSettings = new RenderingContextSettings(true);
  private overlayContext: CanvasRenderingContext2D = new CanvasRenderingContext2D(this.canvasSettings);

  private pipeline: VisionPipelineService | undefined = undefined;
  private surfaceId: string = '';
  private pageVisible: boolean = false;
  private disposed: boolean = false;
  private cameraWanted: boolean = true;
  private cameraLife: CameraLifecycle = new CameraLifecycle(
    (id: string) => this.startLiveCamera(id),
    async () => {
      if (this.pipeline) {
        await this.pipeline.suspendCamera();
      }
    }
  );
  @State private previewAreaW: number = 0;
  @State private previewAreaH: number = 0;
  private canvasWidth: number = 0;
  private canvasHeight: number = 0;
  private latestDetections: DetectionResult[] = [];
  private latestFrameWidth: number = 1280;
  private latestFrameHeight: number = 720;

  private getAbilityContext(): common.UIAbilityContext | undefined {
    const hostContext = this.getUIContext().getHostContext();
    return hostContext ? (hostContext as common.UIAbilityContext) : undefined;
  }

  async aboutToAppear(): Promise<void> {
    const context = this.getAbilityContext();
    if (!context) {
      this.statusBanner = '应用上下文尚未就绪，无法初始化视觉引擎';
      return;
    }
    const permResult = await checkAndRequestPermissions(context);
    if (this.disposed) {
      return;
    }
    this.cameraGranted = permResult.cameraGranted;
    if (!permResult.cameraGranted) {
      this.statusBanner = '未授予相机权限：请开启相机权限，或使用“导入录像”离线调试';
    }

    const service = new VisionPipelineService(context);
    service.setOnResultListener((result: PipelineFrameResult) => {
      this.handlePipelineResult(result);
    });
    service.setOnPreviewPixelMapListener((preview: image.PixelMap) => {
      this.swapVideoPreviewPixelMap(preview);
    });
    service.setOnVideoProgressListener((currentMs: number, durationMs: number) => {
      this.videoCurrentMs = currentMs;
      this.videoDurationMs = durationMs;
    });

    await service.init();
    if (this.disposed) {
      await service.release();
      return;
    }
    this.pipeline = service;
    service.watchThermal((state: ThermalPolicyState) => {
      if (!this.disposed) {
        this.thermalState = state;
        if (state === ThermalPolicyState.HOT_SUSPENDED) {
          this.clearOverlay();
        }
      }
    });
    this.snapshotEnabled = service.isSnapshotEnabled();
    this.backendLabel = service.getDetectorBackendLabel();
    if (permResult.cameraGranted) {
      this.statusBanner = service.getModelStatusMessage();
      this.syncCamera();
    }
  }

  onPageHide(): void {
    this.pageVisible = false;
    this.syncCamera();
  }

  onPageShow(): void {
    this.pageVisible = true;
    this.syncCamera();
  }

  async aboutToDisappear(): Promise<void> {
    this.disposed = true;
    this.pageVisible = false;
    const service = this.pipeline;
    if (service) {
      this.syncCamera();
      await this.cameraLife.enqueue(() => service.release());
      this.pipeline = undefined;
    }
    this.releaseCurrentPreviewPixelMap();
  }

  private handlePipelineResult(result: PipelineFrameResult): void {
    if (this.disposed || result.sourceType !== this.activeSourceType ||
      this.thermalState === ThermalPolicyState.HOT_SUSPENDED ||
      (result.sourceType === 'LIVE_CAMERA' && !this.isRunning)) {
      return;
    }
    this.latestDetections = result.detections;
    this.detectedCount = result.vehicleCount;
    if (this.pipeline) {
      this.backendLabel = this.pipeline.getDetectorBackendLabel();
    }
    this.latestFrameWidth = result.frameWidth > 0 ? result.frameWidth : 1280;
    this.latestFrameHeight = result.frameHeight > 0 ? result.frameHeight : 720;
    this.latencyMs = result.latencyMs;
    this.encounters = result.encounters;
    this.refreshHistoryCounts(result.encounters);
    if (result.sourceType === 'LIVE_CAMERA') {
      this.cameraAspect = this.latestFrameWidth / this.latestFrameHeight;
    }
    this.frameDiagnostic = result.statusMessage;
    this.statusBanner = this.pipeline?.isDetectorReady() && !result.statusMessage.includes('异常') &&
      !result.statusMessage.includes('未就绪') ? '' : result.statusMessage;
    this.currentRoad = result.sourceType === 'VIDEO_FILE' ? '录像回放分析' : '后置相机实时识别';
    this.redrawDetectionOverlay();
  }

  /** 车牌集合变化时刷新历史同行次数，避免每帧查库 */
  private async refreshHistoryCounts(list: EncounterRecord[]): Promise<void> {
    if (!this.pipeline) {
      return;
    }
    const plates: string[] = [];
    for (let i = 0; i < list.length; i++) {
      if (plates.indexOf(list[i].plateNo) < 0) {
        plates.push(list[i].plateNo);
      }
    }
    const key = plates.slice().sort().join('|');
    if (key === this.lastCountKey) {
      return;
    }
    this.lastCountKey = key;
    try {
      this.historyCounts = await this.pipeline.getHistoryCounts(plates);
    } catch (_err) {
      // 历史次数仅为展示增强，失败时忽略
    }
  }

  private async openVehicleDetail(plateNo: string): Promise<void> {
    if (!this.pipeline) {
      return;
    }
    try {
      const history = await this.pipeline.getVehicleHistory(plateNo);
      this.detailPlate = plateNo;
      this.detailProfile = history.profile;
      this.detailEncounters = history.encounters;
      this.detailFavorite = history.profile ? history.profile.isFavorite : false;
      this.detailNote = history.profile ? history.profile.note : '';
      this.showDetailSheet = true;
    } catch (err) {
      this.statusBanner = `读取历史记录失败: ${(err as Error).message}`;
    }
  }

  private async saveVehicleDetail(): Promise<void> {
    if (!this.pipeline) {
      return;
    }
    try {
      await this.pipeline.updateVehicleNote(this.detailPlate, this.detailFavorite, this.detailNote);
    } catch (err) {
      this.statusBanner = `保存备注失败: ${(err as Error).message}`;
    }
  }

  private formatTime(ts: number): string {
    const d = new Date(ts);
    const pad = (n: number): string => (n < 10 ? `0${n}` : `${n}`);
    return `${d.getMonth() + 1}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
  }

  @Builder
  private vehicleDetailSheet() {
    Column({ space: 10 }) {
      Row() {
        Text(this.detailPlate)
          .fontSize(22)
          .fontWeight(FontWeight.Bold)
        Blank()
        Text('星标')
          .fontSize(13)
        Toggle({ type: ToggleType.Switch, isOn: this.detailFavorite })
          .onChange((isOn: boolean) => {
            this.detailFavorite = isOn;
          })
      }
      .width('100%')

      if (this.detailEncounters.length > 0 && this.detailEncounters[0].snapshotPath.length > 0) {
        Image(`file://${this.detailEncounters[0].snapshotPath}`)
          .width('100%')
          .height(140)
          .objectFit(ImageFit.Contain)
          .borderRadius(8)
      }

      Text(`历史同行 ${this.detailProfile ? this.detailProfile.encounterCount : 0} 次 · ` +
        `${this.detailProfile && this.detailProfile.brandModel.length > 0 ? this.detailProfile.brandModel : '未知车型'}`)
        .fontSize(13)
        .width('100%')

      TextInput({ text: this.detailNote, placeholder: '备注（仅保存在本机）' })
        .maxLength(60)
        .onChange((value: string) => {
          this.detailNote = value;
        })
      Button('保存')
        .width('100%')
        .onClick(() => {
          this.saveVehicleDetail();
        })

      List({ space: 6 }) {
        ForEach(this.detailEncounters, (e: EncounterRecord) => {
          ListItem() {
            Row() {
              Text(this.formatTime(e.firstSeenAt)).fontSize(13)
              Blank()
              Text(`${e.roadName} · ${e.durationSec}s`).fontSize(12)
            }
            .width('100%')
            .padding(8)
          }
        }, (e: EncounterRecord) => `${e.id}_${e.firstSeenAt}`)
      }
      .layoutWeight(1)
    }
    .padding(16)
    .height('100%')
  }

  private async toggleDetectorBackend(): Promise<void> {
    if (!this.pipeline) {
      return;
    }
    this.backendLabel = await this.pipeline.toggleDetectorBackend();
    this.statusBanner = this.pipeline.getModelStatusMessage();
  }

  private swapVideoPreviewPixelMap(nextPixelMap: image.PixelMap): void {
    const previous = this.videoPreviewPixelMap;
    this.videoPreviewPixelMap = nextPixelMap;
    if (previous) {
      // 延迟释放上一帧展示图，防止 Image 组件尚未完成切帧渲染时释放底层缓冲
      setTimeout(() => {
        previous.release().catch(() => {
          // 忽略释放异常
        });
      }, 60);
    }
  }

  private releaseCurrentPreviewPixelMap(): void {
    if (this.videoPreviewPixelMap) {
      const target = this.videoPreviewPixelMap;
      this.videoPreviewPixelMap = undefined;
      target.release().catch(() => {
        // 忽略释放异常
      });
    }
  }

  private desiredSurface(): string {
    return cameraTarget(this.pageVisible && !this.disposed, this.cameraWanted,
      this.cameraGranted, this.activeSourceType, this.surfaceId);
  }

  private syncCamera(): void {
    if (!this.pipeline) {
      return;
    }
    const target = this.desiredSurface();
    if (!target && !this.disposed && this.activeSourceType === 'LIVE_CAMERA') {
      this.isRunning = false;
      this.clearOverlay();
    }
    this.cameraLife.update(target).catch((err: Error) => {
      if (target && target === this.desiredSurface()) {
        this.isRunning = false;
        this.statusBanner = `相机启动失败，请点击实时相机重试: ${err.message}`;
      }
    });
  }

  private async startLiveCamera(surfaceId: string): Promise<void> {
    const service = this.pipeline;
    if (!service) {
      return;
    }
    await service.bindCameraPreview(surfaceId);
    await service.startCamera();
    await service.setCameraZoom(this.zoomRatio);
    if (surfaceId === this.desiredSurface()) {
      this.isRunning = true;
      this.currentRoad = '后置相机实时识别';
      this.statusBanner = service.getModelStatusMessage();
    }
  }

  private async toggleLiveCamera(): Promise<void> {
    if (!this.pipeline || this.disposed) {
      return;
    }
    if (this.activeSourceType === 'LIVE_CAMERA' && this.isRunning) {
      this.cameraWanted = false;
      this.syncCamera();
      this.currentRoad = '已暂停';
      this.statusBanner = '';
      return;
    }
    if (!this.cameraGranted) {
      const context = this.getAbilityContext();
      if (!context) {
        this.statusBanner = '应用上下文尚未就绪，无法申请相机权限';
        return;
      }
      const perm = await checkAndRequestPermissions(context);
      this.cameraGranted = perm.cameraGranted;
      if (!perm.cameraGranted) {
        this.statusBanner = '请在系统设置中授予 CarPal 相机权限';
        return;
      }
    }
    this.cameraWanted = true;
    this.activeSourceType = 'LIVE_CAMERA';
    this.clearOverlay();
    this.releaseCurrentPreviewPixelMap();
    this.syncCamera();
  }

  private async switchZoom(targetZoom: number): Promise<void> {
    this.zoomRatio = targetZoom;
    if (this.pipeline && this.activeSourceType === 'LIVE_CAMERA' && this.isRunning) {
      await this.pipeline.setCameraZoom(targetZoom);
    }
  }

  private async importAndPlayVideo(): Promise<void> {
    if (!this.pipeline) {
      return;
    }
    const context = this.getAbilityContext();
    if (!context) {
      this.statusBanner = '应用上下文尚未就绪，无法打开文件选择器';
      return;
    }
    const uri = await VideoFileFrameSource.pickLocalVideoUri(context);
    const service = this.pipeline;
    if (!uri || !service || this.disposed) {
      return;
    }
    this.activeSourceType = 'VIDEO_FILE';
    this.surfaceId = '';
    this.syncCamera();
    this.isRunning = false;
    this.isVideoPaused = false;
    this.clearOverlay();

    await this.cameraLife.enqueue(async () => {
      if (this.disposed || this.activeSourceType !== 'VIDEO_FILE') {
        return;
      }
      try {
        const meta = await service.openAndStartVideo(uri, this.videoMode);
        if (this.disposed || this.activeSourceType !== 'VIDEO_FILE') {
          return;
        }
        this.videoDurationMs = meta.durationMs;
        this.videoCurrentMs = 0;
        this.isRunning = true;
        this.currentRoad = '录像回放分析';
        this.statusBanner = service.getModelStatusMessage();
      } catch (error) {
        this.statusBanner = `录像打开失败: ${(error as Error).message}`;
      }
    });
  }

  private toggleVideoPause(): void {
    if (!this.pipeline || this.activeSourceType !== 'VIDEO_FILE') {
      return;
    }
    if (this.isVideoPaused) {
      this.pipeline.resumeVideo();
      this.isVideoPaused = false;
    } else {
      this.pipeline.pauseVideo();
      this.isVideoPaused = true;
    }
  }

  private stepVideoFrame(): void {
    if (!this.pipeline || this.activeSourceType !== 'VIDEO_FILE') {
      return;
    }
    this.isVideoPaused = true;
    this.pipeline.stepVideoFrame();
  }

  private toggleVideoMode(): void {
    const nextMode: VideoPlaybackMode =
      this.videoMode === 'REALTIME_DEBUG' ? 'FAST_SCAN' : 'REALTIME_DEBUG';
    this.videoMode = nextMode;
    if (this.pipeline && this.activeSourceType === 'VIDEO_FILE') {
      this.pipeline.setVideoPlaybackMode(nextMode);
    }
  }

  private formatDuration(ms: number): string {
    const totalSec = Math.max(0, Math.floor(ms / 1000));
    const min = Math.floor(totalSec / 60);
    const sec = totalSec % 60;
    const minStr = min < 10 ? `0${min}` : `${min}`;
    const secStr = sec < 10 ? `0${sec}` : `${sec}`;
    return `${minStr}:${secStr}`;
  }

  /** 实时预览按旋转后的分析帧宽高比（竖屏 9:16 / 横屏 16:9）居中等比适配，避免拉伸压缩 */
  private previewFitRect(): FitRect {
    const aspect = this.cameraAspect || (this.isLandscape ? 16 / 9 : 9 / 16);
    const rect = computePreviewFitRect(this.previewAreaW, this.previewAreaH, aspect);
    // 容器尺寸未就绪时退回铺满，保证 XComponent 能创建 Surface
    if (rect.width <= 0 || rect.height <= 0) {
      return { x: 0, y: 0, width: 1, height: 1 };
    }
    return rect;
  }

  private clearOverlay(): void {
    this.latestDetections = [];
    this.detectedCount = 0;
    this.frameDiagnostic = '';
    this.redrawDetectionOverlay();
  }

  private redrawDetectionOverlay(): void {
    if (this.canvasWidth <= 0 || this.canvasHeight <= 0) {
      return;
    }
    const ctx = this.overlayContext;
    ctx.clearRect(0, 0, this.canvasWidth, this.canvasHeight);
    if (this.latestDetections.length === 0) {
      return;
    }
    const fit = computePreviewFitRect(this.canvasWidth, this.canvasHeight,
      this.latestFrameWidth / this.latestFrameHeight);
    const scale = fit.width / this.latestFrameWidth;
    const bounds: BoundingBox = {
      left: fit.x + 2, right: fit.x + fit.width - 2,
      top: Math.max(fit.y, this.debugMode ? 76 : 42), bottom: Math.min(fit.y + fit.height, this.canvasHeight - 44)
    };
    const project = (box: BoundingBox): BoundingBox => {
      const b = clampBoundingBox(box, this.latestFrameWidth, this.latestFrameHeight);
      return {
        left: fit.x + b.left * scale, top: fit.y + b.top * scale,
        right: fit.x + b.right * scale, bottom: fit.y + b.bottom * scale
      };
    };
    const ordered = this.latestDetections.slice().sort((a: DetectionResult, b: DetectionResult) =>
      (b.plateInfo ? 1 : 0) - (a.plateInfo ? 1 : 0));
    const occupied: BoundingBox[] = [];
    for (const det of ordered) {
      const rect = project(det.boundingBox);
      occupied.push(rect);
      ctx.strokeStyle = det.plateInfo?.plateType === PlateType.NEW_ENERGY ? '#22C55E' :
        (det.plateInfo ? '#5097FF' : 'rgba(90, 162, 255, 0.65)');
      ctx.lineWidth = det.plateInfo ? 1.5 : 1;
      ctx.strokeRect(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top);
      if (det.plateBox) {
        const plate = project(det.plateBox);
        occupied.push(plate);
        if (this.debugMode) {
          ctx.strokeStyle = '#F59E0B';
          ctx.lineWidth = 1;
          ctx.strokeRect(plate.left, plate.top, plate.right - plate.left, plate.bottom - plate.top);
        }
      }
    }
    ctx.font = '12vp sans-serif';
    for (const det of ordered) {
      if (!det.plateInfo && !this.debugMode) {
        continue;
      }
      const tag = det.category === VehicleCategory.LICENSE_PLATE ? '车牌' : det.category;
      const label = det.plateInfo?.plateNo ?? `#${det.trackId} ${tag} ${Math.round(det.confidence * 100)}%`;
      const slot = placeLabel(project(det.boundingBox), Math.ceil(ctx.measureText(label).width) + 10,
        bounds, occupied);
      if (slot) {
        occupied.push(slot);
        ctx.fillStyle = 'rgba(11, 13, 16, 0.82)';
        ctx.fillRect(slot.left, slot.top, slot.right - slot.left, slot.bottom - slot.top);
        ctx.fillStyle = '#F2F4F8';
        ctx.fillText(label, slot.left + 5, slot.top + 13);
      }
    }
  }

  build() {
    Flex({
      direction: this.isLandscape ? FlexDirection.Row : FlexDirection.Column
    }) {
      // 上/左侧：实时相机预览或录像回放画布 + 检测叠框 + 悬浮控制栏
      Stack({ alignContent: Alignment.TopStart }) {
        if (this.activeSourceType === 'LIVE_CAMERA') {
          XComponent({
            id: 'carpal_camera_preview',
            type: XComponentType.SURFACE,
            controller: this.xComponentController
          })
            .width(this.previewFitRect().width)
            .height(this.previewFitRect().height)
            .position({ x: this.previewFitRect().x, y: this.previewFitRect().y })
            .onLoad(() => {
              this.surfaceId = this.xComponentController.getXComponentSurfaceId();
              this.syncCamera();
            })
            .onDestroy(() => {
              this.surfaceId = '';
              this.syncCamera();
            })
        } else {
          if (this.videoPreviewPixelMap) {
            Image(this.videoPreviewPixelMap)
              .width('100%')
              .height('100%')
              .objectFit(ImageFit.Contain)
              .backgroundColor($r('app.color.hud_surface'))
          } else {
            Column() {
              Text('录像帧等待加载中...')
                .fontSize(14)
                .fontColor($r('app.color.hud_text_secondary'))
            }
            .width('100%')
            .height('100%')
            .justifyContent(FlexAlign.Center)
            .backgroundColor($r('app.color.hud_surface'))
          }
        }

        // 透明检测框叠加层
        Canvas(this.overlayContext)
          .width('100%')
          .height('100%')
          .hitTestBehavior(HitTestMode.None)
          .onReady(() => {
            this.redrawDetectionOverlay();
          })
          .onAreaChange((_oldArea: Area, newArea: Area) => {
            this.canvasWidth = Number(newArea.width);
            this.canvasHeight = Number(newArea.height);
            this.redrawDetectionOverlay();
          })

        // 顶部状态胶囊
        Flex({ wrap: FlexWrap.Wrap }) {
          Button(this.debugMode ? '日常' : '调试')
            .fontSize(11)
            .height(24)
            .backgroundColor('#CC1E3A5F')
            .margin({ right: 6, bottom: 4 })
            .onClick(() => {
              this.debugMode = !this.debugMode;
              this.redrawDetectionOverlay();
            })
          if (this.debugMode || this.thermalState !== ThermalPolicyState.NORMAL) {
            Text(this.thermalState === ThermalPolicyState.NORMAL ? '温控正常' :
              (this.thermalState === ThermalPolicyState.HOT_SUSPENDED ? '高温暂停识别' : '温热降频'))
              .fontSize(11)
              .fontColor($r('app.color.hud_text_primary'))
              .padding({ left: 8, right: 8, top: 4, bottom: 4 })
              .margin({ right: 6, bottom: 4 })
              .backgroundColor('#AA0B0D10')
              .borderRadius(6)
          }
          if (this.debugMode) {
            Text(`耗时: ${this.latencyMs}ms`)
              .fontSize(11)
              .fontColor($r('app.color.hud_accent'))
              .padding({ left: 8, right: 8, top: 4, bottom: 4 })
              .margin({ right: 6, bottom: 4 })
              .backgroundColor('#AA0B0D10')
              .borderRadius(6)

            Text(`引擎: ${this.backendLabel}`)
              .fontSize(11)
              .fontColor($r('app.color.hud_text_primary'))
              .padding({ left: 8, right: 8, top: 4, bottom: 4 })
              .margin({ right: 6, bottom: 4 })
              .backgroundColor('#CC1E3A5F')
              .borderRadius(6)
              .onClick(() => {
                this.toggleDetectorBackend();
              })
          }
          Text(`车辆: ${this.detectedCount}`)
            .fontSize(11)
            .fontColor(this.detectedCount > 0 ? '#22C55E' : $r('app.color.hud_text_secondary'))
            .padding({ left: 8, right: 8, top: 4, bottom: 4 })
            .margin({ right: 6, bottom: 4 })
            .backgroundColor('#AA0B0D10')
            .borderRadius(6)

          if (this.activeSourceType === 'VIDEO_FILE') {
            Text(
              `${this.formatDuration(this.videoCurrentMs)} / ${this.formatDuration(this.videoDurationMs)}`
            )
              .fontSize(11)
              .fontColor($r('app.color.hud_text_primary'))
              .padding({ left: 8, right: 8, top: 4, bottom: 4 })
              .margin({ right: 6, bottom: 4 })
              .backgroundColor('#AA0B0D10')
              .borderRadius(6)
          }
        }
        .padding(10)
        .hitTestBehavior(HitTestMode.Transparent)

        // 底部悬浮控制条
        Column() {
          Blank()
          Row({ space: 6 }) {
            Button(this.activeSourceType === 'LIVE_CAMERA' && this.isRunning ? '暂停相机' : '实时相机')
              .fontSize(11)
              .height(30)
              .backgroundColor(
                this.activeSourceType === 'LIVE_CAMERA' ? $r('app.color.hud_accent') : '#CC161A20'
              )
              .onClick(() => {
                this.toggleLiveCamera();
              })

            Button('导入录像')
              .fontSize(11)
              .height(30)
              .backgroundColor(
                this.activeSourceType === 'VIDEO_FILE' ? $r('app.color.hud_accent') : '#CC161A20'
              )
              .onClick(() => {
                this.importAndPlayVideo();
              })

            if (this.activeSourceType === 'LIVE_CAMERA') {
              Button('1x')
                .fontSize(11)
                .height(30)
                .backgroundColor(this.zoomRatio < 1.5 ? $r('app.color.hud_accent') : '#CC161A20')
                .onClick(() => {
                  this.switchZoom(1.0);
                })

              Button('2x')
                .fontSize(11)
                .height(30)
                .backgroundColor(this.zoomRatio >= 1.5 ? $r('app.color.hud_accent') : '#CC161A20')
                .onClick(() => {
                  this.switchZoom(2.0);
                })
            } else {
              Button(this.videoMode === 'REALTIME_DEBUG' ? '1x调试' : '极速扫')
                .fontSize(11)
                .height(30)
                .backgroundColor('#CC161A20')
                .onClick(() => {
                  this.toggleVideoMode();
                })

              Button(this.isVideoPaused ? '继续' : '暂停')
                .fontSize(11)
                .height(30)
                .backgroundColor('#CC161A20')
                .onClick(() => {
                  this.toggleVideoPause();
                })

              Button('单步')
                .fontSize(11)
                .height(30)
                .backgroundColor('#CC161A20')
                .onClick(() => {
                  this.stepVideoFrame();
                })
            }
          }
          .width('100%')
          .padding({ left: 10, right: 10, bottom: 10 })
        }
        .width('100%')
        .height('100%')
        .hitTestBehavior(HitTestMode.Transparent)
      }
      .width(this.isLandscape ? '55%' : '100%')
      .height(this.isLandscape ? '100%' : '62%')
      .backgroundColor($r('app.color.hud_surface'))
      .onAreaChange((_oldArea: Area, newArea: Area) => {
        this.previewAreaW = Number(newArea.width);
        this.previewAreaH = Number(newArea.height);
      })

      // 下/右侧：模型状态提示、当前道路摘要与同行车辆列表
      Column() {
        Row() {
          Text(`同行车辆 (${this.encounters.length})`)
            .fontSize(16)
            .fontWeight(FontWeight.Medium)
            .fontColor($r('app.color.hud_text_primary'))
          Blank()
          Text(this.currentRoad)
            .maxLines(1)
            .flexShrink(1)
            .fontSize(12)
            .fontColor($r('app.color.hud_text_secondary'))
          Button('清历史')
            .fontSize(11)
            .height(26)
            .margin({ left: 8 })
            .backgroundColor($r('app.color.hud_surface'))
            .fontColor($r('app.color.hud_text_secondary'))
            .onClick(() => {
              this.getUIContext().showAlertDialog({
                title: '清空全部历史',
                message: '将删除本机所有同行记录、车辆档案与抓拍缩略图，且不可恢复。',
                primaryButton: { value: '取消', action: () => {} },
                secondaryButton: {
                  value: '清空',
                  fontColor: Color.Red,
                  action: async () => {
                    if (this.pipeline) {
                      await this.pipeline.clearAllHistory();
                    }
                    this.encounters = [];
                    this.historyCounts = new Map<string, number>();
                    this.lastCountKey = '';
                  }
                }
              });
            })
          if (this.encounters.length > 0) {
            Button('清空')
              .fontSize(11)
              .height(26)
              .margin({ left: 8 })
              .backgroundColor($r('app.color.hud_surface'))
              .fontColor($r('app.color.hud_text_secondary'))
              .onClick(() => {
                if (this.pipeline) {
                  this.pipeline.clearSessionEncounters();
                }
                this.encounters = [];
              })
          }
        }
        .width('100%')
        .padding({ left: 16, right: 16, top: 12, bottom: 6 })

        // 状态与模型提示条
        if (this.statusBanner.length > 0 || (this.debugMode && this.frameDiagnostic.length > 0)) {
          Text(this.statusBanner || this.frameDiagnostic)
            .fontSize(11)
            .maxLines(4)
            .fontColor($r('app.color.hud_text_secondary'))
            .width('100%')
            .padding({ left: 16, right: 16, bottom: 8 })
        }

        Row() {
          Text('仅存车牌不存图')
            .fontSize(12)
            .fontColor($r('app.color.hud_text_secondary'))
          Blank()
          Toggle({ type: ToggleType.Switch, isOn: !this.snapshotEnabled })
            .onChange((isOn: boolean) => {
              this.snapshotEnabled = !isOn;
              if (this.pipeline) {
                this.pipeline.setSnapshotEnabled(!isOn);
              }
            })
        }
        .width('100%')
        .padding({ left: 16, right: 16, bottom: 6 })

        if (this.encounters.length === 0) {
          Column() {
            Text('暂无同行车辆记录')
              .fontSize(14)
              .fontColor($r('app.color.hud_text_secondary'))
            Text('可连接真机相机行驶识别，或点击“导入录像”回放行车 MP4')
              .fontSize(12)
              .fontColor($r('app.color.hud_text_secondary'))
              .margin({ top: 6 })
          }
          .width('100%')
          .layoutWeight(1)
          .justifyContent(FlexAlign.Center)
          .padding({ left: 16, right: 16 })
        } else {
          List({ space: 8 }) {
            ForEach(this.encounters, (item: EncounterRecord) => {
              ListItem() {
                Row() {
                  Column() {
                    Text(item.plateNo)
                      .fontSize(15)
                      .fontWeight(FontWeight.Bold)
                      .fontColor($r('app.color.hud_text_primary'))
                    Text(`${item.roadName} · ${item.brandModel === '未知车型' ? '品牌未识别' : item.brandModel} · 历史${this.historyCounts.get(item.plateNo) ?? 1}次`)
                      .fontSize(12)
                      .fontColor($r('app.color.hud_text_secondary'))
                      .margin({ top: 2 })
                  }
                  .alignItems(HorizontalAlign.Start)

                  Blank()

                  Text(`${item.durationSec}s`)
                    .fontSize(14)
                    .fontColor($r('app.color.hud_accent'))
                }
                .width('100%')
                .padding(12)
                .backgroundColor($r('app.color.hud_surface'))
                .borderRadius(8)
                .onClick(() => {
                  this.openVehicleDetail(item.plateNo);
                })
              }
            }, (item: EncounterRecord) =>
              `${item.tripId}_${item.plateNo}_${item.firstSeenAt}_${item.durationSec}_${item.brandModel}`
            )
          }
          .width('100%')
          .layoutWeight(1)
          .padding({ left: 12, right: 12, bottom: 12 })
        }
      }
      .width(this.isLandscape ? '45%' : '100%')
      .height(this.isLandscape ? '100%' : '38%')
      .backgroundColor($r('app.color.hud_background'))
      .bindSheet(this.showDetailSheet, this.vehicleDetailSheet(), {
        height: SheetSize.MEDIUM,
        showClose: true,
        title: { title: '车辆历史同行' },
        onDisappear: () => {
          this.showDetailSheet = false;
        }
      })
    }
    .width('100%')
    .height('100%')
    .onAreaChange((_oldVal: Area, newVal: Area) => {
      const width = Number(newVal.width);
      const height = Number(newVal.height);
      if (this.isLandscape !== (width > height)) {
        this.isLandscape = width > height;
        if (this.activeSourceType === 'LIVE_CAMERA') {
          this.cameraAspect = 0;
          this.clearOverlay();
        }
      }
    })
  }
}
