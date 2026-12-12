# 内部模块接口契约（Module Contracts）

本文档定义 CarPal 车伴核心服务层与仓储层的 ArkTS 接口契约及统一错误码约定，作为 M1~M3 编码实现与 Mock 单元测试的共同边界。

---

## 1. 核心服务接口

### 1.1 `IVideoFrameSource`（统一视频帧源）及其特化接口

为同时支持实时后置相机、本地录像调试/离线扫描及后续外置 USB/UVC 相机，上游帧采集抽象为统一接口：

- **`IVideoFrameSource`**
  - `readonly sourceType: 'LIVE_CAMERA' | 'VIDEO_FILE' | 'USB_UVC'`
  - `start(onFrame: (pixelMap: image.PixelMap, timestamp: number) => void): Promise<void>`：启动帧源并按采样间隔回调 `PixelMap` 与时间戳（实时流为系统时钟，录像流为视频时间轴毫秒数）。
  - `setSamplingInterval(intervalMs: number): void`：由 `CompanionTracker` / `ThermalGuard` 动态调整抽帧最小间隔。
  - `stop(): Promise<void>`：停止帧输出并释放底层资源。

- **`ICameraService extends IVideoFrameSource`**（实时相机双流控制）
  - `bindPreviewSurface(previewSurfaceId: string): Promise<void>`：绑定 `XComponent` 预览表面，实现 `PreviewOutput` + `ImageReceiver` 双流输出。
  - `setZoomRatio(ratio: number): Promise<void>`：在设备支持的变焦范围内切换 `1.0x / 2.0x`。
  - （预留）`selectCameraDevice(connectionType?: 'BUILT_IN' | 'USB_PLUGIN'): Promise<void>`：支持后续切换外置 `CAMERA_CONNECTION_USB_PLUGIN`（如运动相机 Webcam 模式）。

- **`IVideoFileFrameSource extends IVideoFrameSource`**（本地录像帧源，M1）
  - `open(uri: string, mode: 'REALTIME_DEBUG' | 'FAST_SCAN', startEpochMs?: number): Promise<{ durationMs: number; width: number; height: number }>`：打开本地 MP4 文件并配置回放模式（1x 调试预览或极速离线扫描）。
  - `seekTo(timeMs: number): Promise<void>` / `pause(): void` / `resume(): void`：支持调试模式下进度跳转与暂停步进。
  - `onProgress(cb: (currentTimeMs: number, durationMs: number) => void): void`：汇报抽帧/扫描进度；回调 `onFrame` 的 `timestamp` 固定取 `startEpochMs + currentTimeMs`。

### 1.2 `IVehicleDetector`（目标检测推理）
- `init(modelRawfilePath: string): Promise<void>`
  - 加载 `.ms` 模型并配置 `['nnrt', 'cpu']` 推理上下文，自动识别 `ModelClassSchema`（`COCO_80` / `JOINT_2` / `JOINT_5` / `PLATE_1`）及输入排布/精度。
- `detect(pixelMap: image.PixelMap): Promise<DetectionResult[]>`
  - 输入原始帧，返回过滤、经 NMS 且联合模型已通过 `associatePlatesToVehicles` 挂接 `plateBox`/`plateConfidence` 的候选框列表（不负责释放调用方传入的 `pixelMap`）。
- `release(): Promise<void>`
  - 销毁 MindSpore Lite 上下文、模型会话与复用输入缓冲。

> M3-T3.2 联合检测扩展：
> - 领域类型：`ModelClassSchema` 枚举与 `DetectionResult.plateBox`、`DetectionResult.plateConfidence`；
> - 纯逻辑：`utils/JointDetectionUtils.ets`（`inferModelClassSchemaFromChannelCount`、`associatePlatesToVehicles`、`expandPlateBoxForOcr`、`detectPlateColorHintInBgra`）。
>
> M3-T3.1 C++ NDK 加速契约：
> - 桥接层：`services/NativeVisionBridge.ets`（自动探测 `libcarpal_native.so`，不可用时无缝回退纯 ArkTS 实现）；
> - Native 模块（`libcarpal_native.so`，扁平 TypedArray/ArrayBuffer 零对象分配接口）：
>   - `preprocessBgraToYolo(srcPixels, srcW, srcH, inputW, inputH, isBgra, isNhwc, outputFp16, outBuffer?) -> ArrayBuffer`
>   - `preprocessNv21ToYolo(nv21Bytes, srcW, srcH, rowStride, rotationDeg, inputW, inputH, isNhwc, outputFp16, outBuffer?) -> ArrayBuffer`
>   - `decodeYoloRawHeads(headBuffers, headShapes, srcW, srcH, inputW, inputH, schemaCode, confThreshold, iouThreshold, minVehicleWidthPx, minPlateHeightPx, maxDetections) -> Float32Array`
>   - `decodeYoloSingleHead(outputBuffer, shape, srcW, srcH, inputW, inputH, schemaCode, confThreshold, iouThreshold, minVehicleWidthPx, minPlateHeightPx, maxDetections) -> Float32Array`
>   - `extractCompactOcrRgba(bgraPixels, frameW, frameH, left, top, right, bottom, maxRawSide, padPx, targetMinW, targetMinH, maxOutSide, enhanceContrast, outMeta) -> Uint8Array | null`

### 1.3 `IOcrEngine`（文本识别与字段解析）
- `recognizeCrop(cropPixelMap: image.PixelMap): Promise<string[]>`
  - 调用 `@kit.CoreVisionKit` 的 `textRecognition` 返回清洗前的文本行数组。
- `extractVehicleMeta(lines: string[]): { plateInfo?: LicensePlateInfo; brandModel?: string }`
  - 结合 `LicensePlateParser` 与内置品牌词典解析结构化车牌与车型。

### 1.4 `ICompanionTracker`（多帧投票与同行会话状态机）
- `startTrip(initialRoad: string): Promise<TripRecord>`
- `onFrameDetections(detections: DetectionResult[], location: LocationSnapshot, timestamp: number): Promise<EncounterRecord[]>`
  - 执行跨帧 IoU 关联、字符级投票、编辑距离归并，返回当前行程活跃同行列表快照。
- `endTrip(): Promise<void>`

> M2-T2.1 纯逻辑实现：`utils/CompanionTracker.ets`
> - `observe(plateNo, brandModel, timestamp, tripId, roadName): { record: EncounterRecord; isNewSession: boolean }`
> - `getSnapshot(): EncounterRecord[]`（按 `lastSeenAt` 倒序，返回拷贝）、`getSessionCount(plateNo): number`、`clear(): void`
> - 构造参数：`gapMs`（默认 240000）、`fuzzyWindowMs`（默认 20000）。

### 1.5 `ILocationService`（定位、车速与道路解析）
- `startTracking(onUpdate: (snapshot: LocationSnapshot) => void): Promise<void>`
- `getCurrentSnapshot(): LocationSnapshot`（含 `latitude`、`longitude`、`speedKmh`、`roadName`）
- `stopTracking(): void`

> M2 实现：`services/LocationService.ets`（`geoLocationManager` 订阅，`enableReverseGeocode` 默认 `false`，因系统逆地理编码可能联网，符合离线红线需用户显式开启）；纯逻辑 `utils/LocationPolicy.ets`（降频、距离、节流）。
> 缩略图：`services/SnapshotStore.ets` + `utils/SnapshotUtils.ets`（裁剪 clamp、整数步长降采样、淘汰计划）。

### 1.6 `IThermalGuard`（温控保护）
- `startMonitoring(onPolicyChange: (state: ThermalPolicyState) => void): void`
- `getCurrentPolicy(): ThermalPolicyState`
- `stopMonitoring(): void`

### 1.7 `ICarPalRepository`（本地 RDB 数据仓储）
- `init(context: common.Context): Promise<void>`
- `createTrip(trip: TripRecord): Promise<void>`
- `closeTrip(tripId: string, endTime: number, endRoad: string): Promise<void>`
- `upsertEncounter(encounter: EncounterRecord, vehicleType: VehicleCategory): Promise<VehicleProfile>`
- `getVehicleHistory(plateNo: string): Promise<{ profile: VehicleProfile | null; encounters: EncounterRecord[] }>`
- `updateVehicleNote(plateNo: string, isFavorite: boolean, note: string): Promise<void>`
- `clearAllHistory(): Promise<void>`

---

## 2. 内部错误码规范

| 错误码 | 常量名 | 含义 | 处理建议 |
| :--- | :--- | :--- | :--- |
| `1001` | `ERR_CAMERA_PERMISSION_DENIED` | 相机权限未授予 | 引导用户至系统设置开启权限 |
| `1002` | `ERR_CAMERA_SESSION_FAILED` | 相机会话创建或流配置失败 | 记录日志并尝试重建会话或提示重进 |
| `1003` | `ERR_VIDEO_FILE_UNSUPPORTED` | 本地录像打开失败或帧提取异常 | 提示检查 MP4 编码格式/权限并重新选择文件 |
| `2001` | `ERR_MODEL_LOAD_FAILED` | `.ms` 模型加载或 NNRt 初始化失败 | 回退 `cpu` 上下文；若仍失败则降级提示 |
| `2002` | `ERR_OCR_UNAVAILABLE` | `CoreVisionKit` OCR 调用异常 | 跳过当前帧 OCR，不阻塞相机预览 |
| `3001` | `ERR_RDB_INIT_FAILED` | `relationalStore` 初始化或迁移失败 | 抛出致命错误并阻断写操作防止损坏数据 |
| `4001` | `ERR_THERMAL_SUSPENDED` | 设备过热触发推理熔断 | 暂停 AI 推理并向 UI 发送 `HOT_SUSPENDED` 横幅 |

## 实时相机生命周期

- `VisionPipelineService.suspendCamera()` 异步停止定位、双流和短期追踪，保留同行记录与行程 ID。
- `startCamera()` 在尚未结束的相机行程内恢复采集。手动暂停沿用暂挂语义，切换帧源或退出由 `stopActiveSource()` 结束行程。

## 路测诊断

- `VehicleTracker.pickOcrTargets` 返回本帧有资格识别的候选目标，独立车牌与车辆分开匹配轨迹。
- `PipelineFrameResult` 的车辆数仅计过滤后的车辆实体。诊断记录轨迹号、识别区域、尺寸、结果和耗时，不输出原始 OCR 文本。
- `VisionPipelineService` 统一监听系统热档位，回调通知页面并调整相机抽帧与识别预算。
