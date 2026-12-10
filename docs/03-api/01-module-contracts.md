# 内部模块接口契约（Module Contracts）

本文档定义 CarPal 车伴核心服务层与仓储层的 ArkTS 接口契约及统一错误码约定，作为 M1~M3 编码实现与 Mock 单元测试的共同边界。

---

## 1. 核心服务接口

### 1.1 `ICameraService`（相机双流控制）
- `start(previewSurfaceId: string, onFrame: (pixelMap: image.PixelMap, timestamp: number) => void): Promise<void>`
  - 初始化后置摄像头双路输出（`PreviewOutput` + `ImageReceiver`），注册帧到达回调。
- `setZoomRatio(ratio: number): Promise<void>`
  - 在设备支持的变焦范围内切换 `1.0x / 2.0x`。
- `setSamplingInterval(intervalMs: number): void`
  - 由 `CompanionTracker` / `ThermalGuard` 动态调整抽帧最小间隔。
- `stop(): Promise<void>`
  - 停止采集会话并释放 `CameraInput`、`CaptureSession` 与 `ImageReceiver`。

### 1.2 `IVehicleDetector`（目标检测推理）
- `init(modelRawfilePath: string): Promise<void>`
  - 加载 `.ms` 模型并配置 `['nnrt', 'cpu']` 推理上下文。
- `detect(pixelMap: image.PixelMap): Promise<DetectionResult[]>`
  - 输入原始帧，返回过滤并经 NMS 后的车辆/车牌候选框列表（不负责释放调用方传入的 `pixelMap`）。
- `release(): Promise<void>`
  - 销毁 MindSpore Lite 上下文与模型会话。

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

### 1.5 `ILocationService`（定位、车速与道路解析）
- `startTracking(onUpdate: (snapshot: LocationSnapshot) => void): Promise<void>`
- `getCurrentSnapshot(): LocationSnapshot`（含 `latitude`、`longitude`、`speedKmh`、`roadName`）
- `stopTracking(): void`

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
| `2001` | `ERR_MODEL_LOAD_FAILED` | `.ms` 模型加载或 NNRt 初始化失败 | 回退 `cpu` 上下文；若仍失败则降级提示 |
| `2002` | `ERR_OCR_UNAVAILABLE` | `CoreVisionKit` OCR 调用异常 | 跳过当前帧 OCR，不阻塞相机预览 |
| `3001` | `ERR_RDB_INIT_FAILED` | `relationalStore` 初始化或迁移失败 | 抛出致命错误并阻断写操作防止损坏数据 |
| `4001` | `ERR_THERMAL_SUSPENDED` | 设备过热触发推理熔断 | 暂停 AI 推理并向 UI 发送 `HOT_SUSPENDED` 横幅 |
