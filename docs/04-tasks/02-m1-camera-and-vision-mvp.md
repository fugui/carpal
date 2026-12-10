# M1 作战卡：端侧相机与视觉识别 MVP

## 目标
打通 HarmonyOS NEXT 端侧“统一视频帧源（后置相机双流 / 本地录像回放）→ NPU 轻量化车辆检测 → 车尾安全裁剪 → CoreVisionKit OCR → 车牌提取 → HUD 双分栏界面展示”完整闭环。

---

## 任务拆解（TDD 先行）

- [ ] **T1.1 统一帧源抽象、权限申请与相机双流服务 (`IVideoFrameSource` / `CameraService`)**
  - 定义统一视频帧源接口 `IVideoFrameSource`，解耦上游帧来源与下游检测/OCR 流水线。
  - 实现动态权限申请（`CAMERA`、`APPROXIMATELY_LOCATION`、`LOCATION`）。
  - 封装 `@kit.CameraKit`，绑定 `XComponent` 预览流与 `1280×720` `ImageReceiver` 分析流，预留外置 `CAMERA_CONNECTION_USB_PLUGIN` 设备切换能力。
  - 实现单并发背压锁与可调采样间隔，保证每帧 `Image` / `PixelMap` 用毕释放。
- [ ] **T1.2 轻量化模型转换与推理 (`VehicleDetector`)**
  - 将 `yolo11n`（或 `yolov8n`）ONNX 模型转换为 `.ms` 放入 `rawfile/models/`。
  - 基于 `@kit.MindSporeLiteKit` 实现模型加载（`target = ['nnrt', 'cpu']`）、输入缩放、后处理类别过滤（仅保留 `car/bus/truck/motorcycle`）与 NMS。
  - 编写 `@ohos/hypium` 单测验证后处理坐标映射与 NMS 逻辑。
- [ ] **T1.3 安全裁剪与离线 OCR (`OcrEngine`)**
  - 对车辆框执行边界 `clamp` 与纵向 `40%~100%` 车尾区域裁剪，避免越界丢框。
  - 集成 `@kit.CoreVisionKit`（`textRecognition`）提取文本并调用 `LicensePlateParser` 解析车牌与车尾品牌词。
- [ ] **T1.4 响应式 HUD 主界面 (`Index.ets`)**
  - 集成真实 `XComponent` 预览与 Canvas 叠框绘制（车辆框 + 车牌标签）。
  - 增加 `1x / 2x` 变焦快捷切换按钮。
- [ ] **T1.5 本地录像回放帧源 (`VideoFileFrameSource`)**
  - 基于 `@kit.CoreFileKit` 文件选择器与 `@kit.MediaKit`（`media.createAVImageGenerator()`）实现本地 MP4 导入与 `1280×720` `PixelMap` 抽帧。
  - 支持 `REALTIME_DEBUG`（1x 调试预览 + 逐帧步进）与 `FAST_SCAN`（极速离线扫描）双模式，按视频时间轴（`startEpochMs + currentVideoTimeMs`）投喂下游流水线，支撑工位回归与模型调优。

---

## 阶段验收门禁
1. Hypium 单元测试全绿（含 `LicensePlateParser` 与后处理 NMS 测试）。
2. 真机上对道路实拍或静态车辆图片可稳定检出车辆并提取出 7 位/8 位中文车牌。
3. 导入一段实拍行车录像（如 Ace Pro MP4）可稳定完成车辆检测、OCR 与车牌提取，且全程无 `PixelMap` 泄漏或计时错乱。
4. 连续预览与推理 10 分钟无 `PixelMap` 泄漏或 UI 线程卡死。
