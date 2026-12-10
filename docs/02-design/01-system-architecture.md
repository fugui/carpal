# 系统架构设计（System Architecture）

本文档描述 CarPal 车伴在 HarmonyOS NEXT（Stage 模型，API 12+）上的整体分层架构、线程并发模型与车载稳定性保障机制。

---

## 1. 分层架构图

```mermaid
flowchart TB
    UI["UI 表现层 (ArkUI Pages / Components)<br/>Index.ets (预览 + 同行列表) | HistoryDialog | SettingsPage"]
    SVC["业务编排层 (ArkTS Services)<br/>CompanionTracker | ThermalGuard | LocationService"]
    AI["端侧视觉层 (AI Pipeline + TaskPool)<br/>VideoFrameSource (Camera / VideoFile / UVC预留) -> VehicleDetector (MindSpore + NNRt) -> OcrEngine (CoreVisionKit) -> PlateParser"]
    NDK["Native 加速层 (C++ Node-API, M3)<br/>YUV->RGB | Letterbox | YOLO 解码 | NMS"]
    DATA["数据持久化层 (ArkData RDB)<br/>CarPalRepository -> relationalStore (trips / vehicles / encounters)"]

    UI --> SVC
    SVC --> AI
    AI --> NDK
    SVC --> DATA
```

### 依赖约束
- 严格遵循单向依赖：`UI 表现层 -> 业务编排层 -> 端侧视觉层 / 数据持久化层`。
- 禁止 `data/` 或 `utils/` 引用 `pages/` 或 `@kit.ArkUI` 组件状态。

---

## 2. 并发与线程模型

车载连续推理对帧率稳定性与主线程响应要求极高，各职责按以下线程隔离：

| 线程域 | 承担职责 | 关键约束 |
| :--- | :--- | :--- |
| **主线程 (Main Thread)** | ArkUI 状态渲染、`XComponent` 预览承载、弹窗交互、权限申请 | 严禁执行图像转换、模型推理或大批量 RDB 同步查询 |
| **Camera 回调线程** | 接收 `ImageReceiver` 的 `imageArrival` 通知，执行节流门控 | 若上一帧尚未推理完或距上次推理不足当前采样间隔，立即 `release()` 丢弃新帧 |
| **录像抽帧任务（TaskPool / 异步）** | `VideoFileFrameSource` 调用 `media.createAVImageGenerator()` 按步长抽帧 | 严格控制单帧提取-推理-释放串行节奏，每帧用毕立即 `release()`，不阻塞主线程 |
| **TaskPool 工作池** | 执行帧格式转换、MindSpore Lite 推理、OCR 调用、车牌解析 | 同时仅允许 1 个在途视觉任务（单并发背压），避免多帧积压 OOM |
| **C++ NDK 线程（M3）** | 原生内存上的 YUV→RGB、Letterbox 缩放、Tensor 填充与 NMS | 避免 ArkTS `ArrayBuffer` 频繁拷贝与 GC 停顿 |

---

## 3. 车载稳定性与防过热机制

手机架于前挡风玻璃下工作，必须具备主动温控与能耗管理：

1. **屏幕常亮与 OLED 暗色 HUD**：
   - `EntryAbility` 启动后调用 `window.setWindowKeepScreenOn(true)`；
   - 默认深色背景（`#0B0D10` / `#161A20`）以降低 OLED 发光功耗与机身发热。
2. **GPS 车速动态调频**：
   - 正常行车（速度 >= 5 km/h）：基础采样周期 `1200ms`；
   - 怠速/堵车（速度 < 3 km/h）：自动拉长至 `4000ms`，避免红灯静止时反复识别同一批车尾。
3. **系统温控闭环（`thermal.registerThermalLevelCallback`）**：
   - `COOL / NORMAL`：维持默认采样策略；
   - `WARM`：强制降级为 `WARM_THROTTLED`（采样间隔 >= `3000ms`，仅在车速变化或新框出现时触发 OCR）；
   - `HOT / OVERHEATED / EMERGENCY`：切换为 `HOT_SUSPENDED`，暂停模型推理与 OCR，保留预览与已记录列表，在界面顶部显示温控保护提示，待温度回落后自动恢复。
