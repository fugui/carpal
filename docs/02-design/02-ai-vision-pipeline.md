# AI 视觉流水线与同行状态机设计

本文档定义 CarPal 车伴从相机取帧到输出稳定同行记录的完整端侧流水线设计。

---

## 1. 端侧视觉处理流水线

```mermaid
flowchart LR
    CAM["统一视频帧源 IVideoFrameSource<br/>CameraKit / 本地录像 / UVC 预留"] --> GATE["节流与背压门控<br/>(车速 + 温控 + 单并发锁)"]
    GATE --> PRE["图像预处理<br/>转 RGB / Letterbox 640x640"]
    PRE --> YOLO["MindSporeLiteKit + NNRt<br/>轻量车辆/车牌检测 (.ms)"]
    YOLO --> FILTER["类别过滤与框筛选<br/>car/bus/truck/motorcycle + 面积阈值"]
    FILTER --> CROP["区域裁剪 (clamp 防越界)<br/>车牌框 或 车辆下部 40%~100%"]
    CROP --> OCR["CoreVisionKit textRecognition<br/>离线中英文 OCR"]
    OCR --> PARSE["LicensePlateParser + 车型词典<br/>7/8位车牌提取 + 车尾字样匹配"]
    PARSE --> VOTE["多帧投票 & 同行状态机"]
```

---

## 2. 关键环节工程规范

### 2.1 统一视频帧源（`IVideoFrameSource`）

#### 2.1.1 相机双流采集（`@kit.CameraKit`）
- **PreviewOutput**：绑定至界面 `XComponent` 提供的 `surfaceId`，保证 30fps 流畅取景。
- **ImageReceiver**：分辨率优先选用 `1920×1080`（按设备能力自适应回退），兼顾 10 米外车牌清晰度与内存带宽；支持用户切换 `1x / 2x` 数码变焦以适应不同支架焦距。
- **外置 USB/UVC 扩展预留**：后续支持检测 `camera.ConnectionType.CAMERA_CONNECTION_USB_PLUGIN`（如运动相机 Webcam 模式），作为 `IVideoFrameSource` 的可切换数据源，实现相机架前挡采光、手机放阴凉处低功耗推理。

#### 2.1.2 本地录像回放与离线扫描（`@kit.MediaKit` + `@kit.CoreFileKit`）
- **帧提取链路**：通过系统文件选择器获取本地 MP4 后，调用 `media.createAVImageGenerator()` 的 `fetchFrameByTime(timeUs, options, { width: 1920, height: 1080 })` 按 `samplingInterval`（默认 `400ms` / 极速扫描 `250ms`）递增步长抽取 `PixelMap`，直接投喂下游检测与 OCR 流水线；UI 预览图则降采样至 `<= 960px` 宽以控制渲染内存开销。
- **两种运行模式**：
  - `REALTIME_DEBUG`（1x 调试预览）：按视频真实时间节奏推进，支持暂停、进度跳转与逐帧步进，并将识别框叠加渲染于界面用于工位调参及模型 A/B 回归；
  - `FAST_SCAN`（极速离线扫描）：不做定时等待，前帧推理与释放完成后立即提取下一时间点帧，全速跑满端侧 NPU。
- **视频时间轴时间戳规范**：回调给 `ICompanionTracker` 的时间**必须**采用 `videoStartEpochMs + currentVideoTimeMs`（严禁使用 `Date.now()`），保证在倍速扫描下 `durationSec` 与 `GAP_TOLERANCE`（240 秒宽限窗口）依然准确。
- **离线定位与内存约束**：无随路 GPS 元数据时传入虚拟 `LocationSnapshot`（`roadName: '录像回放'`，固定虚拟车速 `>= 10 km/h` 以免触发怠速降频）；每帧处理完后必须立即调用 `pixelMap.release()`。

### 2.2 车辆检测（`@kit.MindSporeLiteKit` + NNRt）
- 推理上下文显式配置 `target = ['nnrt', 'cpu']`，优先调度 NPU。
- **精度与导出规范**：优先使用 **FP16** 精度 `.ms` 模型（约 5~6 MB），避免激进 INT8 PTQ 量化引发小框抖动与漏检；模型导出需固定静态输入 shape，并将 NMS 后处理剥离至模型外。
- **NNRt 算子验证与兜底**：真机阶段须核验 NNRt 子图切分命中情况；若 `yolo11n`（含 `C2PSA`）在目标设备 NNRt 上出现算子不支持而回退 CPU，优先切换为纯 CNN 的 `yolov8n` `.ms` 模型。
- **远景过滤阈值**：在后处理中只保留 `car`（2）、`motorcycle`（3）、`bus`（5）、`truck`（7）四类，并剔除车辆宽度 `< 100px` 或车牌高度 `< 16px` 的远景目标，避免无效 OCR 消耗。
- **M1 阶段（通用轻量模型）**：使用 `yolov8n` / `yolo11n` 轻量 `.ms` 模型识别上述四类车辆。
- **M3 阶段（联合检测模型，T3.2）**：
  - 优先加载 `rawfile/models/vehicle_plate.ms`；若不存在或加载失败，无缝回退至基线 `rawfile/models/yolov8n.ms`。
  - 支持自动 Schema 探测（`COCO_80` / `JOINT_2` / `JOINT_5` / `PLATE_1`），按模型类别通道数自动匹配映射表，并兼容 NHWC/NCHW 6 头 Raw-Head 与单头输出。
  - 通过 `associatePlatesToVehicles` 将检出的 `license_plate` 子框按包含率（`>= 0.5` 或中心落入 5% 容差框且面积 `<= 0.35 * 车框`）、下部加权与水平居中度挂接至父车辆的 `plateBox`；画面边缘半截车身场景保留孤立 `LICENSE_PLATE` 条目直接触发识别。
- **M3 阶段（C++ NDK 图像与后处理加速，T3.1）**：
  - 核心热点下沉至 `libcarpal_native.so`（Node-API + C++17），覆盖 BGRA/NV21 Letterbox 预处理与 FP16/FP32 量化、6 头 Raw-Head DFL 与单头单遍诊断解码 + 类别贪心 NMS、以及紧凑 OCR ROI 裁剪与 2%~98% LUT 对比度拉伸。
  - 推理输入缓冲采用按模型字节数复用的 `reusableInputBuffer`，消除单帧 `Float32Array` 频繁分配与 ArkTS GC 抖动；在 Previewer 或缺少 `.so` 时无缝回退纯 ArkTS 实现。

### 2.3 安全裁剪与 OCR（`@kit.CoreVisionKit` / 联合精框直出 + 车牌 ROI 增强）
- **防越界裁剪（修复 Android 原型痛点）**：所有检测框在裁剪前必须执行坐标截断：
  - `left = clamp(box.left, 0, imgW - 1)`，其余三边同理；
  - 仅当裁剪宽高均大于最小阈值（如 `>= 24px`）时送入 OCR。
- **近景优先 Top-K 裁剪**：对过滤后的有效车辆目标按线性尺寸（`0.75`）、画面纵向贴近度（`0.15`）与居中度（`0.10`）综合评分排序，过滤未关联车牌且宽度不足 72 像素或高度不足 44 像素的远景目标，高分辨率帧同步提高阈值，并优先将每帧 OCR 预算分配给携带联合 `plateBox` 且尚未确认车牌的近景车辆。
- **三阶段车尾/车牌聚焦增强**：
  - **阶段 0（联合模型精确车牌框直出）**：当检测结果携带 `plateBox`（或独立高置信 `LICENSE_PLATE`）时，经 `expandPlateBoxForOcr` 适度留白与 `detectPlateColorHintInBgra` 底色快检后，走 `NativeVisionBridge.extractCompactOcrRgbaFast` 直送 `CoreVisionKit` OCR；命中合法车牌即返回 `sourceTag = '精框'`，完全跳过耗时的全车尾颜色 ROI BFS 与大车尾兜底；
  - **阶段 A（颜色 ROI 精裁）**：通用模型或阶段 0 未执行时，在车尾下部（`35% ~ 100%`）通过蓝/绿/黄车牌底色聚类与字符孔洞密度定位车牌 ROI，执行整数步长紧凑提取、原生 `ImageKit.scale()` 放大（满足 `>= 160×120` 且长宽比 `<= 6.5:1`，避免 CoreVisionKit `1001400001` 小图报错）与 2%~98% 对比度拉伸，命中合法车牌即刻返回；
  - **阶段 B（车尾增强兜底）**：无精框和颜色候选时识别车尾。未命中后在后续帧轮换车尾中下部与完整车尾，每个目标每帧最多选择一个区域。
- **M1/M2 → M3 混合双引擎 OCR 分工**：
  - **M1/M2 阶段**：统一使用 `@kit.CoreVisionKit`（`textRecognition`）对增强后的裁剪区域同时提取车牌号与车尾品牌字标，遇 `1001400001` 瞬态错误自动重试一次；
  - **M3 阶段**：依赖 `IOcrEngine` 抽象切换为混合双引擎——独立 `license_plate` 子框直出超轻量车牌专项 `.ms` 模型（如 CRNN/LPRNet，FP16 约 1~2 MB，耗时 2~5ms）高精度识别车牌；`CoreVisionKit` 仅在新车首次稳定出现时低频调用，负责提取 `brandModel` 字样。

---

## 3. 车牌与车型解析规则

1. **文本归一化**：全角转半角、小写转大写，剔除空格、点号（`·`）、短横线、括号等噪声分隔符；支持相邻 2~3 行断行拼接与繁体/高频形近省份字（如 `粵/奥->粤`、`滬/泸->沪`）及 `8->B` 兜底纠错。
2. **车牌匹配优先级**：
   - 先匹配 **8 位新能源绿牌**（如 `沪AD12345`、`粤BD12345`、`粤B12345D`），防止被 7 位规则截断；
   - 再匹配 **7 位常规蓝/黄牌**（省份简称白名单 + 发牌机关代号 `A-HJ-NP-Z` + 5 位字母数字组合，排除易混淆的 `I`/`O`）。
3. **车型辅助提取**：对未命中车牌规则的同一车辆内 OCR 文本行，与内置常见汽车品牌/车系词典（如“比亚迪”“一汽奥迪”“Model Y”“理想”等）进行模糊匹配，补充记录到 `brandModel`。

---

## 4. 多帧投票与同行会话状态机

### 4.1 多帧投票防抖（Anti-Jitter）与 Track Cache
- 通过连续帧边界框 IoU（阈值 `>= 0.35`）维护短期 `trackId`；
- 对同一个 `trackId` 保留最近 `5` 帧的合法车牌候选，逐字符统计出现频次，当某车牌连续命中 `>= 2` 帧或累计票数占比最高时输出为稳定车牌；
- 若新稳定车牌与当前活跃同行车牌编辑距离（Levenshtein）`<= 1`，优先归并至已活跃记录，防止反光单字误识（如 `5` 误识为 `S`、`B` 误识为 `8`）裂变出脏数据；
- **Track Cache（已锁定目标免重复 OCR）**：当某 `trackId` 经多帧投票锁定高置信度车牌后，后续持续同行仅维持检测框 IoU 跟踪与时间戳续期，**每 5~10 帧复核一次 OCR** 即可，可降低 70% 以上的无效 OCR 算力与机身发热。

### 4.2 同行会话状态机
- **发现（ACTIVE）**：稳定车牌首次在当前行程出现，创建或激活 `EncounterRecord`，记录 `firstSeenAt` 与当前道路名。
- **持续同行（EXTENDED）**：后续帧继续识别到该车牌，更新 `lastSeenAt`、`durationSec = lastSeenAt - firstSeenAt` 与最新经纬度。
- **瞬断缓冲（GAP_TOLERANCE）**：车辆被变道/大车遮挡离开画面后，在 **宽限窗口（默认 240 秒 / 4 分钟）** 内重新出现于同一行程，直接沿用原同行会话，持续累加同行时长，不重复增加历史同行次数。
- **会话结束（CLOSED）**：超过宽限窗口未再出现或当前行程结束，落库最终 `durationSec`；跨不同行程或间隔超过 30 分钟的新相遇才计入 `vehicles.encounter_count + 1`。

---

## M2 同行会话状态机（`CompanionTracker`，T2.1）

纯函数式工具类 `utils/CompanionTracker.ets`，从 `VisionPipelineService` 中抽离同行记录逻辑，便于单测与后续对接 RDB。

- **会话键**：以标准车牌 `plateNo` 为键；新车牌若与「窗口内（默认 20s）同省份、同长度、编辑距离 = 1」的活跃会话匹配，则归并（OCR 误识容错）。
- **瞬断缓冲**：同一车牌再次出现距上次 `lastSeenAt` ≤ `gapMs`（默认 4 分钟）视为同一次同行，仅累加时长（`durationSec = (lastSeenAt - firstSeenAt)/1000`），不新增会话；超过 `gapMs` 则开启新会话（新 `id`），旧会话保留在列表中作为历史。
- **历史次数**：`getSessionCount(plateNo)` 返回本进程内该车牌的会话数，M2 的 T2.3 以其为基础累加 `vehicles.encounter_count`。
- **新会话事件**：`observe()` 返回 `{ record, isNewSession }`，持久化层据此仅在新会话时执行 `+1`。
- **车型回填**：非空 `brandModel` 覆盖 `未知车型`。

---

## 相机方向与预览适配（真机问题修复）

- **问题**：相机分析流始终是传感器方向（1920x1080 横向）。手机竖屏使用时，预览被系统转正，但分析帧是“躺着”的，导致检出率骤降、叠框错位；同时 XComponent 铺满非 9:16 区域导致预览被压缩。
- **修复**：
  - 优先使用 CameraKit 按屏幕角度计算和设置预览旋转，异常时使用 `computeUprightRotationDeg` 计算。`CameraService` 在送检前对 `PixelMap.rotate()`，之后帧宽高、检测框、OCR 裁剪均在正向坐标系。
  - `computePreviewFitRect` 按竖屏 9:16 / 横屏 16:9 对 XComponent 等比居中适配（letterbox），叠框层沿用同一等比映射，二者重合。
  - Ability 设置 `orientation: auto_rotation`，随传感器旋转（车载横置/竖置均可）。
- 切换数据源（相机/录像）时清空本次会话同行列表，避免两类来源记录混在一起（历史仍保留在 RDB）。

## 相机暂挂与恢复

- 将页面可见性、用户启动意愿、相机权限、帧源及预览 Surface 共同作为启动条件。隐藏和 Surface 销毁都必须先停流，即使马上重新显示并复用相同 ID。
- 串行处理相机启停、录像切换及退出。停止接收新帧，等待在途回调归还图像，再释放接收器。恢复时清除旧检测框和短期目标追踪，保留行程与同行会话，按原有重逢窗口归并。

## 路测调度与显示

- 关联车牌后、追踪前排除无牌且横跨两侧、贴底并始于画面下部的轿车框。保留大幅近景前车、客货车及有车牌证据的车辆。
- 先按精框、尺寸和位置择优，随后按上次尝试时间轮换，保留失败退避和已确认复核间隔。跟踪过期时间覆盖低速采样间隔，方向改变时仅清理短期追踪。
- 仅将裁剪后的独立缓冲交给 TaskPool 做底色定位与紧凑裁剪。暗蓝候选提高蓝红比例要求，排除车尾边缘小块黄色灯光。
- 每帧至多两个目标，实时首个目标用时达到 150 ms 后推迟第二个。温热时限制为一个，高温暂停推理，降温后恢复。离线扫描不按墙钟时间截断。
- 预览等比居中，按同一矩形映射检测框。先绘框，再按车牌优先顺序寻找不遮挡车辆、控件与已放置标签的位置，空间不足时略去标签。
