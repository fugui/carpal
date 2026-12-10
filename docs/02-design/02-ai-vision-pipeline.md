# AI 视觉流水线与同行状态机设计

本文档定义 CarPal 车伴从相机取帧到输出稳定同行记录的完整端侧流水线设计。

---

## 1. 端侧视觉处理流水线

```mermaid
flowchart LR
    CAM["CameraKit ImageReceiver<br/>720p / 1080p YUV"] --> GATE["节流与背压门控<br/>(车速 + 温控 + 单并发锁)"]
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

### 2.1 相机双流采集（`@kit.CameraKit`）
- **PreviewOutput**：绑定至界面 `XComponent` 提供的 `surfaceId`，保证 30fps 流畅取景。
- **ImageReceiver**：分辨率优先选用 `1280×720`（高配设备可切 `1920×1080`），兼顾 10 米外车牌清晰度与内存带宽；支持用户切换 `1x / 2x` 数码变焦以适应不同支架焦距。

### 2.2 车辆检测（`@kit.MindSporeLiteKit` + NNRt）
- 推理上下文显式配置 `target = ['nnrt', 'cpu']`，优先调度 NPU。
- **M1 阶段（通用轻量模型）**：使用 `yolo11n` / `yolov8n` 量化 `.ms` 模型，在后处理中只保留 `car`（2）、`motorcycle`（3）、`bus`（5）、`truck`（7）四类，并剔除宽高像素过小（例如宽度 `< 80px`）导致车牌不可辨识的远景目标。
- **M3 阶段（联合检测模型）**：微调包含 `vehicle` 与 `license_plate` 两类目标的轻量模型，若车辆框内直接关联到 `license_plate` 子框，则优先精准裁剪车牌区域送入 OCR。

### 2.3 安全裁剪与 OCR（`@kit.CoreVisionKit`）
- **防越界裁剪（修复 Android 原型痛点）**：所有检测框在裁剪前必须执行坐标截断：
  - `left = clamp(box.left, 0, imgW - 1)`，其余三边同理；
  - 仅当裁剪宽高均大于最小阈值（如 `>= 24px`）时送入 OCR。
- **车尾聚焦裁剪**：当仅检出整车框而无独立车牌框时，重点裁剪车辆边界框纵向 `40% ~ 100%` 区域（车牌与车标主要集中于车尾中下部），减少车窗反光与天空背景干扰。

---

## 3. 车牌与车型解析规则

1. **文本归一化**：全角转半角、小写转大写，剔除空格、点号（`·`）、短横线等分隔符。
2. **车牌匹配优先级**：
   - 先匹配 **8 位新能源绿牌**（如 `沪AD12345`、`粤BD12345`、`粤B12345D`），防止被 7 位规则截断；
   - 再匹配 **7 位常规蓝/黄牌**（省份简称白名单 + 发牌机关代号 `A-HJ-NP-Z` + 5 位字母数字组合，排除易混淆的 `I`/`O`）。
3. **车型辅助提取**：对未命中车牌规则的同一车辆内 OCR 文本行，与内置常见汽车品牌/车系词典（如“比亚迪”“一汽奥迪”“Model Y”“理想”等）进行模糊匹配，补充记录到 `brandModel`。

---

## 4. 多帧投票与同行会话状态机

### 4.1 多帧投票防抖（Anti-Jitter）
- 通过连续帧边界框 IoU（阈值 `>= 0.35`）维护短期 `trackId`；
- 对同一个 `trackId` 保留最近 `5` 帧的合法车牌候选，逐字符统计出现频次，当某车牌连续命中 `>= 2` 帧或累计票数占比最高时输出为稳定车牌；
- 若新稳定车牌与当前活跃同行车牌编辑距离（Levenshtein）`<= 1`，优先归并至已活跃记录，防止反光单字误识（如 `5` 误识为 `S`、`B` 误识为 `8`）裂变出脏数据。

### 4.2 同行会话状态机
- **发现（ACTIVE）**：稳定车牌首次在当前行程出现，创建或激活 `EncounterRecord`，记录 `firstSeenAt` 与当前道路名。
- **持续同行（EXTENDED）**：后续帧继续识别到该车牌，更新 `lastSeenAt`、`durationSec = lastSeenAt - firstSeenAt` 与最新经纬度。
- **瞬断缓冲（GAP_TOLERANCE）**：车辆被变道/大车遮挡离开画面后，在 **宽限窗口（默认 240 秒 / 4 分钟）** 内重新出现于同一行程，直接沿用原同行会话，持续累加同行时长，不重复增加历史同行次数。
- **会话结束（CLOSED）**：超过宽限窗口未再出现或当前行程结束，落库最终 `durationSec`；跨不同行程或间隔超过 30 分钟的新相遇才计入 `vehicles.encounter_count + 1`。
