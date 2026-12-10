# 开发环境搭建、模型转换与真机验证指南

本文档指导如何搭建 HarmonyOS NEXT 开发环境、准备 `.ms` 车辆检测模型以及开展真机调试与车载压测验证。

---

## 1. 开发工具与环境要求

- **IDE**：DevEco Studio 5.0+（含 HarmonyOS NEXT API 12+ SDK、ArkTS 工具链、Hvigor 5.0+）。
- **测试设备**：搭载 HarmonyOS NEXT 的真机（建议具备 NPU 支持以便启用 NNRt）。
  > 注意：模拟器通常缺少完整 NNRt NPU 驱动与真实后置道路相机流，仅适合检查静态 UI 布局；核心视觉链路须在真机验证。

---

## 2. 模型获取与转 MindSpore Lite (`.ms`)

推荐从轻量级模型 `yolov8n` / `yolo11n` 起步，避免直接搬运原 Android 仓的 `yolo11m`（77 MB）；转换产物优先采用 **FP16** 精度以兼顾 NPU 速度与小目标检测稳定性。

### 2.1 M1/M2 通用车辆检测模型（`yolov8n` / `yolo11n`）

1. **导出静态输入尺寸 ONNX**（固定 `640×640`，`simplify=True`，确保不包含内置 NMS 后处理）：
   ```bash
   yolo export model=yolov8n.pt format=onnx imgsz=640 simplify=True opset=12
   ```
   > 若改用 `yolo11n`，真机须核验 NNRt 子图切分命中率；如因 `C2PSA` 注意力模块出现算子不支持而回退 CPU，优先切回纯 CNN 结构的 `yolov8n`。
2. **使用 MindSpore Lite `converter_lite` 转换为 FP16 `.ms`**：
   ```bash
   converter_lite \
     --fmk=ONNX \
     --modelFile=yolov8n.onnx \
     --outputFile=yolov8n \
     --inputShape="images:1,3,640,640" \
     --fp16=on
   ```
   > 优先保持 **FP16**（约 5~6 MB），避免激进 INT8 PTQ 量化引起远景小框抖动或漏检；仅在确认精度无损后再考虑校准量化。

### 2.2 M3 车牌专项识别模型（CRNN / LPRNet，~1~2 MB）

中国车牌字符集固定（约 70~80 个字符），无需从零训练，可直接复用成熟开源权重转换：
- **首选（Apache-2.0，商用友好）**：`HyperLPR3`（`szad670401/HyperLPR`）提供的轻量车牌识别 ONNX 模型及对应 CTC 字符字典，原生支持蓝牌、黄牌、8 位新能源绿牌与双层牌。
- **备选（CRNN 双头）**：`we0091234/Chinese_license_plate_detection_recognition` 中的轻量 CRNN 权重（约 1.5~3 MB）。
- **纯 CNN 最稳 NPU 方案**：`LPRNet`（输入 `1×3×24×94`，FP16 约 1 MB），不含 LSTM/GRU 算子，NNRt 兼容性最佳（若配合 4 角点仿射矫正效果更佳）。

固定静态输入 shape 转换示例（以常见 `48×168` 输入为例，需按实际模型输入节点名与尺寸调整）：
```bash
converter_lite \
  --fmk=ONNX \
  --modelFile=plate_rec.onnx \
  --outputFile=plate_rec \
  --inputShape="input:1,3,48,168" \
  --fp16=on
```
> **说明**：若 CRNN 含轻量 RNN 算子并在 NNRt 上局部回退 CPU，因模型仅 1~2 MB，手机 CPU 单次耗时约 3~8ms，可满足实时性要求；应用层只需配套约 20 行 CTC 贪心解码即可。

### 2.3 M3 车辆 + 车牌双类联合检测模型（~5~6 MB）

- **路线 A（推荐，0 人工标注伪标签微调）**：
  1. 以公开中国车牌数据集 **CCPD2019 + CCPD2020**（原生带精准 `license_plate` 框）为主体，可混入少量自有行车视角实拍帧；
  2. 离线使用高精大模型（如 `yolo11x` / `yolov8x`）批量扫描图片生成伪标签，将 `car/bus/truck/motorcycle` 合并为 `class 0: vehicle`，与原生的 `class 1: license_plate` 合并为 2 类 YOLO 标签；
  3. 基于轻量主干（如 `yolov8n.pt`）抽取 2~5 万张覆盖昼夜/雨雾的图片微调 50~100 epochs，导出静态 shape（无内置 NMS）ONNX 后按 2.1 节命令转为 FP16 `.ms`。
- **路线 B（零训练快速备选）**：
  直接采用 `HyperLPR3` 或 `Chinese_license_plate_detection_recognition` 自带的轻量单类车牌检测（部分带 4 角点关键点）ONNX 转 `.ms`；代价是缺少整车框，无法直接框选无牌车或在车尾整框上按比例定位车标区域。

### 2.4 模型存放与开源合规说明

- **放置路径**：将转换后的 `.ms` 文件放置于 `entry/src/main/resources/rawfile/models/`（如 `yolov8n.ms`、`vehicle_plate.ms`、`plate_rec.ms`）。
- **二进制治理**：`.ms` 二进制模型不直接提交至 Git 文本历史，应通过版本化下载脚本或 Git LFS 管理，且单包内置模型须严控体积，禁止将 >30 MB 未量化大模型打入 HAP。
- **开源许可证自查（若计划公开发布商用）**：
  - `HyperLPR3` 采用 **Apache-2.0** 协议，可商用；
  - Ultralytics（`yolov8` / `yolo11`）代码默认 **AGPL-3.0**，闭源商用建议替换为 Apache-2.0 的 **YOLOX-nano** 或 **PP-YOLOE-s** 同理微调；
  - **CCPD** 数据集标注限科研/学术用途，商用发布前应替换为自有行车采集或具备商用授权的数据集重新微调。

---

## 3. 构建、单测与真机验证命令

在配置好 DevEco Studio 命令行工具（`hvigorw` / `ohpm`）的环境下执行：

```bash
# 1. 安装 OHPM 依赖
ohpm install --all

# 2. 编译 HAP
hvigorw assembleHap --mode module -p product=default -p buildMode=debug --no-daemon

# 3. 运行 Hypium 单元测试（真机/本地测试配置视工程测试类型而定）
hvigorw test --mode module -p module=entry@default --no-daemon
```

---

## 4. 真机车载验证清单

- [ ] **权限验证**：首次启动弹出相机与定位授权说明，拒绝后应有清晰引导且不崩溃。
- [ ] **双流与内存检查**：开启 DevEco Profiler 观察连续识别 15 分钟内存曲线，确认无 `PixelMap` 持续攀升。
- [ ] **车牌解析抽测**：使用道路实拍图或实车测试，核对 7 位蓝/黄牌、8 位新能源绿牌及误识过滤效果。
- [ ] **横竖屏切换**：将手机横置放置于支架位置，确认预览区与记录区自动切换为左右 50%/50% 分栏且文本不截断。
- [ ] **温控触发检查**：验证模拟或真实升温至 `WARM` / `HOT` 等级时，抽帧间隔自动拉长或触发推理暂停横幅。
