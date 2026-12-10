# 开发环境搭建、模型转换与真机验证指南

本文档指导如何搭建 HarmonyOS NEXT 开发环境、准备 `.ms` 车辆检测模型以及开展真机调试与车载压测验证。

---

## 1. 开发工具与环境要求

- **IDE**：DevEco Studio 5.0+（含 HarmonyOS NEXT API 12+ SDK、ArkTS 工具链、Hvigor 5.0+）。
- **测试设备**：搭载 HarmonyOS NEXT 的真机（建议具备 NPU 支持以便启用 NNRt）。
  > 注意：模拟器通常缺少完整 NNRt NPU 驱动与真实后置道路相机流，仅适合检查静态 UI 布局；核心视觉链路须在真机验证。

---

## 2. YOLO 模型转 MindSpore Lite (`.ms`)

推荐从轻量级模型 `yolo11n`（或 `yolov8n`）起步，避免直接搬运原 Android 仓的 `yolo11m`（77 MB）。

1. **导出静态输入尺寸 ONNX**（建议 `640×640`，`simplify=True`）：
   ```bash
   yolo export model=yolo11n.pt format=onnx imgsz=640 simplify=True opset=12
   ```
2. **使用 MindSpore Lite `converter_lite` 转换为 `.ms`**：
   ```bash
   converter_lite \
     --fmk=ONNX \
     --modelFile=yolo11n.onnx \
     --outputFile=yolo11n \
     --inputShape="images:1,3,640,640"
   ```
   > 若需进一步压缩体积与提升 NPU 吞吐，可在 `converter_lite` 中配合 `--configFile` 开启 INT8 量化校准。
3. **放置模型文件**：
   将生成的 `yolo11n.ms` 复制到 `entry/src/main/resources/rawfile/models/yolo11n.ms`。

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
