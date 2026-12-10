# ADR-01：HarmonyOS 端侧 AI 视觉技术栈选型

- **状态**：已采纳（Accepted）
- **日期**：2026-12-10
- **关联文档**：[02-ai-vision-pipeline.md](../02-design/02-ai-vision-pipeline.md)

---

## 背景
Android 原型仓（`fugui/carpal`）采用 **ONNX Runtime（CPU）+ `yolo11m.onnx`（76.9 MB）+ 手写 PaddleOCR 三段式模型（13 MB）**。在手机端连续行车场景下存在明显局限：
1. 纯 CPU 跑大号模型功耗高、帧耗时久，挡风玻璃下暴晒极易过热降频；
2. 安装包体积膨胀接近 90 MB，且需在应用层维护复杂的 DBNet 连通域轮廓提取与 CTC 解码代码。

## 决策
在 HarmonyOS NEXT 版本中：
1. **目标检测**：采用 **`@kit.MindSporeLiteKit` + NNRt（NPU 加速）** 运行轻量化 `.ms` 模型（如 `yolo11n` 量化版，约 3~6 MB）。
2. **文字识别**：首选 **`@kit.CoreVisionKit`（`textRecognition`）** 系统级离线 OCR 能力。
3. **图像预处理与解码**：M3 阶段下沉至 **C++ NDK（Node-API）**。

## 后果与权衡
- **正向收益**：
  - 充分调用麒麟芯片 NPU 算力，降低 CPU 负载与发热；
  - 免除内置大型 OCR 模型文件与维护底层后处理代码，显著缩小 HAP 包体；
  - 架构保持 `IOcrEngine` 抽象接口，若未来在复杂夜间/逆光车牌场景下需要更高召回率，可平滑替换或补充专项轻量 `.ms` 车牌识别模型。
- **约束代价**：
  - NNRt 与 `CoreVisionKit` 强依赖真机硬件与系统能力，调试与验收必须在 HarmonyOS NEXT 真机上执行；
  - 需建立从 PyTorch/ONNX 到 `.ms` 格式的模型转换规范（见 `06-ops/01-dev-setup-and-verification-guide.md`）。
