# CarPal 车伴（HarmonyOS NEXT）研发路线图 (Roadmap)

本文档规划项目从工程骨架搭建到端侧车载落地的三个核心里程碑（M1 ~ M3）、依赖顺序与量化验收门禁。

---

## 1. 里程碑依赖拓扑

```mermaid
flowchart LR
    M0["M0: 工程骨架与 SDD 基线<br/>(当前已完成)"] --> M1["M1: 端侧相机与视觉识别 MVP<br/>CameraKit + MindSpore + CoreVisionKit"]
    M1 --> M2["M2: 同行状态机、定位与 RDB 持久化<br/>投票纠错 + 行程/车辆/历史回溯"]
    M2 --> M3["M3: NDK 加速、联合模型与车载防过热<br/>Node-API + 联合检测 + ThermalGuard + 隐私治理"]
```

---

## 2. 量化质量与性能门禁

| 指标项 | M1 基线目标 | M2 目标 | M3 终验目标 |
| :--- | :--- | :--- | :--- |
| **车辆检测 + OCR 端到端耗时**（中高端鸿蒙真机） | <= `350ms` / 分析帧 | <= `300ms` / 分析帧 | <= `180ms` / 分析帧（NDK + 联合模型） |
| **相机预览帧率** | >= `28 fps` | >= `28 fps` | >= `30 fps`（零明显卡顿） |
| **车牌解析单元测试通过率** | `100%` | `100%` | `100%`（含状态机与 RDB 仓储单测） |
| **连续运行 30 分钟内存增长** | 无 `PixelMap` 泄漏 | 稳定 `< 250 MB` | 稳定 `< 200 MB` |
| **温控自动降频触发准确性** | 手动可观测 | 接入车速降频 | `WARM`/`HOT` 级别切换实时响应 |

---

## 3. 作战卡清单

- **M1**：[02-m1-camera-and-vision-mvp.md](./02-m1-camera-and-vision-mvp.md)
- **M2**：[03-m2-tracking-location-and-rdb.md](./03-m2-tracking-location-and-rdb.md)
- **M3**：[04-m3-ndk-thermal-and-polish.md](./04-m3-ndk-thermal-and-polish.md)
