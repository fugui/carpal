# M3 作战卡：NDK 加速、联合模型与车载防过热打磨

## 目标
优化极端车载场景下的性能、功耗与热稳定性，完善用户隐私控制，达到长期日常通勤可用标准。

---

## 任务拆解

- [ ] **T3.1 C++ NDK 图像与后处理加速**
  - 引入 Native C++ 模块（Node-API），将 YUV→RGB、Letterbox 缩放、YOLO 输出张量解码与 NMS 下沉至 C++ 层。
  - 对比验证端到端单帧耗时下降至 `<= 180ms`，消除 ArkTS GC 抖动。
- [ ] **T3.2 车辆 + 车牌联合检测模型升级**
  - 接入包含 `vehicle` 与 `license_plate` 类别的轻量化微调 `.ms` 模型，优先裁剪车牌精确框送入 OCR。
- [ ] **T3.3 温控自适应保护 (`ThermalGuard`)**
  - 注册 `@kit.BasicServicesKit` 的 `thermal.registerThermalLevelCallback`。
  - 实现 `NORMAL` / `WARM_THROTTLED` / `HOT_SUSPENDED` 三档策略切换，并在 UI 顶部展示温和的温控状态横幅。
- [ ] **T3.4 隐私设置与存储清理页面**
  - 提供“仅存车牌不存图”开关、缩略图保留天数配置以及“一键清空全部历史记录”功能。

---

## 阶段验收门禁
1. 车载或模拟高亮高负载连续运行 30 分钟，内存稳定 `< 200 MB`，触发 `WARM`/`HOT` 时按预期降频/熔断且无闪退。
2. 隐私设置“一键清空”后，RDB 三表记录与沙箱 `snapshots/` 目录均为空。
