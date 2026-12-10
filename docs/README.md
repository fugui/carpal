# CarPal 车伴（HarmonyOS NEXT）文档知识库 (Docs Hub)

本项目严格采用 **SDD (Spec-Driven Development，规范驱动开发) + TDD (Test-Driven Development，测试驱动开发)** 模式。所有需求边界、端侧架构设计、视觉与追踪流水线、数据库模型、内部模块契约、Milestone 作战卡、架构决策记录 (ADR) 与真机验证指南均在此目录统一版本化管理。

---

## 目录分层架构

```text
docs/
├── README.md                                                     # 文档总索引与 SDD/TDD 治理规范
├── 00-prompt/                                                    # 提示词库：项目初始化与阶段接力指令
│   └── 01-project-init-and-handoff-prompt.md                     # 新会话接力实施 M1~M3 的标准指令
├── 01-features/                                                  # 特性与需求边界
│   └── 01-feature-matrix.md                                      # P0/P1/P2 特性矩阵、场景故事与 Non-Goals
├── 02-design/                                                    # 系统与子系统技术架构 (SDD)
│   ├── 01-system-architecture.md                                 # Stage 分层架构、并发线程模型与车载温控治理
│   ├── 02-ai-vision-pipeline.md                                  # CameraKit 双流、MindSpore+NNRt、CoreVisionKit OCR 与同行状态机
│   └── 03-database-schema.md                                     # relationalStore 三表模型 DDL、索引策略与图片清理规范
├── 03-api/                                                       # 内部模块接口契约
│   └── 01-module-contracts.md                                    # 核心 Service/Repository 接口定义与统一错误码
├── 04-tasks/                                                     # TDD 实施路线图与验收作战卡 (M1 ~ M3)
│   ├── 01-roadmap.md                                             # 总路线图、依赖拓扑、量化性能指标与阶段门禁
│   ├── 02-m1-camera-and-vision-mvp.md                            # M1：相机双流、NPU 车辆检测、OCR 与 HUD 主界面
│   ├── 03-m2-tracking-location-and-rdb.md                        # M2：多帧投票、同行会话状态机、GPS 与 RDB 落库
│   └── 04-m3-ndk-thermal-and-polish.md                           # M3：NDK 加速、联合模型、温控降频与隐私合规打磨
├── 05-adr/                                                       # 架构决策记录 (ADR)
│   ├── 01-harmonyos-ai-stack-selection.md                        # ADR-01：选用 MindSporeLiteKit+NNRt 与 CoreVisionKit 替代 ONNX/PaddleOCR
│   └── 02-local-first-privacy-and-storage.md                     # ADR-02：100% 端侧本地处理与 RDB 存储隐私决策
└── 06-ops/                                                       # 环境搭建、模型转换与真机验证指南
    └── 01-dev-setup-and-verification-guide.md                    # DevEco 5.x 配置、converter_lite 转 .ms 模型与真机压测清单
```

---

## 快速导航（按角色与任务）

| 场景 | 推荐入口 |
| :--- | :--- |
| **新会话接力实施 M1~M3** | [01-project-init-and-handoff-prompt.md](./00-prompt/01-project-init-and-handoff-prompt.md) |
| **确认产品功能边界与优先级** | [01-feature-matrix.md](./01-features/01-feature-matrix.md) |
| **理解整体分层与并发模型** | [01-system-architecture.md](./02-design/01-system-architecture.md) |
| **深入 AI 检测、OCR 与同行状态机** | [02-ai-vision-pipeline.md](./02-design/02-ai-vision-pipeline.md) |
| **查阅 RDB 数据库建表与索引** | [03-database-schema.md](./02-design/03-database-schema.md) |
| **对接内部模块接口契约** | [01-module-contracts.md](./03-api/01-module-contracts.md) |
| **查看里程碑排期与量化门禁** | [01-roadmap.md](./04-tasks/01-roadmap.md) |
| **开始 M1 编码实施** | [02-m1-camera-and-vision-mvp.md](./04-tasks/02-m1-camera-and-vision-mvp.md) |
| **审阅技术选型背景与权衡** | [01-harmonyos-ai-stack-selection.md](./05-adr/01-harmonyos-ai-stack-selection.md) |
| **准备 DevEco 环境与 `.ms` 模型** | [01-dev-setup-and-verification-guide.md](./06-ops/01-dev-setup-and-verification-guide.md) |

---

## 文档与工程治理规则

1. **双位数字编号递进**：一级目录采用 `00-` ~ `06-` 双位数字前缀，内部文档统一采用 `01-xxx.md` 编号（`docs/README.md` 除外）。
2. **契约先行，实现对齐**：调整接口或表结构时，同步修订 `03-api/01-module-contracts.md` 与 `02-design/03-database-schema.md`，确保代码、测试与文档三者一致。
3. **TDD 闭环推进**：每个 Milestone 均按 `Red -> Green -> Refactor` 推进，对应单测与真机验证全部通过后方可勾选作战卡并提交。
