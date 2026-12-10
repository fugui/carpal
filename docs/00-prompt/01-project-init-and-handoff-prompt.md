# 项目初始化与阶段接力指令（Handoff Prompt）

本文档用于在新会话中接力推进 CarPal 车伴（HarmonyOS NEXT）从 M1 到 M3 的开发实施，确保上下文无损衔接。

---

## 接力提示词模板

```text
请先阅读本仓库根目录 AGENTS.md、docs/README.md 以及目标里程碑对应的文档：
1. 需求与边界：docs/01-features/01-feature-matrix.md
2. 架构与算法：docs/02-design/01-system-architecture.md、docs/02-design/02-ai-vision-pipeline.md、docs/02-design/03-database-schema.md
3. 模块契约：docs/03-api/01-module-contracts.md
4. 里程碑作战卡：docs/04-tasks/01-roadmap.md 及当前执行的 M1/M2/M3 任务卡

执行规则：
- 严格遵循 ArkTS Stage 模型（API 12+）与单向依赖分层（pages -> services -> data/utils）。
- 遵循 TDD：先在 entry/src/test/ 编写或补全 @ohos/hypium 单元测试（覆盖正常、边界、异常与噪声），再完成业务代码。
- 严禁在主线程做模型推理、图像像素遍历或同步重型 I/O；所有 Image / PixelMap 用毕立即 release()。
- 严禁加入任何云端上报逻辑，保持 100% 本地离线处理。
- 完成当前 Milestone 后，更新对应 docs/04-tasks/ 勾选状态并用简体中文提交。

当前待执行阶段：[填写 M1 / M2 / M3]
```
