# CarPal 车伴（HarmonyOS NEXT 版）

**CarPal 车伴** 是一款运行于 **HarmonyOS NEXT（API 12+ / Stage 模型）** 的纯端侧车载同行车辆记录应用。手机架设于车内前挡风玻璃后，利用后置摄像头实时识别同行车辆、车牌与车尾车型标识，结合定位与时间状态机统计同行时长与历史相遇次数，全部计算与存储 **100% 本地离线完成**。

---

## 核心技术选型

| 模块 | 选型方案 | 说明 |
| :--- | :--- | :--- |
| 应用架构 | ArkTS + ArkUI（Stage 模型，API 12+） | 横竖屏响应式布局，支持深色车载 HUD 模式 |
| 相机双流 | `@kit.CameraKit` + `@kit.ImageKit` | `XComponent` 预览流 + `ImageReceiver` 720p/1080p AI 分析流 |
| 目标检测 | `@kit.MindSporeLiteKit` + **NNRt（NPU）** | 运行轻量化 `.ms` 模型（如 `yolo11n` 量化版），硬件加速低功耗 |
| 文字识别 | `@kit.CoreVisionKit`（`textRecognition`） | 系统级端侧离线中英文 OCR，支持后续平滑扩展专项车牌模型 |
| 并发加速 | `TaskPool` + C++ NDK（Node-API） | 图像预处理、Box 解码、NMS 逐步下沉至 NDK 层 |
| 定位道路 | `@kit.LocationKit` + `@kit.MapKit` | 获取车速用于动态降频采样，低频逆地理编码解析道路名称 |
| 本地存储 | `@kit.ArkData`（`relationalStore` RDB） | 本地 SQLite 持久化行程、车辆档案与同行明细 |
| 温控保护 | `@kit.BasicServicesKit`（`thermal`） | 监听设备温控等级，自动降频抽帧与限制重负载任务 |

---

## 工程目录结构

```text
carpal-harmony/
├── AGENTS.md                           # AI 协作、SDD/TDD 与编码治理规范
├── README.md                           # 本文件
├── build-profile.json5                 # 工程级构建配置（API 12）
├── hvigorfile.ts                       # 工程级 Hvigor 构建脚本
├── oh-package.json5                    # 工程级 OHPM 依赖配置
├── hvigor/
│   └── hvigor-config.json5             # Hvigor 工具链版本配置
├── AppScope/
│   ├── app.json5                       # 应用包名（com.fugui.carpal）与版本信息
│   └── resources/base/element/string.json
├── entry/                              # 主入口 HAP 模块
│   ├── build-profile.json5
│   ├── hvigorfile.ts
│   ├── oh-package.json5
│   ├── obfuscation-rules.txt
│   └── src/
│       ├── main/
│       │   ├── module.json5            # Stage 模型能力与权限声明
│       │   ├── ets/
│       │   │   ├── entryability/EntryAbility.ets
│       │   │   ├── pages/Index.ets     # 主界面骨架（预览 + 同行记录）
│       │   │   ├── models/CarPalTypes.ets
│       │   │   ├── utils/LicensePlateParser.ets
│       │   │   ├── services/           # 预留：相机/AI/追踪/定位/温控服务
│       │   │   └── data/               # 预留：RDB 仓储实现
│       │   └── resources/
│       │       ├── base/element/       # 字符串与深色车载色值
│       │       ├── base/profile/       # 页面路由 main_pages.json
│       │       └── rawfile/models/     # MindSpore Lite .ms 模型目录
│       └── test/                       # Hypium 单元测试骨架
└── docs/                               # SDD 规范驱动开发文档知识库
    ├── README.md                       # 文档总索引与导航
    ├── 00-prompt/                      # 初始化与接力提示词
    ├── 01-features/                    # 特性矩阵与需求边界
    ├── 02-design/                      # 系统、AI 视觉流水线与数据库设计
    ├── 03-api/                         # 内部模块接口契约
    ├── 04-tasks/                       # M1 ~ M3 路线图与 TDD 作战卡
    ├── 05-adr/                         # 架构决策记录
    └── 06-ops/                         # 开发环境、模型转换与真机验证指南
```

---

## 快速开始

1. 使用 **DevEco Studio 5.0+**（配套 HarmonyOS NEXT API 12+ SDK）打开本目录。
2. 同步 OHPM 依赖后，将转换好的 MindSpore Lite 车辆检测模型放入 `entry/src/main/resources/rawfile/models/`（转换方法见 [开发环境与验证指南](./docs/06-ops/01-dev-setup-and-verification-guide.md)）。
3. 配置自动签名并在真机上运行（模拟器通常不支持 NPU NNRt 与真实后置相机流）。
4. 完整设计规范、接口契约与里程碑拆解请查阅 [文档知识库总索引](./docs/README.md)。
