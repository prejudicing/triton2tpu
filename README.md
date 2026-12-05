# Triton2TPU

面向 CV181X / Milk-V Duo S 的静态 Triton 编译器。Python 前端导出真实 TTIR 和调用图，C++/MLIR 分析访存、Mask、SSA 与归约并生成 Top IR，复用官方 TPU-MLIR 后端输出 BF16 `.cvimodel`。

当前目录是 **main 开发主线**。源码版本为 `0.2.0rc1`；新发布候选分支为 `release/0.2`，保留旧 `release/0.1`。发布候选的全新 checkout 安装及使用验收由维护者手动完成，不能将既有开发测试视为本版本发布验收。

## 用户入口

- 安装与命令：[docs/USAGE.md](docs/USAGE.md)。`python3 install.py` 构建原生工具并创建隔离环境，完成后执行 `source .local/env.sh`。
- 从模型源码编译：[通用导出接口](docs/GENERIC_EXPORT.md)及[通用模型示例](examples/generic_model/README.md)。
- 独立示例测试：[examples/README.md](examples/README.md)；编译器命令只生成部署包，不执行推理。
- 目标和语言边界：[docs/SUPPORT.md](docs/SUPPORT.md)。仅支持公布的静态子集，不承诺任意 Triton 或原 GPU 优化性能。
- 实板调用：[tools/board](tools/board/README.md)、[SDK](third_party/README.md)及[Add 板测](examples/add/BOARD_TEST.md)。

## 开发工程

| 目录 | 职责 |
| --- | --- |
| `src/triton2tpu/` | Python API、静态模型前端、CLI 和官方后端驱动 |
| `compiler/include/`、`compiler/lib/`、`compiler/tools/` | C++/MLIR IR、语义分析、转换 Pass 和原生工具 |
| `compiler/test/`、`compiler/scripts/` | 真实 TTIR 夹具、原生回归和独立端到端实验 |
| `examples/` | 用户编译、独立推理和部署示例 |
| `environments/` | 分别锁定的 GPU 前端和 TPU-MLIR 后端环境 |
| `docs/`、`work_stage/` | 使用说明、设计与能力清单、开发路线 |
| `tools/board/` | 与编译器分离的 SSH 板端运行工具 |
| `tools/release/` | 发布文件清单及发布分支准备工具，仅保留在开发主线 |
| `third_party/` | 固定版本板端 SDK 及来源信息 |
| `01-environment-validation/` | 最初环境与两端最小验证 |
| `02-four-routes/` | Add 的 PyTorch/Triton 四路线实验 |
| `03-ttir-to-cmodel/` | Python 转换原型、独立算子与残差网络实验 |
| `04-resnet18-validation/` | 预训练 ResNet18、ImageNetV2 及精度归因实验 |

01～04 保留原路径，避免破坏历史复现脚本。`my_test/` 为早期学习实验。`.venv*`、`.local`、`output`、各级 `build/results/assets/datasets` 均为本地目录，不进入发布文件清单。

## 已有验证证据

- 1035 项原生检查、152 个新增 GPU/CModel 配置与144个旧配置回归通过，最终二进制296例 Top 与证明一致，见[静态轴归约升级](docs/AXIS_REDUCTIONS.md)。两个低方差 Norm 精度超限例保留，未放宽阈值。
- ResNet18 在 ImageNetV2 全量10,000张的两路线评测及 BN 折叠归因，见[批量评测](04-resnet18-validation/BATCH_TEST.md)。
- Add 与 ResNet18 100张实板验收、冷启动与常驻测试，见[ResNet18 示例](examples/resnet18/README.md)。

上述均为已有开发实验。详细范围、失败记录及本地产物位置以对应报告为准。

开发、合并和发布准备见[开发指南](docs/DEVELOPMENT.md)，转换清单见[work_stage](work_stage/README.md)。
