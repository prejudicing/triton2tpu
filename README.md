# Triton2TPU

将受支持的静态 Triton 程序编译为 CV181X BF16 `.cvimodel`，用于 Milk-V Duo S 对应 TPU Runtime。源码版本 **0.2.0rc1**，发布候选分支 **release/0.2**。

```text
Triton 模型源码 + 静态输入规格 + 可选冻结权重
    → 真实 TTIR / 调用图
    → C++ MLIR 语义分析与 Top IR
    → 官方 TPU-MLIR 后端
    → model.cvimodel
```

Python 前端、C++/MLIR 编译器和示例源码均在本分支。当前支持限定静态子集，范围及精度约束见 [SUPPORT](docs/SUPPORT.md)。本版本为发布候选，尚未完成全新 checkout 的安装与使用验收。

## 安装

从本分支 clone 后进入仓库根目录。需要 Ubuntu24.04 x86_64 / WSL、C++17 编译器、CMake≥3.20、Ninja、uv，以及 LLVM/MLIR20 开发文件。当前前端使用 Triton CUDA 编译链，需要可用的 NVIDIA GPU/驱动。首次安装需联网下载固定版本 Python 和依赖。

```bash
python3 install.py
source .local/env.sh
triton2tpu --version
```

默认使用 `/usr/lib/llvm-20/lib/cmake/mlir`。MLIR 安装在其他位置时，向 `--mlir-dir` 传入实际包含 `MLIRConfig.cmake` 的目录。安装目标必须尚未存在；保留旧安装时可改用新目录：

```bash
python3 install.py --prefix "$PWD/.local-v02"
source .local-v02/env.sh
```

安装会构建原生工具及 Python wheel，并创建 GPU 前端 Python3.11、TPU-MLIR 后端 Python3.10 两个锁定环境。不会修改系统 Python。`--offline` 仅适用于 Python、依赖和构建资源已经缓存的情况。

## 编译用户模型

源码见 [examples/generic_model/model.py](examples/generic_model/model.py)，由两个真实 Triton kernel 组合 Add→ReLU：

```bash
triton2tpu compile examples/generic_model/model.py \
  --entry model --input x=1,1,1,1025 --input y=1,1,1,1025 \
  --finite-values --output output/generic-add
```

结果为 `output/generic-add/model.cvimodel`。前端自动生成 TTIR、调用契约和图连接，不需要用户手写 invocation.json。编译命令不执行参考计算或 CModel；输出目录保留各阶段 IR 和日志，已有目录不覆盖。

如需独立检查这个示例：

```bash
python examples/generic_model/check_add.py --model-dir output/generic-add
```

它另行生成输入、运行 Top/TPU interpreter/CModel 并与 NumPy 参考比较。更多独立测试入口见 [examples](examples/README.md)。

## 其他入口

- [通用模型接口](docs/GENERIC_EXPORT.md)：装饰器、输入规格、冻结参数和 Python API。
- [命令说明](docs/USAGE.md)：`compile`、`compile-kernel`、`compile-model`、`compile-resnet18`。
- [Triton ResNet18](examples/resnet18/README.md)：真实源码、预训练权重编译和独立测试。
- [支持范围](docs/SUPPORT.md)：布局、归约、MatMul、Conv/Pool 及 BF16 精度限制。
- [Add 板端执行](examples/add/BOARD_TEST.md)、[板端调用工具](tools/board/README.md)与[SDK 来源](third_party/README.md)。

## 源码目录

| 目录 | 内容 |
| --- | --- |
| `src/triton2tpu/` | Python API、前端、CLI、后端驱动及已适配的 ResNet18 |
| `compiler/` | C++/MLIR 类型、语义分析、转换 Pass、原生工具及 CMake |
| `environments/` | GPU 和后端依赖配置及锁文件 |
| `examples/` | 用户 Triton 源码、输入准备、独立推理与检查 |
| `docs/` | 用户接口与支持说明 |
| `tools/board/`、`third_party/` | 独立板端运行工具与固定版本 SDK |

模型参数、数据集、虚拟环境和生成产物不随本分支分发。开发历史、原生回归和实验工具保留在 main。上游 SDK 的版权与许可说明按原文件保留，见第三方来源说明。
