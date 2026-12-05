<p align="center">
  <img src="docs/images/banner.svg" alt="Triton2TPU — From Triton kernels to edge deployment" width="100%">
</p>

<h1 align="center">Triton2TPU</h1>

<p align="center"><strong>将受支持的 Triton 程序编译到边缘 TPU</strong></p>
<p align="center"><em>A C++/MLIR compiler from static Triton programs to CV181X deployment packages.</em></p>

<p align="center">
  <img alt="Version" src="https://img.shields.io/badge/version-0.2.0rc1-536dfe">
  <a href="LICENSE"><img alt="Original code: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="C++17" src="https://img.shields.io/badge/C%2B%2B-17-00599c">
  <img alt="MLIR20" src="https://img.shields.io/badge/MLIR-20-6554c0">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%20%7C%203.10-3776ab">
  <img alt="Target" src="https://img.shields.io/badge/target-CV181X-009688">
  <img alt="Status" src="https://img.shields.io/badge/status-release%20candidate-e59b22">
</p>

<p align="center">
  <a href="#安装">安装</a> ·
  <a href="#编译用户模型">编译用户模型</a> ·
  <a href="docs/SUPPORT.md">支持范围</a> ·
  <a href="#项目实测">项目实测</a> ·
  <a href="#其他入口">文档</a>
</p>

---

## 版本说明

**`release/0.2` · 0.2.0rc1 · 发布候选**

此分支提供 Python 前端、C++/MLIR 编译器源码、锁定依赖和用户示例。开发历史与完整实验工具保留在 `main`。维护者已于2026-12-05完成本版本全新 checkout 的安装与使用手动验收，通用 Add→ReLU 部署包编译及 Top/TPU/CModel 对 NumPy 比对通过。

将受支持的静态 Triton 程序编译为 CV181X BF16 `.cvimodel`，用于 Milk-V Duo S 对应 TPU Runtime。源码版本 **0.2.0rc1**，发布候选分支 **release/0.2**。

```text
Triton 模型源码 + 静态输入规格 + 可选冻结权重
    → 真实 TTIR / 调用图
    → C++ MLIR 语义分析与 Top IR
    → 官方 TPU-MLIR 后端
    → model.cvimodel
```

Python 前端、C++/MLIR 编译器和示例源码均在本分支。当前支持限定静态子集，范围及精度约束见 [SUPPORT](docs/SUPPORT.md)。版本号仍保留0.2.0rc1；安装与通用 Add→ReLU 流程已通过维护者手动验收。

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

## 项目实测

下表为项目已有开发实验：同批 100 张 ImageNetV2，ResNet18、batch=1、内部 BF16。本发布候选的安装与通用 Add→ReLU 使用流程另已通过维护者手动验收。

| 路线 | Top-1 | Top-5 | 冷启动进程平均 | 常驻 forward 平均 |
| --- | --- | --- | --- | --- |
| 官方 ONNX → TPU | 59% | 78% | 160.41 ms | 47.72 ms |
| Triton2TPU → TPU | 59% | 78% | 160.21 ms | 47.70 ms |

两路线 Top-1 预测一致率 **100%**，logits 平均相对 L2 差异 **0.366%**。冷启动含进程、模型加载和文件 IO；常驻计量预热后的阻塞 forward。均在板端本地计时，不计 SSH。两条路线来自独立轮次，不将微小差别解释为性能提升。

此前 ImageNetV2 10,000 张 CModel 评测中，官方 ONNX / Triton 转换路线 Top-1 分别为 **57.28% / 57.21%**，预测一致率 **99.53%**；这与 100 张实板实验是独立的样本集和执行环境。

## 致谢与许可

基于 Triton、LLVM/MLIR、TPU-MLIR 和 Milk-V SDK 构建，是独立项目。项目自有代码采用 [Apache-2.0](LICENSE)；ResNet18 参考实现保留 BSD-3-Clause，见 [NOTICE](NOTICE)。第三方依赖与 SDK 不由本项目重新授权；完整清单、分发要求及尚未确认的 SDK 授权见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
