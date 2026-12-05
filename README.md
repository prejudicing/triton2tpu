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
  <a href="#快速开始">快速开始</a> ·
  <a href="#编译流程">编译流程</a> ·
  <a href="#支持范围">支持范围</a> ·
  <a href="#验证与实测">验证与实测</a> ·
  <a href="#文档与示例">文档与示例</a>
</p>

---

## 最新进展

| 日期 | 更新 |
| --- | --- |
| 2026.12.05 | **1000张实板对照完成**：官方ONNX和自研路线均完成冷启动/常驻测试，Top-1均57.4%，预测一致率99.8%；替换此前100张主结果。 |
| 2026.12.05 | **静态轴归约扩展**：rank2/rank3 各静态轴、非连续布局与组合归约；累计 1,035 项原生检查通过。见[支持范围](docs/SUPPORT.md)。 |
| 2026.12.05 | **发布候选 `0.2.0rc1`**：`release/0.2` 提供精简源码与用户示例。维护者已完成全新 checkout 的安装与使用手动验收，通用 Add→ReLU 编译及 Top/TPU/CModel 独立比对通过。 |

## 项目介绍

Triton2TPU 为受支持的静态 Triton 程序提供一条面向 **CV181X / Milk-V Duo S** 的编译路径。Python 前端导出真实 TTIR、调用契约、图连接和冻结权重，C++/MLIR 分析计算语义并生成 Top IR，随后复用官方 TPU-MLIR 后端输出 BF16 `.cvimodel`。

这为手写 Triton kernel 提供了标准 ONNX 模型导入之外的入口。当前实现面向明确公布的静态子集，支持独立 kernel 与显式组合模型，并已完成适配后的 Triton ResNet18 实板验证。

- **真实 IR 转换**：分析 SSA、访存索引、Mask、循环与归约，证明支持范围内的张量语义。
- **源码到部署包**：通用静态模型接口自动生成调用图和契约，无需用户手写 `graph.json` 或 `invocation.json`。
- **阶段产物可见**：保留 TTIR、Top/TPU IR、后端 IR 和编译日志，便于学习与调试。
- **编译与执行分离**：编译器输出部署包，独立工具完成 CModel 验证或实际板端运行。

## 快速开始

在仓库根目录执行。当前开发平台为 **Ubuntu 24.04 x86_64 / WSL**，需要 C++17 编译器、CMake ≥ 3.20、Ninja、uv、LLVM/MLIR 20 开发文件，以及当前 Triton CUDA 前端所需的 NVIDIA GPU/驱动。

### 1. 构建安装

```bash
python3 install.py
source .local/env.sh
triton2tpu --version
```

默认 MLIR 路径为 `/usr/lib/llvm-20/lib/cmake/mlir`；其他位置可通过 `--mlir-dir` 指定。安装目录须尚未存在，首次安装需要联网下载依赖。安装会构建 C++ 工具，并创建 GPU 前端 Python 3.11 和 TPU-MLIR 后端 Python 3.10 两个锁定环境。详见[命令与依赖说明](docs/USAGE.md)。

保留旧安装时，使用新的安装目录：

```bash
python3 install.py --prefix "$PWD/.local-v02"
source .local-v02/env.sh
```

`--offline` 仅适用于所需 Python、依赖及构建资源已经缓存的情况。


### 2. 编译一个 Triton 模型

[示例源码](examples/generic_model/model.py) 用两个真实 Triton kernel 组合 Add → ReLU：

```bash
triton2tpu compile examples/generic_model/model.py \
  --entry model \
  --input x=1,1,1,1025 --input y=1,1,1,1025 \
  --finite-values \
  --output output/generic-add
```

输出为 `output/generic-add/model.cvimodel`。命令只编译，不执行参考计算或推理；输出目录保留中间 IR 和日志，已有目录不覆盖。

如需独立检查这个示例：

```bash
python examples/generic_model/check_add.py --model-dir output/generic-add
```

该脚本另行准备输入、运行 Top/TPU interpreter/CModel，并与独立 NumPy 参考严格比较。重复编译时选择新的输出目录，检查脚本中的 `--model-dir` 与之保持一致。


### 3. 编译已适配的 ResNet18

准备官方预训练权重，然后编译：

```bash
mkdir -p assets/weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth \
  -o assets/weights/resnet18-f37072fd.pth

triton2tpu compile-resnet18 \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --input-shape 1 3 224 224 \
  --output output/resnet18
```

部署包已包含模型执行信息和冻结权重，板端另行提供运行时输入。模型源码、预处理及独立测试入口见 [ResNet18 示例](examples/resnet18/README.md)。

## 编译流程

```mermaid
flowchart LR
    A["Triton 源码 + 静态输入规格 + 权重"] --> B["Python 静态导出"]
    B --> C["TTIR + 调用图 / 契约"]
    C --> D["C++ / MLIR 语义分析与转换"]
    D --> E["Top IR"]
    E --> F["官方 TPU-MLIR 后端"]
    F --> G["model.cvimodel"]
```

| 路线 | 前端与转换入口 | 共同后端 |
| --- | --- | --- |
| 官方 ONNX 路线 | PyTorch → ONNX → 官方 OnnxConverter → Top IR | TPU-MLIR → `.cvimodel` → TPU Runtime |
| Triton2TPU 路线 | Triton → TTIR → 本项目 C++/MLIR Pass → Top IR | TPU-MLIR → `.cvimodel` → TPU Runtime |

TPU 后端会重新优化和调度计算，不能将此路线理解为原 GPU 分块优化的直接保留。模型图来自显式静态导出协议，目前不是任意 Python/PyTorch 代码的自动捕获。

## 支持范围

| 类别 | 已适配的静态计算范围 |
| --- | --- |
| 逐元素 | 算术、激活、比较、where、布尔逻辑、广播与 SSA 组合 |
| 布局与归约 | reshape/transpose、可证明的非负 stride/offset；rank2/rank3 各静态轴 sum/max/mean |
| Softmax / Norm | 稳定 Softmax、LayerNorm/RMSNorm 及受支持的仿射组合 |
| MatMul | 基于 `tl.dot` 的静态分块与可证明 K-loop、batch 广播、转置、bias/ReLU |
| Conv / Pool | 可证明的 NCHW 窗口读取与通道累加、group/depthwise/dilation、固定窗口池化、GlobalAvgPool、FC |
| 模型 | 显式静态图组合、冻结参数、多输出图；已适配 ResNet18 |

**支持某种运算不意味着支持它的任意 Triton 写法。** 地址、循环、Mask、布局和数据关系均须落在分析器可证明的范围内。动态 shape、任意控制流、跨 program 原子归约、透明 TPU JIT 等仍不支持。

目标内部计算为 BF16；源 FP16/BF16、一般比较等需要显式精度策略。归约顺序、舍入和 LUT 会影响数值，已记录低方差 Norm 的精度超限输入。完整约束见 [SUPPORT](docs/SUPPORT.md)。

## 验证与实测

### ResNet18 · 实际板端 · 1,000 张 ImageNetV2

相同 checkpoint、相同预处理输入、1000类每类一张，batch=1、内部BF16。两条路线在本次实验中重新编译；官方ONNX不经过TTIR Pass，不人为统一BN折叠参数。各路线冷启动和常驻均完成1000张，共4000次正式样本推理。

| 部署路线 | Top-1 | Top-5 | 冷启动进程平均 | 常驻 forward 平均 |
| --- | --- | --- | --- | --- |
| 官方 ONNX → TPU | 57.4% | 78.3% | 161.46 ms | 47.68 ms |
| Triton2TPU → TPU | 57.4% | 78.3% | 160.82 ms | 47.69 ms |

两路线 **Top-1 预测一致率 99.8%**，正确的574张完全相同；另外2张预测不同但均为双方错误。logits平均相对L2差异 **0.3707%**，最大 **0.6164%**。各路线的1000张冷启动/常驻输出按FP32原始位模式逐位相同；全部通过既定数值规则。

时间直接在板端测量，不含SSH、上传、无损解压或输入准备。冷启动是新建官方runner进程，含模型加载、NPZ读写和退出，保留OS文件缓存；常驻预热3次后计量阻塞forward。两路线依次运行、未锁频，不将微小耗时差异解释为性能提升。1000张是ImageNetV2平衡子集，不是原ImageNet验证集或全部10,000张。

方法、复现及结果见 [1000张配对实板实验](https://github.com/prejudicing/triton2tpu/blob/main/examples/resnet18/PAIRED_BOARD_TEST.md)。旧100张结果保留为[历史记录](https://github.com/prejudicing/triton2tpu/blob/main/docs/history/RESNET18_BOARD_100.md)，不再作为主表。

### ResNet18 · CModel · 10,000 张 ImageNetV2

| 部署路线 | Top-1 | Top-5 |
| --- | --- | --- |
| 官方 ONNX → CModel | 57.28% | 79.83% |
| Triton 转换路线 → CModel | 57.21% | 79.83% |

Top-1 差距 **0.07 个百分点**，预测一致率 **99.53%**。这是此前完整数据集的软件仿真评测，与上面的 1000 张实板实验分别记录；另通过控制变量实验分析了 BN 折叠浮点运算顺序的影响。详见[main 中的精度分析](https://github.com/prejudicing/triton2tpu/blob/main/04-resnet18-validation/PRECISION_ANALYSIS.md)。

原生语义与回归覆盖 **1,035 项检查**，并保留真实 TTIR、GPU/CModel 对照及已知失败输入，见[main 中的静态轴归约记录](https://github.com/prejudicing/triton2tpu/blob/main/docs/AXIS_REDUCTIONS.md)。上述为已有开发实验，**维护者已完成新发布候选的全新安装与使用手动验收，通用 Add→ReLU 编译及独立数值比对通过**。

## 文档与示例

| 入口 | 内容 |
| --- | --- |
| [安装与命令](docs/USAGE.md) | CLI、Python API、依赖和排错 |
| [通用模型导出](docs/GENERIC_EXPORT.md) | 装饰器、静态输入、冻结权重与模型组合 |
| [支持范围](docs/SUPPORT.md) | 算子语义、布局和精度约束 |
| [用户示例](examples/README.md) | 编译与独立验证入口 |
| [通用 Triton 模型](examples/generic_model/README.md) | 逐元素、归约、MatMul、Attention 和卷积示例 |
| [Add 板端测试](examples/add/BOARD_TEST.md) | 从编译到硬件运行的手动步骤 |
| [板端工具](tools/board/README.md) | SSH/SCP 自动运行和 C API 常驻计时 |
| [第三方 SDK](third_party/README.md) | 板端 SDK、来源和许可说明 |

## 开发与发布

当前为 **release/0.2 发布候选分支**，版本 `0.2.0rc1`。本分支保留用户需要的编译器源码、安装配置、文档及示例；完整开发源码、测试夹具和历史实验保留在 [main](https://github.com/prejudicing/triton2tpu/tree/main)。旧 `release/0.1` 保留。

| 目录 | 内容 |
| --- | --- |
| `src/triton2tpu/` | Python 前端、CLI、编译编排及已适配的 ResNet18 |
| `compiler/` | C++/MLIR 类型、分析、转换 Pass、原生工具及 CMake |
| `environments/` | 两套隔离依赖与锁文件 |
| `examples/` | 用户模型与独立验证入口 |
| `tools/board/`、`third_party/` | 板端调用工具、SDK及来源说明 |
| `docs/` | 用户接口与支持说明 |
| `licenses/` | 许可原文、来源及依赖清单 |

权重、数据集、虚拟环境、构建目录和生成的部署产物不随本分支分发。开发记录与历史实验的链接明确指向 main，不要求在发布分支中存在这些目录。提交问题时请附源码、输入规格、版本、完整命令及失败日志。

## 致谢与许可

本项目基于 [Triton](https://github.com/triton-lang/triton)、[LLVM/MLIR](https://github.com/llvm/llvm-project)、[TPU-MLIR](https://github.com/sophgo/tpu-mlir) 及 [Milk-V SDK](https://github.com/milkv-duo/tpu-sdk-sg200x) 构建，是独立项目。

项目自有代码采用 [Apache-2.0](LICENSE)；ResNet18 参考实现保留 BSD-3-Clause，见 [NOTICE](NOTICE)。第三方依赖与 SDK 不由本项目重新授权；完整清单、分发要求及尚未确认的 SDK 授权见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

Python 包许可证表达式为 `Apache-2.0 AND BSD-3-Clause`。Milk-V SDK 整包及供应商二进制的再分发授权尚未确认，CUDA 等组件另有专有许可，不能把所有依赖统一认定为 Apache-2.0 或全部开源。
