# Triton2TPU

板端配套：[Milk-V SG200X SDK](third_party/README.md) 已作为普通目录纳入父仓库，包含 RISC-V `model_runner`、runtime 库和接口头文件，无需再 clone 子仓库；已完成当前板端SDK传输和runner启动检查，模型推理验证待进行。

最新：[P2 标量、多输入和 rank 接口](docs/POINTWISE_EXTENDED.md) 已支持向量/矩阵逻辑形状；273项原生检查和45个新部署/执行用例通过。BF16 标量路径包含官方 LUT 近似，精度边界单独记录。

最新升级：[P1 可组合逐元素表达式](docs/POINTWISE_DAG.md)，支持一个 kernel 内多步 Add/Sub/Mul/ReLU、分支与共享值。222项原生检查及16个目标模型受控数值比较通过。

当前开发分支：`dev/generic-model-export`。新接口说明见 [通用静态模型导出](docs/GENERIC_EXPORT.md)，示例见 [examples/generic_model](examples/generic_model/README.md)。前端从符号张量和 kernel 调用自动生成图及契约，编译命令不执行推理。`release/0.1` 保持独立。

开发包现使用根目录 `src/`、`pyproject.toml` 和固定 GPU dev 依赖组；旧的 `uv run --locked` GPU 工作流保留，后端仍为独立 Python3.10 环境。以下历史实验记录按其原阶段保留，旧实验的 `--run` 不属于新的纯编译接口。

PyTorch/Triton 对照示例：[ResNet18 模型定义与图片推理](examples/pytorch_resnet18/README.md)，展示 BasicBlock、完整 forward、Triton kernel 与权重加载过程。

该示例新增 `compile.py` 整模型入口：从本地原始权重/图片与 Triton 模型源码重新生成 TTIR、图、契约和 `.cvimodel`，全部产物集中到一个输出目录，支持一条命令编译并验证 CModel。

开发阶段入口：[work_stage/](work_stage/README.md)，包含当前转换清单、源码/目标支持边界和后续扩展优先级。

新增：[用户 Triton 源码直接编译入口](compiler/SOURCE_ENTRY.md)，自动选择已有原生转换并生成 `.cvimodel`；8 个源码案例通过 GPU/CPU/Top/Tpu/CModel 精确验证，仍限定支持子集。


面向 Milk-V Duo S / SG2000 的受限 Triton TTIR → TPU-MLIR 编译器项目。正式 C++/MLIR 工程入口为 [compiler/](compiler/README.md)，已有 Python 原型与验证记录保留在01～04目录。项目范围见 [项目计划](triton2tpu.md)。

原生编译器已完成 [受限ResNet18图串联](compiler/MODEL_COMPILER.md)：48个真实TTIR、1个显式View及42个常量经C++重新验证并组装，受控模型和三张真实权重图片通过CModel，真实图片输出与旧Python转换路线逐位一致。131项原生检查通过；本阶段未重跑10,000张数据集，原有41个独立算子模型记录保留。

## 目录

```text
triton2tpu/
├── work_stage/                 # 统一转换能力清单、开发优先级与验收条件
├── compiler/                   # 正式 C++/MLIR 工程：Dialect、Pass、CLI、语义回归
├── 01-environment-validation/    # 环境配置、两端最小验证
│   ├── README.md
│   ├── environments/cmodel/     # CModel 的独立 uv 配置和锁文件
│   ├── scripts/                 # 环境安装、运行、TTIR 导出与 CModel 验证
│   └── results/                 # 最初的成功、失败与版本记录
├── 02-four-routes/               # Add 四条路线打通
│   ├── README.md                # 各阶段阅读指南
│   ├── examples/                # 最小 PyTorch Add
│   ├── scripts/                 # 四路线统一入口及 worker
│   └── results/                 # 中间产物、输入输出和日志
├── 03-ttir-to-cmodel/            # 受限 TTIR → Top → CModel 端到端原型
│   ├── adapter.py               # 真实 MLIR SSA、索引与 Mask 分析
│   ├── tpu_backend.py           # Top 构造及目标编译、执行
│   ├── run.py                   # 五种算子的统一验证入口
│   ├── conv_adapter.py          # 卷积 SSA、CI 循环与访问映射
│   ├── run_residual.py          # 简化残差块完整模型验证
│   └── results/                 # TTIR、图、Top/Tpu IR 和实际输出
├── 04-resnet18-validation/      # 真实训练权重：PyTorch 基准与两路线对照
│   ├── model.py / prepare.py    # 原始模型、权重、源码及输入数据
│   ├── run_pytorch.py           # CPU FP32 基准与 12 个检查点
│   ├── triton_model.py          # 真实权重的 Triton ResNet18
│   ├── run_triton.py            # BN 折叠验证、GPU 对照与 IR 导出
│   └── assets/ / results/       # 本地资产、实际输出及报告
├── pyproject.toml / uv.lock      # 共用的 GPU 项目环境入口
├── .venv/ / .venv-cmodel/        # 本地虚拟环境，共用
├── agent.md                     # 协作约定
└── triton2tpu.md                 # 编译适配器研发计划
```

按顺序阅读 [第一阶段：环境与验证](01-environment-validation/README.md)、[第二阶段：四路线实验](02-four-routes/README.md)、[第三阶段：TTIR→CModel](03-ttir-to-cmodel/README.md)、[第四阶段：真实 ResNet18 权重基准](04-resnet18-validation/README.md)。历史报告、日志、IR 与源码快照中的旧路径保留原样，当前复现使用文档中的新路径。

## TTIR → CModel 最小原型

已实现 Add、Sub、Mul、ReLU、Add→ReLU 的受限 TTIR→Top 转换。五种算子在 N=256 和 N=1025 下均完成 CV181X BF16 编译和 CModel 实际执行，与 GPU 和独立 CPU 参考精确一致；另有五个语义拒绝案例。

```bash
uv run --locked python 03-ttir-to-cmodel/run.py --output 03-ttir-to-cmodel/results/my-e2e
```

实现边界见 [第三阶段说明](03-ttir-to-cmodel/README.md)，实际产物见 [端到端索引](03-ttir-to-cmodel/results/e2e/INDEX.md)。

已进一步打通 [简化残差块](03-ttir-to-cmodel/RESIDUAL.md)：`Conv→ReLU→Conv→Add(input)→ReLU`，8×8 和 7×7 输入各生成一个完整 cvimodel，五个检查点与 Triton GPU 及 CPU 参考精确一致。

已进一步验证 [卷积基础、CI 循环及 ResNet18 全部 11 种卷积规格](03-ttir-to-cmodel/CONV.md)，22 个卷积案例通过 Triton GPU、CPU、Top/Tpu 和 CModel 精确对照。还已接通 [池化、Flatten、FC、完整分类头与 stem/投影块](03-ttir-to-cmodel/HEAD_AND_BLOCKS.md)。现已完成 [完整 ResNet18 拓扑串联](03-ttir-to-cmodel/RESNET18.md)：受控权重下，部署模型和 12 检查点模型均通过 CModel，与 Triton、CPU 和独立 TorchVision 参考精确一致。真实权重、BN 折叠及分类精度仍待验收。

标准模型的后续工作见 [ResNet18 语义与目标支持清单](03-ttir-to-cmodel/RESNET18_SUPPORT.md)，包含完整算子库存、卷积规格、当前差距和验收顺序。

```bash
uv run --locked python 03-ttir-to-cmodel/run_residual.py --output 03-ttir-to-cmodel/results/my-residual
```

## 真实权重 ResNet18 基准

[第四阶段](04-resnet18-validation/README.md) 已下载官方 ImageNet-1K 预训练权重、准备实际安装的 ResNet 源码快照和三张示例图片，并运行原始 PyTorch CPU FP32 模型。保留真实 BN，每张保存 logits 和 12 个检查点。已进一步实现 [真实权重 Triton ResNet18](04-resnet18-validation/TRITON.md)：20 个 eval BN 折叠、三张图片的 49 节点 GPU 对照和 Top-5 一致，保存 TTIR/图/权重供后续部署。后续 [两条 CModel 路线](04-resnet18-validation/CMODEL.md) 也已完成：四个真实权重 BF16 模型、三张图片对照全部通过预设规则，Top-1 一致。两条目标路线共用这些原始权重及预处理输入。PyTorch 结果见 [索引](04-resnet18-validation/results/pytorch-fp32/INDEX.md)。已另外下载 [ImageNetV2 10,000 张带标签测试图片](04-resnet18-validation/DATASET.md)，覆盖 1,000 类并准备平衡1,000张子集，尚未运行批量评测。

## Add 四条路线观察实验

已打通 PyTorch Eager GPU、`torch.compile` GPU、PyTorch → TPU-MLIR → CModel，以及手写 Triton GPU 四条路线，保存各阶段实际产物并通过同一输入的严格数值对照。

先看 [产物阅读索引](02-four-routes/results/add-verified/INDEX.md)，再看 [四条路线说明与复现命令](02-four-routes/README.md)。

## uv 环境

在项目根目录执行：

```bash
uv sync --locked
uv run python --version
```

uv 使用 `.python-version` 指定的 Python 3.11.17，在本项目的 `.venv/` 中安装 `uv.lock` 锁定的依赖。当前安装 NumPy 1.24.3、PyTorch 2.15.0（CUDA 13.2）与 Triton 3.9.0，均使用 PyPI 发行包。Torch 和 Triton 的这两个版本要求 Python ≥3.11，因此项目环境由最初的 Python 3.10 改为 3.11。

通常可直接使用 `uv run python ...`。需要手动激活时：

```bash
source .venv/bin/activate
```

检查 GPU 或导出 Add TTIR：

```bash
uv run --locked python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
uv run --locked python 01-environment-validation/scripts/export_add.py --n 1025 --output 01-environment-validation/results/my-add-n1025
```

导出时输出目录必须不存在。项目环境的 GPU 与 Add 验证结果见 [环境记录](01-environment-validation/results/project-environment/README.md)。原有基线使用独立的源码安装环境，保留作为历史记录。

## CModel 独立环境

TPU-MLIR 1.30.2 使用独立的 Python 3.10 环境 `.venv-cmodel/`。安装及命令入口：

```bash
bash 01-environment-validation/scripts/setup_cmodel.sh
bash 01-environment-validation/scripts/cmodel.sh tpuc-opt --version
```

版本、WSL 兼容处理和模型基线状态见 [CModel 环境记录](01-environment-validation/results/cmodel-environment/README.md)。

`.venv-cmodel/` 和 `.tools/` 未被项目 `.venv/` 引用。
