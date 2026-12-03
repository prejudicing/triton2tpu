# PyTorch / Triton ResNet18：阅读、推理与 TPU 整模型编译

这个目录同时提供 PyTorch 模型、Triton 模型和一个整模型 TPU 编译入口。现在可以在本目录运行一条命令，从 `triton_model.py` 出发，自动准备权重、导出 TTIR/图/契约、调用 C++ 编译器和官方后端，拿到 `.cvimodel`。

## 1. 一条命令生成部署包

```bash
# 从项目根目录进入示例目录
cd examples/pytorch_resnet18

# 默认读取本目录 triton_model.py，编译后验证 Top/Tpu/CModel
uv run --locked python compile.py triton_model.py --run
```

产物统一在 **`results/resnet18/`**，最终文件是 **`results/resnet18/model.cvimodel`**。

不加 `--run` 也会完成目标编译，只省略最后的官方 Top/Tpu/CModel 执行；权重准备、真实 GPU JIT 导出及 GPU/CPU 检查点对照仍执行。已有输出目录不覆盖，重复实验指定新目录：

```bash
uv run --locked python compile.py triton_model.py \
  --output results/my-second-run --run
```

只使用一张自选图片，或更换兼容的原始预训练权重：

```bash
uv run --locked python compile.py triton_model.py \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --image assets/images/vision-dog1.jpg \
  --output results/one-image --run
```

需要已有的两个 uv 环境、NVIDIA GPU 和正式 C++ 工具 `compiler/build/triton2tpu-compile`；本次未新增环境或依赖。C++ 构建方式见 [compiler/README.md](../../compiler/README.md)。`--locked` 是 uv 的依赖锁定选项，不是 Triton 编译选项。

## 2. 这个命令做了什么

```text
本目录 triton_model.py + triton_topology.py + Triton kernels
本目录 assets/ 中的原始 .pth 和图片
                  ↓ compile.py：统一编排
 tpu_pipeline.py prepare：加载 PyTorch 权重、折叠 BN、准备输入/CPU参考
                  ↓
 Triton 模型真实 GPU 执行，导出 TTIR + graph.json + 各层契约
                  ↓
 compiler/build/triton2tpu-compile：C++ 分析/转换/模型 SSA 串联
                  ↓
 model.top_origin.mlir
                  ↓ tpu_pipeline.py build 调用共用 OfficialBackend
 Top 优化 → BF16 lowering → 目标优化/地址分配 → Codegen
                  ↓
 model.cvimodel
                  ↓ --run 可选
 官方 Top/Tpu 参考 + CModel 实际执行，与原始 PyTorch CPU 对照
```

`compile.py` 是现在应当优先阅读的流程入口。CPU 环境的工作集中在本目录 `tpu_pipeline.py`；正式转换算法仍复用 `compiler/`，官方命令复用 `compiler/scripts/official_backend.py`，不在示例目录复制另一套编译器。

本地 `triton_contracts.py` 根据实际调用参数组织 shape/grid/布局/绑定。模型导出只声明候选节点和连接，**不调用旧 Python adapter 恢复计算**；C++ 必须重新解析真实 TTIR，证明候选确实是 Conv/Add/Pool 等计算，再构造 Top。

当前仍是该 ResNet18 的整模型入口：网络连接由 `topology()` 明确表达。输入 `.py` 中的模型需遵循 `Model(weights)` 与 `model(x, export=目录)` 接口，并提供本例所需的节点/参考约定。它不是自动追踪任意 Python 程序或通用 PyTorch/Triton 混合模型；指定另一个文件不会自动获得新的计算支持。

## 3. 所有中间产物放在哪里

```text
results/resnet18/
├── model.cvimodel             # 最终完整 ResNet18 部署包
├── graph.json                 # 本次从模型拓扑导出的候选图和连接
├── topology.json              # 实际执行计划
├── weights.npz                # 本次从原始 .pth 重新折叠得到的 42 个 FP32 常量
├── folds.json                 # 20 处 Conv/BN 对应关系
├── layers/<节点>/
│   ├── contract.json          # 本次调用的 shape/grid/constexpr/绑定
│   ├── kernel.ttir            # 真实 Triton TTIR，显式 host view 无此文件
│   └── kernel.{ttgir,llir,ptx,cubin}
├── native-kernels/            # C++ 逐 kernel 恢复出的 Top IR
├── model.top_origin.mlir      # C++ 串联出的整模型 Top
├── model.top.mlir             # 官方优化后的 Top
├── model.tpu.mlir             # BF16 lowering 后的 Tpu
├── model.final.mlir           # 地址分配等完成后的目标 IR
├── ...weight*.npz             # 官方阶段生成的权重中间文件
├── samples/<图片名>/
│   ├── inputs.npz             # 本次图片预处理得到的输入，key 为 X
│   ├── cpu.npz                # 原始 BN PyTorch 的 12 个检查点
│   ├── gpu.npz                # 当前 Triton 模型的全部 49 个节点
│   └── {top,tpu,cmodel}*.npz   # --run 时生成的实际执行输出
├── assets/                    # 本次使用的原始 checkpoint/图片副本
├── sources/                   # 示例/编译器源码和环境锁文件快照
├── source-hashes.json         # 源码快照哈希
├── logs/                      # 每个阶段的命令输出与失败日志
├── request.json               # 本次源码路径、参数、目标输出等
├── preparation.json           # 输入/权重准备记录与哈希
├── frontend.json              # C++ 编译报告
├── backend-report.json        # 目标编译与 CModel 比较报告
├── policy.json                # 预先规定的数值规则
└── report.json                # 总状态及产物大小/哈希
```

新入口不读取第三/四阶段 `results/` 中保存的图、TTIR、契约或折叠权重。编译需要的导出包、目标中间文件和验证结果都在一次运行的输出目录内。

## 4. PyTorch 与 Triton 推理

从项目根目录运行 PyTorch CPU eager 版本：

```bash
.venv-cmodel/bin/python examples/pytorch_resnet18/infer.py --print-model
```

先用上述 `compile.py` 生成默认导出包后，运行 NVIDIA GPU Triton 版本：

```bash
uv run --locked python examples/pytorch_resnet18/infer_triton.py
```

它默认读取 `results/resnet18/` 中的权重、输入和类别名；也可以指定另一份新导出包：

```bash
uv run --locked python examples/pytorch_resnet18/infer_triton.py \
  --bundle examples/pytorch_resnet18/results/my-second-run --sample vision-dog1
```

`infer_triton.py` 只是 NVIDIA GPU 推理，不运行本项目的 TPU 转换；`compile.py` 才是得到 `.cvimodel` 的整模型命令。

## 5. 源码阅读入口

| 文件 | 职责 |
| --- | --- |
| [model.py](model.py) | 完整 PyTorch BasicBlock/ResNet18，保留原始 BN |
| [infer.py](infer.py) | PyTorch 加载权重、图片预处理、推理和 Top-5 |
| [triton_model.py](triton_model.py) | Triton 模型调用、候选图/契约/真实 IR 导出 |
| [triton_topology.py](triton_topology.py) | stem、四个 stage、残差连接和分类头 |
| [triton_conv_kernels.py](triton_conv_kernels.py) | 原有卷积 kernel 完整副本，模型使用 `conv2d_loop` |
| [triton_head_kernels.py](triton_head_kernels.py) | 原有 MaxPool、GlobalAvgPool、FC kernel |
| [triton_pointwise_kernels.py](triton_pointwise_kernels.py) | 原有逐元素 kernel，模型使用 Add/ReLU |
| [triton_contracts.py](triton_contracts.py) | 本地的启动/布局/形状契约，无计算语义转换 |
| [compile.py](compile.py) | 源码到最终部署包的统一驱动 |
| [tpu_pipeline.py](tpu_pipeline.py) | CPU 准备、调用 C++/官方后端、实际执行与数值验证 |
| [infer_triton.py](infer_triton.py) | 使用导出包在 GPU 上运行 Triton 模型 |
| [TRITON_COMPARISON.md](TRITON_COMPARISON.md) | PyTorch 层与 Triton 实现的对应关系 |

模型结构遵循标准 ResNet18，参数数为 **11,689,512**。PyTorch 的 `__init__()` 注册层，`forward()` 定义计算连接；Triton 模型用 `topology()` 列表表达连接，再调用各 kernel。Triton 仍用 torch 分配显存、搬运数据并创建连续 Flatten view。

本目录 `assets/` 已放入已有官方 V1 checkpoint 和三张图片的字节一致副本，未联网下载。来源与哈希见 [assets.json](assets.json)。资产和结果目录在本地忽略；新机器需要提供这些原始文件，或通过 `--checkpoint`、`--image` 指定输入。

## 6. 权重、BN 与验证边界

PyTorch 模型保留 `Conv → BN → ReLU`；Triton 模型使用 `fuse_conv_bn_eval` 离线折叠后的 `Conv(W,B) → ReLU`。`.pth` 保存训练参数和 BN 统计量；`weights.npz` 是本次编译用的冻结常量；最终 `.cvimodel` 包含部署所需权重。

`model.eval()` 让 BN 使用保存的统计量，`torch.inference_mode()` 则关闭推理中的自动求导开销，两者作用不同。FP32 折叠运算顺序与 BF16 lowering 的误差分开验证，不承诺任意浮点输入位级等价。

已保存的 [verification.json](verification.json) 与 [triton_verification.json](triton_verification.json) 是此前学习副本的验证记录；本次统一入口的证据在 `results/resnet18/report.json`、`frontend.json` 和 `backend-report.json`。结果只表示记录中的图片和精度规则通过，不代表新做了全量数据集或板端评测。

本次默认入口实际运行已通过：48 个真实 TTIR + 1 显式 view + 42 常量，部署包 **23,840,792 字节（约 22.74 MiB）**。三图各 49 个 GPU 节点与旧 Triton 实验精确一致，CModel logits 与既有原生模型精确一致；修改真实 TTIR 副本的乘法为除法会被 C++ 拒绝。摘要见 [pipeline_verification.json](pipeline_verification.json)，完整诊断保存在输出目录的 `audit/`，未修改原始成功包。
