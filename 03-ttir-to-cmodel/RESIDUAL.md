# 简化残差网络：两层卷积的最小残差块

2026-11-29 已完成一个残差块的真实 Triton → TTIR → Top → CV181X `.cvimodel` → CModel 验证。输入形状 `[1,2,8,8]`、`[1,2,7,7]` 均通过，每例生成一个完整模型，并输出五个检查点供逐层对照。

先打开 [模型产物索引](results/residual-verified/INDEX.md)，总体结果见 [report.json](results/residual-verified/report.json)。

```mermaid
flowchart LR
    X[输入 X] --> C1[Conv1: 3×3 s1 p1]
    C1 --> R1[ReLU1]
    R1 --> C2[Conv2: 3×3 s1 p1]
    C2 --> A[Add]
    X --> A
    A --> R2[ReLU / 输出]
```

这是固定小尺寸的残差块，不含 BatchNorm、池化、分类头或训练，不是标准 ResNet18。当前目标是验证卷积语义恢复、权重打包和多 Kernel 模型组合。尚无 Milk-V Duo S 实机结果。

## 运行

从项目根目录使用已配置的两套环境：

```bash
# 默认验证 8×8 和 7×7
uv run --locked python 03-ttir-to-cmodel/run_residual.py \
  --output 03-ttir-to-cmodel/results/my-residual

# 只跑一个最小案例
uv run --locked python 03-ttir-to-cmodel/run_residual.py \
  --sizes 8 --output 03-ttir-to-cmodel/results/my-residual-8

# 用真实 TTIR 检查卷积访问映射和残差连接
uv run --locked python 03-ttir-to-cmodel/check_residual.py \
  --model 03-ttir-to-cmodel/results/residual-verified/residual-8x8 \
  --output 03-ttir-to-cmodel/results/my-residual-checks
```

输出目录使用新名称。沿用原实验的直接执行方式，不增加环境探测、缺失工具兜底、NaN/Inf 等异常值筛查。保留转换语义检查、数值断言及子进程失败日志。

## 实现

| 文件 | 职责 |
| --- | --- |
| [residual_kernels.py](residual_kernels.py) | Triton 3×3 卷积：NCHW 输入、OIHW 权重，用 `static_range` 展开通道和空间乘加 |
| [conv_adapter.py](conv_adapter.py) | 用 Triton MLIR API 遍历真实 SSA，解释整数索引/Mask，核对卷积的每一项输入×权重 |
| [run_residual.py](run_residual.py) | 固定权重、独立参考、GPU Kernel 执行、模型拓扑组合与逐层验证 |
| [adapter.py](adapter.py) | 复用已有逐元素 TTIR 分析，识别两个 ReLU 和残差 Add |
| [tpu_backend.py](tpu_backend.py) | 按每个 Tensor 的真实形状构造 Top，嵌入权重，生成完整 cvimodel 并执行 |
| [check_residual.py](check_residual.py) | 错误权重寻址、缺失 grid、二维 grid 的拒绝案例，及错误残差连接的数值敏感性测试 |

PyTorch 只负责分配/搬运 Tensor 和提供独立 CPU 参考。GPU 网络的五个节点都执行实际 Triton Kernel；Top 模型由 TTIR 分析结果组成，没有通过 TorchScript 或 ONNX 导入这个网络。

### 卷积如何恢复

当前只支持 batch=1、输入输出通道相同、3×3、stride=1、padding=1、dilation=1、group=1、无 bias 的 FP32 卷积。两个验证形状都使用 2 个通道，BLOCK=64，一维 grid。

以输出 lane 的扁平下标为起点，`conv_adapter.py` 核对：

1. store 对完整 NCHW 输出恰好覆盖一次。
2. 实际输出 SSA 是零初值和 `CI×3×3` 个乘积的有序累加。双通道情况下逐项核对 18 个乘积。
3. 第 `(ic,kh,kw)` 项的两个 load 确实分别读取输入和权重。
4. 输入位置为 `X[ic, oh+kh-1, ow+kw-1]`，padding Mask 和零填充值正确。
5. 权重位置为 `W[oc,ic,kh,kw]`，按 OIHW 布局展开，所有有效读取位于相应 Tensor 中。

形状等元数据提供候选卷积契约；实际索引、Mask、乘加数量及 SSA 必须与该契约一致。转换不按函数名或层名直接认定这是卷积。

Triton FP32 卷积关闭 `enable_fp_fusion`，保留当前分析器支持的独立乘法/加法链。本实现不支持任意 `tt.dot`、`tt.reduce`、循环 region、卷积变体或优化 GPU Conv Kernel。

### 模型如何组合

`run_residual.py` 显式记录模型连接关系与各 Kernel 的参数绑定：

```text
conv1(X,w1) → relu1 → conv2(relu1,w2) → add(conv2,X) → output(ReLU)
```

卷积节点来自已通过核对的 Conv 分析结果，逐元素节点来自已有 SSA 适配器。逐元素 Kernel 以连续扁平下标处理数据，组合时将这些 Tensor 视为相同内存顺序的 NCHW 形状。

完整 `graph.json` 包含一个输入、两个常量权重和五个计算节点。`tpu_backend.py` 使用官方 MLIR Python API 构造一个 Top module，再一次性完成 Lowering、Codegen 和 CModel 执行。每种形状只调用一次完整模型；没有把每个算子分别生成模型后交给 CPU 串接。

为了观察中间结果，模型同时输出 `conv1`、`relu1`、`conv2`、`add`、`output`，包括最终输出在内共五个检查点。这会影响内存分配及优化机会，因此它是观测验证模型，不提供性能结论。

## 怎么验证

两种形状的五个检查点都比较以下独立结果：

| 结果 | 来源 |
| --- | --- |
| NumPy CPU 参考 | 显式 padding 和通道/卷积窗口求和 |
| PyTorch CPU 参考 | `torch.nn.functional.conv2d`、ReLU、Add |
| 原始 GPU 网络 | 两次 Triton Conv、两次 Triton ReLU、一次 Triton Add |
| 恢复的模型图 | 按分析得到的 Conv/Relu/Add 图执行 NumPy 计算 |
| Top / Tpu 参考 | TPU-MLIR 的参考执行 |
| 实际 CModel 输出 | 同一个完整 `.cvimodel` 的五个输出 |

当前使用确定的小整数输入和每个卷积滤波器三个非零的 ±1 权重。输入绝对值不超过 6，各级乘积、累加及残差结果都在 BF16 可精确表示的整数范围内，因此使用严格逐元素相等检查。7×7 的最后一个 BLOCK 有无效 lane，同时覆盖空间 padding 和输出尾部 Mask。

所有检查点误差均为 0。这个结果验证当前固定子集和受控数据上的语义及运行链路，不表示训练权重、任意 FP32 输入、模型分类精度或真实硬件性能已经验证。后续采用一般浮点权重时，需要另行建立 BF16 逐层精度标准。

## 看产物

以 [8×8 案例](results/residual-verified/residual-8x8/) 为例：

- [卷积 TTIR](results/residual-verified/residual-8x8/conv1/kernel.ttir)、[输入契约](results/residual-verified/residual-8x8/conv1/contract.json)、[18 项乘加映射证明](results/residual-verified/residual-8x8/conv1/analysis.json)
- [完整模型图](results/residual-verified/residual-8x8/graph.json)
- [原始 Top](results/residual-verified/residual-8x8/kernel.top_origin.mlir)、[优化 Top](results/residual-verified/residual-8x8/kernel.top.mlir)
- [Tpu IR](results/residual-verified/residual-8x8/kernel.tpu.mlir)、[完成内存分配的 IR](results/residual-verified/residual-8x8/kernel.final.mlir)
- [完整 cvimodel](results/residual-verified/residual-8x8/kernel.cvimodel)、[CModel 执行日志](results/residual-verified/residual-8x8/cmodel.log)
- [逐层目标报告](results/residual-verified/residual-8x8/target-report.json)、[实际输出](results/residual-verified/residual-8x8/actual-outputs.npz)

目录还保存实际输入、权重、NumPy/PyTorch 参考、Triton 输出和恢复图输出。`sources/` 保留运行时源代码及两套 uv 锁文件。主报告记录命令、版本、硬件和逐层结果；目标报告记录各阶段命令、退出码、TPU-MLIR Commit、CVI 库 SHA256 和模型 SHA256。

## 回归与已知范围

- [残差块语义检查](results/residual-checks/report.json)：转置权重索引、缺失 grid、二维 grid 被拒绝；错误残差连接会改变最终输出。负例仅使用真实 Triton warmup 导出，不启动非法访存 Kernel。
- [原有逐元素端到端回归](results/residual-backend-regression/report.json)：5 个算子×2 种形状全部通过，验证共享 Top 后端扩展后仍能执行原案例。
- [原有逐元素语义回归](results/residual-pointwise-semantics/report.json)：原来的拒绝案例及 SSA 标签测试全部通过。

`residual-probe/`、`residual-first/`、`residual-e2e/` 和 `residual-semantics/` 保留开发过程中的实际记录。最终入口为 `residual-verified/` 和 `residual-checks/`。

当前完成的是简化残差块的 CModel 验证。BatchNorm 折叠、更多通道/步长/布局、全局池化、分类头、标准 ResNet 和 Duo S 实机验证仍待后续工作。
