# 第三阶段：真实 TTIR → Top IR → CModel

新增：[简化残差块](RESIDUAL.md) 已完成两层 Triton 卷积、两个 ReLU 和残差 Add 的完整模型转换。8×8 与 7×7 输入各生成一个 cvimodel，五个检查点均通过 CModel 精确对照。入口是 `run_residual.py`，结果见 [模型索引](results/residual-verified/INDEX.md)。下文保留最初的逐元素原型说明。

已按优先级完成 [卷积基础、CI 循环和 11 种真实卷积规格](CONV.md)，均通过 CModel 严格数值对照。入口为 `run_conv.py --suite foundation|reduction|resnet18-convs`。还已补齐 [池化、Flatten、FC、完整分类头、stem 与三种真实投影块](HEAD_AND_BLOCKS.md)，入口为 `run_head.py` 和 `run_blocks.py`。现已完成 [完整 ResNet18 拓扑串联](RESNET18.md)，入口 `run_resnet18.py`：只输出 logits 的部署模型和含 12 个检查点的调试模型均通过 CModel，并通过独立 TorchVision 对照。当前使用受控权重，真实权重/BN 折叠及精度仍待验收，见 [支持清单](RESNET18_SUPPORT.md)。

2026-11-29 已完成五种逐元素算子的最小端到端验证。主结果见 [e2e/report.json](results/e2e/report.json)，逐例入口见 [产物索引](results/e2e/INDEX.md)。全部从实际 Triton 编译器导出的 TTIR 出发。

| 算子 | 从 TTIR 识别的计算 | Top 表达 | N=256 | N=1025 |
| --- | --- | --- | --- | --- |
| Add | `arith.addf` | `top.Add` | 通过 | 通过 |
| Sub | `arith.subf` | `top.Sub` | 通过 | 通过 |
| Mul | `arith.mulf` | `top.Mul` | 通过 | 通过 |
| ReLU | `arith.maxnumf` / `arith.maximumf` 与零 | `top.Relu` | 通过 | 通过 |
| Add→ReLU | Add 的 SSA 结果流入 maximum | `top.Add` → `top.Relu` | 通过 | 通过 |

每例都执行了 NumPy CPU 参考、原 Triton GPU Kernel、恢复的 Tensor 图、Top 参考、BF16 Tpu IR 参考和 CModel。所有实际结果精确一致，最大绝对误差为 0。输入使用小整数，所测结果均可由 BF16 精确表示；未使用 NaN/Inf 等异常值测试或宽松容差。

## 运行

在项目根目录使用已有两套 uv 环境：

```bash
# 最小单例
uv run --locked python 03-ttir-to-cmodel/run.py \
  --ops add --sizes 256 \
  --output 03-ttir-to-cmodel/results/my-add

# 默认五个算子 × 两种形状，包含尾部 Mask
uv run --locked python 03-ttir-to-cmodel/run.py \
  --output 03-ttir-to-cmodel/results/my-e2e

# 转换语义检查：真实 TTIR 的支持/拒绝案例
uv run --locked python 03-ttir-to-cmodel/check_semantics.py \
  --output 03-ttir-to-cmodel/results/my-semantics
```

输出目录需使用新名称。脚本直接使用已配置的依赖、输入和路径，不做环境探测、重复参数预检或异常值筛查；数值断言、编译错误及原始日志会保留。

## 文件与流程

```text
03-ttir-to-cmodel/
├── kernels.py            # Triton Kernel 和语义负例
├── adapter.py            # Triton MLIR 解析、SSA/索引/Mask 分析 → Tensor 图
├── tpu_backend.py        # 官方 Top Python API 构造 → 编译 → CModel 执行
├── run.py                # 导出、转换、目标调用和数值验证
├── check_semantics.py    # 非连续访问、覆盖缺失、不支持操作等拒绝测试
├── residual_kernels.py   # 固定 3×3 Triton 卷积
├── conv_adapter.py       # 卷积寻址、CI 循环、累加 SSA 与 bias 分析
├── conv_kernels.py       # 通用到模型范围的静态/循环卷积
├── run_conv.py           # 基础、循环、11 种真实规格验证
├── head_kernels.py       # MaxPool、GlobalAvgPool、FC Triton Kernel
├── head_adapter.py       # 池化窗口、点积与连续 View 证明
├── run_head.py           # 池化/Flatten/FC 与整分类头验证
├── run_blocks.py         # stem、投影残差块的整模型验证
├── run_resnet18.py       # 完整八块、部署/检查点模型编译与执行
├── check_resnet18_torchvision.py  # 独立 TorchVision 完整 forward 对照
├── run_residual.py       # 残差块完整模型验证入口
├── check_residual.py     # 卷积映射与残差连接检查
└── results/              # 真实 IR、输入、输出、命令与版本信息
```

```mermaid
flowchart TD
    K[Triton pointwise Kernel 与 constexpr] --> T[真实 kernel.ttir]
    K --> C[contract.json: grid / shape / signature / aliasing]
    T --> A[在 Triton 环境中解析并遍历 MLIR SSA]
    C --> A
    A --> G[graph.json: Tensor 计算与有限索引证明]
    G --> P[在 TPU-MLIR 环境中构造 Top 操作]
    P --> O[kernel.top_origin.mlir]
    O --> Q[kernel.top.mlir]
    Q --> U[kernel.tpu.mlir]
    U --> F[kernel.final.mlir]
    F --> M[kernel.cvimodel]
    M --> R[CV181X CModel 实际输出]
```

Triton 端的 Python 3.11 / Triton 3.9.0 负责 TTIR 解析；TPU-MLIR 端的 Python 3.10 / TPU-MLIR 1.30.2 负责 Top 构造和执行。两者通过 JSON 图和数据文件连接，不在一个进程中混用 MLIR 库。环境安装入口仍在 [第一阶段](../01-environment-validation/README.md)。

## 转换具体做了什么

以 `N=1025、BLOCK=256、grid=(5,)` 的 Add 为例：

1. Triton 的 MLIR 解析器读取文件，遍历真实 operation。通过 `Value.id()` 追踪参数、load、算术结果及 store 的 SSA 连接。
2. 对当前静态 grid 展开整数索引，得到 5×256 个 lane 的访问位置和 Mask。整数运算使用 i32 语义。
3. 对实际 load/store 的有效位置检查是否恰好按序覆盖 `[0,1025)`。最后一块只有一个有效元素；同时确认各次访问的有效 lane 和索引映射一致。
4. 在这个映射成立的前提下，将 load 的值恢复为完整输入 Tensor，将 `arith.addf` 恢复为 Add 节点，store 的真实 SSA 来源确定图输出。
5. 使用 TPU-MLIR 的 `MLIRImporter` 和 `mlir.ir.Operation.create` 构造完整 Tensor 的 Top 操作，交给官方优化、Lowering 和 Codegen。

这些访问检查决定转换是否保持语义，属于转换算法本身。固定案例之外的非连续访问、写入覆盖缺失、控制流、归约及未知操作会直接报错。

Triton 当前 Python binding 仅提供整数常量 getter。浮点常量值从该已解析模块的规范打印中读取，按真实 constant operation 顺序关联；操作类型、参数、SSA、索引和 Mask 均通过 MLIR API 分析。浮点零用于识别 ReLU。没有按 Kernel 名字、`OP` 标签或几行操作名替换来决定数学计算。

该原型使用具体静态 grid 的完整索引展开，所需分析空间随 grid×BLOCK 增长。它不是适用于任意 Triton Kernel 的符号证明器，也不是完整 Triton Native Backend。TPU 后端重新组织调度，不保留原 GPU 分块性能策略。

## 当前支持契约

- 一个已内联、无控制流、无归约的直线函数；一维 grid、一维 BLOCK lane。
- FP32 指针输入、独立输出、连续布局；输入输出互不别名，执行期间输入保持不变。
- scalar/constexpr 已专门化；索引采用 i32；内存访问带 Mask，有效读写严格对应完整 Tensor。
- 数据计算支持 Tensor 间 Add/Sub/Mul 和与零的 ReLU，可沿 SSA 组成 Add→ReLU。
- 目标 Tensor 形状为 `[1,1,1,N]`，CV181X 内部计算精度为 BF16。
- 当前数值验收为有限小整数数据；不承诺任意 FP32、NaN、Inf 或特殊舍入行为的等价性。

`kernels.py` 用 constexpr `OP` 专门化同一个 `pointwise` Kernel，减少重复代码；`adapter.py` 不读取该标签，而是从对应真实 TTIR 恢复计算。

## 看中间产物

先看 [Add→ReLU 的 SSA Tensor 图](results/e2e/add_relu-n1025/graph.json)，再依次打开：

- [真实 TTIR](results/e2e/add_relu-n1025/kernel.ttir)
- [输入契约](results/e2e/add_relu-n1025/contract.json)
- [原始 Top IR](results/e2e/add_relu-n1025/kernel.top_origin.mlir)
- [优化后的 Top IR](results/e2e/add_relu-n1025/kernel.top.mlir)：后端可能把 Add→ReLU 合并为带激活属性的 Add。
- [Tpu IR](results/e2e/add_relu-n1025/kernel.tpu.mlir)
- [完成地址分配的 IR](results/e2e/add_relu-n1025/kernel.final.mlir)
- [实际 cvimodel](results/e2e/add_relu-n1025/kernel.cvimodel)
- [CModel 日志](results/e2e/add_relu-n1025/cmodel.log)：包含 `Start TPU Simulator for cv181x` 与 `bm_run_cmdbuf`。
- [目标分层报告](results/e2e/add_relu-n1025/target-report.json)

每个案例还保存 `inputs.npz`、`reference.npy`、`gpu-output.npy`、`graph-output.npy`、各层 `*-output.npz` 和 CModel 的 `actual.npy`。后者来自实际执行输出，不用参考值填充。

主报告保存启动命令、Torch/Triton 版本、Torch Commit、主机和 GPU 信息；`sources/` 保存运行时源码及两侧锁文件。目标报告逐项记录命令、退出码、TPU-MLIR 上游 Commit 和三个 CVI 库的 SHA256。Triton 使用 PyPI wheel，具体发行包及哈希见 GPU 锁文件，未冒用源码安装环境的 Commit。

共享后端现使用每个节点的 `shape` 和显式 `outputs` 列表，可构造常量权重及多输出完整模型。新运行会保存 `weights.npz`（逐元素案例为空权重包）和按逻辑输出名保存的 `reference.npz`；目标报告按阶段给出各输出的实际名称和比较结果。原始 `e2e/` 记录保持原样，新后端的逐元素回归见 [residual-backend-regression/report.json](results/residual-backend-regression/report.json)。

## 支持/拒绝验证

[semantics/report.json](results/semantics/report.json) 保存五个真实 TTIR 负例的诊断：

| 负例 | 拒绝原因 |
| --- | --- |
| stride=2 的读取 | 不满足有序连续 Tensor 映射 |
| 少写一个元素 | 输出覆盖缺失 |
| N=1025 只启动 4 个程序 | 输入/输出有效域覆盖不足 |
| `tl.sin` | 当前无对应转换规则 |
| `tl.sum` | 包含归约 region，不在逐元素子集中 |

负例调用 Triton `warmup` 真实编译导出 IR，不启动有非法访存风险的 Kernel。额外的正例给 Sub TTIR 附上 Add 标签，仍识别为 Sub，验证实际 SSA 优先于标签。

`first-run/` 保存最初五个整块案例；`verified/` 与 `semantic-checks/` 保存开发过程中的首轮验证。最终验收入口为 `e2e/` 和 `semantics/`。尚无板端执行或性能结论。后续已补充受限常量 FC 的 MatMul，见 [分类头记录](HEAD_AND_BLOCKS.md)；通用 MatMul 和动态形状仍未支持。
