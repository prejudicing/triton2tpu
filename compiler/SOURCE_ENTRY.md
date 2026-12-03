# 从用户 Triton 源码生成 .cvimodel

统一的当前支持清单见 [转换能力矩阵](../work_stage/CONVERSION_MATRIX.md)，下一阶段任务与验收条件见 [开发路线](../work_stage/ROADMAP.md)。

本页描述单 kernel 入口。ResNet18 的整模型源码编译现有[示例目录统一入口](../examples/pytorch_resnet18/README.md)：`compile.py` 自动准备并集中保存图、契约、权重、IR 和 `.cvimodel`，调用本项目 C++ 模型编译器及官方后端；它仍要求模型显式提供拓扑/导出接口，不是任意 Python 程序自动捕获。

目标是让用户提交 `@triton.jit` 函数和启动/部署参数，自动完成 `Triton → TTIR → Top → Tpu → .cvimodel`。本阶段已增加源码入口，但支持范围仍由原生语义分析限定，不代表任意 Triton 程序均可编译。

## 使用

在项目根目录、已经构建三个 C++ 工具的前提下：

```bash
uv run --locked python compiler/scripts/compile_triton.py \
  compiler/examples/user_kernels.py \
  --function residual_activation \
  --invocation compiler/examples/add_relu.json \
  --output compiler/results/my-source-add-relu
```

输出目录必须是新目录。最终文件是 `model.cvimodel`，同时保留真实 `kernel.ttir`、`model.top_origin.mlir`、官方优化后的 Top/Tpu/最终 IR、命令日志、源码副本、实际专门化参数和版本/哈希记录。该命令只编译，不执行 kernel 或 CModel。

示例函数的输出指针在第一位，参数名是 `destination/left/right`。调用描述里没有 Add、ReLU、Conv 等算子类别，也不需要 `graph.json`：

```python
@triton.jit
def residual_activation(destination, left, right, size: tl.constexpr, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    a = tl.load(left + index, index < size, other=0)
    b = tl.load(right + index, index < size, other=0)
    tl.store(destination + index, tl.maximum(a + b, 0), index < size)
```

[add_relu.json](examples/add_relu.json) 描述各指针角色/逻辑 shape、`float32` 类型、专门化参数、grid/block，以及调用者保证的连续布局、不别名、有限值。前端按函数签名排列真实指针参数，并解析 `constexpr` 默认值；这些信息不能仅由裸指针恢复。

若需执行，准备按函数参数名保存的 NPZ，再加 `--data /absolute/path/data.npz --run`。例如：

```bash
uv run --locked python - <<'PY'
import numpy as np
x=((np.arange(1025)%17)-8).astype(np.float32).reshape(1,1,1,1025)
y=((np.arange(1025)%7)-3).astype(np.float32).reshape(x.shape)
np.savez('/tmp/source-add-data.npz',left=x,right=y)
PY
uv run --locked python compiler/scripts/compile_triton.py \
  compiler/examples/user_kernels.py --function residual_activation \
  --invocation compiler/examples/add_relu.json \
  --output compiler/results/my-source-add-relu-run \
  --data /tmp/source-add-data.npz --run
```

`--run` 执行官方 Top/Tpu 参考及 CModel，保留各阶段 NPZ；`cmodel.logical.npz` 用源函数输出参数名作为 key，并按已验证的 CVI 二维输出 `[N,C,1,1]` ABI 恢复逻辑 shape。编译入口本身不知道用户的数学参考结果，数值比较由验证程序承担。

常量卷积/FC 的指针角色分别为 `weight`、`bias`，同样用实际参数名从 `--data` 读取冻结参数，存为官方后端使用的 W/B；没有数据时，带常量的模型不能完成后端编译。仅运行时输入可在纯编译时省略。保存权重使用未压缩 `np.savez`，避免固定 cnpy 的压缩容器读取问题，不改变数组值。

## 原生编译入口

[KernelCompiler.cpp](lib/Compiler/KernelCompiler.cpp) 和 `triton2tpu-kernel` 接收真实 TTIR 与调用描述：

```bash
compiler/build/triton2tpu-kernel \
  compiler/results/my-source-add-relu/kernel.ttir \
  --invocation compiler/results/my-source-add-relu/invocation.json \
  -o /tmp/source.top.mlir --report /tmp/source.report.json
```

C++ 根据指针角色通过 SSA 替换规范参数顺序，不依赖函数名或 SSA 名。依据 shape 提出有限候选，调用已有 Pass 对索引、Mask、浮点计算和循环归约逐一证明；恢复结果的 shape 还必须与调用描述一致。失败候选诊断保留，所有候选失败则编译报错。不会仅按 shape 判定算子，不调用旧 Python 转换器，也不在失败后回退到 ONNX。

支持的候选：

| 类型 | 当前源码入口范围 |
| --- | --- |
| 逐元素 | rank4 连续 FP32，同 shape；Add/Sub/Mul/ReLU/Add→ReLU；二元两输入、独立 ReLU 可用两指针 |
| Conv | batch1 NCHW / OIHW，固定权重，k1/3/7，统一 stride1/2，双轴相同的零 padding 或半核 padding，group1/dilation1；原有静态展开或单 CI 循环模式 |
| Pool | batch1 NCHW；3×3/s2/p1 MaxPool、全空间 AvgPool，原有静态窗口展开模式 |
| FC | `[1,K]`、冻结 OI `[N,K]` 和 bias `[N]`，原有 K 循环模式 |

这些是有明确计算结构的子集。等价但不同写法仍可能被拒绝。多维 grid、动态 shape、任意循环/分支、atomic、任意指针访存、`tl.dot` 通用矩阵乘法、多 kernel Python 程序自动捕获尚未支持。Reshape 仍走显式宿主 view/模型包接口，不冒充 TTIR kernel。

`finite_values` 是调用者对相关运算值域的保证，不是运行时扫描。目标是 CV181X BF16，不能承诺任意 FP32 与 GPU 位级一致，更不保留 GPU 分块优化性能。

Python 源码前端使用固定 Triton 3.9.0 的 `ASTSource` 和显式 CUDA sm86 导出目标取出真实 TTIR，关闭 FP fusion；这仍调用 NVIDIA 编译链导出，并非已注册 Triton TPU 后端。C++ 接口继续使用本项目维护的受限 tt/top 文本 schema，官方 TPU-MLIR 1.30.2 在独立 CModel 环境中验证和生成目标文件；两个环境不变。这里没有新增包依赖或联网下载。

## 已验证结果

`results/source-entry-final/report.json` 为 passed：8 个从源码重新导出的完整模型——输出指针在前的 Add→ReLU、Sub、两指针 ReLU，k7 卷积、CI64 循环卷积、MaxPool、GlobalAvgPool、FC。每例新跑 NVIDIA GPU 与独立 CPU/NumPy 参考，再运行 Top、Tpu、CModel，shape 和数值均精确一致。数据是原有可由 BF16 精确表示的受控小值，不能推断任意训练数据也位级一致。

4 个源码反例（步进错误读取、sin、不支持归约、不完整 store）均导出真实 TTIR，再在 native 阶段拒绝，未启动 GPU 计算或官方后端。新增 CTest 入口测试覆盖 60 个原有真实 TTIR 正/负 fixture 及 7 个契约反例，共 67 项；连同原有 131 项，五组 CTest 共 198 项通过。

复现：

```bash
ctest --test-dir compiler/build --output-on-failure
uv run --locked python compiler/scripts/validate_source.py \
  --output compiler/results/my-source-validation
```

`results/source-entry-first/` 是首个只编译例子。`results/source-entry-verified/` 保留第一次端到端尝试：前四例已通过，随后前端未解析 CI 循环函数省略的 constexpr 默认值而停止；已修复为按真实函数默认参数解析。完整验收依据 `source-entry-final/`，未改旧产物。

下一阶段应定义并扩大可编译的 Triton 语言子集，逐步覆盖常见表达式组合、布局和控制流；模型级 Python 程序捕获与算子 lowering 是两项独立工作。“任意 Triton 程序都生成 .cvimodel”还受目标硬件能力和执行模型约束，不能作为本次已实现的能力。
