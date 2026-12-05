# 非连续布局、静态轴归约与表达式组合

本轮完成前三项升级的限定静态子集：同一个 Triton kernel 内，非连续加载/转置之后进行归约；rank2/rank3 的任一静态轴；与 where、源类型转换、广播及 affine Norm 组合。Python 只负责真实 TTIR 导出与编译调度，转换由 C++ MLIR Pass 完成，官方 TPU-MLIR 生成 CV181X BF16 `.cvimodel`。编译接口不运行验证。

## 支持范围

| 项目 | 本轮范围 |
| --- | --- |
| 地址布局 | 静态非负 stride、offset、行间 padding、步长采样、二维/三维 `tl.trans`；只读输入可以重叠或使用零 stride |
| 归约 | rank2/rank3 任一静态轴的 `sum`、`max`、`sum / extent`；保留维度或删除归约维度，包含 extent=1 |
| Mask | 对实际访问和写覆盖作证明；只裁去能证明为归约身份值的尾部，sum 为0，max 为负无穷 |
| 分块 | 多个 program 可计算独立输出组，也可沿非归约轴分块；每个组的归约必须完整在本 program 内 |
| 表达式 | where 后求和、稳定 Softmax、LayerNorm/RMSNorm、沿归约轴广播的 gamma/beta，以及相应转置/非连续组合 |
| 类型 | FP32 归约输入和累加；FP16/BF16 输入显式转 FP32，使用既有 `bf16` 部署精度策略 |
| 简化加载 | 接受 Triton 消除恒真 mask 后的有定义无 mask 加载；仍检查完整访问范围 |

例如，`x` 的物理存储并非连续逻辑矩阵：

```python
spec = t.TensorSpec((2, 3, 13), strides=(101, 29, 2), offset=3)
```

源 kernel 按这些步长读取 `[2,3,13]`，可以直接沿 axis=0/1/2 求和、求均值或做 Norm，不需要先启动另一个 kernel 把它复制成连续张量。`transpose_*` 示例在 **同一个 kernel** 内先 `tl.trans` 再归约。

## 实现

- [TensorToTop.cpp](../compiler/lib/Conversion/TensorToTop.cpp)：在实际 program/lane、指针、mask 和输出域上分析 SSA。整数/地址只按静态值求值，运行时张量数据从不在编译器内执行。保留已有行分析器的成功路径，通用路径承接新增布局。
- [TensorReduction.inc](../compiler/lib/Conversion/TensorReduction.inc)：证明 FP32 sum/max combine region、独立归约组、身份值尾部和组的矩形映射。构造归约输入域，经已有 Slice/Copy/Permute/Reshape/Tile 表达布局，统一合法化到最后一轴 `top.Reduce`，再恢复源输出布局；不使用 Gather 或 GenericCpu。
- `sum / C` 及 `sum * float32(1/C)` 只有在 C 与证明后的有效归约宽度一致时才恢复为 `ReduceMean`。其他除数保留源缩放，不能擅自解释为均值。
- 归约内部使用独立 SSA 生成缓存，避免同一源值在不同归约/广播域复用错误布局。
- [Ops.td](../compiler/include/triton2tpu/IR/Ops.td)、[Dialects.cpp](../compiler/lib/IR/Dialects.cpp)：Load 的有 mask+other 与无 mask 形式；不接受有 mask 但没有定义 other 的新子集。

这里仍是从 typed TTIR 做语义和地址证明，不按函数名、constexpr 参数名或正则模式认定某个 kernel 是 Norm。

## 编译与独立验证

[axis_reductions.py](../examples/generic_model/axis_reductions.py) 提供可读 Triton 源码。以下命令只编译，所有中间产物与部署包集中到输出目录：

```bash
uv run --locked triton2tpu compile examples/generic_model/axis_reductions.py \
  --entry transpose_norm1 --input x=2,3,13 --input g=2 --input b=2 \
  --finite-values --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/axis-norm
```

原始 `[2,3,13]` 转置为 `[13,2,3]`，axis=1 长度为2，所以 gamma/beta 的形状是 `[2]`。

静态非连续规格通过 Python API 提供：

```python
import triton2tpu as t
t.compile_source(
    "examples/generic_model/axis_reductions.py", "sum1",
    {"x": t.TensorSpec((2,3,13), strides=(101,29,2), offset=3)},
    "output/strided-sum", finite_values=True,
    native_dir="compiler/build/generic",
    backend_python=".venv-cmodel/bin/python",
)
```

验证独立运行，不属于编译器职责：

```bash
cmake --build compiler/build/generic -j 3
ctest --test-dir compiler/build/generic --output-on-failure
uv run --locked python compiler/test/check_axis_e2e.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/axis-reproduce --gpu
```

固定语义/精度规则：Top FP32 对独立 NumPy oracle 为 atol/rtol=1e-5；真实 Triton CUDA 对同一 oracle 为 atol=1e-5、rtol=1e-4；目标对源 FP32 要求 relativeL2≤2%、cosine≥.999，CModel 对 TPU interpreter 要求 relativeL2≤.5%。FP16/BF16 源输入先独立量化再建立 oracle，不冒充目标支持精确 IEEE FP16 算术。

## 精度超限探针

首轮110个配置中有两个非连续 LayerNorm 输入未通过上述2%规则：`view3-norm1` 与 `grouped-view-norm`。原始数据周期29与物理 stride29 对齐，归约轴上变化很小。Top FP32 和实际 Triton GPU 均符合源参考，TPU interpreter 与 CModel 输出逐位相同，但对源 FP32 的 relativeL2 均为 **2.4293728%**。该现象定位在目标 BF16 路径，尚未证明具体由哪一步舍入/LUT引起，不能断言是转换错误或某一个算子的舍入。

失败报告和原始输入/输出保留在 `compiler/results/axis-e2e-first/`，两例另附 `precision-probe.json`。未删除失败、未调整阈值。随后使用固定随机种子的独立输入，去除数据生成周期与 stride 的相关性；原110个配置复验全部通过。常规配置通过不保证任意低方差输入满足2%精度界。

## 本轮验收结果

固定环境：Triton 3.9.0、PyTorch 2.15.0、MLIR 20.1.2、TPU-MLIR 1.30.2，源 CUDA 在 RTX 3060 上实际执行，目标为 CV181X BF16 CModel。

- 原生 CTest **13/13 组、1035项**通过，其中新增324项：152份真实 TTIR 正例、各自的指针类型契约反例，以及轴、combine、Mask、访存、输出覆盖、除数和 padding cast 舍入回归。
- `compiler/results/axis-final/report.json`：**152/152**个完整配置通过。包括全部轴向/转置模式、非连续视图、源低精度、只读重叠/零stride、keepdims、多program独立组、零/常量/大幅值 Norm 与 singleton。
- 本批 Top 对源参考最大 relativeL2 为 **8.20e-8**，源 GPU 为 **2.10e-7**；CModel 对源参考最大 **0.88633%**，最小 cosine **.9999609**。CModel 对 TPU interpreter 最大 relativeL2 **0.14739%**，不能宣称全部逐位相同。
- 既有60个高级组合/Batch MatMul/Attention/Conv-Pool、54个基础归约/MatMul、30个布局/选择/dtype配置全部通过独立 CModel 回归；输出分别在 `advanced-after-axis/`、`structured-after-axis/`、`tensor-after-axis/`。
- 最后补齐 padding 类型转换舍入证明后，最终二进制重新转换上述 **296个**配置，Top 原文及完整 native proof（包括生成常量）均与已完成数值验收的产物相同。记录在 `compiler/results/axis-delivery-native-recheck/report.json`；没有把这次产物一致性检查称作再次执行 CModel。
- 纯 CLI 的 `transpose_norm1` 和公开 Python API 的非连续 `sum1` 编译成功，分别保存在 `axis-cli/`、`axis-api-final/`，两者没有自动生成 validation 目录。

汇总与源码/二进制/报告指纹保存在 `compiler/results/axis-acceptance/acceptance.json`。原始失败探针属于已记录的精度限制，不计作通过。

真实 TTIR 可用 `uv run --locked python compiler/scripts/export_axis.py --output <新目录>` 重新导出；固定测试夹具在 `compiler/test/AxisInputs/`，附源码/TTIR/契约 SHA256 和上游版本。变异反例仅用于拒绝/证明回归，不冒充真实源程序端到端验收。

## 未支持范围

动态 shape/axis/地址、负 stride、任意不规则 gather、无法表示的 mask 空洞、跨 program 原子归约/合并、多输出 kernel、自定义 reduce combine、未知控制流，以及未证明的更高 rank 归约仍不支持。只读输入重叠合法不意味着支持输出重叠或输入输出别名。有限值契约不能替代越界/覆盖证明，也不承诺 NaN、正负零和 FP32 归约逐位一致。

没有执行本轮板端验收、性能评测或 ImageNet 全量重测。
