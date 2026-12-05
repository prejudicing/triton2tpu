# 静态广播、一般选择与源 dtype 扩展

后续交付见[归约组合、Batch MatMul、Attention 与 Conv/Pool](ADVANCED_COMPOSITION.md)。下文记录本轮静态张量升级的基线，FP16 Conv/Norm 等原先未实现的子集已有后续扩展。

2026-12-05，开发分支 `dev/generic-model-export`。这轮增加 C++ [TensorToTop.cpp](../compiler/lib/Conversion/TensorToTop.cpp) 的 `convert-ttir-tensor-to-top` Pass，并扩展现有 MatMul 的源类型分析。Python 收集调用信息，计算恢复、完整访存证明和 Top 构造仍由 C++ 完成；编译接口只生成 `.cvimodel`，不执行验证。

## 已接通的范围

| 项目 | 本轮范围 | Top / CV181X 表达 |
| --- | --- | --- |
| 广播 | `[M,N]+[N]`、`[M,1]+[1,N]`、静态 singleton 广播、rank3 逐元素 | Reshape、Permute、Tile、Copy、Add/Sub/Mul |
| 布局 | `tl.trans`、静态 `tl.reshape`、索引转置、二维逐元素 tile / 多 program、非负静态 stride、storage offset、零 stride 输入 | Permute、连续 Slice、原生 strided Copy；不生成 Gather/GenericCpu |
| 比较 | 有序 `>`、`>=`、`<`、`<=`、`==`，有限值下 `!=` | Sub、Copy、Relu、Abs、CompareConst(Equal,0)；不是直接发射目标不支持的一般 Compare |
| 选择 | `where(x>y,x+y,x*y)`，布尔 AND/OR/XOR，比较张量作为输出 | 0/1 mask、Mul、Max、Abs、Add；沿 SSA 组合，不按函数名猜测 |
| 源类型 | FP32、FP16、BF16、bool 指针，显式 `to(float16/bfloat16/float32)` | 真实 typed TTIR；目标统一 BF16，模型传输为 FP32 |
| 累加 | FP16/BF16 输入先提升到 FP32 进行算术；二维 MatMul 的 `tl.dot` 必须为 FP32 accumulator | 源类型与累加类型分别证明；目标由官方 BF16 lowering 实现 |

布局分析支持 rank1～4；任意非单位最内维 stride 的 Copy 当前限 rank≤3，rank4 的这一情况明确拒绝。CV18xx TDMA 要求 W 维单位 stride，Pass 将二维/三维 stride 放入 N/C/H，W 固定为 1。输出为新分配的连续张量。

新 Pass 穷举静态 program/lane 的整数地址与 mask，证明每个输出恰好写一次、有效读取有界，随后验证完整地址映射为静态仿射布局；不抽样访存，也不在 host 上计算输入数据。证明开销随 grid/tile 与张量元素数增长。旧的 Conv/Pool/行/MatMul 分析器仍优先使用，已有归约支持范围不因本轮自动扩大。

目前需要显式 mask 的 load、每 kernel 一个输出 store、无 region 的逐元素程序；归约和 K-loop 继续走既有专用 Pass。动态 shape、负 stride、数据相关地址/分支、原子操作、任意 gather/scatter、混合 PyTorch 捕获、FP16 Conv/Norm 并未因此完成。

## 精度策略与传输 ABI

默认 `precision_policy="strict"` 保留原有受限子集。一般比较、源低精度类型和 cast 必须显式选择 `"bf16"`；比较还需要 `finite_values=True`，约定有效输入和中间结果有限。这是编译契约，不会扫描输入数组。

`bf16` 表示用户允许按 CV181X BF16 部署精度重定向运算与源 cast。**不保证 IEEE FP16 算术、精确 FP16 舍入或所有 FP32 中间值的位级等价**。FP32 accumulator 是源 TTIR 的类型证明，不能理解为目标所有中间张量均保留 FP32。源 FP16/BF16→FP32 的扩展和 FP32→低精度→FP32 的边界会在报告中保留；Top 中用 Copy 保持边界，Top 解释器按提升后的 FP32 参考运行，部署按 BF16 处理。因此这也不等于实现了一个精确 IEEE FP16 cast 模拟器。

近值比较可能改变分支。例如源 FP32 的 `1.0003 > 1.0` 为真，BF16 中两个输入都变成 `1.0`，CModel 结果为假。独立精度探针将此差异记录为预期的部署行为；不把这种结果误报成源 FP32 语义完全等价。需要保留这种比较语义的程序应使用默认策略并接受当前的“不支持”诊断。

源指针类型不等于模型 I/O 类型：当前 `.cvimodel` 输入/输出使用 **FP32 transport**。FP16/BF16 输入应先舍入为对应源存储值，再用 FP32 数组传输；bool 用 FP32 的 0/1。`examples/verify.py` 已执行该输入转换，输出保留 FP32 carrier。BF16 可用 FP32 数组存储其精确值，无需 NumPy BF16 dtype。普通输入传物理 backing storage，offset 不需要 host 重复切片；kernel 的静态地址证明已包含 offset。

报告 `frontend.json` / `native-report.json` 包含 `source_types`、`source_casts`、`fp32_accumulator`、`top_reference`、`transport_dtype`、`precision_policy`；后端报告包含 `global_codegen`。一般比较必须走 global codegen，因为固定官方版本的 CompareConst 没有 CV18xx local codegen；当前以正确性为先，尚未做这条路径的性能调优。

## 使用

开发环境已经构建原生工具，并让两个 uv 环境使用当前源码后：

```bash
# 只编译 x[3,13] + bias[13]
uv run --locked triton2tpu compile examples/generic_model/tensor_features.py \
  --entry add_bias --input x=3,13 --input bias=13 \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/broadcast

# 一般 where；显式允许 BF16 部署精度
uv run --locked triton2tpu compile examples/generic_model/tensor_features.py \
  --entry general_where --input x=97 --input y=97 \
  --precision-policy bf16 --finite-values \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/where
```

低精度 CLI 可增加 `--input-dtype x=float16 --input-dtype y=float16`，同时设置 `--precision-policy bf16`。Python 接口还可以表达静态 view：

```python
from triton2tpu import TensorSpec, compile_source

compile_source(
    "examples/generic_model/tensor_features.py", "strided_copy",
    {"x": TensorSpec((3, 5), strides=(20, 2), offset=1)},
    "output/strided", native_dir="compiler/build/generic",
    backend_python=".venv-cmodel/bin/python", finite_values=True,
)
```

此处输入逻辑 shape 为 `(3,5)`，物理 backing 为 `(50,)`；访问元素 `1 + row*20 + col*2`。`TensorSpec` 可显式传 `storage_shape`，否则计算最小 backing extent；符号张量提供 `.stride(axis)`。`graph.json` 和自动生成的 invocation 同时记录逻辑维度、物理形状、stride、offset，不要求用户手写调用契约。

## 验收与复现

```bash
cmake --build compiler/build/generic -j 3
ctest --test-dir compiler/build/generic --output-on-failure

uv run --locked --offline python compiler/test/check_tensor_e2e.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/my-tensor-check

# 可选：本机 NVIDIA 上执行相同源 kernel 与输入，对照独立 source oracle
uv run --locked --offline python compiler/test/check_tensor_gpu.py \
  --results compiler/results/my-tensor-check
```

本轮 `compiler/results/tensor-e2e-accepted/report.json`：30 个源码→C++→Top/TPU/CModel 配置全部通过，另有 3 个默认策略拒绝例和 1 个近值比较精度探针；独立 source oracle 使用 NumPy / PyTorch，输入源类型舍入用 PyTorch，避免用编译器自己的转换实现作参考。Top 对提升后的 FP32 参考进行检查，TPU/CModel 对 source dtype 参考分别记录误差；最大 CModel/source relative L2 为 **0.005369**。比较输出在受控可精确表示的数据、相等值和正负零上精确核对，不为错分支放宽误差。

同目录 `gpu-report.json`：RTX 3060 上 30 个实际 Triton kernel 配置全部通过 source oracle 检查。原生 CTest 共 10 组、519 项检查通过，其中新增 40 项基于真实 typed TTIR 的正/反例；`compiler/results/select-after-tensor/report.json` 的旧条件选择 54 个配置全部回归通过。测试产物位于忽略的 results 中；上面命令可重建。真实 TTIR fixture、调用契约、源文件与版本哈希保存在 `compiler/test/TensorInputs/`，可用 `compiler/scripts/export_tensor.py --output 新目录` 重新导出。

这轮没有重新测 ImageNetV2 或板端性能；软件数值通过不代替硬件验收。
