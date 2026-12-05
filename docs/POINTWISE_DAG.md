# P1：可组合逐元素表达式

本文保留 P1 阶段的范围和验收记录。后续标量常量、多输入、rank1/rank2 升级见 [P2 当前说明](POINTWISE_EXTENDED.md)。

2026-12-04 在 `dev/generic-model-export` 扩展原生 `--convert-ttir-to-top`。本轮 P1 指对话中的“逐元素表达式 DAG”，对应开发路线 S1-2 的两输入表达式组合与复用；不代表旧路线 P1 中的普通 rank 接口、更多输入和标量运算也已完成。

## 新增能力

一个真实 Triton kernel 内可以组合多个 Add、Sub、Mul、零阈值 ReLU；每一步可以读取输入值或此前的计算结果，也可以多次使用同一个 SSA 值。

| 示例入口 | kernel 内计算 |
| --- | --- |
| `mul_chain` | `(x+y)*y` |
| `sub_relu` | `maximum(x-y, 0)` |
| `fork_join` | `maximum((x+y)*(x-y), 0)` |
| `shared_value` | `s=x+y; s*s+(x-y)` |
| `parallel_relu` | `maximum(x+y,0)+maximum(x-y,0)` |
| `relu_mul` | `maximum(x,0)*y` |
| `square` | `x*x`，不使用的第二个运行时输入由单 kernel 编译器消除 |
| `ordered_sub` | `(y-x)*(x+y)`，保留减法的左右顺序 |

源码见 [pointwise_dag.py](../examples/generic_model/pointwise_dag.py)。它通过 constexpr 选择表达式，每次编译得到真实、已特化的直线 TTIR，不在 C++ 中按入口名识别计算。

## 编译示例

沿用 [通用导出接口的开发环境和构建步骤](GENERIC_EXPORT.md)，更新原生工具后执行：

```bash
cmake --build compiler/build/generic -j 3

uv run --locked triton2tpu compile examples/generic_model/pointwise_dag.py \
  --entry fork_join \
  --input x=1,1,1,1025 --input y=1,1,1,1025 \
  --finite-values \
  --native-dir "$PWD/compiler/build/generic" \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/p1-fork-join
```

输出为 `output/p1-fork-join/model.cvimodel`。`model.top_origin.mlir` 保留组合图，`frontend.json` 中的 `native_proof` 记录从 TTIR 恢复出的操作。编译命令不执行参考模型或 CModel。

将 `--entry` 换为表中的入口并使用新输出目录，即可编译对应表达式。内部图/调用 JSON 由前端自动生成。

## 分析和重写

- 地址分析仍要求完整输出覆盖、连续扁平索引和统一的正确 mask；输入输出不重叠的契约保持不变。
- SSA 映射为每个浮点计算结果保存依赖，允许叶节点与中间节点混合参与运算、重复使用相同值。
- 从最终 store 的值反向追踪计算图；保留的算术必须全部贡献到这个输出，无关算术明确拒绝。
- Top 操作按源 SSA 拓扑顺序发射，保留左右操作数及共享边，不做结合律重排。中间操作名称为独立的 `expr_0`、`expr_1` 等，单 kernel 最终输出仍名为 `result`。
- 这是受限语义分析，不是通过文本或正则推断算子。测试中的文本检查仅用于检查转换结果的操作和 SSA 边。

## 数值与支持边界

仍限连续 FP32、rank4 逻辑张量、最多两个输入缓冲区、单目的指针、一维 grid、现有静态索引子集。未加入任意标量运算、广播、归约、动态形状、多目的指针或原地修改。

不接受 fast-math 标志。存在 ReLU 时仍要求 `finite_values`：调用者保证 ReLU 实际消费的值有限，**包括复合表达式的中间结果**。仅保证原始输入有限不足以保证这一点，例如溢出后相减可能得到 NaN。该声明不产生数据扫描，也不承诺 NaN、无穷和正负零的位级等价。

FP32 Top 的计算恢复与 BF16 目标执行是不同阶段。下面的精确比较使用小整数，保证所有中间值在 BF16 中可精确表示，不代表任意 FP32 数据在目标上都能位级一致。

## 验证与实际结果

```bash
ctest --test-dir compiler/build/generic --output-on-failure

CUDA_VISIBLE_DEVICES='' uv run --locked python compiler/test/check_pointwise_dag_e2e.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/my-pointwise-dag
```

本轮结果：

- 原生 CTest 六组共 222 项通过；新增的 24 项覆盖真实 TTIR 的操作顺序、SSA 分支/复用、唯一结果名称、文本往返，以及 mask、地址、阈值、标量与 fast-math 等拒绝条件。
- `compiler/results/pointwise-dag-first/report.json` 为 passed：8 种表达式×2 种长度，共 16 个模型，48 次 Top/Tpu/CModel 与 NumPy 比较的最大绝对误差均为 0。
- `compiler/results/generic-after-p1/report.json` 为 passed：原通用前端的四个模型及契约/不支持语义检查通过；包含带权重和二维输出的分类器。
- 编译阶段只有原生转换和官方目标编译，实际执行由独立的 `examples/verify.py` 完成。该脚本现在分别保存 `top.logical.npz`、`tpu.logical.npz` 和 `cmodel.logical.npz`，不向编译 API 添加验证职责。
- 全程禁用 GPU 可见性，未重跑 ImageNetV2，也没有板端测试或性能结论。

真实 fixture 在 `compiler/test/PointwiseDAGInputs/`，来源、源码/TTIR SHA256、Triton 版本、特化参数和预期 DAG 均记录在 `provenance.json`。需要重新导出时，使用新目录运行 `compiler/scripts/export_pointwise_dag.py --output <新目录>`，核对后再更新 fixture，避免覆盖历史证据。
