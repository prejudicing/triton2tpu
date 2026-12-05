# 等价写法与不依赖参数名的空间语义恢复

2026-12-05，本轮扩展 C++ 语义分析，使已公布 Conv/Pool/MatMul 子集能够接受更多等价源程序。源码入口仍只编译 `.cvimodel`，验证单独执行；没有新增 Python TTIR 翻译器或 ONNX/CPU 回退。

## 用户可见变化

- **Conv/Pool 自动编译不再依赖 `SH/SW/KH/KW/DH/PT` 等 constexpr 名字。** C++ 不再读取 `invocation.specialization` 来猜测几何参数，也不再枚举旧的 stride1/2、对称 padding 候选。
- 支持空间索引的加乘顺序和拆分形式、i32 移位、OR/XOR/取反 mask、有符号/无符号比较，以及可证明的 CI 仿射整除。
- Conv 支持非零起点、正静态步长的 CI 循环，按实际权重槽位核对完整窗口；不再要求 KH/KW 乘积按固定顺序出现。bias 可以出现在后置加法的任一侧。
- Pool 可从完整读取窗口恢复 KH/KW，允许静态窗口读取/累加顺序变化。
- MatMul 可传播 loaded tile、地址和 mask 的 `tt.trans`/等元素数 reshape；支持非零起点、正静态步长的 K-loop，继续证明 K 累加与输出覆盖。

例如以下两种 loaded tile 布局现在可恢复到相同的矩阵计算：

```python
# 直接读取所需的转置存储布局
b = tl.load(B + n[None, :] * K + k[:, None], ...)

# 先读自然 tile，再显式转置
bt = tl.load(B + n[:, None] * K + k[None, :], ...)
b = tl.trans(bt)
```

示例 [equivalent_forms.py](../examples/generic_model/equivalent_forms.py) 的参数名为 `step_rows`、`border_left`、`window_rows` 等，既不使用旧提示名字，也不需要编辑编译器才能导出。循环例子为：

```python
for cursor in range(5, 5 + 2 * channels, 2):
    ic = (cursor - 5) // 2
```

这是确定访问 `0..channels-1` 的循环，不是允许任意循环通过。

## 仍然需要哪些编译信息

前端仍需要真实的 constexpr **值**，才能调用 Triton 生成专门化 TTIR；`TensorSpec` 仍提供静态 shape/dtype/布局，装饰器仍声明哪个参数是输出、哪个 constexpr 表示 tile 大小。这些参数名字可以变化，但声明必须对应实际函数签名。

本轮取消的是 **C++ 按某些固定 constexpr 名字发现空间几何**。已经专门化的 TTIR 交给原生编译器时，删除、改名甚至提供过时的 `specialization` 元数据，都不能改变 C++ 从真实指令恢复的计算；这不意味着从 Python 源码编译时可以丢掉专门化值。

指针本身不包含所有张量维度，因此这也不是“仅凭 TTIR 自动猜出一切 shape”。图连接、静态形状、指针角色、grid/block、别名和精度契约仍来自前端。

## C++ 实现

- [SpatialDiscovery.cpp](../compiler/lib/Analysis/SpatialDiscovery.cpp)：按 typed MLIR SSA 跟踪整数、指针、load、mask 和 X/W 乘积。由权重地址定位 kernel 轴，结合输入地址差和 mask 边界构造几何候选；Pool 结合完整窗口读取集合恢复形状。
- [IntegerProgram.cpp](../compiler/lib/Analysis/IntegerProgram.cpp)：精确处理 i32 算术、位逻辑、移位和比较；CI 相关整除只在可以证明保持仿射且无未定义溢出的情况下接受。
- [ConvAnalysis.cpp](../compiler/lib/Analysis/ConvAnalysis.cpp)、[PoolAnalysis.cpp](../compiler/lib/Analysis/PoolAnalysis.cpp)：候选仍必须通过所有 program/lane 的地址、mask、身份值、算术和覆盖检查。
- [MatMulToTop.cpp](../compiler/lib/Conversion/MatMulToTop.cpp)：传播转置后的 lane 到原地址/mask 的对应关系，检查实际 dot 输入和 FP32 accumulator；没有把 `tt.trans` 当作无操作删除。
- [KernelCompiler.cpp](../compiler/lib/Compiler/KernelCompiler.cpp)：调用几何发现，再运行已有转换 Pass。报告 `geometry_source="ttir-address-mask-proof"` 和实际使用的转换参数。

发现阶段使用少量确定坐标构造候选，**不是用坐标抽样代替正确性证明**。只有完整语义检查通过，才能生成 Top。一个候选通过后，现有转换 Pass 仍独立检查该合同。

固定输出 shape 下，末尾未使用的 padding、单输出位置上的 stride，或 kernel 尺寸为1时的 dilation，可能无法唯一确定。本实现选择经过完整证明的规范等价几何。例如 right padding 从1变成0但输出 shape 和所有有效窗口完全一致时，两者对应同一个受支持计算；不承诺保留原始参数的写法或所有数值。

## 不能把不同程序误判为等价

检查的不只是“都能编译”。测试要求同组程序生成完全相同的规范化 Top，并逐位比较 CModel 输出。

如果将合法的矩阵输入转置改成另一种合法转置，编译器可以生成**不同的正确 Top**，而不应该强行拒绝所有不同程序。错误地址、遗漏输出、错误 mask/权重覆盖、无法证明的布局等必须拒绝，不能套用原先的等价图。

本轮还修正了 MatMul 的布尔常量解释：i1 `true` 必须表示1，不能作为有符号整数扩展为-1。新增“整块对齐但输出 mask 被取反”的拒绝例，避免 mask 被误判为有效。i1 加法与合法布尔逻辑区分，layout transform 必须保持元素类型；尚未证明的 accumulator 转置仍明确拒绝。

## 使用

从项目根目录运行，已构建当前原生工具并配置两个环境：

```bash
# 显式 tl.trans、宽 tile、尾块、非零起点和步长的 K-loop
uv run --locked triton2tpu compile examples/generic_model/equivalent_forms.py \
  --entry matmul_transpose_wide --input a=19,23 --input b=37,23 \
  --finite-values --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/equivalent-matmul
```

编译空间参数名字完全不同的卷积例子：

```bash
mkdir -p output
uv run --locked python - <<'PY'
import numpy as np
np.savez("output/demo-weights.npz",
         w=np.ones((3,2,2,3),dtype=np.float32)/8,
         b=np.zeros(3,dtype=np.float32))
PY
uv run --locked triton2tpu compile examples/generic_model/equivalent_forms.py \
  --entry conv_renamed --input x=2,2,9,10 --weights output/demo-weights.npz \
  --finite-values --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/equivalent-conv
```

最终产物均为输出目录内的 `model.cvimodel`，命令不进行推理。

## 验证与复现

```bash
cmake --build compiler/build/generic -j 3
ctest --test-dir compiler/build/generic --output-on-failure

uv run --locked --offline python compiler/test/check_equivalence_e2e.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/my-equivalence-check --gpu
```

实际结果：

- `compiler/results/equivalence-final/report.json`：41个配置，14组等价程序；源码→C++→Top/TPU/CModel 及 RTX3060 同源 GPU 全部通过。同组规范化 Top 一致，CModel 输出逐位相等。
- 本批最大 CModel/source relative L2 为 **0.0051047（约0.5105%）**，CModel/TPU 为 **0.0034697**；不代表目标与源浮点逐位相等。
- 新增131项原生检查：真实源码正例、过时/删除元数据、组内 Top 一致性以及显式变异的语义反例。当前原生回归总计 **12组、711项**。
- 上轮60个组合/Attention/空间配置以及旧54个行/MatMul配置独立回归，报告为 `advanced-after-discovery`、`structured-after-equivalence`。
- 实际 TTIR、调用合同、源与工具版本哈希在 `compiler/test/EquivalenceInputs/`。使用 `compiler/scripts/export_equivalence.py --output 新目录` 可重新导出。显式修改的测试 IR 只用于反例或不同计算的结构检查，不冒充真实源码正例。

旧失败记录 `equivalence-first`、`equivalence-e2e-first` 和初期 CTest 日志保留。原先要求“过时几何提示必须拒绝”的两项检查已升级为“不得覆盖真实 TTIR”；原先固定 step1/错误mask 的诊断检查也同步到新的语义诊断，没有把错误地址程序改成正例。

本轮扩展的是公开空间/矩阵子集，不是任意整数表达式、任意循环、任意 rank/stride 归约、任意 accumulator 布局转换或动态模型。不能证明的情形仍拒绝。精度仍遵守 [BF16部署策略](TENSOR_UPGRADES.md)，未新增板端或性能结论。
