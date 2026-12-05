# P3/P4：静态行表达式与分块矩阵乘法

后续升级：[组合与空间算子扩展](ADVANCED_COMPOSITION.md) 增加 rank3、仿射 Norm、一般选择后归约、低精度源类型和 Batch MatMul；本页保留首轮 P3/P4 的范围与历史验证记录。

本篇保留P3/P4首轮的范围与证据；同日后续条件选择、多输入行程序及最新测试总数见[条件选择扩展](SELECT.md)。

2026-12-05，开发分支 `dev/generic-model-export`。实现仍为 Python 专门化/编排、C++ MLIR Pass 恢复语义、官方 TPU-MLIR 1.30.2 编译 CV181X BF16。编译 API 和 CLI **只生成部署包，不执行推理验证**。

## 支持范围

| 阶段 | 已接入的真实 TTIR | 当前语义和 Top 表达 |
| --- | --- | --- |
| P3 归约 | `tt.reduce` 及 combine region | 连续 FP32 `[R,C]`，每 program 一行；sum/max；归约内部 axis0 对应整张量最后一维；输出 `[R,1]`；`top.Reduce` |
| P3 数学 | `math.exp/log/sqrt/rsqrt/absf`，`arith.negf` | Exp/Log/Sqrt/Abs；rsqrt 用 `top.Pow(exponent=-0.5)`；负号用 MulConst；实际按 SSA 操作转换 |
| P3 组合 | Add/Sub/Mul/Div、标量常量、归约结果广播 | `[R,C]` 与 `[R,1]`；编译期常量由 C++ 生成冻结 Weight；普通张量 Div；不把此能力推广到旧扁平分析器的全部表达式 |
| P3 Softmax | max→subtract→exp→sum→divide | 稳定最后一维 Softmax，不按 Python 入口名称生成高层 Softmax 标签 |
| P3 Norm | mean、平方、epsilon、rsqrt、广播 | 无可学习 affine 参数的最后一维 LayerNorm/RMSNorm；epsilon 来自真实 FP32 常量 |
| P3 where | 数据比较 `x>0` 和 select 的 SSA 关系 | 有限值 `where(x>0,x,-x)` 证明后生成 Abs；地址比较独立处理；**一般数据比较/where 尚不支持** |
| P4 MatMul | `tt.expand_dims/broadcast/dot`、`scf.for/yield` | FP32 `[M,K]×[K,N]→[M,N]`；二维 grid、多 M/N tile、静态 K 循环、各维尾块；实际 `top.MatMul` |
| P4 参数 | 运行时 B 或冻结 KN 布局 W | 两种路径分别编译、运行验证；不将运行时参数偷偷冻结；旧 OI 常量 FC 的 Permute 路径保留 |
| P4 组合 | bias `[N]` 广播、零阈值 max/ReLU | 支持运行时 B/bias、冻结 W/bias；接受已被 Triton 合并进单次 dot 初始累加器的 bias，也接受循环完成后的显式 Add；ReLU 独立表达 |

示例：[reductions.py](../examples/generic_model/reductions.py)、[matmul.py](../examples/generic_model/matmul.py)。包装器仍只描述调用/输出，不携带高层算子类别。用户不手写 graph/invocation；源码接口自动导出它们。

新直接 Pass：

- `--convert-ttir-rows-to-top='input-shape=3,13 output-shape=3,13 grid=3 block=16 disjoint-io=true finite-values=true'`
- `--convert-ttir-matmul-to-top='left-shape=19,23 right-shape=23,21 grid-shape=2,2 block=16 constant-right=false bias=false disjoint-io=true finite-values=true'`

它们由 `KernelCompiler.cpp` 根据接口形状提出候选，再验证整段 TTIR，接入单 kernel 和通用模型两个入口。不是依据源码函数名、正则替换或 ONNX 回退。

## 编译示例

在开发环境构建一次：

```bash
cmake -S compiler -B compiler/build/generic -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release
cmake --build compiler/build/generic -j 3
```

Softmax：

```bash
uv run --locked triton2tpu compile examples/generic_model/reductions.py \
  --entry softmax --input x=3,13 --finite-values \
  --native-dir compiler/build/generic --backend-python .venv-cmodel/bin/python \
  --output output/softmax
```

运行时两个输入矩阵：

```bash
uv run --locked triton2tpu compile examples/generic_model/matmul.py \
  --entry matmul --input a=19,23 --input b=23,21 --finite-values \
  --native-dir compiler/build/generic --backend-python .venv-cmodel/bin/python \
  --output output/matmul
```

带运行时 bias/ReLU：使用 `--entry bias_relu` 并增加 `--input bias=21`。冻结参数：使用 `--entry frozen` 或 `frozen_bias_relu`，只声明 `--input a=19,23`，用 `--weights parameters.npz` 提供 `b[23,21]` 及可选 `bias[21]`。不需要提供实际运行时输入数据。

产物位于指定输出目录：`model.cvimodel`、Top/TPU/final MLIR、真实 TTIR、自动生成的图/契约、权重、完整编译日志和报告。P3 epsilon/除数等常量由 C++ 发射 `top.Weight` 并在证明报告记录 FP32 值/shape；Python 后端只据此序列化 NPZ。编译时不知道输入数据，不进行数值扫描。

## 证明内容

行分析使用关于 program/lane 的仿射地址，核对整行输入与输出、尾部 mask、归约 region 的两个参数与返回 SSA。sum 的 padding 必须为零，max 必须为负无穷；经过数学/算术/where 后继续追踪 padding 值。归约后的行标量与逐元素值分开表达，避免将不同轴或错误补值误认为同一计算。地址溢出、修改后的 combine region、错误 shape/axis/mask 均拒绝。

矩阵分析解释整数、指针和 mask 张量，浮点张量只携带来源/累加覆盖信息。遍历**每个实际 program、K tile 和 lane**，证明 A/B 的精确地址、输入边界、零填充、累加 carry、输出地址、写覆盖及互斥性；不计算 host 参考值来代替结果。静态循环以 step1 从零开始，必须完整覆盖 K。bias 必须来自正确 `[N]` 地址并且只加一次；ReLU 必须位于完成的累加结果之后。证明成本随静态 grid/K tile 数量增长，尚未优化为大矩阵的符号区间证明。

`--finite-values` 是调用者对有效数据及有效中间值的数值契约；归约尾部的显式负无穷身份值另行处理。log/rsqrt 等要求满足其有限实数值域。当前 ABI/源指针/累加器均为 FP32，`tt.dot` 为默认 IEEE 输入精度；FP16/BF16 源类型、显式 cast、TF32、batch MatMul、三维 batch grid 和动态循环未实现。目标 BF16 不等于源 BF16。Tensor Core 的精度与调度优化也不会被保留。

## 固定后端的合法化

实验发现以下限制，原失败目录均保留：

1. CV181X 不支持直接 `top.Rsqrt` 或 `ConstantFill`：rsqrt 发射 Pow，常量发射冻结 Weight，避免传给官方不支持的操作。
2. Greater `CompareConst` lowering 会中止；这里只对可证明的 Abs 选择惯用式合法化，一般 where 在 C++ 明确拒绝。[固定源码](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/lib/Conversion/TopToTpu/CV18xx/CompareConst.cpp)。
3. 直接将运行时 bias 接到 MatMul 时，Top/TPU 参考与 CModel 不一致；改成显式 Add 后，官方 TPU 优化还会重新融合并丢失激活。运行时 bias 因此采用 **MatMul→Copy→广播 Add→ReLU**，Copy 阻止该不正确融合；冻结 bias 路径不需要此处理。不修改官方 wheel。
4. 官方 BF16 LUT、矩阵输出量化与广播 Add 的舍入会带来数值差异，不能声称 FP32 或各 BF16 阶段天然逐位相同。

初始目标能力记录 `compiler/results/p34-first/`、后续 `p34-third/`；完整首次 `structured-first/` 与第二次 `structured-second/` 的失败也保留。第二次测试还遇到了并行重链接导致执行文件暂时不可执行；最终验收固定二进制后重新跑完整集合，不把失败用例排除。

5. 零方差数据补测发现 `sum(x)/C` 的标量 LUT 会把常量行的均值算偏，使 LayerNorm 输出约 -0.9766。C++ 现在从已证明的 ReduceSum 与真实 FP32 除数 C 恢复 `ReduceMean`，均值和方差均使用原生 mean；没有改变误差阈值。原失败 `structured-data-final/` 保留，修复后9个输入复验全部通过。

## 独立验收

源码导出脚本：[export_structured.py](../compiler/scripts/export_structured.py)，50 份真实 fixture 和 Triton 版本、源文件/TTIR SHA256、专门化与启动参数位于 [StructuredInputs](../compiler/test/StructuredInputs)。当前测试覆盖：

- 行 shape `[1,16]`、`[3,13]`、`[2,33]`，BLOCK16/64，11 个归约/数学/组合入口。
- MatMul M/K/N 为 `(16,16,16)`、`(19,23,21)`、`(3,7,5)`、`(33,35,17)`，分别测试运行时、冻结、bias/ReLU；额外 `(35,37,21)` 使用 BM32/BN16/BK32。
- 4 个公开 `compile_kernel` 独立 AOT 用例，含原生生成常量、运行时矩阵、冻结矩阵及 bias。
- 79项新原生检查（50正例+23反例+6次直接Pass/重读检查），连同原有273项共352项、8组CTest通过。语义拒绝用例明确标为对真实 TTIR/契约的变异，不冒称重新导出的负例；包括 combine/axis/身份值、mask、K carry/step/覆盖、地址、grid、dtype、别名、有限值契约及 bias shape。

运行：

```bash
ctest --test-dir compiler/build/generic --output-on-failure
CUDA_VISIBLE_DEVICES='' uv run --locked --offline python compiler/test/check_structured_e2e.py \
  --native-dir compiler/build/generic --backend-python .venv-cmodel/bin/python \
  --output compiler/results/structured-reproduce
```

运行完整端到端约需数分钟；输出目录必须为新目录。编译完成后，独立脚本调用官方 Top/TPU/CModel 执行器，对照 NumPy 数学参考；浮点归约/数学实现允许 Top FP32 `atol=rtol=5e-6`。BF16 对 FP32、CModel 对 TPU 分别要求相对 L2≤0.02、cosine≥0.999，精确零向量单独按相等判断。没有放宽输入索引或输出 ABI 检查。实际执行报告位于 `compiler/results/structured-mean-final/report.json`；最终54例全部通过，Top对NumPy最大绝对误差2.3841858e-7，CModel对FP32最大相对L2约0.5233%；本批CModel/TPU逐位一致。另复用这批编译模型，用 [check_structured_data.py](../compiler/test/check_structured_data.py) 验证 Softmax/LayerNorm/RMSNorm 的全零、常量2与较大幅值输入，共9例通过，报告 `compiler/results/structured-data-mean-final/report.json`。这不是任意数据的误差上界；此次没有新增板端运行或重跑 ImageNetV2 10k。

这里交付的是有明确边界的 P3/P4 静态 FP32 子集；旧路线的一般广播/stride、任意比较/where、其他 dtype 和 batch/三维矩阵表达仍是后续扩展项。

复验输入而不重新编译：

```bash
CUDA_VISIBLE_DEVICES='' uv run --locked --offline python compiler/test/check_structured_data.py \
  --models-dir compiler/results/structured-reproduce --backend-python .venv-cmodel/bin/python \
  --output compiler/results/structured-data-reproduce
```

fixture 保留真实 TTIR 原始 SHA256； fresh 导出额外比较只规范化项目/Triton安装路径的哈希，以便在其他 clone/venv 路径复现，未修改送入转换器的 IR。

最终二进制另对54例重新转换，Top原文和编译器生成常量与已执行验证版本完全相同，记录 `structured-mean-final/final-native-recheck/report.json`；两个新Pass的直接 `triton2tpu-opt` 调用及Top重读也纳入CTest。
