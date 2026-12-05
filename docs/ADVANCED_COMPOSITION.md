# 归约组合、Batch MatMul、Attention 与 Conv/Pool 扩展

后续更新：[等价写法与空间语义恢复](EQUIVALENT_FORMS.md)已移除Conv/Pool对固定constexpr参数名和旧几何候选的依赖，并扩展显式tile转置和静态循环；下文的验证计数记录本阶段历史。

2026-12-05，在 [静态张量升级](TENSOR_UPGRADES.md) 基础上完成四项升级。继续使用 Python 导出调用图、C++ 分析真实 TTIR 和构造 Top、官方 TPU-MLIR 生成 CV181X BF16 `.cvimodel` 的分工。编译接口不运行模型；以下数值检查属于独立测试。

## 1. 归约与广播、选择、cast 的组合

扩展 [RowToTop.cpp](../compiler/lib/Conversion/RowToTop.cpp)，由 `convert-ttir-tensor-to-top` 发现真实 `tt.reduce` 后调用同一行分析器，不另写 Python 计算翻译器。

- 静态 rank2/rank3，最后一维 Sum、Max、Mean；返回保留末维 1 或去掉末维的结果。
- 将外层静态维度折成 rows，计算结束后恢复源输出 shape。一个 program 处理完整一行，尾块必须使用正确的 reduction identity。
- `[D]` 参数广播到所有行，支持 LayerNorm/RMSNorm 的 scale 和 bias，既可为运行时输入，也可冻结为权重。
- 有限输入/有效中间值约定下支持一般 `where` 后归约，支持布尔条件组合；显式 BF16 策略下允许 FP16/BF16 源 load/cast、FP32 计算。
- 将 `sum / D` 和对应的 FP32 倒数乘法恢复为 ReduceMean，避免固定 CV18xx 标量 LUT 在常量行上产生错误偏移。
- padding 的符号无穷/零与有效行标量分开分析；可证明 Softmax 中 `exp(-inf - finite)=0` 的尾部身份值。

本轮实际验收包括 rank2/rank3、三种源浮点类型、仿射 LayerNorm/RMSNorm、sum/max/mean、squeeze、masked sum、Softmax；另外检查零行、常量行和大幅值输入，冻结 affine 参数。跨 kernel 的转置/布局后再归约可以通过调用图连接；**同一个归约 kernel 内的任意 strided/transpose 读取、任意轴归约、分多个 program 的一行归约尚未支持**。当前行路径要求连续输入；非零 storage offset 会拒绝。

跨布局组合的 `transpose_norm` 用例已经实际验证 Tensor 转置→仿射 LayerNorm 两个真实 kernel 的连接与数值。

源码例子：[advanced.py](../examples/generic_model/advanced.py) 的 `layer_norm`、`rms_norm`、`masked_sum`、`softmax`。

## 2. Batch MatMul

扩展 [MatMulToTop.cpp](../compiler/lib/Conversion/MatMulToTop.cpp)：

```text
A[..., M, K] × B[..., K, N] → Z[..., M, N]
```

支持静态 rank2～4、前导 batch 维按 singleton 广播、二维/三维 grid、左右矩阵的转置读取、M/N/K 尾块和静态 K-loop。源 FP16/BF16 需要显式 BF16 策略；`tl.dot` 的 accumulator/result 必须为 FP32。运行时或冻结的右矩阵及已有 bias/ReLU 支持继续保留。

分析器遍历所有 batch/program/tile/lane，核对 A/B 的 batch 偏移、转置地址、mask、K 覆盖及输出恰好写一次。恢复后显式 Permute/Reshape/Tile，生成 batch 维一致的 Top.MatMul。目标重新调度，不保留 NVIDIA tile 调度和性能承诺。

实际新配置包括两个 batch、rank4、两侧分别广播不同的 batch 维、rank2 右矩阵广播、左右转置、FP16/BF16 输入、19×23×21 尾块。

## 3. 小型 Attention 完整串联

[advanced.py](../examples/generic_model/advanced.py) 的 `attention` 是四个真实 Triton kernel：

```text
Q × Kᵀ → scores
scores / sqrt(D) + mask → scaled
Softmax(scaled) → probabilities
probabilities × V → output
```

输入为 `Q[B,M,D]`、`K[B,N,D]`、`V[B,N,Dv]`、`mask[N]`。当前例子的 mask 是跨 query/batch 广播的有限加性 key mask；不是动态稀疏注意力或完整 Transformer。输出同时返回 `output` 和 `probabilities`，用于独立核对中间连接。

四个配置覆盖 batch1/2、16 对齐尺寸、5/7 等尾块、`D=23` 的非整数缩放，以及零 Q/K 输入；另用零 mask 补测均匀概率。验收使用普通 NumPy 稳定 Softmax 与矩阵乘法，以及真实 Triton GPU 执行；没有使用导出的 Top/CModel 结果生成期望值。

修复了模型串联的 `top.None` 复用问题：固定上游 `module::getName(top.None)` 总返回 `NoneOp`，仅改变 loc 仍会在 `saveWeight()` 中重名。C++ 模型/单 kernel 编译器现在共用一个 None SSA sentinel；Attention 的双 MatMul 不再触发该断言。

## 4. Conv/Pool 参数与源类型

扩展已有 [ConvAnalysis.cpp](../compiler/lib/Analysis/ConvAnalysis.cpp)、[PoolAnalysis.cpp](../compiler/lib/Analysis/PoolAnalysis.cpp) 和对应转换 Pass。

| 项目 | 新范围 | 本轮实际目标配置 |
| --- | --- | --- |
| Conv batch | 静态 NCHW batch，仍为冻结 OIHW 权重 | batch2 |
| kernel/stride | 正静态非方 kernel、独立 SH/SW | 2×3 核、stride2×3，另有1×1/3×3 |
| padding/dilation | 显式四边 padding、独立 DH/DW | pads=(1,2,0,1)，dilation=(2,1) |
| group | 满足输入/输出通道整除关系的 grouped/depthwise Conv | group2、3 通道 depthwise |
| Pool | 静态 batch、固定非方窗口/步长/四边 padding；MaxPool 与固定除数 AvgPool | batch2，2×3窗口、stride2×1、非对称 padding |
| dtype | FP32/FP16/BF16 源指针、FP32 中间运算；目标 BF16 | Conv 四类各三种 dtype；Pool 两类各三种 dtype |

AvgPool 当前采用 **count_include_pad=True、ceil_mode=False**；排除 padding 的动态除数、ceil mode、Pool dilation 未加入本轮范围。Conv 仍要求一个可证明的 CI/group 累加循环或静态展开；不支持动态权重 Conv、转置卷积或任意多输出 kernel。

当前通用入口从 weight shape 和真实 TTIR 的地址、mask、权重索引恢复几何，不再根据 `SH/SW/KH` 等固定名字猜测。几何候选仍必须完整通过原有证明；直接 Pass 也可显式给定参数。详见[后续等价写法升级](EQUIVALENT_FORMS.md)。

## 使用与验证

开发环境构建：

```bash
cmake --build compiler/build/generic -j 3
ctest --test-dir compiler/build/generic --output-on-failure
```

从 Triton Attention 源码**只编译**：

```bash
uv run --locked triton2tpu compile examples/generic_model/advanced.py \
  --entry attention \
  --input q=2,5,16 --input k=2,7,16 --input v=2,7,9 --input mask=7 \
  --finite-values \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/attention
```

仿射 LayerNorm：

```bash
uv run --locked triton2tpu compile examples/generic_model/advanced.py \
  --entry layer_norm --input x=2,3,13 --input g=13 --input b=13 \
  --finite-values \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/layer-norm
```

低精度源输入增加 `--input-dtype x=float16` 等对应参数及 `--precision-policy bf16`。一般比较/masked sum 也需要该精度策略。策略沿用 [张量升级](TENSOR_UPGRADES.md)：模型 I/O 仍为 FP32 carrier，目标不保证 IEEE FP16 cast 舍入或全部 FP32 accumulator 中间精度。

运行 60 个独立端到端配置，并可选使用本机 NVIDIA GPU 对照源 kernel：

```bash
uv run --locked --offline python compiler/test/check_advanced_e2e.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/my-advanced-check --gpu
```

不带 `--gpu` 仍会执行独立 NumPy/PyTorch、Top、TPU 参考和 CModel 检查；编译 API 本身不执行这些步骤。`--case 名称` 可重现单个配置，例如 `attention-tail`。结果目录必须为新目录。

真实 TTIR、契约与源版本哈希位于 `compiler/test/AdvancedInputs/`，使用 `compiler/scripts/export_advanced.py --output 新目录` 可重新导出。原生检查有正例、错误 batch 地址/转置/coverage、错误归约轴/combine、错误实际几何与缺失精度契约等负例；过时几何提示现作为不得覆盖TTIR的正例。

## 实际结果与精度边界

`compiler/results/advanced-final/report.json`：**60/60** 个源码配置完整通过 Top/TPU/CModel 与独立参考检查，RTX 3060 的 **60/60** 个同源配置通过 GPU 对照。Top 最大 relative L2 为 `1.468e-7`，本批最大 CModel/source relative L2 为 **0.0056903（约0.569%）**，最大 CModel/TPU relative L2 为 **0.0034697**，不能声称两者逐位相等。

预设验收规则为 Top atol/rtol `1e-5`；部署相对 source 的 relative L2≤0.02、cosine≥0.999；CModel/TPU relative L2≤0.005。报告保存逐输出指标、源快照/哈希、实际输入、源参考、全部阶段 IR/日志和 GPU 输出。原生 CTest 共 **11组、580项**通过，其中本轮新增61项。旧行/MatMul 54个、旧条件选择54个、上轮张量扩展30个配置均回归通过，报告分别在 `structured-after-advanced`、`select-after-advanced`、`tensor-after-advanced`。

`advanced-final` 还纳入了跨布局 `transpose_norm` 和真正零 Q/K、零 mask 的均匀概率配置。此前 `advanced-accepted` 的59例与 `advanced-uniform-recheck` 的单项补测保留为过程记录；首轮名为 `attention-uniform` 的数据仍有非零 key mask，生成器已修正，最终完整60例使用修正后的规则。

BF16 策略不是任意输入都满足上述相对误差的保证。保留了 `advanced-first/batch-float16` 的近零消减探针：源结果约0.002，目标约0.0057，绝对差约0.0037，但相对误差约1.83；TPU 参考与 CModel 一致。这不是源 FP16 精确等价的验收通过。最初测试生成器将矩阵 `b` 当作 bias 填常数，修正后正式矩阵测试使用独立、有 batch 差异的输入；旧输入/失败记录保留，没有放宽阈值。`advanced-second` 的最后一项在本地二进制重新链接时未能启动，保留失败；`advanced-accepted` 的59例以及最终 `advanced-final` 的完整60例均使用完成构建的固定二进制并全部通过。

这轮未重新运行 ResNet18/10,000张评测或板端测试，也未给出性能结论。任意 Triton、任意轴/stride 归约、动态 batch/shape/控制流仍不在当前支持范围。
