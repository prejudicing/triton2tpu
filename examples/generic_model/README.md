# 通用模型导出示例

[axis_reductions.py](axis_reductions.py)：同kernel非连续布局/转置、rank2/rank3各静态轴sum/max/mean、where与affine Norm/Softmax组合，编译用法及精度边界见[轴归约](../../docs/AXIS_REDUCTIONS.md)。

这里的模型通过普通 Python 组合符号张量和真实 Triton kernel，不手写 graph.json 或 invocation.json。

- [conditional.py](conditional.py)：条件选择、LeakyReLU、逐元素min/max、阈值、裁剪及选择后归约，见[条件选择扩展](../../docs/SELECT.md)。
- [reductions.py](reductions.py)、[matmul.py](matmul.py)：静态行归约、Softmax/Norm、分块 MatMul、运行时/冻结参数和 bias/ReLU，见 [P3/P4](../../docs/STRUCTURED_P3_P4.md)。
- [pointwise_extended.py](pointwise_extended.py)：FP32 标量常量、三/四输入、普通向量/矩阵形状。命令和精度说明见 [P2](../../docs/POINTWISE_EXTENDED.md)。
- [pointwise_dag.py](pointwise_dag.py)：一个 kernel 内组合多个 Add/Sub/Mul/ReLU，包含分支汇合和中间值复用。命令及验证见 [P1 说明](../../docs/POINTWISE_DAG.md)。
- [model.py](model.py)：Add→ReLU 和带残差、多输出的第二个入口。
- [weighted.py](weighted.py)：Conv→MaxPool→AvgPool→Flatten→FC，包含冻结参数。
- [make_weights.py](make_weights.py)：生成小分类器的受控权重，仅用于流程和计算正确性测试。

安装、编译命令、Python API、验证和当前限制见 [通用导出接口](../../docs/GENERIC_EXPORT.md)。编译命令只生成 `.cvimodel`，不执行模型或数值验证。

## 归约组合、Batch MatMul、Attention 与空间算子

完整范围与精度说明见 [ADVANCED_COMPOSITION](../../docs/ADVANCED_COMPOSITION.md)。新增源码：

- `advanced.py`：rank2/rank3 仿射 LayerNorm/RMSNorm、归约、masked sum、Softmax、Batch MatMul/转置/batch 广播、四 kernel Attention，以及 `transpose_norm` 跨布局组合。
- `spatial_extended.py`：静态 NCHW grouped/depthwise/dilated Conv、非方窗口 MaxPool/AvgPool，FP16/BF16 源类型通过显式 BF16 策略部署。

例如只编译 Attention：

```bash
uv run --locked triton2tpu compile examples/generic_model/advanced.py \
  --entry attention \
  --input q=2,5,16 --input k=2,7,16 --input v=2,7,9 --input mask=7 \
  --finite-values --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/attention
```

输出为 `output/attention/model.cvimodel`，同时保留各阶段 IR。模型有两个输出：结果和概率。当前 mask 是 `[N]` 的有限加性 key mask；并非任意 Attention 变体。

独立数值测试（可选 RTX GPU 对照）：

```bash
uv run --locked --offline python compiler/test/check_advanced_e2e.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/my-advanced-check --gpu
```

## 等价源程序

[equivalent_forms.py](equivalent_forms.py) 演示重命名后的 Conv/Pool 参数、非零起点和正步长循环、移位/取反 mask、窗口重排，以及直接地址读取和显式 `tl.trans` 的等价 MatMul。

C++ 空间几何发现已不依赖 `SH/KH` 等 constexpr 名字；前端仍需实际专门化值和输入规格。用法与41个GPU/CModel配置的验证方法见 [EQUIVALENT_FORMS](../../docs/EQUIVALENT_FORMS.md)。
