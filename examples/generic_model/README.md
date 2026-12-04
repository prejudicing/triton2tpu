# 通用模型导出示例

这里的模型通过普通 Python 组合符号张量和真实 Triton kernel，不手写 graph.json 或 invocation.json。

- [conditional.py](conditional.py)：条件选择、LeakyReLU、逐元素min/max、阈值、裁剪及选择后归约，见[条件选择扩展](../../docs/SELECT.md)。
- [reductions.py](reductions.py)、[matmul.py](matmul.py)：静态行归约、Softmax/Norm、分块 MatMul、运行时/冻结参数和 bias/ReLU，见 [P3/P4](../../docs/STRUCTURED_P3_P4.md)。
- [pointwise_extended.py](pointwise_extended.py)：FP32 标量常量、三/四输入、普通向量/矩阵形状。命令和精度说明见 [P2](../../docs/POINTWISE_EXTENDED.md)。
- [pointwise_dag.py](pointwise_dag.py)：一个 kernel 内组合多个 Add/Sub/Mul/ReLU，包含分支汇合和中间值复用。命令及验证见 [P1 说明](../../docs/POINTWISE_DAG.md)。
- [model.py](model.py)：Add→ReLU 和带残差、多输出的第二个入口。
- [weighted.py](weighted.py)：Conv→MaxPool→AvgPool→Flatten→FC，包含冻结参数。
- [make_weights.py](make_weights.py)：生成小分类器的受控权重，仅用于流程和计算正确性测试。

安装、编译命令、Python API、验证和当前限制见 [通用导出接口](../../docs/GENERIC_EXPORT.md)。编译命令只生成 `.cvimodel`，不执行模型或数值验证。
