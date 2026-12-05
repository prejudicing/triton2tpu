# 用户 Triton 模型示例

先在仓库根目录完成安装并 `source .local/env.sh`。以下命令仅编译；调用契约和图由前端生成。

## Add、残差与多 kernel

```bash
triton2tpu compile examples/generic_model/model.py \
  --entry model --input x=1,1,1,1025 --input y=1,1,1,1025 \
  --finite-values --output output/generic-add
```

可选的独立数值检查：

```bash
python examples/generic_model/check_add.py --model-dir output/generic-add
```

源码 [model.py](model.py) 另有 `residual` 入口；选择新输出目录，替换 `--entry` 即可。模型可返回多个节点；每个 kernel 仍只写一个输出。

## 其他完整源码

| 源码 | 演示 |
| --- | --- |
| [pointwise_dag.py](pointwise_dag.py)、[pointwise_extended.py](pointwise_extended.py) | SSA 表达式、多个输入、FP32 标量与逻辑 rank |
| [conditional.py](conditional.py)、[tensor_features.py](tensor_features.py) | 选择/比较/布尔逻辑、广播、布局和源类型转换 |
| [reductions.py](reductions.py)、[axis_reductions.py](axis_reductions.py) | Sum/Max/Mean、静态轴、非连续布局、转置、Norm/Softmax |
| [matmul.py](matmul.py)、[advanced.py](advanced.py) | 矩阵、batch 广播、仿射 Norm、四 kernel Attention |
| [spatial_extended.py](spatial_extended.py)、[equivalent_forms.py](equivalent_forms.py) | 空间算子、等价地址/循环与矩阵转置写法 |
| [weighted.py](weighted.py)、[make_weights.py](make_weights.py) | 冻结参数的小分类器与受控参数生成 |

编译转置后的轴归约示例：

```bash
triton2tpu compile examples/generic_model/axis_reductions.py \
  --entry transpose_norm1 --input x=2,3,13 --input g=2 --input b=2 \
  --finite-values --output output/transpose-norm
```

原 `[2,3,13]` 转置为 `[13,2,3]`，axis1 长度2，所以 g/b 形状为2。

编译静态小型 Attention：

```bash
triton2tpu compile examples/generic_model/advanced.py \
  --entry attention --input q=2,5,16 --input k=2,7,16 \
  --input v=2,7,9 --input mask=7 \
  --finite-values --output output/attention
```

mask 为跨 batch/query 广播的有限加性 key mask，输出结果和概率。通用接口、冻结参数及非连续输入见[使用说明](../../docs/GENERIC_EXPORT.md)，支持与精度边界见[SUPPORT](../../docs/SUPPORT.md)。
