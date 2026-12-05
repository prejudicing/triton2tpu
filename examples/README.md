# 编译与独立测试示例

先在仓库根目录安装并执行 `source .local/env.sh`。编译命令只生成部署包；本目录脚本可以另外执行参考计算和 CModel。

| 入口 | 用途 |
| --- | --- |
| [generic_model](generic_model/README.md) | 推荐入口：用真实 Triton kernel 组合模型，自动导出图和调用契约 |
| [add](add/README.md) | 原始单 kernel AOT 接口及 Add+ReLU 板端测试 |
| [model](model/README.md) | 已有显式 TTIR 图包的导出与编译 |
| [resnet18](resnet18/README.md) | 已适配 Triton ResNet18、权重准备与独立测试 |

从仓库根目录编译通用 Add→ReLU 模型，不必手写 invocation.json：

```bash
triton2tpu compile examples/generic_model/model.py \
  --entry model --input x=1,1,1,1025 --input y=1,1,1,1025 \
  --finite-values --output output/generic-add
```

如需运行独立测试，选择一个新的输出目录：

```bash
python examples/run.py --case add
python examples/run.py --case model
python examples/run.py --case resnet18
```

ResNet18 示例默认生成受控权重和图片，用于数值正确性，不代表分类准确率。使用真实参数时，`--checkpoint` 与 `--image` 同时提供，见对应示例说明。测试需要可用的 NVIDIA GPU；模型执行发生在独立脚本中，不属于编译接口。

输出目录保留模型、各阶段 IR、输入、结果和日志。已存在的输出目录不覆盖；修改输出路径后再执行。
