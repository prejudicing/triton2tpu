# 构建后直接测试

在仓库根目录完成 `python3 release/setup.py` 并加载安装配置后：

```bash
source .local/env.sh
python examples/run.py
```

默认依次运行三项，生成的数据、真实 IR、模型、日志和数值报告全部放入新目录 `output/examples-<时间>/`。不需要旧实验目录、存好的 TTIR 或额外下载测试数据。需要已有构建所要求的 NVIDIA GPU、SDK 和后端依赖。

| 示例 | 测试内容 | 通过条件 |
| --- | --- | --- |
| `add` | 自写 Add→ReLU kernel，带尾块1025元素，输出指针在第一位 | 源码编译、Top/Tpu/CModel执行；CModel与独立NumPy精确一致 |
| `model` | 从两段真实 Triton 源码重新导出 Add→ReLU 模型包 | C++ 串联与目标执行通过；CModel与NumPy精确一致 |
| `resnet18` | 生成确定的受控checkpoint/图片，从源码导出并编译完整模型 | GPU/CPU检查点、Top/Tpu/CModel按包内既定精度规则通过 |

**默认 ResNet18 权重是生成的受控参数，不是预训练权重；图片是生成的 RGB 图样。** 它验证编译和数值正确性，不验证 ImageNet 分类准确率。模型没有读取旧产物或用参考结果替代实际计算。

## 选择单项

```bash
python examples/run.py --case add
python examples/run.py --case model
python examples/run.py --case resnet18
```

也可以指定新的输出目录：

```bash
python examples/run.py --case all --output output/my-examples
```

输出目录不可覆盖。默认输出带时间戳，可重复运行。自定义安装位置时 source 对应 `env.sh`；或者传入 `--backend-python /path/backend/bin/python --native-dir /path/native/bin`，并用装有发行包和Triton的GPU Python启动脚本。

## 使用真正的预训练 ResNet18

```bash
python examples/run.py --case resnet18 \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --image /absolute/path/dog1.jpg /absolute/path/dog2.jpg
```

用户提供兼容 checkpoint 和图片；程序重新准备原始 BN CPU 参考、折叠参数、GPU 导出与目标编译，不依赖本机任何开发数据。未自动联网或下载模型。

## 输出与排错

- 总入口：`report.json`，包含真实命令、退出码和总状态。
- 每步日志：输出根目录的 `*.log`。
- `add/` 和 `model/`：最终 `model.cvimodel`、各阶段 IR/输出；`example-check.json` 为实际 CModel 数值比较。
- `model-package/`：本次真实导出的 `graph.json`、`layers/*/kernel.ttir` 和契约。
- `resnet18/`：最终部署包，`preparation.json`、`frontend.json`、`backend-report.json` 和逐图片输出/比较。
- 任一步失败即以非零状态退出，并保留失败日志和已完成步骤，不静默回退。

## 对照阅读

- [单 kernel 源码](add/kernel.py)、[调用契约](add/invocation.json)
- [两 kernel 模型源码](model/kernels.py)、[模型包导出](model/export.py)
- [完整 ResNet18](resnet18/README.md)
- [测试数据生成](prepare.py)、[实际输出数值比较](check.py)

所有模型、输入、权重和输出都是运行时生成，不加入发布源码。生成参数的seed固定为42；执行不是性能基准，不报告预热或推理吞吐。
