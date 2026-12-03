# 编译已有的 Triton ResNet18

构建后无需下载数据的直接测试：在仓库根目录执行 `python examples/run.py --case resnet18`。它生成受控权重和图片，仅验证编译/数值正确性，不代表分类准确率。以下命令用于真实预训练参数。


完成根目录安装步骤并 source `.local/env.sh` 后，显式提供官方兼容 checkpoint 和图片：

```bash
triton2tpu compile-resnet18 \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --image /absolute/path/dog.jpg \
  --output output/resnet18 --run
```

本分支不携带权重、图片或历史导出包。程序从原始 checkpoint 和图片重新准备输入、折叠 BN，运行真实 Triton 模型导出 TTIR/图/契约，再由 C++ 和官方后端生成 `output/resnet18/model.cvimodel`。

实现可直接阅读：[PyTorch 参考](../../release/src/triton2tpu/_resnet/model.py)、[Triton 网络执行/导出](../../release/src/triton2tpu/_resnet/triton_model.py)、[网络连接](../../release/src/triton2tpu/_resnet/triton_topology.py)、[卷积](../../release/src/triton2tpu/_resnet/triton_conv_kernels.py)、[池化/FC](../../release/src/triton2tpu/_resnet/triton_head_kernels.py)。这些现在是正式包源码，构建不再从其它目录复制、替换 import。

这是本例的显式 topology/export 协议，不是任意 Python 模型捕获。`--source` / `--class-name` 可提供遵循相同协议的模型，CPU 参考和权重准备仍针对标准 ResNet18。
