# Triton ResNet18

## 仅编译

完成安装并 source `.local/env.sh` 后，在仓库根目录下载权重并编译：

```bash
mkdir -p assets/weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth \
  -o assets/weights/resnet18-f37072fd.pth

triton2tpu compile-resnet18 \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --input-shape 1 3 224 224 \
  --output output/resnet18-pretrained
```

输出为 `output/resnet18-pretrained/model.cvimodel`。权重下载约 45 MB，需要联网；重复编译需指定新的输出目录。此命令只加载参数、折叠 BN、静态导出 TTIR/图/契约，并调用 C++ 编译器和 TPU-MLIR。无需图片，不执行 CPU/GPU 推理或 CModel，不比较数值。

当前只支持 batch=1、3 通道 FP32 NCHW 输入；默认形状为 1×3×224×224。本分支不携带权重或历史导出包。

## 独立示例验证

```bash
python examples/run.py --case resnet18
```

自动生成受控权重和图片。先编译，再由示例脚本独立执行 CPU/GPU 参考及 Top/Tpu/CModel，比较数值。生成参数只用于检查计算正确性，不代表预训练模型分类准确率。

使用上述下载的预训练参数和自己的图片（将 `/absolute/path/dog.jpg` 替换为实际图片路径）：

```bash
python examples/run.py --case resnet18 \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --image /absolute/path/dog.jpg
```

编译产物在输出目录的 `resnet18/`，参考结果及验证报告在独立的 `resnet18-validation/`。`verify.py` 承担 CPU 参考和目标执行，`gpu_reference.py` 承担 GPU 参考，两者均不属于编译入口。

## 实现

[PyTorch 参考](../../src/triton2tpu/_resnet/model.py)、[Triton 网络执行/静态导出](../../src/triton2tpu/_resnet/triton_model.py)、[网络连接](../../src/triton2tpu/_resnet/triton_topology.py)、[卷积](../../src/triton2tpu/_resnet/triton_conv_kernels.py)、[池化/FC](../../src/triton2tpu/_resnet/triton_head_kernels.py)。

这是显式 topology/export 协议，不是任意 Python 模型捕获。`--source` / `--class-name` 可提供实现 `export(directory, input_shape=..., cuda_arch=...)` 的类；权重准备仍针对标准 ResNet18。
