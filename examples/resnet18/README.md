# Triton ResNet18

已适配标准 ResNet18 的静态 topology/export 协议。网络连接在 [triton_topology.py](../../src/triton2tpu/_resnet/triton_topology.py)，Triton 执行/导出在 [triton_model.py](../../src/triton2tpu/_resnet/triton_model.py)，PyTorch 对照定义在 [model.py](../../src/triton2tpu/_resnet/model.py)。各 kernel 源码均位于同一 `_resnet` 目录。

## 编译预训练模型

在仓库根目录安装并 source `.local/env.sh` 后，准备官方权重：

```bash
mkdir -p assets/weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth \
  -o assets/weights/resnet18-f37072fd.pth
triton2tpu compile-resnet18 \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --input-shape 1 3 224 224 --output output/resnet18-pretrained
```

权重约45MB，需要联网。编译仅加载参数、折叠推理BN、导出TTIR/图并生成 `output/resnet18-pretrained/model.cvimodel`。不需要图片，不执行参考推理或 CModel。当前仅支持 batch1、3通道静态 FP32 NCHW；不是任意模型自动捕获。

## 独立测试

```bash
python examples/run.py --case resnet18
```

生成受控权重和 RGB 图片，先编译，再由示例脚本分别执行 CPU/GPU 参考及 Top/TPU/CModel 并比较。生成权重用于计算正确性，不代表预训练分类准确率。

使用真实权重时，同时提供自己的图片路径：

```bash
python examples/run.py --case resnet18 \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --image "$HOME/Pictures/dog.jpg"
```

请将图片路径改成实际存在的文件。示例需要可用 NVIDIA GPU，参考/验证保存在独立的 `resnet18-validation/`。运行 `.cvimodel` 到实际板卡见[板端工具](../../tools/board/README.md)。

`compile-resnet18 --source` / `--class-name` 可指定实现 `export(directory, input_shape=..., cuda_arch=...)` 的类，权重准备仍针对标准 ResNet18。
