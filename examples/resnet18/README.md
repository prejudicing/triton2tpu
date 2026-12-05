# Triton ResNet18

## 最新实板结果：1000张双路线对照

同一checkpoint、ImageNetV2 balanced-1000（1000类，每类一张）、batch=1。官方ONNX和自研TTIR路线均在本次实验中重新编译；不统一替换BN折叠参数。两路线分别完成1000张常驻和1000张逐进程冷启动，共4000次正式推理，既定数值规则全部通过。

| 路线 | Top-1 | Top-5 | 冷启动进程平均ms | 常驻forward平均ms | 常驻请求含拷贝平均ms |
| --- | --- | --- | --- | --- | --- |
| 官方 ONNX → TPU | 57.4% | 78.3% | 161.459 | 47.678 | 48.427 |
| Triton2TPU → TPU | 57.4% | 78.3% | 160.821 | 47.688 | 48.439 |

Top-1预测一致998/1000（99.8%）；正确的574张完全相同，另外2张不同预测均为双方错误。跨路线平均relativeL2 0.3707%、最大0.6164%、最低cosine 0.999982430；两路线各自冷常输出uint32位模式完全一致。

相对CPU FP32，自研路线平均relativeL2 0.9442%、最大2.8755%；官方路线平均0.9438%、最大2.8138%。本实验沿用各路线对CPU .99 cosine/.05 relativeL2、跨路线 .999/.02规则，未放宽阈值；CPU参考Top-1/Top-5为57.3%/78.2%。

冷启动计时含新建官方runner、模型加载、NPZ读写和退出，保留文件缓存；常驻注册一次、预热3次。两者都不含SSH、上传、gzip解压及输入准备；不把不同轮次的微小差异解释为加速。原始输入约602MB，以无损压缩逐样本读取，确保板端存储足够且输入位模式不变。

完整[方法与复现](PAIRED_BOARD_TEST.md)、[实验脚本](paired_board_test.py)、[独立统计复核](analyze_paired_board.py)。本地产物为 `output/resnet18-paired-board-1000-verified/`，包含 report.json、analysis.json、SUMMARY.md、逐样本误差/预测、模型/输入指纹和原始板端日志。

旧100张、四平台冷/常驻与官方ONNX对照保留在[历史记录](../../docs/history/RESNET18_BOARD_100.md)，原报告及部署包不覆盖。1000张替代其作为当前主结果；10,000张CModel是独立的软件仿真实验，不与实板混合统计。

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
