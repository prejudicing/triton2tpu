# 批量验证数据：ImageNetV2 MatchedFrequency

本阶段为扩展三张示例图片的实验，准备 **ImageNetV2 MatchedFrequency 测试集**。该版本有 10,000 张带标签图片、1,000 个 ImageNet 类别、每类 10 张；同时生成固定的 1,000 张平衡子集，每类选一张。

已实际下载、完成上游 SHA256 校验、解包并核对数量。入口：

- [来源与校验记录](datasets/imagenetv2-matched-frequency/manifest.json)
- [完整 10,000 张标签清单](datasets/imagenetv2-matched-frequency/samples.jsonl)
- [平衡 1,000 张清单](datasets/imagenetv2-matched-frequency/subsets/balanced-1000.jsonl)
- [图片目录](datasets/imagenetv2-matched-frequency/imagenetv2-matched-frequency-format-val/)
- [下载完成日志](datasets/imagenetv2-matched-frequency/download.log)

来源：[ImageNetV2 作者项目](https://github.com/modestyachts/ImageNetV2)、[作者提供的下载仓库](https://huggingface.co/datasets/vaishaal/ImageNetV2)。这是另行采集的 ImageNetV2 测试数据，后续报告应标注 ImageNetV2，不能把测得准确率称为原始 ILSVRC2012 验证集准确率。

## 本地目录与清单

```text
datasets/imagenetv2-matched-frequency/
├── imagenetv2-matched-frequency.tar.gz      # 上游原始文件，1,264,079,360 字节
├── imagenetv2-matched-frequency-format-val/
│   ├── 0/                                  # ImageNet 输出索引 0
│   ├── 1/
│   └── ... / 999/                          # 每类 10 张 .jpeg
├── samples.jsonl                           # 全量 10,000 张：路径、标签、类别、SHA256
├── subsets/balanced-1000.jsonl              # 每类一张，固定 seed42
├── classes.json                            # 1,000 个类别及计数
├── categories.json                         # 同现有预训练模型的输出索引顺序
├── manifest.json                           # 来源 revision、校验值、数量、预处理约定
└── download_dataset.py                     # 下载时的脚本快照
```

数据只下载和整理，本轮不启动模型推理。原始三张图片的资产、参考结果和 CModel 实验目录保持原样。

每行样本清单记录 `id`、`image`、`label`、`category`、图片宽高、原始颜色模式、字节数与 SHA256。路径相对于本数据集目录；全量按数值类别索引、文件名排序，平衡子集使用固定随机种子。

## 标签与预处理

标签是图片父目录名的整数，即 ImageNet-1K 的 **0～999 输出索引**。这与作者 [官方 PyTorch loader](https://github.com/modestyachts/ImageNetV2_pytorch/blob/master/imagenetv2_pytorch/ImageNetV2_dataset.py) 的行为一致。

不要直接使用默认 `ImageFolder` 按字符串字典序生成的类别编号：`"10"` 会排在 `"2"` 前，可能导致标签与模型输出错位。应读取 `samples.jsonl` 的 `label` 或对目录名执行 `int()`。

后续仍使用相同的权重预处理：RGB、短边 resize256、中心裁剪224、FP32 除以255，并按 ImageNet mean/std 归一化。配置已经复制到 manifest，来自现有权重的 `ResNet18_Weights.IMAGENET1K_V1.transforms()`。现在保留原始 JPEG，在批量评估时按需预处理，不提前存储 10,000 份大 FP32 Tensor。

## 下载、校验和复现

固定 Hugging Face revision：`d626240be2538720e83103a0e1178d24aca8b12c`。

上游 LFS 提供的文件 SHA256：

```text
f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c
```

下载脚本分 16 段、最多 8 个连接，支持保留分块后继续下载。完整文件校验 SHA256，再按 tar 的 data filter 解包，核对 10,000 张、1,000 类、每类 10 张，生成带标签的清单和样本文件哈希。上游文件的扩展名虽为 `.tar.gz`，实际是普通 tar，脚本使用自动识别。

本次下载曾遇到一个 TLS 连接中断，续传缺失分段后完成，首次失败日志另行保留。校验完成后已清理临时分段，保留上游完整归档和解包图片。还抽取类别 0、499、999 的图片验证 RGB 读取和标准 `[1,3,224,224]` FP32 预处理，未运行模型推理。

从项目根目录运行：

```bash
bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/download_dataset.py
```

可用 `--output` 指定其他本地目录。已下载的完整文件会复用并重新校验；中断的分段会续传。数据保存在被忽略的 `datasets/` 下，仓库保留下载代码和说明。

数据来源的图像使用说明见作者项目；其代码仓库的 MIT 许可证不等同于所有 Flickr 图片的许可证。

下一步可以先用平衡 1,000 张子集，比较原始 PyTorch、ONNX CModel、TTIR CModel 的 Top-1/Top-5、两路线预测一致率，以及 logits 数值差异，再扩展到全部 10,000 张。ImageNetV2 上的预训练模型可能本来就预测错误，因此应同时统计“对真实标签的准确率”和“两路线是否一致”。
