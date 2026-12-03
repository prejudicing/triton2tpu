# 第四阶段：真实 ResNet18 权重的两条部署路线

先建立原始 PyTorch FP32 基准，后续由相同权重和输入分别验证 ONNX→TPU-MLIR 与 Triton→TTIR→Top 两条路线。原始 PyTorch 基准保留真实训练 BatchNorm。现已补齐 [真实权重 Triton 版本](TRITON.md)，验证 eval BN 折叠并运行 GPU forward，保存完整 IR 和部署接口；现已完成 [官方 ONNX 与自研 TTIR 两条 CModel 路线的 BF16 对比](CMODEL.md)。

全量10,000张后的 [精度差异分析](PRECISION_ANALYSIS.md) 已定位 BN 折叠计算顺序造成的参数差异，并通过111张同参数控制实验验证。已固定同分排名规则并重统计，当前ONNX/TTIR Top-1为57.28%/57.21%；旧实验报告保留，采用新规则的结果见分析文档。

## 当前配置

| 项目 | 固定选择 |
| --- | --- |
| 模型 | TorchVision ResNet18，BasicBlock `[2,2,2,2]` |
| 权重 | `ResNet18_Weights.IMAGENET1K_V1`，官方 `resnet18-f37072fd.pth` |
| 运行 | PyTorch 2.10.0+cpu / TorchVision 0.25.0+cpu，CPU FP32，`eval()` + `inference_mode()` |
| 环境 | 复用根目录 `.venv-cmodel`，仍由第一阶段 uv 配置和锁文件管理 |
| 数据 | 三张官方仓库示例图片；保留 JPG 和预处理后的输入 Tensor |
| 输入 | RGB、短边 resize256、中心裁剪224、除以255、ImageNet mean/std，连续 `[1,3,224,224]` FP32 |
| 输出 | `[1,1000]` logits；另保存 12 个检查点及供阅读的 Top-5 |

预处理直接调用权重自带的 `transforms()`，包括其双线性插值与 antialias 设置。后续两条路线应直接读取本目录生成的 `inputs/*.npz`，避免各自重复图片预处理而引入输入差异。

官方参考：[ResNet18 与权重预处理说明](https://docs.pytorch.org/vision/2.0/models/generated/torchvision.models.resnet18.html)、[固定版本源码](https://github.com/pytorch/vision/blob/v0.25.0/torchvision/models/resnet.py)。实际安装源码 Commit、下载 URL、文件和 Tensor SHA256 以生成的 `assets/manifest.json` 为准。

## 本次实际产物

已完成三张图片的 CPU FP32 推理。模型含 11,689,512 个参数，原始 state_dict 有 122 个条目，保留全部 20 个 BatchNorm。

- [结果索引](results/pytorch-fp32/INDEX.md)、[运行报告](results/pytorch-fp32/report.json)
- [权重、源码、图片和预处理来源](assets/manifest.json)
- [原始 ResNet 源码快照](assets/source/resnet.py)、[模型结构](assets/source/model.txt)
- [官方预训练权重](assets/weights/resnet18-f37072fd.pth)、[原始参数数组](assets/weights/state_dict.npz)

| 样本 | Top-1 预测 | 概率 |
| --- | --- | ---: |
| hub-dog | Samoyed | 88.46% |
| vision-dog1 | Pembroke | 60.51% |
| vision-dog2 | German shepherd | 99.68% |

权重 SHA256 为 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。图片固定为 PyTorch Hub 和 TorchVision 的明确 Git commit。首次准备过程中 GitHub API 限流，已改为固定 commit 的原始文件 URL；已下载的同一官方权重通过 `--checkpoint` 复用，不再依赖 API。

## 目录

```text
04-resnet18-validation/
├── model.py                  # 加载原始 state_dict，保留训练 BN，提供检查点模块
├── prepare.py                # 权重/图片下载、源码快照、输入 Tensor 和来源记录
├── run_pytorch.py            # 原始 PyTorch CPU FP32 基准
├── prepare_folded.py         # 真实 eval BN 折叠及独立 CPU 49 节点参考
├── triton_model.py           # 真实权重的完整 Triton GPU 网络
├── run_triton.py             # GPU 验证及 TTIR/图/权重导出
├── numerics.py               # FP32 比较规则与指标
├── assets/                   # 本地准备产物；可重建，不纳入源码提交
│   ├── weights/              # 官方 .pth 及原始参数名的 state_dict.npz
│   ├── images/               # 三张原始 RGB 示例 JPG
│   ├── inputs/               # input=[1,3,224,224]，后续两条路线共同复用
│   ├── source/               # 实际安装的 resnet.py、预处理源码、LICENSE、结构文本
│   ├── categories.json       # 固定的 1000 类索引顺序
│   └── manifest.json         # 权重、源码、图片、预处理、版本及 SHA256
└── results/pytorch-fp32/      # logits、检查点、Top-5、运行报告和源码/锁文件快照
```

`assets/source/resnet.py` 可以直接阅读 `BasicBlock`、`ResNet._forward_impl` 和 `resnet18` 构造。执行代码使用锁定环境内的同一官方实现；该快照包含包相对导入，作为带来源的阅读快照，不单独作为脚本启动。项目加载入口是 `model.py`。

`state_dict.npz` 保存原始 PyTorch 名字和数组，包括 `conv1.weight`、各 BN 的 gamma/beta/running statistics、FC 和 `num_batches_tracked`，没有提前折叠或改变布局。Conv 为 OIHW，FC 为 OI。后续 Triton 路线可以从这里加载同一份参数。

## 运行

从项目根目录执行：

```bash
# 下载与准备一次；assets 输出目录需不存在。
bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/prepare.py

# 运行原始预训练模型；结果目录需不存在。
bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/run_pytorch.py \
  --output 04-resnet18-validation/results/pytorch-fp32
```

已有资产可重复执行第二条命令，使用新的结果目录。也可以用 `--assets` 指定另一份准备目录。脚本直接执行固定输入和模型，不增加环境探测或依赖兜底。

已有官方权重时，可用 `prepare.py --checkpoint /path/to/resnet18-f37072fd.pth --assets /path/to/new-assets` 准备另一份资产；仍检查官方权重哈希前缀。

每张图片保存原始输入、logits，以及 stem_pool、八个 BasicBlock 的输出、avg、flatten、logits 共 12 个检查点。这些数值是后续 BN 折叠、ONNX、Triton GPU 和两个 CModel 模型的共同对照基准。Softmax 只用于展示 Top-5，模型比较使用原始 logits。

示例图片没有作为评测标签集使用，Top-5 是预测结果，不是 ImageNet 数据集准确率。这一步建立可复现的真实权重基准；真实权重 Triton 与 BN 折叠现已通过 [FP32 验证](TRITON.md)；两条真实权重的 TPU/CModel 路线也已通过 [BF16 三图片实验](CMODEL.md)，更大评测集与板端仍待验收。

## Triton 版本

已实现真实权重的完整 GPU 网络。三张图片的 49 个节点通过折叠 CPU 对照、12 个检查点通过原始 CPU 对照，Top-5 一致。运行入口和部署准备产物见 [TRITON.md](TRITON.md) 与 [结果索引](results/triton-first/INDEX.md)。

## 两条 CModel 路线

已完成官方 ONNX 和 TTIR 编译器两条 CV181X BF16 路线，各生成部署与检查点两个模型。三图片 Top-1 相同，logits 跨路线相对 L2 为 0.318%～0.384%，没有声称 BF16 与 FP32 逐位相等。入口与结果见 [CMODEL.md](CMODEL.md)。

## 更大的带标签测试集

已下载并整理 [ImageNetV2 MatchedFrequency](DATASET.md)：10,000 张图片、1,000 类、每类10张，另有每类一张的固定1,000张平衡子集。来源文件通过上游完整SHA256校验，保存样本路径、原始ImageNet输出索引和每图哈希。数据在本阶段datasets/中，尚未运行批量模型评测。

## 批量评测任务

已完成 [ImageNetV2 平衡1,000张的 PyTorch/两条CModel测试](BATCH_TEST.md)：PyTorch Top-1/Top-5为57.3%/78.2%，ONNX CModel为57.2%/78.2%，TTIR CModel为57.2%/78.3%；两个CModel的Top-1一致率99.8%，平均跨路线相对L2为0.3707%，无数值规则超限。完整数据见 [结果摘要](results/imagenetv2-balanced-1000/SUMMARY.md) 和 [报告](results/imagenetv2-balanced-1000/report.json)。全量10,000张也已完成：PyTorch Top-1/Top-5为57.28%/79.89%，ONNX CModel为57.24%/79.82%，TTIR CModel为57.18%/79.82%。两CModel Top-1一致率99.12%，全部数值规则通过；详见 [全量摘要](results/imagenetv2-full/SUMMARY.md)。
