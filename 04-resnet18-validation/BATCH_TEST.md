# ImageNetV2 两路线批量测试

已完成固定 seed42 的 **1,000 张平衡子集**，覆盖全部 1,000 类。PyTorch FP32 和两条 CV181X BF16 CModel 均运行完成，总墙钟约59分钟。完整10,000张也已完成，见下方全量任务。

## 全量10,000张任务

已按用户要求使用 `--subset full` 完成全部10,000张，复用同一权重、预处理、两个deploy模型和数值规则，每条路线4个常驻进程。结果写入独立目录，原1,000张结果保留。总墙钟约9小时54分钟。

- [全量实时报告](results/imagenetv2-full/report.json)
- [全量主日志](results/imagenetv2-full-run.log)
- [进程PID](results/imagenetv2-full-run.pid)

**精度归因时发现旧统计没有固定同分排名顺序，已修正评测代码并复用全量 logits 重统计。** 当前结果见 [重统计 SUMMARY.md](results/precision-analysis/reranked-full/SUMMARY.md)：PyTorch Top-1/Top-5为57.28%/79.89%，ONNX CModel为57.28%/79.83%，TTIR CModel为57.21%/79.83%。同分按类别编号升序，Top-1与np.argmax一致。两CModel Top-1一致率99.53%（47张不同），仅ONNX正确12张、仅TTIR正确5张，净差7张（0.07个百分点）。

旧的 [SUMMARY.md](results/imagenetv2-full/SUMMARY.md) 保留历史统计57.24%/57.18%、88张及20/14，不能与新规则混用。推理输出未修改，跨路线平均相对L2仍为0.3704%，最大0.6153%，所有数值规则通过。BN折叠的浮点计算顺序造成实际69个BF16卷积权重不同；统一参数后111张控制样本的输出全部与TTIR逐位一致，见 [精度归因](PRECISION_ANALYSIS.md)。

## 已完成的1,000张任务

下述为旧评测脚本保存的历史结果，包含未固定同分顺序的排名；当前全量结论采用上方的新规则。

- [实时状态和最终报告](results/imagenetv2-balanced-1000/report.json)
- [固定的输入/真实标签清单](results/imagenetv2-balanced-1000/input-samples.jsonl)
- [ONNX 分片状态与日志](results/imagenetv2-balanced-1000/onnx/)
- [TTIR 分片状态与日志](results/imagenetv2-balanced-1000/ttir/)

最终结果见 [SUMMARY.md](results/imagenetv2-balanced-1000/SUMMARY.md)。PyTorch Top-1/Top-5为57.3%/78.2%，ONNX CModel为57.2%/78.2%，TTIR CModel为57.2%/78.3%。两个CModel的Top-1一致率99.8%；两张预测不同的图片均被两者预测错误，正确的572张图片完全相同。跨路线平均相对L2为0.3707%，最大0.6153%，所有数值规则均通过，无超限样本。此结果没有提供TTIR路线准确率更差的证据，也不足以宣称其中一条路线普遍更优。

## 执行方式

复用已验证的 `results/cmodel-verified/onnx-deploy/model.cvimodel` 与 `ttir-deploy/model.cvimodel`，检查文件哈希与原编译报告一致，不重新编译。原始权重仍是 ResNet18 IMAGENET1K_V1。

PyTorch CPU 以 batch16 做 FP32 基准，BN 保持 eval；图片按同一权重 transforms 转 RGB、resize/crop/normalize。预处理结果统一保存在只读共享的 `inputs.npy`，两个 CModel 直接读取完全相同的数据。

每条 CModel 路线默认 4 个独立进程，按样本索引交错分片。每个进程只创建一个原生 `pyruntime_cvi.Model`，随后反复更新输入并运行，避免每张图片启动解释器和重复加载模型。两个路线各写一个独立 logits 文件，同一路线的分片写互不重叠的行。输出遵循已验证的 `[1,1000,1,1]` Runtime ABI，还原为 1,000 维 logits。

开始批量测试前，已用原始三张图片验证常驻模型的输出与官方 `model_runner.py` **逐位一致**。当前属于 CModel 软件仿真，耗时较长；记录的墙钟时间只用于追踪本机任务进度，不是 TPU 硬件性能。

## 最终统计

- 原始 PyTorch、ONNX CModel、TTIR CModel 各自对**真实标签**的 Top-1、Top-5。
- 两条 CModel 的 Top-1 一致率和 Top-5 类别集合一致率。
- 两者均正确、仅 ONNX 正确、仅 TTIR 正确、两者均错误的配对计数。
- 两路线各自相对 FP32，以及 TTIR 相对 ONNX 的 logits 最大绝对误差、相对 L2、余弦相似度；统计均值、中位数、P95、P99、极值。
- 每个样本的预测和误差，以及预测不一致、数值规则超限的样本索引。

继续使用此前的数值规则：目标对 FP32 为余弦≥0.99、相对L2≤5%；两 CModel 间为余弦≥0.999、相对L2≤2%。本批任务在启动前明确采用**记录所有样本**的方式：数值超限不删除、不停止剩余样本；最终通过 `numerical_policy_passed` 和超限清单报告结果。

分类预测不一致会进入准确率和配对统计，不把每张图 Top-1 与 FP32 相同作为运行前提。这可以观察低 margin 输入的 BF16 分类变化，而不会筛掉困难样本。执行状态 `completed` 与数值规则全部通过是不同字段。

统计代码另外用手工可计算的预测矩阵核对了准确率、配对计数、一致率，以及数值超限仍纳入统计的行为。

## 文件

```text
results/imagenetv2-balanced-1000/
├── report.json                 # preparing / running_cmodel / completed / failed
├── policy.json
├── input-samples.jsonl          # 固定顺序、原始 ImageNet 输出索引标签
├── dataset-manifest.json
├── inputs.npy                  # 共享 FP32 预处理输入
├── labels.npy
├── pytorch-logits.npy
├── onnx-logits.npy
├── ttir-logits.npy
├── onnx/worker-*.json / *.log
├── ttir/worker-*.json / *.log
├── sources/                    # 运行代码及 CPU uv 锁文件快照
└── 完成后生成：
    ├── SUMMARY.md
    ├── samples.jsonl
    ├── prediction-disagreements.json
    └── numeric-policy-violations.json
```

分片每完成五张会刷新输出和进度 JSON；主进程每20秒汇总状态。原始三图片实验结果保持原样。本轮没有保存每张图的49层激活，以控制大数据量下的存储；有必要时可用先前的检查点模型针对差异样本定位。

## 运行命令

在项目根目录执行，输出目录使用新名称：

```bash
# 平衡1,000张；默认每路线4个进程
bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/run_dataset.py \
  --output 04-resnet18-validation/results/my-imagenetv2-1000

# 完整10,000张，单独建立实验目录
bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/run_dataset.py --subset full \
  --output 04-resnet18-validation/results/my-imagenetv2-full
```

可用 `--workers-per-route` 调整并发、`--batch-size` 调整 CPU 参考批量；两个 CModel 本身保持已编译的 batch1。结果是 ImageNetV2 子集或全量准确率，不是原始 ILSVRC2012 验证集准确率。
