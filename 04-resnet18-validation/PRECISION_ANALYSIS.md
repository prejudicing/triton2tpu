# 两路线精度差异归因

本次核对的是 `cmodel-verified` 两个 CV181X BF16 模型，以及 ImageNetV2 全量 10,000 张保存的真实输出。结论：**已确认 BN 折叠的浮点计算次序导致参数差异；统一参数后，所检查的分类翻转样本中，两种前端路径的 CModel logits 逐位一致。** 另外修正了评测时未固定并列分数顺序的问题。

原始模型、输入、旧实验输出和旧报告均保留。此次结果位于 [precision-analysis](results/precision-analysis/)。本次没有重跑全量推理。

## 1. 差异在进入 TTIR→Top 转换前已经出现

当前 `prepare_folded.py` 使用 PyTorch 的 `fuse_conv_bn_eval`。对这次固定版本及 ResNet18 参数，逐元素复现得到：

```text
ONNX 导出的折叠参数：
  s  = gamma / sqrt(var + eps)
  W' = W * s
  b' = beta - mean * s

Triton 前处理得到的折叠参数：
  r  = rsqrt(var + eps)
  W' = W * (gamma * r)
  b' = (-mean) * r * gamma + beta
```

这里原卷积没有 bias。上述对应关系通过全部 20 个卷积实际参数的逐位比较确认，四项公式均有 **0 个不匹配元素**。它们实数数学上等价，但倒数平方根、除法和乘法的浮点舍入位置不同，不能期待 FP32 位模式完全相同。

原 FP32 卷积 W/bias 共 3,598,132 个元素不同，最大绝对差异仅约 `4.77e-7`。这不是把 Triton 索引、布局或卷积参数转换错的证据。

## 2. 微小 FP32 差异跨过了 BF16 舍入边界

直接读取实际 `model.bf16.weights.npz`，而非用 Python 模拟量化估算，结果为：

- 11,166,912 个卷积权重中，有 **69 个 BF16 权重值不同**，分布在 12 个卷积。
- 同一 lowering 权重文件还保留了 **1,797 个不同的 FP32 bias 元素**。此处描述的是该阶段文件，不把它们误称为 BF16 bias。
- FC 的 BF16 权重和 bias 两路线相同。
- stem 卷积的目标 W/bias 完全相同；首次 BF16 权重差异出现在 `layer1_0_conv1`，与原先检查点中 stem 一致、第一残差块开始出现差异的观察吻合。

具体例子：`layer1_0_conv1` 的权重 `[30,47,0,1]`：

| 路线 | 折叠 FP32 | 实际 BF16 解码值 |
| --- | ---: | ---: |
| ONNX | -0.02569580264389515 | -0.0257568359375 |
| TTIR | -0.02569580078125 | -0.025634765625 |

FP32 只差约 `1.86e-9`，BF16 值却差约 `1.22e-4`，因为它们位于舍入边界的两侧。扰动经过后续卷积、激活和残差传播，最终 logits 接近时可能改变分类。

完整记录见 [目标权重审计](results/precision-analysis/target-weight-audit.json)。为兼容固定 TPU-MLIR/cnpy 的 ZIP64 尾部，审计脚本读取未压缩的本地 ZIP 条目；没有修改原权重归档。

## 3. 用控制实验验证因果关系

保持官方 ONNX 图、官方导入器、BF16 配置和后端命令不变，只把 ONNX 已折叠的 20 对 Conv W/bias 换成 Triton 前处理导出的参数，重新生成一个 `.cvimodel`。FC 原本相同。

这样，控制模型仍经过官方 ONNX 路线，但与 TTIR 路线使用完全一致的折叠参数。目标权重审计确认，控制模型与 TTIR 的 20 对 Conv 参数全部逐位一致。

检查范围为旧排名规则产生的 88 张不一致样本，加上固定同分规则后新增的 23 张，共 111 张，覆盖新规则下全部 47 张不一致样本。**111/111 张的控制模型 logits 与原 TTIR CModel logits 逐位一致，最大绝对差异全部为 0。** 实际完成状态和逐样本精确比较见：

- [原 88 张控制运行报告](results/precision-analysis/report.json)
- [新增 23 张控制运行报告](results/precision-analysis/additional-control/report.json)

这次同时统一了 W 和 bias，因此不能进一步宣称 69 个 W 与 1,797 个 bias 各自贡献了多少差异。它定位的是**前处理 BN 折叠参数整体**的原因；没有重新运行控制模型的全量 10,000 张，也不把有限样本验证写成任意 Kernel 的正确性证明。

## 4. 评测还有一个必须修正的问题

旧评测用 `np.argsort(values)[:, -5:][:, ::-1]`。默认排序没有固定相同分数之间的类别顺序；BF16 下并列最大分很常见，全量中 ONNX 有 169 张、TTIR 有 153 张。其他位置的小扰动也可能影响不稳定排序对并列类别的选择。

现改成 `np.argsort(-values, axis=1, kind='stable')[:, :5]`：分数降序，同分按类别编号升序；Top-1 与 `np.argmax` 一致。Top-5 边界也使用同一规则。这是明确的评测约定，并列时不存在唯一的数学正确类别。

使用原始 logits 重新统计，结果如下：

| 路线 | Top-1 | Top-5 |
| --- | ---: | ---: |
| PyTorch FP32 | 57.28%（5728） | 79.89%（7989） |
| ONNX CModel BF16 | 57.28%（5728） | 79.83%（7983） |
| TTIR CModel BF16 | 57.21%（5721） | 79.83%（7983） |

两路线 Top-1 一致 9953/10000，即 99.53%；均对 5716，仅 ONNX 对 12，仅 TTIR 对 5，均错 4267。净差 7 张，即 0.07 个百分点。旧的 57.24%/57.18%、88 张和 20/14 属于旧排序规则，不能与新表混用。原有数值误差指标不受排名规则修改影响。

例如样本索引 615，真实类别为 61：ONNX 对类别 61/60 给出 `20.625/20.5`；TTIR 给出 `20.625/20.625`。固定同分规则后 TTIR 选择类别 60，因此该样本翻转。这里并非网络“大幅算错”，而是扰动和 BF16 舍入把两个候选分数变成并列。

新报告：[全量重统计](results/precision-analysis/reranked-full/SUMMARY.md)。旧实验目录没有被覆盖，新的 logits 文件为指向原输出的只读使用链接，报告记录来源和 SHA256。

## 5. 后续改进

如果目标是让两条路线数值对齐，应先统一 BN 折叠算法和折叠后的参数文件，再比较编译器；本次控制实验已经验证这个办法在上述样本上的效果。没有在本次分析中改动正式 Triton 参数导出规则，也没有用标签选择有利的舍入方式。

如果目标是尽量保留原始 FP32 分类精度，还需单独研究目标支持的混合精度、输出精度和量化策略。对齐 ONNX 只能消除路线之间的这一项差异，不能保证所有 BF16 预测都与 FP32 相同。当前观察不足以断言某条路线具有普遍的准确率优势。

复现命令（输出目录必须是新目录）：

```bash
bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/analyze_precision.py \
  --output 04-resnet18-validation/results/precision-analysis

bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/rerank_dataset.py \
  --source 04-resnet18-validation/results/imagenetv2-full \
  --output 04-resnet18-validation/results/precision-analysis/reranked-full

bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/verify_precision_control.py \
  --experiment 04-resnet18-validation/results/precision-analysis

bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/audit_precision_weights.py \
  --experiment 04-resnet18-validation/results/precision-analysis
```
