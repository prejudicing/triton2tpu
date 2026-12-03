# 真实权重：官方 ONNX 与 TTIR 编译器的 CModel 对比

已用第四阶段同一份官方预训练权重、三张固定输入，完成两条 **CV181X BF16** 路线的编译、CModel 执行和逐检查点对照。两个前端均通过 FP32 语义验证，目标输出通过实验前规定的 BF16 规则；两条 CModel 路线数值接近，但不是逐位相等。

## 两条实际执行的路线

```text
原始 PyTorch eval / 真实训练权重
    ├─ torch.onnx.export → ONNX Runtime 验证
    │    → 官方 model_transform.py / OnnxConverter → Top
    │
    └─ 真实 Triton Kernel 导出的 TTIR
         → 本次重新运行 SSA/地址/Mask/归约分析 → graph.json
         → 共用的 Top 构造器

两者分别：Top → 官方 CV181X BF16 Lowering/Codegen → .cvimodel → CModel
```

ONNX 路线导出原始 eval 模型，保留官方导出器的常量折叠和 BN 融合过程，调用官方 `model_transform.py` 导入，没有用手写 Top 图替代 ONNX 导入。为统一目标配置，两条路线显式调用相同的官方 `tpuc-opt` 后端 Pass 和 `model_runner.py`，没有另写目标 Codegen。

TTIR 路线复用上一轮导出的 48 个真实 TTIR，本次在 Triton 环境重新解析并恢复 49 节点图，再在独立 TPU-MLIR 环境构造 Top。使用上一轮已经验证的真实 BN 折叠 FP32 权重，保留 FC 的 OI→KN 常量布局变换。没有在 CModel 环境混用两套 MLIR 解析库。

## 主要结果

| 输入 | ONNX CModel vs FP32：相对 L2 | TTIR CModel vs FP32：相对 L2 | TTIR vs ONNX：相对 L2 | 两路线最大绝对差异 | 两路线余弦 |
| --- | ---: | ---: | ---: | ---: | ---: |
| hub-dog | 1.0698% | 1.0795% | 0.3284% | 0.0625 | 0.999994748 |
| vision-dog1 | 0.6882% | 0.7383% | 0.3838% | 0.03125 | 0.999992642 |
| vision-dog2 | 0.5336% | 0.5693% | 0.3176% | 0.0625 | 0.999995039 |

以上为 logits-only 部署模型的实际 logits 对比；相对 L2 分母为参考 Tensor 的 L2 范数，跨路线以 ONNX 为参考。

- 每条路线各有一个部署模型和一个 12 检查点模型，共四个完整 cvimodel、12 次 CModel 执行。
- 三张图片的 Top-1 与 PyTorch 一致：Samoyed、Pembroke、German shepherd。Top-5 类别集合一致。
- 12 个检查点的跨路线最大相对 L2 差异为 **0.4785%**。stem_pool 在这三张图片上逐位相同，从 layer1 第一个块开始出现小差异。
- 每条路线的部署模型和检查点模型 logits **严格相同**。
- CModel 与各自 Tpu 参考也存在 BF16 实现差异，报告单独记录，未用 FP32 对照替代这项验证。

这验证当前静态 ResNet18 子集及三张真实输入的转换和运行，不能代替 ImageNet 验证集准确率或任意 Triton 程序的编译正确性证明。尚无 Duo S 实机或性能结论。

## 如何区分语义与精度

规则在实验前写入 `policy.json`，后续没有为了通过结果修改阈值：

| 比较层级 | 验收规则 |
| --- | --- |
| ONNX Runtime / 两路线 Top → PyTorch FP32 | 逐元素 `atol=5e-4, rtol=5e-4` |
| CModel → PyTorch FP32 | 余弦 ≥0.99，相对 L2 ≤5%，Top-1 相同 |
| CModel → 本路线 BF16 Tpu 参考 | 余弦 ≥0.999，相对 L2 ≤2% |
| TTIR CModel → ONNX CModel | 余弦 ≥0.999，相对 L2 ≤2% |
| 部署模型 → 同路线检查点模型 logits | 按跨路线规则比较，并额外记录是否严格相等；本次全部严格相等 |

所有比较均记录最大绝对误差和相对 L2；BF16 比较另记录余弦及逐位相等状态。Top-5 集合另行记录，不以分类相同代替数值比较。

源参数审阅发现：ONNX 导出时融合的卷积参数与 `fuse_conv_bn_eval` 生成的参数，有 **3,598,132** 个 FP32 元素不逐位相同，最大绝对差异为 **4.768e-7**。这证明两个前端的融合存在末位舍入差异；BF16 量化和不同图优化可能进一步放大差异，但本次没有逐字节归因所有 BF16 打包权重及 logits 差异，不据此声称两个二进制模型等价。

## 产物入口

- [结果摘要](results/cmodel-verified/SUMMARY.md)、[完整比较报告](results/cmodel-verified/report.json)、[预设规则](results/cmodel-verified/policy.json)
- [模型/IR 索引](results/cmodel-verified/INDEX.md)
- [标准 ONNX 导出及 ONNX Runtime 验证](results/cmodel-verified/onnx-export/report.json)
- [本次 TTIR 重新解析记录](results/cmodel-verified/ttir-frontend/report.json)
- [源 FP32 权重审阅](results/cmodel-verified/weight-audit.json)
- [ONNX 部署模型](results/cmodel-verified/onnx-deploy/model.cvimodel)
- [TTIR 部署模型](results/cmodel-verified/ttir-deploy/model.cvimodel)
- [共享 Top 构造器回归](results/top-builder-regression/report.json)

| 模型 | 输出 |
| --- | --- |
| `onnx-deploy/` | logits |
| `ttir-deploy/` | logits |
| `onnx-checkpoints/` | stem_pool、八个块输出、avg、flatten、logits |
| `ttir-checkpoints/` | 同上 |

每个模型目录保存 Top/Tpu/final IR、cvimodel、编译日志、命令及退出码；每个图片子目录保存实际输入、Top/Tpu/CModel 原始输出和按逻辑名称还原的输出、物理/逻辑输出形状绑定及对照报告。CVI Runtime 的二维矩阵按明确的 `[N,C,1,1]` ABI 还原为 `[N,C]`，原始输出保留。

## 代码与复现

| 文件 | 职责 |
| --- | --- |
| [export_onnx.py](export_onnx.py) | 原始 eval 模型导出 opset13 ONNX；ONNX checker 和三张 ONNX Runtime 对照；生成 logits-only 及检查点两个版本 |
| [rebuild_ttir_graph.py](rebuild_ttir_graph.py) | 用现有适配器重新分析 48 个实际 TTIR，恢复并核对图 |
| [run_cmodel.py](run_cmodel.py) | 官方导入、共用后端编译、四模型执行、分层与跨路线比较 |
| [summarize_cmodel.py](summarize_cmodel.py) | 生成人可读摘要及源 FP32 卷积权重审阅 |
| [第三阶段 tpu_backend.py](../03-ttir-to-cmodel/tpu_backend.py) | 将原有 Top 构造抽出为 `build_top`，两阶段复用；原严格整数验证入口保留 |

CPU uv 环境已按 TPU-MLIR 固定版本的 ONNX 依赖加入 `onnxruntime==1.16.3`、`onnxsim==0.4.17`，并更新锁文件。仍复用原来的 `.venv-cmodel`；GPU TTIR 解析使用原来的 `.venv`。

在项目根目录执行，使用新的结果目录：

```bash
bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/run_cmodel.py \
  --output 04-resnet18-validation/results/my-cmodel

bash 01-environment-validation/scripts/cmodel.sh python \
  04-resnet18-validation/summarize_cmodel.py \
  --experiment 04-resnet18-validation/results/my-cmodel
```

可用 `--assets`、`--reference`、`--triton` 指向其他已有资产及参考目录；比较前核对同一权重 SHA256，每张输入按 Tensor 字节 SHA256 核对。报告记录 TPU-MLIR/ONNX/PyTorch 等版本、上游固定 Commit、CVI 库和模型哈希，源码及 CPU 锁文件保存在实验目录。

`cmodel-first/` 保留首轮工作目录错误的失败记录：从图片子目录执行 Top 参考时找不到相对权重文件。已改为始终在模型目录执行推理、显式传入图片输入和输出的绝对路径，未修改模型或比较规则。`cmodel-compare/` 是首次四模型全部通过的记录；`cmodel-verified/` 进一步纳入本次真实 TTIR 的重新分析，是最终复现入口。

后续已完成 [精度差异归因](PRECISION_ANALYSIS.md)：实际目标文件中有69个不同的BF16卷积权重，来自两种BN折叠的浮点计算次序。统一折叠W/bias后，111张分类翻转相关样本的控制模型输出与TTIR路线逐位一致。全量排名也已明确同分规则并独立重统计；本页原始三图片实验不变。
