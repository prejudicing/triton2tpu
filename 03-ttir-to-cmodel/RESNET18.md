# 完整 ResNet18 拓扑串联

已把标准通道与分辨率的 stem、四个 stage（`[2,2,2,2]`，共八个 BasicBlock）和分类头串成单一模型，从真实 Triton TTIR 转换并生成 CV181X BF16 `.cvimodel`。部署模型和调试模型均由 CModel 实际执行，输出精确匹配。

本次使用受控稀疏权重与输入，验证完整连接、编译和运行；尚未导入训练 checkpoint、实施真实 BN 折叠或验收分类精度。

## 完整路径与规格

```text
[1,3,224,224]
  → stem Conv7/s2/p3 → ReLU → MaxPool3/s2/p1
  → [1,64,56,56]
  → layer1：两个 BasicBlock → [1,64,56,56]
  → layer2：两个 BasicBlock → [1,128,28,28]
  → layer3：两个 BasicBlock → [1,256,14,14]
  → layer4：两个 BasicBlock → [1,512,7,7]
  → GlobalAvgPool → [1,512,1,1]
  → Flatten → [1,512]
  → FC → logits [1,1000]
```

layer2/3/4 的首块使用 stride2 主分支及 1×1 投影支路，其余五块使用 identity skip。所有操作按功能式数据流执行，GPU 的输入 Tensor 在后续残差使用前保持存活。

| 操作 | 数量 |
| --- | ---: |
| Conv | 20：17 个主干卷积、3 个投影卷积 |
| ReLU | 17 |
| Add | 8 |
| MaxPool / GlobalAvgPool | 各 1 |
| Flatten / FC | 各 1 |

共 49 个计算或视图节点，其中 48 个实际 Triton Kernel、一个 GPU Tensor view。每个计算 Kernel 导出真实 TTIR，并经过已有 SSA、索引、mask、循环和归约证明；没有通过 ONNX/TorchScript 直接导入替代这一步。Flatten 保存 view 契约而不制造 TTIR。

## 两个完整模型

| 模型 | 输出 | 模型大小 |
| --- | --- | ---: |
| deploy | 仅 logits | 23,825,424 字节 |
| checkpoints | stem_pool、八个块的输出、avg、flatten、logits，共 12 个 | 23,843,872 字节 |

两个模型各自完整 Lowering、Codegen 并运行一次 CModel；不是分段模型在 CPU 上拼接。最终 IR 的子网为 `TPU_STATIC`，保留真实后端的 LayerGroup 与地址分配。输出选择会影响内存规划和融合，所以同时验证 logits-only 的部署路径。

先打开 [产物索引](results/resnet18-connected-verified/INDEX.md) 和 [主报告](results/resnet18-connected-verified/report.json)：

- [部署模型](results/resnet18-connected-verified/deploy/kernel.cvimodel)
- [完整 Tensor 图](results/resnet18-connected-verified/graph.json)、[拓扑与 skip 记录](results/resnet18-connected-verified/topology.json)
- [部署 Top](results/resnet18-connected-verified/deploy/kernel.top_origin.mlir)、[Tpu](results/resnet18-connected-verified/deploy/kernel.tpu.mlir)、[最终 IR](results/resnet18-connected-verified/deploy/kernel.final.mlir)
- [部署执行报告](results/resnet18-connected-verified/deploy/target-report.json)、[CModel 日志](results/resnet18-connected-verified/deploy/cmodel.log)
- [12 个检查点实际输出](results/resnet18-connected-verified/checkpoints/actual-outputs.npz)、[目标报告](results/resnet18-connected-verified/checkpoints/target-report.json)
- [独立 TorchVision 对照](results/resnet18-connected-verified/torchvision-report.json)

## 如何验证

1. **结构**：核对 20 Conv、17 ReLU、8 Add 等数量，以及与先前 TorchVision meta 库存完全相同的 11 种卷积规格及出现次数。显式核对八个 Add 的两个输入与形状。
2. **逐层 FP32**：实际连续 Triton GPU forward 与独立 NumPy、PyTorch CPU functional forward 的全部 49 个节点严格相等。每层保存 TTIR、契约、分析、形状与数值范围。
3. **恢复图**：重新执行从 TTIR 得到的完整 Tensor 图，全部节点与上述结果严格相等。NumPy 参考为有限数据省略零权重乘法；GPU Kernel 和目标编译仍处理完整通道/窗口规格。
4. **独立模型定义**：在 CPU 环境运行 `torchvision.models.resnet18(weights=None).eval()`，加载同一组受控权重。设置 20 个 BN 为恒等 eval 统计量 `gamma=1, beta=mean=0, running_var=1-eps`，12 个检查点均与原型严格相等。这验证独立库的完整 forward 定义，而不是仅对照复用同一拓扑描述的参考执行。
5. **目标侧**：两个完整模型的 Top 参考、BF16 Tpu 参考、CModel 输出分别对照相同参考；部署/调试模型 logits 再彼此比较，全部误差为零。
6. **分支敏感性**：八个块分别把 Add 的 skip 误换成同形状 conv1，块输出都会改变。最大差异记录在 `structure.skip_connection_checks`；这是局部误连数值对照，不冒充八个错误整模型的目标执行。

最终 logits 含 918 个非零元素，范围 `[-0.34375, 0.41015625]`，不是全零模型。此处不报告图像分类正确率或硬件性能。

## 受控数值设计

输入为有空间变化、通道差异的棋盘数据，取值为 `-1/256、0、1/256`。每个 Conv 输出滤波器只有一个中心 ±1 权重；投影权重为正，bias 为零。stem 池化后每通道空间恒定，取值 0 或 1/256。每个残差块最多让非负整数系数翻倍，八块之后系数至多 256，各节点均处在 BF16 可精确表示的范围。FC 每个输出使用一个有符号权重和零 bias，继续保持精确性。

脚本断言实际 FP32 中间值可以由 BF16 精确表示，没有把输出重新量化后冒充原 FP32 GPU 结果，也没有放宽比较阈值。先前的小卷积/池化实验另已覆盖多个非零窗口权重、非零 bias、非恒定平均窗口与 padding；本次专注整个网络连接。

当前图对应 BN 折叠后的计算拓扑，但权重是直接构造的。独立 TorchVision 参考使用恒等 BN，不表示真实训练 BN 折叠已经实现或验证。一般浮点输入、密集训练权重、累计 BF16 误差与 Top-1/Top-5 精度仍需后续验收。

## 复现

在项目根目录执行，使用新的输出目录：

```bash
uv run --locked python 03-ttir-to-cmodel/run_resnet18.py \
  --output 03-ttir-to-cmodel/results/my-resnet18
```

入口自动完成 GPU/CPU/恢复图验证、独立 TorchVision 对照、部署模型和检查点模型的编译及 CModel 运行。两个 uv 环境通过子进程分离；没有在同一进程混用 Triton 与 TPU-MLIR 的 MLIR 库。

`run_resnet18.py` 定义完整拓扑、受控常量、逐层导出与验证。`check_resnet18_torchvision.py` 在 CPU 环境执行独立库模型。共享 Kernel、适配器和目标后端复用原实现，保持 FC 的 OI→KN 常量布局变换及 CVI 二维输出 ABI 处理。

`sources/` 保存运行时源码、两侧 uv 锁文件和结构库存；报告保存命令、版本、Torch Commit、GPU、目标编译命令、退出码及 CVI 库/模型哈希。`resnet18-connected-first/`、`resnet18-connected/` 是前两轮成功记录；最终完整入口为 `resnet18-connected-verified/`。

下一步导入明确版本的训练权重，验证 eval BN 折叠，再建立 FP32、BF16 逐层及整网精度对照。Milk-V Duo S 板端尚未执行。

后续进展：第四阶段已完成 [真实权重 Triton GPU 和 BN 折叠的 FP32 验证](../04-resnet18-validation/TRITON.md)，保留48个实际TTIR和完整图供目标部署；真实权重CModel/BF16精度和板端仍待验收。

真实权重目标实验也已完成：[官方 ONNX 与 TTIR 两路线 CModel BF16 对比](../04-resnet18-validation/CMODEL.md)，范围为同一权重的三张示例图片；更大评测集和板端仍待验证。
