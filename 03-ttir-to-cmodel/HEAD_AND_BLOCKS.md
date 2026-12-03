# ResNet18 池化、分类头、stem 与投影残差块

已补齐优先级 3 的 MaxPool、GlobalAvgPool、Flatten/Reshape、FC，并完成优先级 4 的独立 stem 与投影 BasicBlock 验证。全部使用实际 Triton Kernel 导出的 TTIR 和官方 CV181X BF16 后端；Flatten 是主机图中的连续 view。

后续已完成 [完整 ResNet18 受控拓扑串联](RESNET18.md)；训练权重、真实 BN 折叠、分类精度和板端仍未验证。

## 通过的模型

| 模型组 | 输入 / 规格 | 验证 |
| --- | --- | --- |
| MaxPool | `[1,3,7,9]`、`[1,64,112,112]`；k3/s2/p1 | 两个独立 cvimodel |
| GlobalAvgPool | `[1,3,3,3]`、`[1,512,7,7]` → 每通道 1×1 | 两个独立 cvimodel |
| Flatten | `[1,3,2,5] → [1,30]`、`[1,512,1,1] → [1,512]` | 两个独立 cvimodel，验证非单位空间展平 |
| FC | 16→5、512→1000，含 bias | 两个独立 cvimodel |
| 完整分类头 | `[1,512,7,7] → AvgPool → Flatten → FC → [1,1000]` | 一个完整 cvimodel，三个检查点 |
| stem | `[1,3,15,17] → Conv7/s2/p3(4通道) → ReLU → MaxPool` | 一个完整 cvimodel，三个检查点 |
| 真实 stem | `[1,3,224,224] → Conv7/s2/p3(64通道) → ReLU → MaxPool → [1,64,56,56]` | 一个完整 cvimodel，三个检查点 |
| 小投影块 | `[1,2,7,9] → [1,3,4,5]` | 一个完整 cvimodel，六个检查点 |
| layer2 投影块 | `[1,64,56,56] → [1,128,28,28]` | 一个完整 cvimodel，六个检查点 |
| layer3 投影块 | `[1,128,28,28] → [1,256,14,14]` | 一个完整 cvimodel，六个检查点 |
| layer4 投影块 | `[1,256,14,14] → [1,512,7,7]` | 一个完整 cvimodel，六个检查点 |

共 9 个池化/分类头模型、6 个 stem/投影块模型。所有观察输出均通过 NumPy 恢复图、PyTorch CPU、实际 Triton GPU、Top 参考、Tpu 参考和实际 CModel 的严格数组相等检查，最大绝对误差为零。

- [池化与分类头索引](results/head-final/INDEX.md)、[报告](results/head-final/report.json)
- [stem 与投影块索引](results/blocks-first/INDEX.md)、[报告](results/blocks-first/report.json)
- [新增语义检查报告](results/head-semantic-final/report.json)
- [卷积回归：6 例](results/head-conv-regression/report.json)
- [逐元素回归：10 例](results/head-elementwise-regression/report.json)
- [原有残差块回归：两种形状、各五个输出](results/head-residual-regression/report.json)

## 实现与证明

`head_kernels.py` 实现窗口 MaxPool、全局空间求和/除面积、带 K 循环和 bias 的 FC。`head_adapter.py` 读取真实 MLIR operation、SSA、地址和 mask；按最多 128 个 program 分批遍历所有输出，不抽样。

MaxPool 逐项核对九个输入窗口、stride2、padding、完整输出覆盖及最大值归约。masked `other` 必须为负无穷，不能用零代替；测试输入包含全负窗口，能发现错误 zero-padding。负无穷是窗口无效元素的数学初值，不是输入异常值筛查。

GlobalAvgPool 核对每个通道内所有 H×W 的读取、求和 SSA，以及除以窗口面积，支持 TTIR 中的 `arith.divf` 或乘对应倒数。仅支持全局空间窗口、无 padding、输出 1×1；没有把它推广为任意自适应池化。

FC 复用已经通过验证的单循环点积证明：`H=W=1` 的逐通道点积访问与 `X[1,K] @ W[N,K].T + B[N]` 完全相同。适配器先验证实际 load 地址、K 范围/步长、累加 SSA、bias 和输出覆盖，再恢复 `top.MatMul`；没有按函数名认定它是 FC。第一版限制 batch1、静态形状、常量 OI 权重与 bias，不含通用 batched MatMul、`tt.dot` 或任意归约。

Flatten 接受显式连续 NCHW 布局契约，将 batch 后各维合并，线性元素地址保持不变。GPU 使用实际 Tensor view，目标图构造 `top.Reshape`；保存 `view.json`，不伪造 Flatten TTIR。实际最终 IR 中 Reshape 走全局视图路径，与已知未实现的 local codegen 区分。

`run_blocks.py` 把已证明的 Conv、ReLU、MaxPool 和 Add 组合为整模型。投影块为：

```text
X → Conv3/s2/p1 → ReLU → Conv3/s1/p1 ─┐
X → Conv1/s2/p0 ──────────────────────┤ Add → ReLU
```

两个分支都实际执行 Triton Kernel，Top 使用相应 SSA 图连接，CModel 一次运行完整块。各卷积包含固定 bias，尚未声称这些 bias 来自真实 BN 折叠。

## 固定版本的目标侧适配

1. **二维输出 ABI**：CVI Runtime 将 `[N,C]` 逻辑输出暴露为 `[N,C,1,1]`。后端明确检查该形状，再恢复模型的二维视图，不改变数值或元素次序。原始 `cmodel-output.npz` 保留运行时形状；`actual-outputs.npz` 保存逻辑形状。报告记录两者。
2. **FC 常量布局**：当前 TPU-MLIR 1.30.2 路径在 `right_transpose=true` 时，Top 与 FP32/GPU 一致，但 Tpu 参考和 CModel 的结果不符。现在固定在 Top 构造阶段把常量 W 从 `[N,K]` 转为连续 `[K,N]`，使用 `right_transpose=false`。图接口和原始权重仍是 OI；打包权重另存，目标报告的 `legalizations` 记录变换。该变换对所有本子集 FC 确定执行，不是失败后的静默回退。

`results/head-first/` 保存第一次二维输出 shape 断言失败；`results/head-verified/` 保存原始 FC 转置路径的数值失败。小 FC 原参考为 `[-6,1,0,-1,-1]`，Tpu/CModel 为 `[-4,8,-2,4,0]`；这是实际布局差异，不能用 BF16 容差掩盖。修正后逐算子和完整分类头重新通过。`head-weight-layout/` 是修正布局后的成功记录，`head-final/` 进一步让 GPU 分类头直接传递池化 Tensor 和 Flatten view 给 FC。

## 数值范围与拒绝案例

池化/分类头输入使用有限整数或精确的二进制分数；平均池化用每通道不同均值和非恒定、零和的空间扰动，均值恰为可精确表示整数。Conv/FC 使用每个输出通道最多五个非零 ±1 权重及有界 bias。这是受控的转换正确性实验，不代表随机浮点数据、密集训练权重或整网 BF16 分类精度。

九个拒绝案例包括：MaxPool 错误零填充、错误 stride、缺失 grid，AvgPool 错误除数、错误通道，FC 错误权重转置寻址、错误 bias 广播、循环 step2，以及 Flatten 错误布局。Kernel 负例只 warmup 导出真实 TTIR，不启动。四个投影块另有错误连接对照：把 Add 的 skip 换成同形状 conv1 会改变输出，记录在块报告中。

## 复现

在项目根目录执行，输出目录需不存在：

```bash
uv run --locked python 03-ttir-to-cmodel/run_head.py \
  --output 03-ttir-to-cmodel/results/my-head

uv run --locked python 03-ttir-to-cmodel/run_blocks.py \
  --output 03-ttir-to-cmodel/results/my-blocks
```

每个计算层保存实际 TTIR、契约和分析；每个模型保存图、权重、输入、参考与 GPU/恢复图/CModel 实际输出、Top/Tpu/final IR、完整命令与退出码。顶层 `sources/` 保存运行时源码和两套 uv 锁文件，报告保存版本、GPU、上游 Commit 与运行库哈希。

后续已将 stem、四个 stage（八个 BasicBlock）和分类头 [串成单一 cvimodel](RESNET18.md)，部署 logits-only 与 12 检查点模型均通过 CModel。下一步是真实权重、BN 折叠和逐层/整网 BF16 精度验收。
