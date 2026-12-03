# ResNet18 卷积：前三项工作的首批结果

已完成卷积基础扩展、受限 CI 循环归约，以及 ResNet18 全部 11 种卷积规格的独立端到端验证。全部使用真实 Triton TTIR；没有通过 ONNX/PyTorch 导出替代 TTIR 转换。

| 验证组 | 案例 | 结果与中间产物 |
| --- | ---: | --- |
| 基础语义 | 6 | [索引](results/conv-foundation-final/INDEX.md)、[报告](results/conv-foundation-final/report.json) |
| 输入通道循环 | 5：Cin=3/64/128/256/512 | [索引](results/conv-reduction-final/INDEX.md)、[报告](results/conv-reduction-final/report.json) |
| 标准模型卷积规格 | 11 | [索引](results/resnet18-convs-verified/INDEX.md)、[报告](results/resnet18-convs-verified/report.json) |
| 原有简化残差模型回归 | 8×8、7×7，各五个输出 | [报告](results/conv-extension-residual-regression/report.json) |
| 原有逐元素回归 | 10 | [报告](results/conv-extension-elementwise-regression/report.json) |
| 原有卷积映射、skip 检查 | 3 个拒绝案例及错误 skip 对照 | [报告](results/conv-extension-residual-checks/report.json) |

每个卷积都比较独立 NumPy、PyTorch CPU、原始 Triton GPU、恢复图、Top 参考、BF16 Tpu 参考和实际 CModel 输出，使用严格数组相等，最大绝对误差为零。每例单独生成一个模型；这批 11 个模型尚未连成完整 ResNet18。

## 实现

- `conv_kernels.py`：独立 Cin/Cout、输入/输出空间大小，k1/3/7、stride1/2、padding、归约结束后的 bias。`conv2d` 静态展开用于基础案例；`conv2d_loop` 用真正的 `scf.for` 遍历输入通道，只展开 KH×KW。
- `conv_adapter.py`：通过 Triton MLIR API 分析实际 SSA、窗口 mask、NCHW/OIHW 地址、输出覆盖、bias 的 `B[oc]` 广播。恢复的节点携带独立输出 shape 和真实卷积属性。
- `tpu_backend.py`：向 `top.Conv` 传递第三个 bias 操作数，无 bias 的原有模型仍使用 `none`。
- `run_conv.py`：三组验证入口，保存源代码、两套锁文件、输入和权重、实际 TTIR、契约、分析、恢复图、各阶段 IR/输出、完整命令和版本。
- `run_residual.py`：原有无 bias 卷积的契约补充显式输出 shape、bias 标志和 dilation。

循环分析确认范围为 `[0,Cin)`、step=1、零初值、一个 loop-carried 累加状态。yield 必须保留该状态并按顺序追加 KH×KW 个输入×权重乘积，模型输出必须实际消费循环结果。

整数地址表示为关于通道变量的 `base + coefficient*ic`。例如：

```text
X 的 base        = ih*Win + iw
X 的 coefficient = Hin*Win
W 的 base        = (oc*Cin*KH + kh)*KW + kw
W 的 coefficient = KH*KW
```

逐个输出 lane 核对基值、系数及 mask，再检查整个 ic 区间的地址范围与 i32 运算溢出。每次分析最多保留 128 个 program 的地址数组，所有 program 都会经过核对。既不抽样输出，也不枚举 512 次通道循环来膨胀分析数据；512 通道的 k3 body 仍只有 9 个乘积，语义上总计 4608 项。`analysis.json` 的 `proof.reduction` 和 `proof.analysis` 保存这些证据。

## 复现

在项目根目录执行，输出目录使用新名称：

```bash
uv run --locked python 03-ttir-to-cmodel/run_conv.py \
  --suite foundation --output 03-ttir-to-cmodel/results/my-conv-foundation

uv run --locked python 03-ttir-to-cmodel/run_conv.py \
  --suite reduction --output 03-ttir-to-cmodel/results/my-conv-reduction

uv run --locked python 03-ttir-to-cmodel/run_conv.py \
  --suite resnet18-convs --output 03-ttir-to-cmodel/results/my-resnet18-convs
```

基础组覆盖非方形和奇数空间、通道增减、非整块输出、k7 的有效窗口与 p3。循环组和真实规格组还包含六个语义拒绝案例：错误 bias 广播、错误 stride、grid 覆盖不足、循环 step2、每次迭代重置累加器、错误通道地址系数。它们只调用 Triton `warmup` 导出真实 TTIR，不执行非法 Kernel；诊断见各组 `semantics/report.json`。

## 数值范围与失败记录

本批使用小整数输入、有界 bias `[-3,-1,1,3]` 和每个输出通道最多五个非零的 ±1 权重，控制各阶段结果可由 BF16 精确表示。所有通道与窗口访问仍按真实规格核对和执行，权重稀疏不等于省略这些语义分析。

`results/conv-foundation/` 保留首轮测试配置错误：用于覆盖不足负例的输出实际只有一个 block，改为多 block 后才形成有效负例。

`results/resnet18-convs/` 保留首轮精度失败：最初 bias 随输出通道增长，layer2-downsample 有 4/100352 个结果在 BF16 下不再精确，最大绝对误差为 1。编译和执行命令完成后被严格数值断言报告；随后修正本批的受控测试数据并完整重跑，没有修改比较阈值。训练权重和真实浮点输入将另建 BF16 精度验收。

## 下一步

优先级 3 的卷积规格部分已通过。后续已补齐 [MaxPool、GlobalAvgPool、Flatten/Reshape、FC 及 stem/投影块](HEAD_AND_BLOCKS.md)。完整图也已在受控权重下 [串联并通过 CModel](RESNET18.md)。下一步为真实权重与 BN 折叠。任意循环、动态形状、group/dilation 扩展和板端运行尚未支持或验证。
