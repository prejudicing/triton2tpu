# ResNet18：所需语义与 CV181X 目标支持清单

日期：2026-11-29。本文保留需求与源码核对结果，并更新实现状态；完整 ResNet18 拓扑已在受控权重下完成转换和 CModel 执行；真实训练权重精度尚未验收。

当前已通过 5 种逐元素操作、8×8/7×7 简化残差块、卷积基础/CI 循环/全部 11 种真实卷积规格，以及 [池化、FC、分类头、stem 与投影块](HEAD_AND_BLOCKS.md)。最新已完成 [整网串联](RESNET18.md)，部署与 12 检查点模型均通过 CModel；各算子证据见 [卷积扩展记录](CONV.md)，原始组合模型见 [残差块验证](RESIDUAL.md)。

## 1. 固定第一版目标

| 项目 | 约定 |
| --- | --- |
| 模型 | TorchVision ResNet18，BasicBlock 数量 `[2,2,2,2]` |
| 模式 | 只做 `eval()` 推理，不实现训练与反向传播 |
| 输入 | 静态 `[1,3,224,224]`，NCHW，连续 FP32 |
| 输出 | `[1,1000]` logits；Softmax 不在标准 forward 中 |
| 卷积 | group=1、dilation=1，Cin/Cout 可不同，kernel=1/3/7，stride=1/2 |
| BN | 使用 running statistics，离线折叠到 Conv；不增加独立 BN Kernel |
| 权重 | 固定来源和版本，常量权重及 bias 打包进模型；本次未下载预训练权重 |
| GPU 基线 | Triton FP32；记录 FMA/乘法精度策略，暂不以 TF32 优化代替参考计算 |
| TPU 目标 | TPU-MLIR 1.30.2，CV181X，BF16，生成一个完整 `.cvimodel` |
| 执行验收 | 先逐算子/分段/整模型 CModel；Duo S 实机另验 |

模型结构以 [TorchVision v0.25.0 源码](https://github.com/pytorch/vision/blob/v0.25.0/torchvision/models/resnet.py) 为准。在当前 CPU 环境用 meta Tensor 执行形状推导，并用 FX 统计 Add/Flatten，得到 [inventory.json](results/resnet18-inventory/inventory.json) 和 [FX 图](results/resnet18-inventory/fx_graph.txt)。这只验证结构与形状，没有进行 GPU/TPU 数值执行。

## 2. 完整算子库存

| 原始推理组件 | 数量 | 编译策略 |
| --- | ---: | --- |
| Conv2d | 20 | 17 个主干卷积 + 3 个投影卷积，转换为 `top.Conv` |
| BatchNorm2d | 20 | 离线折叠到相邻 Conv，产生折叠后的卷积权重与 bias |
| ReLU 调用 | 17 | `top.Relu`，或者由目标优化合法融合 |
| 残差 Add | 8 | 两分支同形状相加，转换为 `top.Add` |
| MaxPool2d | 1 | `top.MaxPool`，3×3/s2/p1 |
| AdaptiveAvgPool2d(1) | 1 | 在固定 7×7 输入下恢复为 7×7 全局平均池化，转换为 `top.AvgPool` |
| Flatten | 1 | 连续内存视图 `[1,512,1,1] → [1,512]`，用 `top.Reshape` 表达 |
| Linear | 1 | `X × Wᵀ + b`，512→1000，转换为带常量权重/bias 的 `top.MatMul` |

共 8 个 BasicBlock。ResNet18 的“18 层”不包含投影支路，因此不能由这个名字推断只需要 17 个 Conv 加一个 FC。计数以实际结构清单为准。

不必为第一版增加：训练态 BN、反向图、Dropout、动态 batch、动态分辨率、group/depthwise convolution、任意 dilation、Softmax，以及通用 batched MatMul。

## 3. 必须补齐的语义与目标入口

状态说明：**已实测**指本项目保存了编译和 CModel 结果；**源码有入口**只表示固定版本有实现，ResNet18 的真实规格仍需逐例编译、执行。

| 所需能力 | TTIR / 模型侧必须表达和识别 | Top / CV181X 入口 | 当前差距 |
| --- | --- | --- | --- |
| 通用到本模型范围的 Conv2d | Cin/Cout 分离、输入/输出 H/W 分离；k1/3/7；s1/2；p0/1/3；OIHW；按输出坐标读取窗口 | `top.Conv → tpu.Conv2D`；BF16 Lowering、权重和 bias 路径存在 | Cin/Cout 分离、k1/3/7、s1/2、bias 和全部 11 种真实规格已独立实测；完整受控图已接通 |
| 卷积 bias | 每个 Cout 的 bias 在归约结束后广播到其 Hout×Wout；由真实 SSA 确认 | `top.Conv` 第三个操作数，替换当前 `none` | 已实现并实测归约结束后的 B[oc] 广播和 Top bias |
| BN 折叠 | eval 模式的 γ、β、running_mean、running_var、eps；编译期生成等价常量 | 折入 Conv 权重和 bias，无独立 BN 运行操作 | 第四阶段已完成真实 eval BN 折叠和 CPU/GPU FP32 对照；三图片目标 BF16 对比也已完成 |
| 可扩展的归约/循环 | 跨 CI×KH×KW 的归约初值、迭代范围、乘加与 loop-carried SSA | 恢复高层 Conv/MatMul/Pool 后交给目标后端 | 已支持单个 CI scf.for、累加 SSA 与通道仿射地址证明；Cin=3/64/128/256/512 已实测 |
| ReLU | 正确消费上一层 SSA；FP32/BF16 数值契约 | `top.Relu → tpu.Relu` | 已在真实 stem/投影块形状实测；一般浮点数据仍待精度验收 |
| 残差 Add / 投影支路 | identity 原输入存活；两分支形状相同；正确消费两个分支结果 | `top.Add → tpu.Add` | 普通块及小型/三种真实投影下采样块均已实测；完整八块已在受控图串联并通过 CModel |
| MaxPool | 窗口最大值归约、s2/p1、floor 输出形状；无索引输出 | `top.MaxPool → tpu.Pool2D(mode=Max)`；存在 BF16 代码生成 | 已实现，真实 [1,64,112,112] 及小形状通过 CModel |
| GlobalAvgPool | 每通道 7×7 求和，再除以 49；只约去空间轴 | `top.AvgPool → tpu.Pool2D(mode=Avg)`；存在 BF16 代码生成 | 已实现，真实 [1,512,7,7] 及小形状通过 CModel |
| Flatten / View | 保持 NCHW 展平顺序、元素数与连续内存；不是转置 | `top.Reshape → tpu.Reshape`，global codegen 为无操作视图 | 已实现 host view 及 top.Reshape，非单位空间和真实 Flatten 均通过 CModel；二维 runtime ABI 明确还原 |
| FC / Linear | 输入 `[1,512]`，权重 `[1000,512]`，计算转置方向、K=512 归约及 bias | `top.MatMul → tpu.MatMul`，CV18xx 有常量 FC/BF16 路径 | 已实现受限 K 循环 FC，16→5 和 512→1000 通过 CModel；OI 常量在 Top 构造时转为 KN |
| 权重和图组合 | 20 个 Conv + FC 的参数、布局和常量绑定，8 个 skip，静态 shape 传播 | 已有 `top.Weight`、节点 shape、多输出、整图 Codegen 框架 | 完整受控 ResNet18 图已通过；支持 logits-only 部署与 12 检查点输出，真实权重绑定待验收 |
| 精度与输入语义 | FP32 基准、BN 折叠误差、BF16 转换和累加、固定图像预处理 | Top/Tpu 参考 + CModel | 现有小整数精确比较不能直接作为训练权重的验收标准 |

“源码有入口”不是“目标已通过”。本次核对了下列固定源码，URL 与 SHA256 保存在 [source-audit.json](results/resnet18-inventory/source-audit.json)：

- [Conv BF16 Lowering](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Conversion/TopToTpu/CV18xx/Conv.cpp)、[Conv2D Codegen](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Dialect/Tpu/Interfaces/CV18xx/Conv2D.cpp)
- [MaxPool Lowering](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Conversion/TopToTpu/CV18xx/MaxPool.cpp)、[AvgPool Lowering](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Conversion/TopToTpu/CV18xx/AvgPool.cpp)、[Pooling2D Codegen](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Dialect/Tpu/Interfaces/CV18xx/Pooling2D.cpp)
- [MatMul Lowering](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Conversion/TopToTpu/CV18xx/MatMul.cpp)、[MatMul Codegen](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Dialect/Tpu/Interfaces/CV18xx/MatMul.cpp)
- [Reshape Lowering](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Conversion/TopToTpu/CV18xx/Reshape.cpp)、[Reshape Codegen](https://github.com/sophgo/tpu-mlir/blob/ecc9dd6c32e79517807610c51a9bbfdd66c41029/lib/Dialect/Tpu/Interfaces/CV18xx/Reshape.cpp)

需要特别验证几个实现约束：Pooling2D 全局代码生成要求 `do_relu=false`；平均池化带 padding 时要求 `count_include_pad=true`，本模型 GlobalAvgPool 使用 pad=0。Reshape 的 local codegen 未实现，应让连续 Flatten 作为全局 view 或经合法优化消除，不能默认任意 LayerGroup 中都可执行。

Milk-V 有 [ResNet18 部署教程](https://milkv.io/docs/duo/application-development/tpu/tpu-resnet18)，明确 Duo S 使用 `cv181x`。那是现成 ONNX/INT8 路线的证据；本项目的 Triton/BF16 路线仍需以下实际验收。

## 4. 全部 11 种卷积配置

每行 batch=1、方形空间、group=1、dilation=1。BN 折叠前这些卷积无 bias，折叠后必须支持 bias。数量相加为 20。

| 位置 | Cin→Cout | K / S / P | Hin→Hout | 次数 |
| --- | --- | --- | --- | ---: |
| stem | 3→64 | 7 / 2 / 3 | 224→112 | 1 |
| layer1 | 64→64 | 3 / 1 / 1 | 56→56 | 4 |
| layer2 下采样 | 64→128 | 3 / 2 / 1 | 56→28 | 1 |
| layer2 普通卷积 | 128→128 | 3 / 1 / 1 | 28→28 | 3 |
| layer2 投影 | 64→128 | 1 / 2 / 0 | 56→28 | 1 |
| layer3 下采样 | 128→256 | 3 / 2 / 1 | 28→14 | 1 |
| layer3 普通卷积 | 256→256 | 3 / 1 / 1 | 14→14 | 3 |
| layer3 投影 | 128→256 | 1 / 2 / 0 | 28→14 | 1 |
| layer4 下采样 | 256→512 | 3 / 2 / 1 | 14→7 | 1 |
| layer4 普通卷积 | 512→512 | 3 / 1 / 1 | 7→7 | 3 |
| layer4 投影 | 256→512 | 1 / 2 / 0 | 14→7 | 1 |

关键张量链：

```text
[1,3,224,224]
  → stem Conv/ReLU [1,64,112,112]
  → MaxPool       [1,64,56,56]
  → layer1        [1,64,56,56]
  → layer2        [1,128,28,28]
  → layer3        [1,256,14,14]
  → layer4        [1,512,7,7]
  → GlobalAvgPool [1,512,1,1]
  → Flatten       [1,512]
  → FC            [1,1000]
```

池化和 FC 的真实规格分别为：MaxPool `[1,64,112,112] → [1,64,56,56]`，kernel3/stride2/pad1、`ceil_mode=False`、`return_indices=False`；AvgPool `[1,512,7,7] → [1,512,1,1]`；FC 的 `(M,K,N)=(1,512,1000)`，并带 1000 元素 bias。

## 5. 卷积分析必须扩展到的关系

卷积扩展现已按下列关系实现并验证 Cin/Cout 和独立输出空间：

```text
Hout = floor((Hin + 2*P - D*(K-1) - 1)/S) + 1
Wout = floor((Win + 2*P - D*(K-1) - 1)/S) + 1

ih = oh*S + kh*D - P
iw = ow*S + kw*D - P

Y[n,oc,oh,ow] = bias[oc]
  + sum_ic,kh,kw X[n,ic,ih,iw] * W[oc,ic,kh,kw]
```

需要确认输入窗口、OIHW 权重、padding Mask、bias 的 Cout 广播、累加来源、输出覆盖和无写冲突。完整输出按 `[N,Cout,Hout,Wout]` 分配，不能继续沿用输入 shape。

优先解决的规模问题：`512×3×3 = 4608` 项/输出。直接使用全部 `static_range` 展开和全 grid×lane 数组枚举会放大 TTIR 与分析内存。当前已实现单 CI 循环的 induction variable、累加状态 SSA 和仿射地址分析，KH×KW 有限展开；输出按最多 128 个 program 分批完整分析，不抽样。全部 11 种卷积规格已通过，证据见 [CONV.md](CONV.md)。这不表示支持任意循环或归约。

## 6. BN 折叠及偏置

对推理态 BatchNorm：

```text
s[oc]      = gamma[oc] / sqrt(running_var[oc] + eps)
W_fold[oc] = W[oc] * s[oc]
b_fold[oc] = beta[oc] + (b[oc] - running_mean[oc]) * s[oc]
```

原始 ResNet18 Conv 的 `b=0`，折叠后通常仍产生非零 `b_fold`。因此只实现新的 Conv 权重而继续把 bias 设为 `none`，不能表示标准模型。

要固定 checkpoint、模型变体和 BN eps，保存折叠前后的参数与误差。先比较原始 eval PyTorch 与折叠后的 FP32 模型，再用相同折叠参数验证 Triton、Top 和目标精度。折叠不应使用当前输入 batch 的统计量。

## 7. 其他操作的语义重点

- **MaxPool**：padding 不应成为窗口最大值。通用实现使用负无穷作为无效窗口值，这是算子语义常量，不是要求新增异常值筛查；不能未经证明就把它换成零。
- **AvgPool**：每个通道单独归约 H/W，除数为 49；固定输出 1×1 时不需要支持任意自适应池化尺寸。
- **FC**：明确 PyTorch 的 `[out,in]` 权重存储与 `X×Wᵀ+b`。可以采用目标支持的转置属性或编译期布局变换，但不能丢失转置关系。
- **Flatten**：该处是连续内存 view，可由主机图记录为 reshape；不必为元数据变化写一个复制 Kernel。
- **残差块**：stage2/3/4 首块增加 stride2、通道变化和 1×1 投影；Add 的另一路不再总是原始 X。原始 PyTorch 的 inplace 写法应转成清晰的功能式 SSA，保持 skip 输入存活。

## 8. 整图、权重和数值验收

整图还需要：固定预处理和类别顺序；完整参数打包；8 个残差分支的连接；节点间 NCHW/Flatten 布局契约；计算输出 shape；按需求选择观测输出；保留转换诊断、版本与各层实际结果。

小残差块输出所有中间 Tensor 便于定位，但不应直接把全部 ResNet18 中间层都永久作为部署输出。正式模型默认输出 logits，调试按层或按 stage 选择检查点，以免额外输出改变内存占用、Tensor 存活期和融合机会。后端真实形状下的分块、内存分配和整图资源占用都需实测。

数值验收分开记录：

1. 原始 PyTorch eval → BN 折叠后的 FP32：量化前的折叠等价性。
2. 折叠 FP32 → 原始 Triton GPU → 恢复的 Tensor 图 / Top：定位语义转换问题。
3. BF16 Tpu 参考 → 实际 CModel：定位目标编译、舍入或执行差异。
4. 完整 CModel → FP32 基准：统计累计 BF16 误差，并验证 logits、Top-1/Top-5 和有标签数据集精度。

记录最大绝对误差、相对误差/归一化误差等合适指标，在实际实验前规定对应比较规则；本清单不凭空给出容差阈值。训练权重的数值误差不应继续套用当前小整数案例“误差必须为零”的规则，也不能用宽容差掩盖索引、布局或分支连接错误。

## 9. 推荐实现/验证顺序

1. **卷积基础扩展（已通过）**：Cin/Cout 分离、独立输出 shape、bias；先在小形状验证 k1/k3/k7、s1/s2、p0/p1/p3。
2. **可扩展归约语义（受限 CI 循环已通过）**：受限循环和累加 SSA；逐步验证 3/64/128/256/512 输入通道，避免在后期才遇到全部展开的规模问题。
3. **目标侧真实规格（Conv、Pool、Reshape、FC 已通过）**：逐行验证 11 种 Conv 配置；另测 MaxPool、AvgPool、Reshape 和 FC。源码实现、Top/Tpu 参考、Codegen 和 CModel 分别报告。
4. **投影块、stem 与完整网络串联（受控权重已通过）**：先接通带 stride2 和 1×1 支路的单个 BasicBlock，再串联 stem、四个 stage 和分类头。
5. **真实权重与完整模型**：折叠 BN，逐层/逐 stage 比较，生成一个完整 cvimodel 并验收 logits 和数据集精度。
6. **板端**：最后确认与所生成模型兼容的 Duo S SDK/Runtime 和实际执行；没有板卡时保持该项未验证。

最新已完成前两项、第三项全部算子的独立真实规格，以及第四项的 stem/投影块验证。具体入口与证据见 [卷积](CONV.md) 和 [池化、分类头及块](HEAD_AND_BLOCKS.md)。后续已完成 [完整 ResNet18 图的受控验证](RESNET18.md)。第四阶段已完成真实权重/BN 折叠和三图片 CModel 对比，见 [实验记录](../04-resnet18-validation/CMODEL.md)；更大验证集及板端仍待完成。

真实权重后续进展：第四阶段已完成 [Triton GPU 与真实 eval BN 折叠](../04-resnet18-validation/TRITON.md)，三张图片的 49 节点及 Top-5 对照通过；本清单中的真实权重目标 BF16/CModel 和板端仍未验收。

真实权重目标后续进展：[第四阶段 CModel 两路线对比](../04-resnet18-validation/CMODEL.md) 已完成，三图 Top-1 一致、logits 跨路线相对 L2 0.318%～0.384%；不代表完整验证集精度或板端验证。
