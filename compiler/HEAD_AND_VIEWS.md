# 原生 Pool、FC 与连续 View

本阶段增加三个C++ Pass：`--convert-ttir-pool-to-top`、`--convert-ttir-linear-to-top`、`--convert-contiguous-view-to-top`。实现位于 [HeadToTop.cpp](lib/Conversion/HeadToTop.cpp)。当前是独立算子的迁移，尚未原生串联完整分类头或ResNet18。

## 支持与语义证明

| 输入模式 | 原生转换 | 当前约束 |
| --- | --- | --- |
| 静态窗口加载并求最大值 | `top.MaxPool` | batch1、FP32、NCHW、floor输出；已验证k3/s2/p1 |
| 全空间求和并乘面积倒数，或除以面积 | `top.AvgPool` | 静态全局平均池化，输出空间1×1，无padding |
| K循环点积，随后加bias | `top.MatMul` | 输入[1,K]、常量OI权重[N,K]和bias[N] |
| 显式连续NCHW的batch后维度合并 | `top.Reshape` | 静态4D→2D，连续布局保证，保持batch及元素数 |

Pool使用 [PoolAnalysis.cpp](lib/Analysis/PoolAnalysis.cpp) 检查真实SSA，确认归约身份值、完整KH×KW读取、缩放因子、每个窗口的padding和mask。MaxPool的masked other必须为负无穷，平均池化必须为零；所有有效访存和全部启动lane都经过核对。`finite-values=true` 是输入数值域契约，不增加运行时检查，也不承诺任意NaN或正负零的位级等价。

整数DAG求值器已抽到 [IntegerProgram.cpp](lib/Analysis/IntegerProgram.cpp)，由Conv和Pool共用。保留i32地址/i1 Mask的类型区别；Conv仍用CI的基值和系数证明，不枚举通道。

FC直接复用原生Conv分析的H=W=1点积等价关系，检查[0,K)、step1、零初值、carry/yield、X[k]、W[n*K+k]和B[n]。它是常量全连接子集，不是通用MatMul支持。

当前CV181X后端对直接 `right_transpose=true` 的路径曾出现数值错误，因此C++生成：

```text
top.Weight W[N,K]
    ↓ top.Permute order=[1,0]
W_kn[K,N]
    ↓ top.MatMul right_transpose=false，与X和B相连
result[1,N]
```

验证确认官方Top优化会折叠这个**常量转置**，最终没有运行时Permute。Python驱动没有转置编译权重，仅保存原W/B并提供独立数值参考。

View的输入是明确的 `tensor.collapse_shape` 描述，不是TTIR，也不伪造Triton copy Kernel。原生Pass确认它直接连接输入与返回，重关联组为 `[[0],[1,2,3]]`，且声明 `contiguous=true`。物理连续性由调用者保证，不能从普通Tensor类型中推断。

## 构建与命令

按 [README](README.md) 构建。以小MaxPool为例：

```bash
compiler/build/triton2tpu-opt \
  compiler/test/HeadInputs/max-small/kernel.ttir \
  --convert-ttir-pool-to-top='input-shape=1,3,7,9 kernel-shape=3,3 strides=2,2 pads=1,1,1,1 grid=1 block=64 layout=NCHW disjoint-io=true finite-values=true' \
  --mlir-print-debuginfo -o /tmp/maxpool.top.mlir
```

FC与View：

```bash
compiler/build/triton2tpu-opt \
  compiler/test/HeadInputs/fc-small/kernel.ttir \
  --convert-ttir-linear-to-top='input-features=16 output-features=5 grid=1 block=64 layout=contiguous weight-layout=OI disjoint-io=true constant-weights=true' \
  --mlir-print-debuginfo -o /tmp/fc.top.mlir

compiler/build/triton2tpu-opt \
  compiler/test/HeadInputs/flatten-small/view.mlir \
  --convert-contiguous-view-to-top='contiguous=true' \
  --mlir-print-debuginfo -o /tmp/view.top.mlir
```

FC后端编译需要weights.npz中的W/B。Pool和View验证使用空权重文件，输入名称统一X，最终输出名称result。

完整运行8例（新输出目录）：

```bash
bash 01-environment-validation/scripts/cmodel.sh python \
  compiler/scripts/validate_head.py \
  --output compiler/results/my-native-head
```

Python仅序列化契约、调用工具及比较数据，没有调用旧adapter、build_top或ONNX转换器。View描述由保存的宿主图shape生成，转换及合法性验证仍在C++中。

## 实际结果

[head-native-first](results/head-native-first/SUMMARY.md) 是本阶段首次成功完整验证，8个独立模型全部通过：

| 模式 | 小规格 | 实际模型规格 |
| --- | --- | --- |
| MaxPool | [1,3,7,9] | [1,64,112,112] |
| GlobalAvgPool | [1,3,3,3] | [1,512,7,7] |
| FC | K=16、N=5 | K=512、N=1000 |
| 连续Flatten | [1,3,2,5]→[1,30] | [1,512,1,1]→[1,512] |

Top、Tpu参考及实际CModel输出均与保留的NumPy参考、新运行的PyTorch CPU和保留的GPU结果精确一致，最大绝对误差0。View的GPU基准是原图的连续view，不代表独立Triton Kernel。

CVI Runtime把二维输出暴露为 `[N,C,1,1]`，验证明确核对这一形状后还原逻辑[N,C]；原始输出与绑定规则记录在报告中。没有通过宽松广播或容差掩盖布局错误。

26项新原生检查包含全部7份真实负例，以及缺失有限值/连续性/冻结权重契约、错误View重关联、dtype和SSA重命名。连同原39项逐元素和47项Conv，共112项检查，三个CTest套件全部通过。输入及来源哈希见 [HeadInputs/provenance.json](test/HeadInputs/provenance.json)，其中13份为真实TTIR正/负例，两份明确标记为宿主View描述。

共用整数分析器提取后，同一二进制还回归23个卷积及10个逐元素模型：

- [新8例报告](results/head-native-first/report.json)
- [23例Conv回归](results/conv-after-head/report.json)
- [10例逐元素回归](results/pointwise-after-head/report.json)

本阶段使用受控BF16精确数据，没有重跑GPU，也没有重新评测预训练ResNet18准确率或进行板端测试。下一步是C++原生图串联、逻辑shape和权重命名管理，随后对照原完整ResNet18基准。
