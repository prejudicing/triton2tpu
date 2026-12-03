# 原生 TTIR Conv → Top Conv

卷积转换已从 Python 原型迁移为 C++/MLIR Pass。入口为 `--convert-ttir-conv-to-top`，语义分析位于 [ConvAnalysis.cpp](lib/Analysis/ConvAnalysis.cpp)，重写位于 [TTIRConvToTop.cpp](lib/Conversion/TTIRConvToTop.cpp)。两者不调用旧 Python 适配器，也不通过 ONNX 或 graph.json 重建卷积。

## 当前范围

| 项目 | 支持范围 |
| --- | --- |
| 数据与布局 | FP32 指针，batch1，输入 NCHW、常量权重 OIHW |
| 卷积属性 | KH/KW为1/3/7，SH/SW为1/2，group1、dilation1、显式padding |
| 输入通道归约 | 全静态展开；或一个遍历CI的 `scf.for` |
| 循环形式 | `[0,Cin)`、step1、零初值、一个累加状态、按KH/KW顺序累加 |
| bias | 可选；有bias时必须在归约结束后加 `B[oc]` |
| 常量绑定 | 调用者将W及可选B冻结到 `weights.npz` 的W/B键 |
| 索引与Mask | i32地址运算、i1 Mask AND；完整输出覆盖和全CI区间不溢出 |

不支持任意循环、动态权重、动态形状、group/dilation扩展、布局转换或任意浮点特殊值的位级等价。TopConv允许目标后端决定累加实现；精确数值验收使用受控小整数和稀疏±1权重，真实训练权重还需独立精度验收。

## 分析如何工作

原生分析先读取真实SSA关系，恢复load、乘积、累加树、循环carry和输出store。必须确认：

- 乘积来自实际X/W load，不能用其他浮点计算冒充。
- CI循环上下界、step、零初值和yield均正确；carry必须保留，输出必须消费循环结果。
- bias为最后一个归约外的B读取。
- 仅包含支持的整数表达式、访存及乘加操作；类型约束在C++中验证。

随后把整数表达式编为小型DAG，**检查全部已启动的program/lane**。CI保持符号形式 `base + coefficient*ic`：

```text
X: base = ih*Win + iw
   coefficient = Hin*Win

W: base = ((oc*Cin)*KH + kh)*KW + kw
   coefficient = KH*KW
```

静态展开时，每个乘积的ic已知，系数应为0。每个输出lane核对每个窗口项的mask、基值及系数，再用CI区间两端验证仿射地址范围与i32运算不溢出。**不抽样输出，也不枚举Cin次循环。** 例如Cin=512、3×3循环体仍验证9个乘积，表示每个有效输出的4608项计算。

输出store、bias读取和所有有效访存另行核对。匹配成功后，原生Pattern创建 `func.func @main`、`top.Input`、`top.Weight`、可选 `top.None` 和 `top.Conv`，输出名称为result。

源kernel的W/B原为指针参数，将其变成常量是部署时的特化。因此必须显式提供 `constant-weights=true` 和 `disjoint-io=true`。这些是调用者保证，不能仅凭TTIR函数推断；没有增加运行时检查。

`--print-proof=true` 输出一行 `triton2tpu-conv-proof: {JSON}`，内容来自完成验证的C++分析，包含全部检查的lane数、归约形式、每lane乘积数及通道迭代数。验证驱动只记录这个结果，不在Python中判断卷积语义。

## 使用

从项目根目录执行，先按 [README](README.md) 构建：

```bash
compiler/build/triton2tpu-opt \
  compiler/test/ConvInputs/reduction-ci512-k3-loop/kernel.ttir \
  --convert-ttir-conv-to-top='input-shape=1,512,5,7 weight-shape=3,512,3,3 strides=1,1 pads=1,1,1,1 dilations=1,1 layout=NCHW weight-layout=OIHW group=1 grid=2 block=64 bias=true disjoint-io=true constant-weights=true print-proof=true' \
  --mlir-print-debuginfo -o /tmp/conv.top.mlir
```

这里只生成Top文本；进入官方后端前需提供对应的 `weights.npz`。输入空间与权重shape是明确的NCHW/OIHW契约，输出shape由原生Pass计算并与实际索引证明相互核对。无bias时使用 `bias=false`，TTIR参数必须为X/W/Z。

执行全部23例端到端验证，输出用新目录：

```bash
bash 01-environment-validation/scripts/cmodel.sh python \
  compiler/scripts/validate_conv.py \
  --output compiler/results/my-conv-native
```

可用 `--suites foundation reduction resnet18 residual` 选择验证组。脚本读取已有真实TTIR、输入、权重和GPU基线，独立重算PyTorch CPU参考，然后直接调用原生Pass及官方后端。共享 [official_backend.py](scripts/official_backend.py) 只封装原有官方命令，与逐元素验证使用相同后端配置。

## 验证记录

最终结果位于 [conv-native-final](results/conv-native-final/)，包含逐步命令、完整日志、IR、权重、CModel和输出，以及原生proof JSON。

| 验证组 | 案例数 | 覆盖 |
| --- | ---: | --- |
| foundation | 6 | 静态展开；非方形/奇数空间、通道变化、k1/3/7、s1/2、padding |
| reduction | 5 | Cin=3/64/128/256/512的真实CI循环 |
| resnet18 | 11 | 标准ResNet18全部11种卷积规格，包括stem和投影卷积 |
| residual | 1 | 原简化残差块的无bias卷积，验证top.None路径 |

测试输入及契约来自原实验，来源及SHA256见 [ConvInputs/provenance.json](test/ConvInputs/provenance.json)。其中另保留9份真实负例：基础组3份、循环组6份，覆盖错误stride、bias、grid、循环step、丢失carry及错误通道系数。无效Kernel未启动GPU。

原生Conv有47项检查，连同逐元素39项共86项，由两个CTest套件执行。附加检查覆盖SSA重命名、i1 true Mask、i1/i32类型区分、缺失冻结权重契约、错误padding和非零循环初值等。

23个模型的Top/Tpu参考及实际CModel输出都与保留的NumPy参考、新运行的PyTorch CPU和保留的真实Triton GPU输出精确一致，最大绝对误差0。[完整报告](results/conv-native-final/report.json)、[汇总](results/conv-native-final/SUMMARY.md)。当前版本另外回归了10个逐元素模型，结果位于 [pointwise-conv-final](results/pointwise-conv-final/report.json)。

首轮成功验证保留在conv-native-verified和pointwise-after-conv；随后收紧i1/i32整数表达式规则并补充测试，再运行上述最终验证。源码快照和二进制SHA256分别保留，避免混用版本。单元测试首次失败是新增负例引用了错误SSA名称，未实际修改循环初值；修正测试构造后通过，失败日志另行保留。

这批是**独立卷积模型**验证，尚未将C++编译的卷积连成完整ResNet18，也未进行板端验证。
