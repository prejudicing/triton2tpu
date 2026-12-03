# Triton2TPU 项目计划

2026-12-03 发布候选阶段：初始化 Git、建立 main 基线和 release/0.1 分支；0.1.0rc1 提供可安装 CLI/API wheel、Ubuntu24.04 x86_64 原生包及源码包。两个独立锁定环境在 /tmp 解压/安装，源码和发行原生工具分别通过198项检查，单kernel/显式模型包/三图ResNet18均完成CModel验证；修复虚拟环境解释器符号链接被解析成基础Python的问题。此为同机独立环境RC验收，不等于新系统/板端/生产业务验收。见 [release/ACCEPTANCE.md](release/ACCEPTANCE.md)。


2026-12-03 新增 [ResNet18 统一示例编译入口](examples/pytorch_resnet18/README.md)：在示例目录运行 `uv run --locked python compile.py triton_model.py --run`，从本地原始 checkpoint/图片重新生成折叠权重、48 份真实 TTIR、候选图/契约，调用 C++ 串联及官方后端，所有产物保存在 `results/resnet18/`。移除学习模型对旧 Python adapter 的依赖；三图 GPU/CPU 12 检查点及 Top/Tpu/CModel 验证通过，模型 23,840,792 字节，GPU 49 节点与旧 Triton、CModel logits 与既有原生结果逐位一致。是该模型的统一显式导出/编译流程，不是任意 Python 模型自动捕获；未新增算子或板端/全量评测。

2026-12-01 统一开发清单：当前能力以 [work_stage/CONVERSION_MATRIX.md](work_stage/CONVERSION_MATRIX.md) 为入口；后续按 [work_stage/ROADMAP.md](work_stage/ROADMAP.md) 扩大用户自写 Triton 的语义覆盖。优先明确契约、普通 rank 接口、可组合逐元素表达式，再扩展广播、布局、归约和矩阵乘法；模型捕获与透明 JIT/Runtime 单独推进。该文档更新不代表新增转换或重新运行实验，以下历史记录按当时阶段保留。

最新源码入口目标：用户提交 `@triton.jit` 函数、静态形状和启动/指针角色描述，由原生 C++ 自动识别已有计算模式并编译到 `.cvimodel`。已实现 `triton2tpu-kernel` 与源码 CLI，8 个完整源码案例通过 fresh GPU/CPU/Top/Tpu/CModel，4 个真实源码反例被拒绝；新增 67 项入口检查，总计 198 项通过。当前仅支持明确静态子集，不承诺任意 Triton 或多 kernel Python 程序自动捕获。用法与后续范围见 [源码入口](compiler/SOURCE_ENTRY.md)。


面向 Milk-V Duo S（SG2000）的受限 Triton 算子编译适配与验证。

2026-11-30 研发方向更新：用户明确要求正式C++/MLIR Pass工程。已建立 [compiler/](compiler/README.md)：LLVM/MLIR20.1.2、CMake/TableGen、注册的受限TTIR/Top文本接口、原生CLI和Add转换Pass。17项语义检查通过，N=256/1025真实TTIR经原生Pass及官方后端生成cvimodel，Top/Tpu/CModel与保存的GPU和NumPy精确一致。此后以compiler/作为正式源码入口，03/04保留原型与基准；后续依次迁移逐元素其余规则、Conv、Pool/FC/View及ResNet18图串联。完整上游Dialect源码/LLVM版本整合仍待实施，当前不是直接链接两个wheel的C++ SDK。

原生迁移第二步已完成：Sub/Mul/ReLU/Add→ReLU已加入C++ Pass，连同Add共10个真实TTIR案例（各N=256/1025）通过Top/Tpu/CModel与NumPy、保存GPU的精确对照，结果compiler/results/pointwise-native-verified/。39项语义检查通过，包括原先5个真实负例；ReLU要求显式finite-values契约，不添加运行时检查。当前保留受限五种模式，未支持任意逐元素图；下一项迁移Conv与CI循环归约。

原生迁移第三步已完成：[Conv与CI归约](compiler/CONV.md) 已实现独立C++分析/重写Pass。6个基础、5个CI循环、11种ResNet18卷积规格及1个无bias案例共23个模型经官方后端/CModel精确通过，最新结果compiler/results/conv-native-final/；10个逐元素最终回归在pointwise-conv-final/。原生检查共86项（逐元素39、Conv47）。Conv按全部输出lane核对地址基值、CI系数、mask、bias和循环carry，不枚举CI；W/B需显式constant-weights冻结契约。目前仍是独立算子模型，后续迁移Pool/FC/View，再做C++原生模型串联。

原生迁移第四步已完成：[Pool/FC/连续View](compiler/HEAD_AND_VIEWS.md) 已实现三个C++ Pass。Pool与Conv共用抽出的IntegerProgram整数DAG；FC复用H=W=1点积证明，C++生成Weight→Permute→MatMul并由官方优化折叠常量转置；View消费显式tensor.collapse_shape，不伪装成TTIR。8个小/真实规格独立模型全部通过Top/Tpu/CModel与CPU、保留GPU的精确对照，结果head-native-first/；同一二进制回归23Conv和10逐元素（conv-after-head/、pointwise-after-head/）。原生检查112项(39+47+26)通过。尚未原生串联完整分类头或ResNet18；下一步为图、逻辑shape及权重命名管理。

原生迁移第五步已完成首批模型验证：[triton2tpu-compile](compiler/MODEL_COMPILER.md) 在C++中读取图/绑定契约、重新解析48个真实TTIR并调用原生Pass，管理42个常量和1个显式View，组装单一Top模块。逐元素增加经元素数验证的logical-shape支持，图标签/shape/绑定不符等16项图级检查拒绝。最终compiler/results/resnet18-native-final/包含受控及官方预训练两种权重的deploy/12-checkpoints四个完整模型；受控严格相等，3张真实图通过原有BF16规则且39组CModel输出与旧Python路线逐位一致，deploy/debug logits一致。131项原生检查通过。修复Conv DenseMap扩容引用失效（ASan复现UAF，修复后两例检查通过）；目标NPZ改为stored归档并逐数组验证字节不变。首次失败和中间成功记录保留；未重跑10k准确率或板端，后续推进大数据集、版本整合和发布。

计划周期：12 周。状态：受限逐元素 TTIR→Top Adapter 已实现，并通过 Add/Sub/Mul/ReLU/Add→ReLU 在 N=256、1025 下的 CV181X BF16 编译与 CModel 端到端验证。保留五个语义拒绝案例和 SSA 识别正例；板端执行尚未验证。最新结果见 [第三阶段](03-ttir-to-cmodel/README.md)。早期环境证据见 [Triton 基线](01-environment-validation/results/README.md) 和 [CModel 基线](01-environment-validation/results/cmodel-environment/README.md)。其余内容为后续研发计划。

模型驱动验证：已扩展固定 3×3/s1/p1 卷积的 TTIR 乘加与寻址分析，并组成两层卷积残差块；8×8、7×7 的完整 cvimodel 已由 CModel 执行，五个检查点精确匹配。配置和限制见 [简化残差网络记录](03-ttir-to-cmodel/RESIDUAL.md)。该结果使用受控小整数与稀疏 ±1 权重，不代表标准 ResNet、训练权重精度或实机部署已完成。

后续标准 ResNet18 的需求与目标支持已完成 [清单盘点](03-ttir-to-cmodel/RESNET18_SUPPORT.md)：固定 batch1、224×224、BN 折叠、BF16；通过 meta 推导得到 20 个卷积、11 种配置，并核对固定 CV18xx 后端源码。现已补齐 Cin/Cout、stride、输出 shape、bias 和受限 CI 循环归约，全部 11 种卷积规格已独立通过 CModel，见 [卷积扩展](03-ttir-to-cmodel/CONV.md)。现已进一步补齐 [Pool/FC/View、完整分类头及 stem/投影块](03-ttir-to-cmodel/HEAD_AND_BLOCKS.md)：9 个头部模型和 6 个块模型通过 CModel。现已将完整八个 BasicBlock 与分类头 [串成单一 cvimodel](03-ttir-to-cmodel/RESNET18.md)，部署及 12 检查点模型在受控权重下与 GPU/CPU/独立 TorchVision/CModel 精确一致。真实权重、BN 折叠与分类精度仍待验收。

真实权重阶段已建立 [第四阶段 PyTorch 基准](04-resnet18-validation/README.md)：官方 ResNet18 IMAGENET1K_V1、三张真实示例图片、固定预处理和实际源码快照；原始 BN/FP32 CPU 推理完成，每张保存 logits 及 12 检查点。按用户后续顺序先实现了 [真实权重 Triton 与 BN 折叠](04-resnet18-validation/TRITON.md)：49 节点 GPU/CPU 对照通过，Top-5 与原始模型一致，48 个真实 TTIR 及图/FP32 权重已导出。后续已完成 [官方 ONNX 与 TTIR 两条 CModel 路线](04-resnet18-validation/CMODEL.md)，四个 BF16 完整模型在三图片的 Top/目标/跨路线比较通过预设规则。两路线 logits 相对 L2 差异0.318%～0.384%，Top-1一致；尚非ImageNet验证集精度或板端验收。

扩大评测准备：已下载 [ImageNetV2 MatchedFrequency](04-resnet18-validation/DATASET.md) 全量10,000张带标签图片和1,000张平衡子集，完成上游SHA256及类别分布核对。下一步才运行三路线批量推理，统计真实标签Top-1/Top-5、两CModel预测一致率与数值误差。

后续进展：全量10,000张三路线推理已完成；[精度归因](04-resnet18-validation/PRECISION_ANALYSIS.md) 确认BN折叠计算顺序使69个卷积BF16权重不同，统一参数后111张控制样本全部与TTIR输出逐位一致。评测已固定同分按类别编号升序，使用原始logits重统计得到PyTorch/ONNX/TTIR Top-1=57.28%/57.28%/57.21%，Top-5=79.89%/79.83%/79.83%；旧实验保持原样。尚未统一正式参数导出策略或完成板端测试。

补充验证：已完成 [Add 四路线观察实验](02-four-routes/README.md)，包括 Eager、torch.compile、真实 PyTorch TorchScript 导入 TPU-MLIR/CModel，以及手写 Triton GPU。该实验用于理解各阶段产物，不替代本项目的 TTIR→Top 语义适配。

## 1. 项目目标

开发一个受限的 Triton Kernel 编译适配层，将经过语义检查的计算转换为 TPU-MLIR Top IR，复用 CV181X 后端生成 `.cvimodel`，通过兼容的 CModel 或 Duo S 实机验证结果。

核心问题是：如何将 Triton 的程序实例、指针访问、Mask 和块级计算，恢复成 TPU-MLIR 能处理的张量计算，并保持支持范围内的语义。

项目不重新实现 SG2000 底层 Codegen，也不承诺支持任意 Triton Kernel。第一版是独立的编译适配原型，不等同于完整的 Triton Native Backend。

建议独立研发仓库名为 `triton2tpu`。目前本目录包含计划、协作约定、Add 导出脚本与基线产物，尚未初始化 Git；不改动已经完成的 Lab0～Lab6。

## 2. 硬件与现有基础

目标板卡为 Milk-V Duo S，SoC 为 SG2000。Milk-V 官方模型部署教程要求 Duo S 使用 `--chip cv181x`，产物为 `.cvimodel`。不能直接照搬 BM1684X/BM1688 的目标配置、模型格式与运行库。

现有学习项目提供以下基础：

| 已有经验 | 新项目中继续深入 |
| --- | --- |
| TableGen、Dialect、Operation、Verifier | 理解 Triton 与 Top/Tpu 的操作及约束 |
| Pattern、Conversion、Pass Pipeline | 实现受限语义转换、诊断与验证 |
| Matmul 分块、内存规划、伪指令生成 | 理解设备约束及 CV181X 后端的实际处理 |
| FP32/INT8、模拟执行、数值对照 | 分离转换错误、量化误差和设备执行差异 |
| CMake、CTest、lit、FileCheck | 建立分层回归与可复现工程 |

已有 Lab6 是单次 ATen Matmul 到自定义后端的教学前端，不能直接替代本项目的 TTIR 分析和 CV181X 接入。

## 3. 支持范围

| 内容 | 第一版安排 |
| --- | --- |
| 真实 Triton TTIR 获取与分析 | 必须实现，固定生成版本与专门化参数 |
| 静态、连续输入的 Vector Add | 必须完成的首个闭环 |
| ReLU 或 Add→ReLU | Add 稳定后的第二个目标 |
| 规则尾部 Mask | 在明确证明覆盖与边界语义后支持 |
| 明确的类型、形状、输入输出契约 | 必须实现 |
| Top IR 构造、CV181X 编译集成 | 必须实现并验证 |
| CModel 或实机执行 | 端到端目标的必要验收项 |
| 基础 MatMul 子集 | 探索目标，不作为第一版硬性承诺 |
| 固定小卷积与残差块 | 已验证 2 通道 3×3/s1/p1、batch1、8×8/7×7 的受控数据案例；后续扩展依据实测 |
| 编译优化 | 有实际问题和测量证据后开展 |
| 任意指针访问、原子操作、复杂控制流 | 第一版拒绝 |
| 动态形状、多维复杂启动网格 | 第一版不支持 |
| 自研 SG2000 ISA Codegen、完整运行时 | 不纳入范围 |
| 无实机时的延迟、吞吐或功耗结论 | 不作承诺 |

即使 Top IR 可以表达某个操作，也必须进一步确认固定版本的 CV181X 后端能编译并执行所需形状与精度。

## 4. 成功标准

| 层级 | 必须提供的证据 |
| --- | --- |
| 语义适配原型 | 从真实 TTIR 出发生成通过验证的 Top IR；支持和拒绝案例均有测试；高层计算与参考一致 |
| 端到端编译与执行 | 生成 CV181X `.cvimodel`，由兼容 CModel 或实机执行，保存真实输出并通过对照 |
| 优化实验 | 对同一输入及环境保存优化前后产物与指标，正确性回归通过 |

只有模型级参考解释器验证时，成果仍属于高层语义验证，不能替代设备模型执行。SDK 构建成功、`.cvimodel` 生成成功，也分别不等于执行成功。

## 5. 编译与执行架构

```mermaid
flowchart TD
  A[Triton Python Kernel 与专门化参数] --> B[真实 TTIR]
  A --> C[启动网格与形状等接口契约]
  B --> D[受限语义分析]
  C --> D
  D --> E[结构化张量计算描述]
  E --> F[TPU-MLIR Top IR]
  F --> G[Top-to-Tpu 与 CV181X 后端]
  G --> H[cvimodel]
  H --> I[CModel 或 Duo S Runtime]
  J[相同的实际输入与参数] --> I
  J --> K[独立参考执行]
  I --> L[结果比较与报告]
  K --> L
```

结构化张量描述是候选的进程间接口，用于隔离上游版本；是否采用、具体格式如何，由可行性实验决定。

当前原型已采用 `graph.json`：记录 SSA 恢复的操作、Tensor 形状、权重引用、连接与输出，并由独立 TPU-MLIR 进程构造 Top。该接口仍是实验格式。

### 5.1 工程边界

优先通过文件与进程边界解耦 Triton 和 TPU-MLIR，分别固定环境与 Commit，保留现有 MLIR 20 安装。

进程隔离可以避免部分库链接和 ABI 冲突，但不会自动解决 IR 解析与语义兼容。必须明确：

- TTIR 在哪个版本的环境中解析，使用哪些方言定义与接口。
- 谁负责检查指针类型、SSA 连接、Mask 和访问范围。
- Top IR 如何构造，如何满足目标版本的模型属性、类型及输入输出要求。
- 中间接口保存哪些语义，如何保证没有丢失必要信息。

首版可以使用受限模式识别，但不能只靠操作名字或几条正则表达式判断 Kernel 等价性。

### 5.2 Kernel 输入契约

TTIR 文件之外，应显式保存以下信息，而不是假定全部存在于 IR 中：

```text
kernel.ttir
kernel.json
    grid
    参数名称、类型、输入输出角色
    逻辑 Tensor 形状和布局
    constexpr 与专门化参数
    输入输出别名约束
    数值精度与参考比较规则
```

首版约定连续输入、独立输出、不允许不明确的别名和跨程序写冲突。

## 6. 核心语义示例

```python
@triton.jit
def add_kernel(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(X + idx, mask, 0)
    y = tl.load(Y + idx, mask, 0)
    tl.store(Z + idx, x + y, mask)
```

该片段用于说明目标模式；实际导出脚本还需提供 import、签名、目标及专门化配置，并按固定 Triton 版本验证。

Adapter 需要确认有效元素满足 `Z[i] = X[i] + Y[i]`，其中 `0 <= i < N`：

| Triton 信息 | 需要分析的内容 |
| --- | --- |
| program_id 与 grid | 所有实例的覆盖范围，不能漏写或重复写有效输出 |
| arange 与指针偏移 | 下标是否为支持的规则连续访问 |
| load 与 Mask | 有效读范围，失效 lane 的值是否可能影响有效输出 |
| add/max 等计算 | SSA 数据依赖、数据类型和数值语义 |
| store 与 Mask | 输出位置、完整覆盖、别名和写入冲突 |

例如 `N=1025、BLOCK=256` 时，可以采用 5 个程序实例；最后一块只有一个有效元素。必须结合实际 grid 检查语义，不能看到 `idx < N` 就直接删除所有 Mask。

恢复为完整张量运算后，TPU-MLIR 将按自己的规则组织设备计算。该设计不保证保留 Triton 原本的分块和调度性能策略。

## 7. 前置可行性检查

| 门槛 | 要实际验证的内容 | 未通过时的处理 |
| --- | --- | --- |
| G1 Triton 前端 | 固定版本能导出真实 TTIR，并保存签名、grid 与专门化参数 | 明确依赖与导出入口，不依靠虚构 IR 代替 |
| G2 目标编译 | 已知支持的最小模型能生成 CV181X cvimodel | 固定官方兼容版本，先排除环境问题 |
| G3 执行 | CModel 或实机能加载自己生成的模型并产生输出 | 记录阻碍；暂时缩小为编译/高层语义验证 |
| G4 IR 接入 | 分析真实 TTIR，并构造目标版本认可的 Top IR | 验证解析环境与结构化接口，必要时缩小子集 |
| G5 支持范围 | 确认 Add/ReLU 的形状、精度和目标限制 | 使用实际可执行案例调整范围 |

第二周结束前，优先拿到两端独立的最小证据，不要求此时已经接通 Adapter。

## 8. 十二周研发安排

| 阶段 | 时间 | 工作 | 交付与验收 |
| --- | --- | --- | --- |
| 立项与两端可行性 | 第 1～2 周 | 固定环境，导出 Add TTIR，独立编译并执行最小 CV181X 模型 | 版本清单、输入输出、日志、可行性结论 |
| 语义与接口设计 | 第 3～4 周 | 定义输入契约、索引/Mask 分析、类型与 Top IR 构造方案 | 支持子集、拒绝诊断、TTIR/Top 对照案例 |
| Add Adapter | 第 5～6 周 | 实现受限 Add 的分析和转换，接通目标编译 | 命令行入口、正反例、实际编译产物 |
| 组合与边界 | 第 7～8 周 | 支持 ReLU 或 Add→ReLU，完善尾部 Mask；评估 MatMul | 至少一个可靠的端到端算子，最小失败案例 |
| 优化与分析 | 第 9～10 周 | 针对实际冗余或映射问题改进，必要时继续补正确性 | 前后对照、回归及指标；无收益也记录真实结论 |
| 工程交付 | 第 11～12 周 | 自动回归、复现说明、板端演示（设备可用时）、技术总结 | 可运行仓库、支持边界、原始结果与演示 |

十二周是计划估计，进度以门槛验证结果为准。若前两周无法确认目标编译与执行路径，先明确阻碍并缩小目标，避免长期搁置语义开发。

## 9. 正确性与优化验证

### 9.1 分层正确性

1. 比较原 Kernel 的独立参考计算与 Adapter 输出的高层计算，排查语义转换错误。
2. 使用同一输入比较高层计算与 CV181X 执行结果，分析目标精度、量化与后端行为。
3. 有板卡后，进一步核对兼容软件模型与真实设备结果。

FP32 参考通过不意味着 BF16/INT8 设备路径自动通过。记录转换、舍入、量化与反量化规则，并分别设置有依据的容差。

### 9.2 测试矩阵

| 类别 | 示例 | 验证目标 |
| --- | --- | --- |
| 基础功能 | Add、ReLU、Add→ReLU | 计算结果与 SSA 数据关系 |
| 边界形状 | N=1、256、1024、1025 | 小输入、整块、尾部 Mask |
| 输入数据 | 零、正负数、受支持范围内的边界值 | 激活、舍入和数值行为 |
| 非法语义 | 非连续指针、别名、写冲突、不支持的控制流 | 明确拒绝，不静默改错 |
| 启动契约 | 有效范围未完整覆盖、grid 与约定不符 | 检查缺失语义与不满足约束的输入 |
| 目标编译与执行 | 固定目标、精度与输入 | 产物可执行，实际输出可复现 |
| 优化回归 | 同一案例优化前后 | 语义保持及真实指标变化 |

### 9.3 优化原则与指标

先观察实际 IR 与执行结果，再决定是否增加 Canonicalization、布局或形状映射优化。不能为了展示优化而人为插入无用操作，也不能把高层 Op 数减少直接等同于硬件加速。

可记录编译时间、Op 数、中间 Tensor、模型大小与转换成功率。设备命令和访存统计依赖工具可用性；真实延迟、吞吐和功耗需要相应硬件测量。

每次实验保留上游 Commit、工具/Runtime 版本、完整命令、输入、形状、精度、各阶段 IR、输出和诊断。

## 10. 风险与备选路线

| 风险 | 应对 |
| --- | --- |
| 工具链、模型格式与板端 Runtime 不兼容 | 建立已知可执行基线，固定完整版本组合 |
| CModel 依赖不可获取或不能执行 | 采用实机；否则明确降级为编译与高层语义验证 |
| 两套 LLVM/MLIR 版本不兼容 | 进程隔离，并明确每一侧的 IR 解析方案 |
| 指针语义无法可靠恢复为 Tensor 图 | 缩小可证明子集，对其余输入明确拒绝 |
| MatMul 的索引、累加和精度过于复杂 | 延后，先保证 Add/ReLU 闭环 |
| 优化没有实际收益 | 如实记录，优先保证适配可靠性和测试质量 |

备选 A：转向现有 TPU-MLIR CV181X 算子转换、优化或测试贡献。备选 B：保留 TTIR→Top 的语义适配原型，将设备执行列为未完成部分。调整目标时同步修改验收与成果表述。

## 11. 当前目录组织与后续工程

```text
triton2tpu/
├── README.md
├── pyproject.toml / uv.lock      # 共用 GPU 环境入口
├── 01-environment-validation/
│   ├── README.md
│   ├── environments/cmodel/     # 独立 Python 3.10 uv 配置
│   ├── scripts/                 # 环境安装、导出和两端最小验证
│   └── results/                 # 初始基线与诊断
├── 02-four-routes/
│   ├── README.md
│   ├── examples/                # 最小 Add 模型
│   ├── scripts/                 # 四路线统一入口与 worker
│   └── results/                 # 各阶段中间产物与数值结果
├── 03-ttir-to-cmodel/
│   ├── kernels.py              # 常见逐元素 Kernel
│   ├── adapter.py              # SSA 与静态索引映射 → Tensor 图
│   ├── tpu_backend.py          # Top 构造、Codegen 与 CModel
│   ├── run.py                  # 最小闭环入口
│   ├── check_semantics.py      # 真实 TTIR 正反例
│   ├── conv_adapter.py         # 固定卷积语义分析
│   ├── run_residual.py         # 简化残差块整模型验证
│   └── results/                # 输入、IR、输出和报告
├── agent.md
└── triton2tpu.md
```

项目已整理为四个阶段；前三阶段受控转换已验证，第四阶段真实权重 PyTorch FP32 基准已建立，后续依据实际需求扩展算子、语义子集及测试。第三阶段逐元素仍按具体静态 grid 分析；卷积新增受限 CI 循环的仿射证明，并按 program 分批完整核对输出索引；当前数值验收使用 BF16 可精确表示的小整数。共享的 `.venv/`、`.venv-cmodel/` 与 `.tools/` 保留在根目录且不提交。第三方完整源码、工具链、模型权重和大型二进制不直接提交进自研代码仓库。旧实验报告及源码快照保留执行时的路径，当前复现入口以阶段 README 为准。

## 12. 第一周执行清单

- [ ] 确认可用板卡、主机环境和每天可投入时间。
- [ ] 固定 Triton、TPU-MLIR、CModel/SDK/Runtime 的候选版本组合。
- [x] 跑通一个使用官方工具链的目标侧 Add 基线，保存可重放的输入输出（手写 Top，CV181X BF16，CModel 通过）。
- [x] 导出最简单 Add 的真实 TTIR，保存 grid 和专门化配置（N=1、256、1024、1025，BLOCK=256，CUDA 基线精确比较通过）。
- [x] 对照一个合法 Top IR，确认模型接口与必要属性（两输入 Add，形状 `[1,1,1,256]`）。
- [x] 尝试编译并执行最小 CV181X 模型，分别记录编译与执行结果（Codegen 和 CModel 均通过，保留首次版本参数错误）。
- [ ] 整理未解决问题，决定下一阶段的最小支持子集。

仅勾选已有实验记录支持的任务。用户暂无目标硬件；WSL RTX 3060 与已有 Triton 环境已确认，每天可投入时间尚未确认。

## 13. 官方资料

- [Milk-V Duo 系列规格](https://milkv.io/docs/duo/overview)
- [Milk-V 模型转换与部署示例](https://milkv.io/docs/duo/application-development/tpu/tpu-squeezenet)
- [Triton 源码](https://github.com/triton-lang/triton)
- [Triton 编译工具入口](https://github.com/triton-lang/triton/blob/main/python/triton/tools/compile.py)
- [TPU-MLIR 源码](https://github.com/sophgo/tpu-mlir)
- [TPU-MLIR 目标支持矩阵](https://github.com/sophgo/tpu-mlir/blob/master/regression/chip.py)
- [TDL SDK 构建说明](https://github.com/sophgo/tdl_sdk/blob/master/docs/getting_started/build.md)

链接指向会变化的上游分支，仅用于查找资料；实际实验必须记录固定版本与 Commit。

最新批量任务：已启动 [ImageNetV2平衡1,000张三路线测试](04-resnet18-validation/BATCH_TEST.md)，三路线均已完成：PyTorch Top1/Top5为57.3%/78.2%，ONNX CModel为57.2%/78.2%，TTIR CModel为57.2%/78.3%；两个CModel的Top1一致率99.8%，平均跨路线相对L2为0.3707%，全部数值规则通过。已保存真实标签准确率、配对预测及误差分布。当前10,000张全量未运行。

全量评测已按用户要求启动：ImageNetV2全部10,000张，结果在第四阶段 results/imagenetv2-full/，原1,000张结果不覆盖。当前任务异步准备FP32基准并继续两CModel路径，最终准确率及差异待全量完成后报告。

2026-11-30 全量评测完成：ImageNetV2 10,000张的PyTorch/ONNX CModel/TTIR CModel Top1分别为57.28%/57.24%/57.18%，后两者Top5同为79.82%；两CModel预测Top1一致99.12%，全部数值规则通过。详见 [全量结果](04-resnet18-validation/results/imagenetv2-full/SUMMARY.md)。
