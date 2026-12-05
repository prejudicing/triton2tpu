# 当前转换能力清单

当前最新：[静态轴/非连续归约升级](../docs/AXIS_REDUCTIONS.md)，rank2/rank3全静态轴、同kernel stride/offset/transpose、where/cast/affine Norm组合。1035项原生/13组、152个新GPU/CModel配置和144个旧配置通过；最终二进制296例Top及proof一致。另保留两个低方差Norm的2.43%精度超限探针，不计为通过。以下711等计数为历史阶段。

上一轮：[EQUIVALENT_FORMS](../docs/EQUIVALENT_FORMS.md)。C++直接从TTIR地址/mask/权重槽位恢复Conv/Pool几何，不再使用constexpr命名提示或旧参数枚举；增加整型位逻辑、可证明仿射整除、显式loaded-tile转置与正静态步长循环。711项原生/12组、41个新GPU/CModel配置及60+54旧配置回归通过，14组等价Top/CModel结果一致。以下580等为历史阶段。

最新交付：[ADVANCED_COMPOSITION](../docs/ADVANCED_COMPOSITION.md) 完成 rank2/rank3 归约/广播/where/cast 组合、仿射 LayerNorm/RMSNorm、rank2～4 Batch MatMul（batch广播/转置）、四 kernel Attention、Conv batch/group/dilation/非方核及固定窗口 AvgPool/源低精度扩展。580项原生/11组、60个新GPU/CModel配置、138个旧CModel配置回归与额外均匀概率补测通过。此前的477/519等计数为历史阶段。

核对日期：2026-12-05。以当前正式 C++ 工程为准；状态不包含计划中的功能。下一步见 [ROADMAP.md](ROADMAP.md)。

2026-12-03 入口补充：[ResNet18 的统一源码编译入口](../examples/pytorch_resnet18/README.md) 已完成本例的自动准备/导出/调用串联，编译包和目标中间产物集中到同一输出目录。模型连接仍来自显式 topology/export 接口，未扩展为任意宿主代码捕获；下列计算支持范围保持不变。

2026-12-05 [P3/P4](../docs/STRUCTURED_P3_P4.md)：静态行归约/数学/Softmax/无 affine Norm、二维分块 IEEE FP32 MatMul 和运行时/冻结 bias/ReLU 已接入纯编译入口。352项原生检查/8组、54例 Top/TPU/CModel 与9组输入复验通过；旧条目按各分析器范围解读，一般 where、其他源 dtype、batch MatMul 仍未支持。

2026-12-05 条件选择增量：[SELECT](../docs/SELECT.md)扩展两个既有Pass、共用SSA分析。当前477项原生检查/9组通过，54个新部署配置、两个一般where拒绝通过，旧54配置回归通过；与P3/P4首轮计数区分。

2026-12-05 张量升级：[TENSOR_UPGRADES](../docs/TENSOR_UPGRADES.md)接通静态广播/转置/非负stride/rank3、多维逐元素tile、一般比较/where/布尔结果，以及FP16/BF16源类型和cast/FP32 accumulator。一般比较和低精度需显式BF16策略，目标不提供精确IEEE FP16语义。新增40项原生检查，当前519项/10组；30个新CModel配置、同源GPU30例和旧选择54例通过。详细范围与精度探针见专题；前两段计数为历史阶段。

## 1. 怎样理解“支持”

必须分开看四个层次：

1. **能解析**：已注册某种 TTIR/arith/scf 操作，能读取其文本。
2. **能恢复语义**：分析器能证明某段访存/计算对应某个张量操作。
3. **能编译目标**：官方后端实际把生成的 Top lowering 并 codegen 成 `.cvimodel`。
4. **能正确执行**：实际 CModel 输出通过预先规定的数值规则。

仅增加一个 ODS operation、能解析 `arith.divf`，或生成合法 Top，都不等于新增了一项完整编译能力。例如 Pool 内部的“求和后除以面积”已支持，但通用逐元素除法尚未支持。

下文的“源码入口”指 [compile_triton.py](../compiler/scripts/compile_triton.py) → [KernelCompiler.cpp](../compiler/lib/Compiler/KernelCompiler.cpp)；“原生 Pass”指 `triton2tpu-opt` 的直接转换接口。二者能力边界并不完全相同。

## 2. 计算恢复清单

| 编号 | 计算语义 | 当前 Top 结果 | 已支持的写法/条件 | 源码入口 | 实现与证据 |
| --- | --- | --- | --- | --- | --- |
| C01 | Add | `top.Add` | 输入或中间结果，同值可复用；同 shape、相同扁平地址和 Mask，无 fast-math | 已支持 | `TTIRToTop.cpp`；逐元素两种长度，源码组合例 |
| C02 | Sub | `top.Sub` | 同上；保持左右操作数顺序，不将减法视作可交换 | 已支持 | 同上；源码 `difference` 输出指针在前 |
| C03 | Mul | `top.Mul` | 同上；P2另支持有限编译期标量常量乘法 | 已支持 | 同上；两个长度的原生端到端证据 |
| C04 | ReLU | `top.Relu` | `maxnumf/maximumf(x,0)`，零可在任一侧；显式有限值契约 | 已支持，包括真实两指针函数 | 同上；源码 `activation` |
| C05 | Add→ReLU | `top.Add` → `top.Relu` | 必须是连通的 Add 结果送入零阈值 ReLU；官方优化可再融合 | 已支持 | 同上；源码 `residual_activation` |
| C06 | Conv2D | `top.Conv` + 常量 W/[B] | batch1、NCHW/OIHW、FP32、group1/dilation1；KH/KW 各取 1/3/7，SH/SW 各取 1/2；静态展开或受限 CI 循环 | 已支持较窄自动候选，见下节 | `ConvAnalysis.cpp`、`TTIRConvToTop.cpp`；23 个独立模型、完整 ResNet18 |
| C07 | MaxPool | `top.MaxPool` | 静态窗口展开、负无穷 padding、完整窗口/Mask；已有 k3/s2/p1 验证 | 自动候选为 k3/s2/p1 | `PoolAnalysis.cpp`、`HeadToTop.cpp`；小规格、真实规格及源码例 |
| C08 | GlobalAvgPool | `top.AvgPool` | 全空间求和后除以面积或乘其倒数，零 padding 值，无空间 padding，输出 1×1 | 已支持 | 同上；小规格、真实规格及源码例 |
| C09 | 带 bias 的常量 FC | `top.Weight` → `top.Permute` → `top.MatMul` | X `[1,K]`、OI 常量 W `[N,K]`、B `[N]`；K 循环点积，不是通用 MatMul | 已支持 | `HeadToTop.cpp`，复用 Conv 点积证明；K16/N5、K512/N1000及源码例 |
| C10 | 连续 Flatten | `top.Reshape` | 显式 `tensor.collapse_shape`，4D→2D，组 `[[0],[1,2,3]]`，保持 batch，需连续性保证 | 不作为 TTIR kernel 自动识别 | `HeadToTop.cpp`；小规格、真实规格及模型包 |
| C11 | 静态行 Sum/Max | `top.Reduce` | FP32 `[R,C]→[R,1]`，真实 reduce region、身份值、mask 与轴证明 | 已支持 | `RowToTop.cpp`；P3/P4报告 |
| C12 | 行数学/除法 | Exp/Log/Sqrt/Pow/Abs、Div及算术 | 单行lane程序；归约结果 `[R,1]` 广播，常量冻结；rsqrt发射Pow | 已支持 | 同上 |
| C13 | Softmax/Norm | 归约与算术组合 SSA 图 | 静态最后一维；LayerNorm/RMSNorm无可学习affine参数 | 已支持 | 同上；不同列长/尾块 |
| C14 | 数据 select 惯用式 | Relu/Abs/LeakyRelu/Max/Min/MaxConst/MinConst | 有序大小比较与分支SSA证明；条件反转、常量阈值、嵌套clip、算术DAG和归约组合；不支持一般where/布尔输出 | 部分支持 | 共享`SelectAnalysis.cpp`；逐元素/多输入行Pass；见SELECT |
| C15 | 分块二维 MatMul | MatMul，[Copy→Add]，Relu | `[M,K]×[K,N]`，真实dot/K-loop；运行时或冻结KN右矩阵，bias/ReLU | 已支持此子集 | `MatMulToTop.cpp`；BM/BK16/32、多tile、M/N/K尾块 |
| C16 | 静态广播与布局 | Reshape/Permute/Tile/Slice/Copy | rank1～4静态仿射映射、非负stride/offset；非单位最内维stride限rank≤3；连续新输出 | 已支持限定范围 | `TensorToTop.cpp`；完整program/lane覆盖证明，10个布局配置 |
| C17 | 一般比较与选择 | Sub/Copy/Relu/Abs/CompareConst/算术mask | 有限值，六类比较、AND/OR/XOR、一般where、bool输出；显式bf16策略 | 已支持限定范围 | 同上；global codegen，无GenericCpu，近值分支可能随BF16改变 |
| C18 | 源dtype与cast | typed TTIR、Copy、MatMul | FP16/BF16/bool源指针及FP32 accumulator；源cast按BF16目标精度映射，FP32 transport | 已支持BF16部署策略 | `TensorToTop.cpp`/`MatMulToTop.cpp`；不承诺IEEE FP16或精确源舍入 |
| C19 | 静态轴归约组合与仿射Norm | Reduce/数学/比较mask/Copy/Permute/Tile/算术 | rank2/rank3任一静态轴；非负stride/offset/转置、gamma/beta广播、有限where及cast后归约 | 已支持限定范围 | `TensorToTop.cpp`/`TensorReduction.inc`；每组完整位于一个program，见[轴归约](../docs/AXIS_REDUCTIONS.md) |
| C20 | Batch MatMul | Permute/Reshape/Tile/Copy/MatMul | rank2～4、前导batch广播、左右转置、3D grid、K-loop/尾块；FP32 accumulator | 已支持限定范围 | `MatMulToTop.cpp`逐batch/地址完整证明；FP16/BF16需bf16策略 |
| C21 | 小型Attention模型 | 两次MatMul及缩放/加mask/Softmax | 静态Q/K/V与有限加性key mask[N]，返回输出及概率 | 端到端通过 | `advanced.py`，4真实kernel；不是完整Transformer或动态稀疏attention |
| C22 | Conv参数/类型扩展 | Conv | 静态batch、非方核、独立stride/四边pads/dilation、group/depthwise、冻结W/B；三种源浮点类型 | 已支持限定范围 | `ConvAnalysis.cpp`；由SpatialDiscovery恢复几何并完整证明 |
| C23 | 固定窗口Pool扩展 | MaxPool/AvgPool | 静态batch、非方窗口/stride/四边pads；三种源浮点类型；AvgPool计入padding、ceil=false | 已支持限定范围 | `PoolAnalysis.cpp`；不含排除padding的除数/ceil/dilation |
| C24 | 等价空间/矩阵写法 | 规范化Conv/Pool/MatMul | 地址拆分/移位/比较逻辑、CI/K静态正步长、窗口次序、loaded tile的trans/reshape；名字无关几何恢复 | 已支持公布子集 | SpatialDiscovery/IntegerProgram与原有证明；不是任意控制流或accumulator布局 |

C11～C14 的直接 Pass 为 `--convert-ttir-rows-to-top`；C15 为 `--convert-ttir-matmul-to-top`。支持范围、目标合法化、复现命令见 [P3/P4](../docs/STRUCTURED_P3_P4.md)。

C01～C05 的直接 Pass 为 `--convert-ttir-to-top`；C06 为 `--convert-ttir-conv-to-top`；C07/C08 为 `--convert-ttir-pool-to-top`；C09 为 `--convert-ttir-linear-to-top`；C10 为 `--convert-contiguous-view-to-top`。

对应源码：

- [逐元素转换](../compiler/lib/Conversion/TTIRToTop.cpp)
- [Conv 分析](../compiler/lib/Analysis/ConvAnalysis.cpp)、[Conv 转换](../compiler/lib/Conversion/TTIRConvToTop.cpp)
- [Pool 分析](../compiler/lib/Analysis/PoolAnalysis.cpp)、[Pool/FC/View 转换](../compiler/lib/Conversion/HeadToTop.cpp)

C01～C24 是文档追踪编号，便于规划和测试关联，不是编译器中已有的错误码。

## 3. 现有源码入口的共同限制

| 项目 | 当前要求 |
| --- | --- |
| 输入程序 | 单个真实 `@triton.jit` 函数，专门化后为一个 TTIR 函数；不是整个 Python 程序自动捕获 |
| 编译信息 | 单kernel AOT显式 invocation；通用模型前端从符号调用自动生成 invocation/graph/绑定 |
| 参数 | 源指针 FP32/FP16/BF16/bool（后3类需bf16策略），模型传输FP32；非指针参数通过 specialization 固定；解析 constexpr 默认值；不支持通用运行时标量参数 |
| 输入输出数量 | 逐元素允许多个同 shape 输入；行程序可有多个同shape输入；MatMul有A/B及可选bias；单kernel一个输出，最多一份冻结weight/bias |
| 形状 | 正的静态形状，元素数和分析中的索引受 i32 范围限制；没有动态 shape 编译 |
| 逐元素接口 | rank1～4；新Pass增加静态广播/转置/非负stride；FP16/BF16源需bf16策略；编译期有限标量；模型输出ABI末尾补1至四维 |
| 启动方式 | 旧逐元素/Conv/Pool/行分析为单轴；新布局逐元素支持多轴静态grid；新MatMul二维grid、program_id(0/1)、静态K循环；均证明输出覆盖 |
| 内存 | 显式 disjoint；连续或可证明的静态非负stride/offset；不支持原地写、部分输出写、任意 scatter/gather 或跨 program 冲突 |
| 数值 | 不支持任意 fast-math；ReLU/Pool 需要有限值约定；FP32 输入/计算语义与 BF16 目标误差分开验证 |
| Conv 自动候选 | 从TTIR的地址、mask和weight槽位恢复stride/pads/dilation及shape约束的group；不依赖constexpr名字；所有候选完整证明。不可观察参数可规范化为等价值 |
| Pool 自动候选 | 从完整窗口读取及mask恢复KH/KW/stride/pads，支持固定窗口Max/Avg，不依赖constexpr名字；完整证明 |
| 权重 | Conv/旧FC权重冻结；新二维MatMul分别支持运行时B/bias和冻结W/bias；P3可由C++生成常量Weight |
| 源码导出 | 固定 Triton 3.9.0，显式 CUDA sm86、关闭 FP fusion，从 `triton.compile` 的产物取 TTIR；当前会走 NVIDIA 编译链，不是独立的仅 TTIR 前端 |
| C++ IR 接口 | 本项目注册的受限 tt/top schema + 标准 MLIR dialect；不是完整上游 Triton/Top C++ SDK |
| 目标 | 固定官方 TPU-MLIR 1.30.2、CV181X BF16；没有证明其它芯片/类型自动适用 |

Conv 原生 Pass 可接收独立 SH/SW、显式四边 pads、dilation与group；源码入口现从真实TTIR发现候选。应分别记录“分析器接受的合同范围”“源码入口能自动发现的范围”和“已有实际目标验证的配置”，不能混用。

源码入口已经规范指针 ABI，因此输出不必放最后，参数不必命名为 X/Y/Z；独立 ReLU 两指针及多输入逐元素由P2变长ABI直接处理。角色归一化不等于支持任意参数数量、任意别名或任意计算图。

## 4. TTIR 与辅助操作清单

[Ops.td](../compiler/include/triton2tpu/IR/Ops.td) 中当前注册 16 个 `tt.*` 操作：

| 操作 | 当前用途/边界 |
| --- | --- |
| `tt.func`、`tt.return` | 受限入口函数及返回；设备函数调用不由此自动获得支持 |
| `tt.get_program_id` | 旧分析器/行程序axis0；MatMul轴0/1/2（batch） |
| `tt.make_range` | 一维 lane 范围，要求与 block 对应 |
| `tt.splat` | 标量/指针扩展为分析支持的 lane 张量 |
| `tt.addptr` | 标量或向量指针地址；必须进一步证明符合计算模式 |
| `tt.load`、`tt.store` | 受限Mask/padding；行归约输出允许已证明的标量store；不支持任意修饰/冲突 |
| `tt.reduce`、`tt.reduce.return` | 静态行sum/max，核对完整combine region |
| `tt.expand_dims`、`tt.broadcast` | 新MatMul的具体shape/索引语义，不是任意布局支持 |
| `tt.dot` | FP32或显式bf16策略下的FP16/BF16输入；必须FP32 accumulator；K carry、bias与覆盖证明 |
| `tt.trans`、`tt.reshape` | 完整静态shape/元素对应证明，非动态布局 |
| `tt.bitcast` | 仅bool指针的i1/i8存储表示转换，不支持任意重解释 |

此外按分析器支持部分 `arith.constant`、整数加减乘除余/比较/Mask AND，以及浮点加减乘、最大值等。`scf.for/scf.yield` 用于当前受限 Conv/旧FC及新MatMul静态K累加；Pool 仍要求静态展开。

整数除法/余数是地址分析能力，不代表已支持逐元素整数计算；浮点除法在Pool及新行表达式中被接受，旧扁平逐元素分析器仍不支持任意 `a/b`。

上述tt操作只在明确子集中实现，不支持任意布局/归约/dot、atomic或数据相关分支/循环。今后新增操作必须同时考虑 parser/schema、分析器、转换、目标后端、测试五个环节。

## 5. Top schema 的含义

当前本项目注册：

```text
top.Input   top.Weight   top.None
top.Add     top.Sub      top.Mul       top.Relu
top.Conv    top.MaxPool  top.AvgPool
top.Permute top.MatMul   top.Reshape
```

其中 Input/Weight/None 是接口和常量辅助操作；Permute 目前用于 FC 的常量转置；Reshape 来自显式宿主 view。P2另加入AddConst/SubConst/MulConst/Copy；P3/P4实际发射Reduce/Exp/Log/Sqrt/Pow/Abs/Div。不能把schema数量解释为任意用户kernel种类数，更不能把官方 Top 的全部操作数当作目标芯片可执行能力。

FC 的常量转置由原生 Top 构造，官方优化折叠；固定后端直接 `right_transpose=true` 曾有实际数值问题，现有路径不应未经回归替换。

## 6. 模型图与运行方式

| 项目 | 当前状态 | 未覆盖部分 |
| --- | --- | --- |
| 层级串联 | C++ 读取外部 graph、bindings、真实 TTIR 并重做验证，组装单一 Top 模块 | 不会从独立 kernel 集合自动推断模型连接 |
| 权重管理 | W/B 映射全局常量名、校验 shape，官方读取 stored NPZ | 非通用在线参数更新/训练 |
| 多输出 | 模型包可以选择多个输出和检查点 | 单源码入口仍为单输出；自动捕获多返回未做 |
| 完整 ResNet18 | 48 TTIR + 1 显式 view + 42 常量，4 个原生模型已通过 | 不是任意 ResNet 实现均支持，也未对新原生路线重跑 10k |
| 显式编译 | 正式`triton2tpu compile/compile-kernel`只生成`.cvimodel`；验证用独立脚本 | 不透明拦截 `kernel[grid](...)` |
| JIT/缓存/Runtime | 使用 Triton 导出时有其原有编译机制；本项目目标模型调用链未接成透明 JIT | 项目级目标缓存、设备 Tensor、Runtime 启动、板端验证待做 |

## 7. 验证证据与已知拒绝

| 验证层 | 已有记录 | 范围 |
| --- | --- | --- |
| 直接转换 | [逐元素](../compiler/results/pointwise-native-verified/report.json) 10 例、[Conv](../compiler/results/conv-native-final/report.json) 23 例、[head/view](../compiler/results/head-native-first/report.json) 8 例 | 使用受控数据，目标实际编译与 CModel 数值通过 |
| 用户源码入口 | [source-entry-final](../compiler/results/source-entry-final/report.json)：8 正例 + 4 源码反例 | 正例 fresh GPU/CPU/Top/Tpu/CModel 精确一致；反例只导出，不 GPU 执行 |
| 原生模型 | [resnet18-native-final](../compiler/results/resnet18-native-final/report.json) | 受控精确验证；预训练 3 图按已固定 BF16 规则通过 |
| 语义测试 | [测试目录](../compiler/test/)、[已保存日志](../compiler/results/source-entry-final/ctest.log) | 早期198项/5组；P3/P4为352项/8组；条件选择后477项/9组，54新端到端及旧54回归见专题报告，不把原生检查项数当作CModel模型数 |

已有负例包含错误步进 load、错误/不完整 store Mask、遗漏 grid 尾部、sin、不符合当前证明范围的归约、错误 Conv/Pool 地址和累加、错误图标签/shape/绑定等。拒绝是支持边界的一部分；新功能扩大后，需要有意识地把其中部分负例改为新的合法正例，同时保留真正错误的访存反例。

当前纯 CLI 生成成功只意味着目标 codegen 完成。完整验收还需实际执行；板端可用性最终要以真实 Runtime 和设备上的结果为准。

## 通用静态模型前端（2026-12-04）

`dev/generic-model-export` 已新增显式符号调用捕获：模型入口+TensorSpec生成真实TTIR、连接、契约和权重包，无需用户手写JSON。C++对通用kernel节点仍复用现有单算子语义恢复；未扩展本表的计算语义集合。支持静态残差、多输出、冻结参数和既有rank4→rank2连续view。接口/限制见[通用模型导出](../docs/GENERIC_EXPORT.md)。四个新模型独立CModel受控精确比较通过，原198项回归通过；不表示任意混合模型、动态形状或板端已支持。

## P1 逐元素表达式图（2026-12-04）

已扩展为 Add/Sub/Mul/ReLU 的连通 SSA DAG，支持分支汇合和共享值，仍限最多两个输入缓冲区、单目的指针、rank4 静态连续 FP32。原生222项及16个新模型的Top/Tpu/CModel受控精确比较通过，通用前端四模型回归通过。来源、命令及数值前提见[P1说明](../docs/POINTWISE_DAG.md)。未包含普通rank、标量、广播或板端升级。

## P2 逐元素接口扩展（2026-12-04）

已支持 FP32 标量 Add/Sub/Mul、方向保持、超过两个运行时输入、rank1/rank2/rank4及连续Copy。新增49项原生检查，当前总273项；45个新部署/执行用例Top FP32精确，BF16按独立规则通过，最大CModel相对L2约0.477%。说明与来源见[P2接口](../docs/POINTWISE_EXTENDED.md)。上述P1段落为历史范围；当前不再限制两输入/rank4，但广播、任意布局和动态shape仍未完成。
