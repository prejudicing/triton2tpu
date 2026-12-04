# 当前转换能力清单

核对日期：2026-12-04。以当前正式 C++ 工程为准；状态不包含计划中的功能。下一步见 [ROADMAP.md](ROADMAP.md)。

2026-12-03 入口补充：[ResNet18 的统一源码编译入口](../examples/pytorch_resnet18/README.md) 已完成本例的自动准备/导出/调用串联，编译包和目标中间产物集中到同一输出目录。模型连接仍来自显式 topology/export 接口，未扩展为任意宿主代码捕获；下列计算支持范围保持不变。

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
| C03 | Mul | `top.Mul` | 同上；支持多层组合，不包含任意标量常量乘法 | 已支持 | 同上；两个长度的原生端到端证据 |
| C04 | ReLU | `top.Relu` | `maxnumf/maximumf(x,0)`，零可在任一侧；显式有限值契约 | 已支持，包括真实两指针函数 | 同上；源码 `activation` |
| C05 | Add→ReLU | `top.Add` → `top.Relu` | 必须是连通的 Add 结果送入零阈值 ReLU；官方优化可再融合 | 已支持 | 同上；源码 `residual_activation` |
| C06 | Conv2D | `top.Conv` + 常量 W/[B] | batch1、NCHW/OIHW、FP32、group1/dilation1；KH/KW 各取 1/3/7，SH/SW 各取 1/2；静态展开或受限 CI 循环 | 已支持较窄自动候选，见下节 | `ConvAnalysis.cpp`、`TTIRConvToTop.cpp`；23 个独立模型、完整 ResNet18 |
| C07 | MaxPool | `top.MaxPool` | 静态窗口展开、负无穷 padding、完整窗口/Mask；已有 k3/s2/p1 验证 | 自动候选为 k3/s2/p1 | `PoolAnalysis.cpp`、`HeadToTop.cpp`；小规格、真实规格及源码例 |
| C08 | GlobalAvgPool | `top.AvgPool` | 全空间求和后除以面积或乘其倒数，零 padding 值，无空间 padding，输出 1×1 | 已支持 | 同上；小规格、真实规格及源码例 |
| C09 | 带 bias 的常量 FC | `top.Weight` → `top.Permute` → `top.MatMul` | X `[1,K]`、OI 常量 W `[N,K]`、B `[N]`；K 循环点积，不是通用 MatMul | 已支持 | `HeadToTop.cpp`，复用 Conv 点积证明；K16/N5、K512/N1000及源码例 |
| C10 | 连续 Flatten | `top.Reshape` | 显式 `tensor.collapse_shape`，4D→2D，组 `[[0],[1,2,3]]`，保持 batch，需连续性保证 | 不作为 TTIR kernel 自动识别 | `HeadToTop.cpp`；小规格、真实规格及模型包 |

C01～C05 的直接 Pass 为 `--convert-ttir-to-top`；C06 为 `--convert-ttir-conv-to-top`；C07/C08 为 `--convert-ttir-pool-to-top`；C09 为 `--convert-ttir-linear-to-top`；C10 为 `--convert-contiguous-view-to-top`。

对应源码：

- [逐元素转换](../compiler/lib/Conversion/TTIRToTop.cpp)
- [Conv 分析](../compiler/lib/Analysis/ConvAnalysis.cpp)、[Conv 转换](../compiler/lib/Conversion/TTIRConvToTop.cpp)
- [Pool 分析](../compiler/lib/Analysis/PoolAnalysis.cpp)、[Pool/FC/View 转换](../compiler/lib/Conversion/HeadToTop.cpp)

C01～C10 是文档追踪编号，便于规划和测试关联，不是编译器中已有的错误码。

## 3. 现有源码入口的共同限制

| 项目 | 当前要求 |
| --- | --- |
| 输入程序 | 单个真实 `@triton.jit` 函数，专门化后为一个 TTIR 函数；不是整个 Python 程序自动捕获 |
| 编译信息 | 显式 invocation：指针名字/角色/静态 shape、dtype、grid、block、别名/布局和数值域约定 |
| 参数 | 运行时仅 FP32 指针；非指针参数通过 specialization 固定；解析 constexpr 默认值；不支持通用运行时标量参数 |
| 输入输出数量 | 1～2 个普通输入、1 个输出，最多一份冻结 weight 和 bias；各计算模式另有更窄限制 |
| 形状 | 正的静态形状，元素数和分析中的索引受 i32 范围限制；没有动态 shape 编译 |
| 逐元素接口 | rank1/rank2/rank4、多个同 shape 连续 FP32 输入；编译期有限 FP32 标量常量；目标 ABI 在末尾补1至四维 |
| 启动方式 | 单轴 grid，`program_id(0)`，`arange(0,BLOCK)`；相应分析要求完整输出覆盖 |
| 内存 | 显式 disjoint、连续布局；不支持原地写、部分输出写、任意 scatter/gather 或跨 program 冲突 |
| 数值 | 不支持任意 fast-math；ReLU/Pool 需要有限值约定；FP32 输入/计算语义与 BF16 目标误差分开验证 |
| Conv 自动候选 | stride 两轴相同，取 1/2；四边 padding 相同，取 0 或 `KH/2`；仍须原生证明和输出 shape 核对；不能据此宣称所有非方核组合均已验收 |
| Pool 自动候选 | k3/s2/p1 或全局窗口/s1/p0；不枚举任意窗口参数 |
| 权重 | Conv/FC 权重冻结在模型中；普通参数输入并不等同于已支持动态 W/B |
| 源码导出 | 固定 Triton 3.9.0，显式 CUDA sm86、关闭 FP fusion，从 `triton.compile` 的产物取 TTIR；当前会走 NVIDIA 编译链，不是独立的仅 TTIR 前端 |
| C++ IR 接口 | 本项目注册的受限 tt/top schema + 标准 MLIR dialect；不是完整上游 Triton/Top C++ SDK |
| 目标 | 固定官方 TPU-MLIR 1.30.2、CV181X BF16；没有证明其它芯片/类型自动适用 |

Conv 原生 Pass 可接收独立 SH/SW 和显式四边 pads，并按真实 TTIR 核对；这比源码入口的候选枚举宽。应分别记录“分析器接受的合同范围”“源码入口能自动发现的范围”和“已有实际目标验证的配置”，不能混用。

源码入口已经规范指针 ABI，因此输出不必放最后，参数不必命名为 X/Y/Z；独立 ReLU 两指针通过内部补充未用形参适配旧 Pass。角色归一化不等于支持任意参数数量、任意别名或任意计算图。

## 4. TTIR 与辅助操作清单

[Ops.td](../compiler/include/triton2tpu/IR/Ops.td) 中当前注册 8 个 `tt.*` 操作：

| 操作 | 当前用途/边界 |
| --- | --- |
| `tt.func`、`tt.return` | 受限入口函数及返回；设备函数调用不由此自动获得支持 |
| `tt.get_program_id` | 分析器只接受 axis0 |
| `tt.make_range` | 一维 lane 范围，要求与 block 对应 |
| `tt.splat` | 标量/指针扩展为分析支持的 lane 张量 |
| `tt.addptr` | 标量或向量指针地址；必须进一步证明符合计算模式 |
| `tt.load`、`tt.store` | 受限显式 Mask 和 padding；不支持任意访问修饰、冲突和副作用 |

此外按分析器支持部分 `arith.constant`、整数加减乘除余/比较/Mask AND，以及浮点加减乘、最大值等。`scf.for/scf.yield` 仅用于当前受限的 Conv/FC 累加模式；Pool 仍要求静态展开。

整数除法/余数是地址分析能力，不代表已支持逐元素整数计算；浮点除法在 Pool 缩放中被接受，不代表已支持任意 `a/b`。

尚未支持通用 `tt.broadcast`、`tt.expand_dims`、`tt.reduce`、`tt.dot`、atomic、数据相关分支/循环等语义。今后新增操作必须同时考虑 parser/schema、分析器、转换、目标后端、测试五个环节。

## 5. 当前 13 个 Top schema 的含义

当前本项目注册：

```text
top.Input   top.Weight   top.None
top.Add     top.Sub      top.Mul       top.Relu
top.Conv    top.MaxPool  top.AvgPool
top.Permute top.MatMul   top.Reshape
```

其中 Input/Weight/None 是接口和常量辅助操作；Permute 目前用于 FC 的常量转置；Reshape 来自显式宿主 view。不能把“13 个 schema”解释为“已支持 13 类任意用户 kernel”，更不能把官方 Top 的全部操作数当作目标芯片可执行能力。

FC 的常量转置由原生 Top 构造，官方优化折叠；固定后端直接 `right_transpose=true` 曾有实际数值问题，现有路径不应未经回归替换。

## 6. 模型图与运行方式

| 项目 | 当前状态 | 未覆盖部分 |
| --- | --- | --- |
| 层级串联 | C++ 读取外部 graph、bindings、真实 TTIR 并重做验证，组装单一 Top 模块 | 不会从独立 kernel 集合自动推断模型连接 |
| 权重管理 | W/B 映射全局常量名、校验 shape，官方读取 stored NPZ | 非通用在线参数更新/训练 |
| 多输出 | 模型包可以选择多个输出和检查点 | 单源码入口仍为单输出；自动捕获多返回未做 |
| 完整 ResNet18 | 48 TTIR + 1 显式 view + 42 常量，4 个原生模型已通过 | 不是任意 ResNet 实现均支持，也未对新原生路线重跑 10k |
| 显式编译 | `compile_triton.py` 生成 `.cvimodel`，`--run` 可验证 | 不透明拦截 `kernel[grid](...)` |
| JIT/缓存/Runtime | 使用 Triton 导出时有其原有编译机制；本项目目标模型调用链未接成透明 JIT | 项目级目标缓存、设备 Tensor、Runtime 启动、板端验证待做 |

## 7. 验证证据与已知拒绝

| 验证层 | 已有记录 | 范围 |
| --- | --- | --- |
| 直接转换 | [逐元素](../compiler/results/pointwise-native-verified/report.json) 10 例、[Conv](../compiler/results/conv-native-final/report.json) 23 例、[head/view](../compiler/results/head-native-first/report.json) 8 例 | 使用受控数据，目标实际编译与 CModel 数值通过 |
| 用户源码入口 | [source-entry-final](../compiler/results/source-entry-final/report.json)：8 正例 + 4 源码反例 | 正例 fresh GPU/CPU/Top/Tpu/CModel 精确一致；反例只导出，不 GPU 执行 |
| 原生模型 | [resnet18-native-final](../compiler/results/resnet18-native-final/report.json) | 受控精确验证；预训练 3 图按已固定 BF16 规则通过 |
| 语义测试 | [测试目录](../compiler/test/)、[已保存日志](../compiler/results/source-entry-final/ctest.log) | 198 项检查属于 5 个 CTest suite；不是 198 个 CModel 模型 |

已有负例包含错误步进 load、错误/不完整 store Mask、遗漏 grid 尾部、sin、不支持归约、错误 Conv/Pool 地址和累加、错误图标签/shape/绑定等。拒绝是支持边界的一部分；新功能扩大后，需要有意识地把其中部分负例改为新的合法正例，同时保留真正错误的访存反例。

当前纯 CLI 生成成功只意味着目标 codegen 完成。完整验收还需实际执行；板端可用性最终要以真实 Runtime 和设备上的结果为准。

## 通用静态模型前端（2026-12-04）

`dev/generic-model-export` 已新增显式符号调用捕获：模型入口+TensorSpec生成真实TTIR、连接、契约和权重包，无需用户手写JSON。C++对通用kernel节点仍复用现有单算子语义恢复；未扩展本表的计算语义集合。支持静态残差、多输出、冻结参数和既有rank4→rank2连续view。接口/限制见[通用模型导出](../docs/GENERIC_EXPORT.md)。四个新模型独立CModel受控精确比较通过，原198项回归通过；不表示任意混合模型、动态形状或板端已支持。

## P1 逐元素表达式图（2026-12-04）

已扩展为 Add/Sub/Mul/ReLU 的连通 SSA DAG，支持分支汇合和共享值，仍限最多两个输入缓冲区、单目的指针、rank4 静态连续 FP32。原生222项及16个新模型的Top/Tpu/CModel受控精确比较通过，通用前端四模型回归通过。来源、命令及数值前提见[P1说明](../docs/POINTWISE_DAG.md)。未包含普通rank、标量、广播或板端升级。

## P2 逐元素接口扩展（2026-12-04）

已支持 FP32 标量 Add/Sub/Mul、方向保持、超过两个运行时输入、rank1/rank2/rank4及连续Copy。新增49项原生检查，当前总273项；45个新部署/执行用例Top FP32精确，BF16按独立规则通过，最大CModel相对L2约0.477%。说明与来源见[P2接口](../docs/POINTWISE_EXTENDED.md)。上述P1段落为历史范围；当前不再限制两输入/rank4，但广播、任意布局和动态shape仍未完成。
