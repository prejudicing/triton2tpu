# Triton2TPU 开发阶段与转换清单

最新：[静态轴/非连续归约升级](../docs/AXIS_REDUCTIONS.md)。1035项原生/13组，152个新GPU/CModel配置及144个旧配置通过，最终二进制296例产物复核一致。低方差Norm仍有两例2.43%目标精度超限，详见专题。

上一轮：[等价写法升级](../docs/EQUIVALENT_FORMS.md)，711项原生/12组，41个新配置及114个旧配置回归通过。空间几何发现已不依赖constexpr参数名。

更早的组合扩展验收见[组合/Batch MatMul/Attention/Conv-Pool升级](../docs/ADVANCED_COMPOSITION.md)：580项原生检查、60个新配置和138个旧配置回归通过。下文早期基线保留为历史，不作为当前未支持项清单。

更新时间：2026-12-05。当前新增计算与实际验收见[张量/精度升级](../docs/TENSOR_UPGRADES.md)、[条件选择](../docs/SELECT.md)和[P3/P4](../docs/STRUCTURED_P3_P4.md)。以下2026-12-01基线叙述保留作为历史，当前支持范围以转换清单及专题说明为准。

2026-12-03 入口进展：[ResNet18 示例](../examples/pytorch_resnet18/README.md) 已支持在一个目录中用 `compile.py` 串起权重准备、真实导出、C++ 编译与 CModel 验证，产物全部集中保存；本例模型仍显式提供拓扑，不表示 P6 的通用图捕获已完成。原 198 项检查和语言支持范围不因封装入口而增加。

项目目标：用户编写受支持的 Triton 函数，提供必要的输入形状、类型和专门化参数，即可自动生成 CV181X BF16 `.cvimodel`，并通过 CModel 数值验证。逐步扩大这一语言子集，而不要求用户只能套用仓库里的固定 kernel 模板。

“任意 Triton 代码都能生成 `.cvimodel`”是长期愿景，不能仅靠把全部 Top operation 补齐来保证。任意指针访问、跨 program 原子操作、数据相关循环等语义，可能无法通过当前目标和 Top 路线表达；必须明确编译支持范围和拒绝原因。

## 阅读入口

| 文档 | 用途 |
| --- | --- |
| [CONVERSION_MATRIX.md](CONVERSION_MATRIX.md) | 当前支持哪些计算、支持哪种写法、对应源码、限制与验证证据 |
| [P3/P4](../docs/STRUCTURED_P3_P4.md) | 新增行归约/数学/Softmax/Norm、分块MatMul与目标限制、复现命令 |
| [ROADMAP.md](ROADMAP.md) | 后续开发优先级、任务编号、依赖和验收条件 |
| [现有源码入口](../compiler/SOURCE_ENTRY.md) | 当前怎样把用户 Triton 函数编译成 `.cvimodel` |
| [现有模型编译器](../compiler/MODEL_COMPILER.md) | 怎样把已提供拓扑的多个 kernel 连接成完整模型 |

早期的 [ResNet18 支持盘点](../03-ttir-to-cmodel/RESNET18_SUPPORT.md) 是模型驱动的历史清单；本目录作为下一阶段面向用户自写 Triton 程序的统一开发入口。正式实现仍放在 `compiler/`，不在本目录复制编译代码或历史产物。

## 当前已经做到什么

```text
用户 @triton.jit 函数 + invocation.json
        ↓ Python 驱动：导入、constexpr 专门化、真实 TTIR 导出
C++ KernelCompiler：按指针角色/shape 提出候选
        ↓ 原生 Pass 检查索引、Mask、SSA 与归约语义
       Top IR
        ↓ 官方 TPU-MLIR：优化、lowering、内存分配、codegen
     .cvimodel
        ↓ 可选：官方参考执行与 CModel 验证
```

| 能力 | 当前状态 |
| --- | --- |
| 单个用户函数源码编译 | 已实现显式 CLI，无需指定 Add/Conv 等类别或手写图 |
| 计算恢复 | 已实现受限 Add/Sub/Mul/ReLU/Add→ReLU、Conv、MaxPool、GlobalAvgPool、常量 FC |
| 宿主连续 Flatten | 已实现显式 view 转换，不属于 TTIR kernel 自动识别 |
| 模型串联 | 已实现已提供图/绑定的模型包编译；不是自动捕获任意 Python 程序 |
| Python/C++ 分工 | Python 驱动；C++ 分析、转换和模型 SSA 串联；进程边界调用官方后端 |
| 官方目标后端 | 复用 TPU-MLIR 1.30.2，目标 CV181X BF16 |
| 源码端到端证据 | 8 个案例生成模型，fresh GPU、CPU/NumPy、Top、Tpu、CModel 受控数值精确一致；4 个真实源码反例正确拒绝 |
| 语义回归证据 | 已记录 198 项检查通过：42 逐元素 + 47 Conv + 26 head/view + 16 模型 + 67 源码入口 |
| 完整模型证据 | 原生 C++ ResNet18 的受控及预训练两种配置、各 deploy/checkpoints，共 4 个模型；预训练验证为 3 张图片 |
| 尚未完成 | 通用表达式/广播/归约/MatMul、任意控制流、自动模型捕获、透明 JIT/Runtime、板端验证 |

本地证据：[源码报告](../compiler/results/source-entry-final/report.json)、[源码阶段 CTest 日志](../compiler/results/source-entry-final/ctest.log)、[原生 ResNet18 报告](../compiler/results/resnet18-native-final/report.json)。`results/` 属于本地忽略产物；分享源码时应同时分享对应的复现命令，而不能假设接收者已有这些文件。

受控数据精确一致不代表任意 FP32 数据在 BF16 上位级相等。旧 Python 原型的 ImageNetV2 10,000 张评测也不能作为新 C++ 源码入口已通过全量评测的证据。

## 下一步先做什么

建议从 [ROADMAP.md 的 P0/P1](ROADMAP.md#p0冻结支持边界和测试入口) 开始：

1. 固定语言/内存/精度契约，建立可追踪的支持项与拒绝诊断。
2. 支持普通一维、二维静态 Tensor 接口，明确目标侧 ABI。
3. 把固定 Add→ReLU 模式扩展为可组合的逐元素 SSA 表达式，先验证 `a*b+c`、`(a-b)*c`、常量参与等情况。
4. 再扩大广播、布局、归约和 `tl.dot` 支持；每项先确认固定目标能 lowering 和执行。

透明的 `python xx.py → 自动编译 → TPU 执行` 可以作为单独的接口阶段推进。它改善使用体验，但不会自动扩大 kernel 的可编译范围。

## 当前复现入口

从项目根目录执行；输出必须使用新目录。

```bash
# 已有转换的语义回归
ctest --test-dir compiler/build --output-on-failure

# 已有用户源码示例，只编译
uv run --locked python compiler/scripts/compile_triton.py \
  compiler/examples/user_kernels.py \
  --function residual_activation \
  --invocation compiler/examples/add_relu.json \
  --output compiler/results/my-source-stage-check

# 已有 8 个源码案例及 4 个拒绝案例的完整验证
uv run --locked python compiler/scripts/validate_source.py \
  --output compiler/results/my-source-stage-validation
```

## 通用模型前端开发

2026-12-04 开始在 `dev/generic-model-export` 从调用规格生成图和契约，保留原生 Pass 负责 TTIR 语义恢复。接口和可复现命令见 [通用导出接口](../docs/GENERIC_EXPORT.md)。该阶段不等同于任意 Python 模型或透明 JIT 支持。

## P2 逐元素接口升级

FP32标量常量、多输入、rank1/rank2/rank4及CVI ABI已实现，说明见[P2](../docs/POINTWISE_EXTENDED.md)。273项原生检查通过；新模型的Top FP32正确性与官方BF16 LUT误差分开报告，不能套用P1的逐位一致结论。
