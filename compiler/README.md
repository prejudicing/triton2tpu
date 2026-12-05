# Triton2TPU 原生编译器

当前开发版本0.2.0rc1，最新范围见[支持清单](../docs/SUPPORT.md)与[轴归约升级](../docs/AXIS_REDUCTIONS.md)。既有1035项原生检查通过；以下按原阶段保留，不作为当前能力上限。

2026-12-04：[P2 逐元素扩展](../docs/POINTWISE_EXTENDED.md) 支持 FP32 标量常量、多输入以及 rank1/rank2/rank4；当前273项原生检查和45个新端到端用例通过。标量 BF16 LUT 精度与 Top FP32 正确性分开记录。以下保留各阶段历史说明，最新范围以上述文档为准。

2026-12-04：[P1 逐元素 DAG 升级](../docs/POINTWISE_DAG.md) 已支持 Add/Sub/Mul/ReLU 多步组合、分支和同值复用。当前原生回归共 222 项通过，16 个新模型的 Top/Tpu/CModel 受控精确比较通过。

这是正式 C++/MLIR 编译器工程的入口。原生Pass已支持逐元素、[Conv与CI循环归约](CONV.md)、[Pool/FC/连续View](HEAD_AND_VIEWS.md)，构造Top IR，再交给官方TPU-MLIR后端生成CV181X BF16 `.cvimodel`。

**当前已完成受限ResNet18的C++原生图串联和CModel验证。** 新入口 [triton2tpu-compile](MODEL_COMPILER.md) 重新验证48个TTIR、处理逻辑shape/权重命名并组装单一Top模块；受控模型与三张真实权重图片均通过，旧03/04原型和基准保留。

新增[用户 Triton 源码入口](SOURCE_ENTRY.md)：提交 JIT 函数与启动/形状/指针角色描述，无需选择算子或手写 graph，由 C++ 自动提出候选并做语义证明，再生成 `.cvimodel`。8 个源码端到端案例和 4 个拒绝案例已验证；当前仍是明确支持的语言子集。

## 源码组织

```text
compiler/
├── CMakeLists.txt
├── include/triton2tpu/
│   ├── IR/Dialects.td          # 受限 TTIR/Top 文本接口的 Dialect 定义
│   ├── IR/Ops.td               # TableGen 操作定义
│   ├── IR/Dialects.h           # 类型与操作声明
│   ├── Analysis/ConvAnalysis.h # 原生卷积分析接口
│   └── Conversion/Passes.h     # Pass 注册入口
├── lib/
│   ├── IR/Dialects.cpp         # 原生解析、打印和类型验证
│   ├── Analysis/ConvAnalysis.cpp # 全lane地址/Mask、CI归约证明
│   ├── Analysis/IntegerProgram.cpp # Conv/Pool共用的整数DAG求值器
│   ├── Analysis/PoolAnalysis.cpp # 池化归约、窗口、mask与缩放证明
│   └── Conversion/            # 逐元素/Conv的RewritePattern与Pass
├── tools/triton2tpu-opt.cpp    # mlir-opt 风格命令行工具
├── tools/triton2tpu-compile.cpp # 模型包原生编译入口
├── lib/Compiler/ModelCompiler.cpp # 逐层原生Pass、SSA串联、常量命名
├── test/                      # 真实 TTIR fixture、来源哈希、语义回归
├── scripts/validate_pointwise.py # 五种模式的官方后端/CModel 验证驱动
├── scripts/validate_add.py      # 原 Add 验证命令的兼容入口
├── scripts/validate_conv.py     # 23个独立卷积模型的端到端验证
├── scripts/validate_head.py     # 8个Pool/FC/连续View模型验证
├── scripts/validate_model.py    # 完整受控/真实权重ResNet18验证
├── scripts/official_backend.py  # 两种驱动共用的官方后端命令
├── build/                     # 本地构建，忽略
└── results/                   # 本地实验，忽略
```

核心转换在 [TTIRToTop.cpp](lib/Conversion/TTIRToTop.cpp)，不调用原 `adapter.py`，不经过 `graph.json`，也不调用 Python `build_top`。Python 驱动只负责启动进程、传递部署契约和比较数值。

卷积使用独立的 `--convert-ttir-conv-to-top` Pass；具体契约、算法和命令见 [CONV.md](CONV.md)。它注册标准SCF Dialect并分析实际循环，不将循环文本改名为Conv。

## 构建和使用

本机已具备 LLVM/MLIR 20.1.2、GCC 13、CMake 和 Ninja。构建只使用系统 C++ 开发库，不改动两个 uv 环境，不混合链接 wheel 中的 MLIR 库。

从项目根目录执行：

```bash
cmake -S compiler -B compiler/build -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=Release
cmake --build compiler/build -j 3
ctest --test-dir compiler/build --output-on-failure
```

直接转换真实导出的 TTIR：

```bash
compiler/build/triton2tpu-opt \
  compiler/test/Inputs/add-1025.ttir \
  --convert-ttir-to-top='num-elements=1025 grid=5 block=256 disjoint-io=true' \
  --mlir-print-debuginfo -o /tmp/add.top.mlir
```

N/grid/block 和存储不别名约定属于启动/部署契约，不能仅凭 TTIR 函数签名自动得到。首版接口固定三个 FP32 指针 X/Y/Z，输入输出均连续，逻辑张量为 `[1,1,1,N]`；`disjoint-io=true` 是调用者保证，不是编译器能够证明的运行时事实。

部署到 TPU-MLIR 时保留 `--mlir-print-debuginfo`：官方工具使用 Location 名称绑定输入输出。当前 Pass 的名称为 X、Y、result；独立 ReLU 不使用的 Y 会被消除。旧 Add 实验中的输出名 sum 保留在原产物中，当前统一为 result。

ReLU 与 Add→ReLU 还需传入 `finite-values=true`：调用者保证被 ReLU 消费的数值有限。该契约用于限定 NaN 语义，不产生运行时检查；本阶段不承诺特殊值与正负零的位级等价。例如：

```bash
compiler/build/triton2tpu-opt \
  compiler/test/Inputs/add_relu-1025.ttir \
  --convert-ttir-to-top='num-elements=1025 grid=5 block=256 disjoint-io=true finite-values=true' \
  --mlir-print-debuginfo -o /tmp/add-relu.top.mlir
```

运行后端及 CModel（输出使用新目录）：

```bash
bash 01-environment-validation/scripts/cmodel.sh python \
  compiler/scripts/validate_pointwise.py \
  --output compiler/results/my-pointwise-native
```

默认验证五种模式、两种长度，共10例；`--ops sub relu` 可选择部分模式。`validate_add.py` 仍默认仅运行两个 Add 案例，使用同一个验证实现。

也可安装三个工具：`cmake --install compiler/build --prefix /desired/prefix`。完整模型命令与输入协议见 [MODEL_COMPILER.md](MODEL_COMPILER.md)。

## Pass 做了什么

`--convert-ttir-to-top` 是 `OperationPass<ModuleOp>`，内部使用 `OpRewritePattern<ttir::FuncOp>`。对整个 Kernel 做恢复，因为输入是一段索引、访存和算术程序，不是一个可直接改名的张量操作。

分析采用关于 `program_id` 和 lane 的整数仿射表达式，覆盖整个启动范围，而非抽查少量索引。当前规则要求：

1. 真实有效地址为 `program_id * block + lane`，Mask 为该地址 `< N`。
2. load 从 X/Y 按统一地址和 Mask 读取；已加载值及中间值可复用。
3. 计算由下表操作构成连通的 SSA 表达式 DAG，所有保留算术均贡献到输出，且不使用 fast-math。
4. 一次 store 将该结果按同一地址和 Mask 写入 Z。
5. 启动参数完整覆盖输出，索引计算不会溢出受支持的 i32 范围。

| TTIR 计算 | Top 操作 |
| --- | --- |
| `arith.addf` | `top.Add` |
| `arith.subf` | `top.Sub`，保留左右操作数顺序，`is_reverse=false` |
| `arith.mulf` | `top.Mul` |
| `arith.maxnumf(x,0)` / `arith.maximumf(x,0)` | 有限值契约下的 `top.Relu`，零可在任一侧 |
| `addf` 的结果连接 `maxnumf` / `maximumf` | `top.Add → top.Relu` |

通过分析后，Pattern 直接根据 SSA 数据关系构造 `func.func @main`、Top 输入及计算操作和返回。函数名、SSA 名称不参与识别，尤其不能把 Sub 的操作数排序。独立 ReLU 或 x*x 等表达式不需要第二个实际输入；现在支持由这些操作构成的多层组合，仍不支持任意标量常量和广播。

原生 Pass 保留 Add→ReLU 两个操作，官方 Top 优化随后可融合为 `top.Add {do_relu=true}`；没有绕过 TTIR 中的连接关系直接按模式标签构造融合算子。后续 CV181X BF16 lowering 是单独的目标精度阶段；当前精确数值案例使用可由 BF16 精确表示的小整数，不能泛化为任意 FP32 位级等价。

错误索引、错误 Mask、不贡献到输出的额外算术和未支持操作会报告诊断并使 Pass 失败；不回退到 Python 转换器。

## 两端 Dialect 的工程边界

这是**本项目维护的受限 TTIR/Top 文本接口定义**，不是完整上游 Triton Dialect 或完整 TPU-MLIR Top Dialect 的 C++ SDK。支持的 `tt.*` 操作、`!tt.ptr` 和 `top.*` 操作均在本进程注册；没有通过 `allowUnregisteredDialects` 绕过操作注册。

输入 fixture 来自当前 Triton 3.9.0 实际导出，未修改；来源和 SHA256 在 [provenance.json](test/Inputs/provenance.json)。输出通过独立进程交给官方 `tpuc-opt` 解析、验证、优化、lowering、codegen 和运行，官方目标端是另一个必要的验证边界。

这使本机 MLIR 20 原生 Pass 可先独立构建，并避免假定两种 wheel 中的原生库具有同一个 C++ ABI。后续若需要直接链接完整上游 Dialect，必须先统一并固定 LLVM/MLIR、Triton 和 TPU-MLIR 的源码构建版本；当前不宣称已完成这一工作。

工程组织采用 MLIR 的 [Dialect 工程结构](https://mlir.llvm.org/docs/Tutorials/CreatingADialect/) 和 [Pass 基础设施](https://mlir.llvm.org/docs/PassManagement/)。

## 已验证的结果

- 以下为迁移阶段历史记录；当前222项检查，最新结果见上述P1说明。原131项检查（逐元素42、Conv47、Pool/FC/View26、模型图16）通过；完整ResNet18结果见 [原生模型记录](MODEL_COMPILER.md)。以下保留此前迁移阶段的结果入口。

- CTest 通过，包含39项检查：五种模式的真实 N=256/1025、SSA 重命名、Sub 操作数顺序、ReLU 零阈值、最大值语义、文本往返，以及错误地址/Mask/输入/算术/启动参数、断开组合连接等拒绝案例。包括原 Python 阶段的全部5个真实语义负例。
- [pointwise-native-verified/report.json](results/pointwise-native-verified/report.json)：10例均经 C++ Pass→官方 Top 优化→BF16 lowering→后端 codegen→CModel；[结果摘要](results/pointwise-native-verified/SUMMARY.md)。
- 10例 Top、Tpu 参考和实际 CModel 输出都与独立 NumPy 计算精确一致，也与保存的真实 Triton GPU 输出精确一致，最大绝对误差0。
- 原 [add-native-verified/report.json](results/add-native-verified/report.json) 保留第一阶段的两个 Add 验证结果及当时源码。
- `add-native-first/` 保留测试驱动第一次因 Tpu 参考多返回 `sum_f32` 中间值而失败的记录；修正为读取最终逻辑输出 `sum`，没有改变转换规则或比较容差。

当前未重新导出 GPU Kernel，复用已保存的真实导出和 GPU 结果；未运行板端。

## 后续迁移顺序

| 顺序 | 工作 | 验收 |
| --- | --- | --- |
| 1，已完成 | CMake/TableGen、原生解析、Add Pass、CLI、回归、CModel | 两个 Add 案例精确闭环 |
| 2，已完成 | 迁移 Sub/Mul/ReLU/Add→ReLU | 10例CModel精确通过，39项语义检查通过 |
| 3，已完成 | 独立Conv分析与重写，迁移静态展开/CI归约 | 23例CModel精确通过，含全部11种规格；47项Conv检查 |
| 4，已完成 | Pool、常量FC、显式连续View | 8个独立模型CModel精确通过；26项新检查 |
| 5，已完成首批验证 | 原生图串联、逻辑shape与权重命名、ResNet18 | 受控严格对照及3张真实图片逐层对照；尚未重跑全量数据集 |
| 6 | 工具链版本整合、发布和板端 | 明确兼容范围，独立安装复现，实机验证 |

规则迁移时继续保留语义分析和目标精度的分层验证，不把 Python 版本已通过的 ResNet18 结果当成 C++ 版本已经通过。
