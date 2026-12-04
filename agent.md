# Triton2TPU 协作约定

本文件供后续协作时显式阅读，约定项目范围、工作方式与证据要求。项目计划见 [triton2tpu.md](triton2tpu.md)。

## 项目上下文

- 2026-12-04 用户授权发送SDK到板子：使用milkv.txt连接root@192.168.42.1，/mnt剩余约508444KB、目标原不存在，确认/lib/ld-musl-riscv64v0p7_xthead.so.1存在；通过scp -O传9,996,088字节tar.gz至/mnt/tpu后校验archive SHA256并解压到/mnt/tpu/tpu-sdk-sg200x。281原文件SHA256/符号链接/执行位逐个验证通过，远端压缩包已移除，未覆盖/mnt/system/lib。板时钟未设置导致tar未来时间警告，内容校验通过，未改板时钟。source SDK环境后model_runner可启动并输出Cvitek Runtime (1.4.0)t4.1.0-23-gb920beb@20230910及Usage；该版不接受--help，参数解析退出251，不是加载库失败。尚未加载或执行cvimodel。output/board-sdk-deploy/report.json记录（忽略目录），第三方README更新实际状态；milkv.txt仍未跟踪，不提交密码。

- 2026-12-04 用户明确要求完全纳入父Git、删除子仓库.git：已将 https://github.com/milkv-duo/tpu-sdk-sg200x.git 固定6fa0d80a635db13b6b9dc061d68b8da0593b79f3的全部281文件/符号链接导入third_party/tpu-sdk-sg200x，总原始34712048字节；UPSTREAM.json记录URL/tree/commit/mode/blob SHA1及SHA256，删除内层.git，无gitlink/submodule。原文件、符号链接、执行权限保留。实际是SDK发布物（头文件、预编译库、runner、样例/资源），无独立C/C++实现文件，也无独立LICENSE/COPYING；原头文件版权许可保留，不声明重新授权。bin/model_runner为riscv64 double-float、musl解释器/lib/ld-musl-riscv64v0p7_xthead.so.1，依赖libcvikernel/libcviruntime/libcnpy等。说明third_party/README.md。只导入和静态验证，未推送、未往板端部署/执行，未变编译器/精度路径；milkv.txt未加入父Git。

- 2026-12-04 完成对话P2（不是旧路线的广播阶段）：逐元素支持有限FP32编译期标量Add/Sub/Mul，Top标量schema/注册、常量位值及SubConst方向保持；ABI由固定X/Y/Z扩展为多个输入+最后输出，运行时内部名X/Y/X2/X3，取消单输入dummyY；rank1/2/4逻辑shape保持，独立verify按真实返回名严格核对CVI末尾补1物理形状。纯load/store发射top.Copy平铺shape/stride，避免官方空子网崩溃。PointwiseExtendedInputs由通用前端真实导出14份，49项新原生检查（42三rank正例+7负例），总7组273项通过；旧P1 scalar负例显式升级为正例，不改原来源记录。pointwise-extended-final-blocks/report.json passed：42通用模型+3单kernel AOT，共45用例，含BLOCK256/N256/1025与额外BLOCK64/N97/grid2；所有Top FP32与NumPy精确，纯张量/恒等/Copy受控目标精确。固定官方CV18xx MulConst/SubConst走LutBF16，初始first的CModel/TPU严格比较不成立；采用项目原有relativeL2<=.02/cos>=.999分开验收，实测CModel-vs-FP32最大.0047691794、TPU-vs-FP32 .0035515173、CModel-vs-TPU .0031756455，未宣称标量BF16位级相等。verified在新copy路径遇官方空子网失败，改用真实Copy后final/final-blocks通过；p2-target-probe等手写Top探针仅为目标能力实验，不当作TTIR来源。pointwise-dag-after-p2的16旧模型和generic-after-p2四模型及拒绝检查均passed。p2-cli-three-inputs纯编译成功。全程无GPU执行，未修改用户.local安装、未跑完整ResNet18/10k/板端。当前不含广播、非连续布局、rank3/0/>4、归约、通用除法、运行时标量。用法/精度边界docs/POINTWISE_EXTENDED.md。

- 2026-12-04 在 dev/generic-model-export 完成对话P1（两输入逐元素DAG）：TTIRToTop.cpp允许Add/Sub/Mul/ReLU消费已有张量表达式，允许重复使用输入/中间SSA值；从最终store反向验证所有保留算术均在输出DAG，拒绝无关计算；按源拓扑顺序构造Top，不重排减法或结合律，中间loc唯一expr_i。仍保持rank4连续FP32、最多两个输入、单store、统一mask/地址、i32范围、无fastmath及ReLU有限值契约（包括中间值）。新增examples/generic_model/pointwise_dag.py及真实导出脚本，PointwiseDAGInputs含16正例+4源码负例、来源哈希/参数/预期SSA边；24项新CTest核对边与名称等，原两条旧拒绝（重复操作数、Sub-ReLU）改为正例；首轮原生回归的旧Y位置断言失败是因无用Top.Input被DCE，修正为实际SSA复用断言后全部通过。当前6组CTest共222项。compiler/results/pointwise-dag-first/report.json passed：8表达式×N256/1025共16模型，Top/Tpu/CModel对受控小整数NumPy48次精确比较误差0，重新导出TTIR与fixture哈希一致。examples/verify.py新增独立保存Top/Tpu逻辑输出；generic-after-p1四模型+负例回归passed，含FC二维ABI。全程CUDA_VISIBLE_DEVICES为空，编译API未加入执行/验证。P1使用说明docs/POINTWISE_DAG.md，原路线S1-1 rank、超过两输入及S1-3标量/广播仍未完成，未跑10k或板端。

- 2026-12-04 从 main 建立 dev/generic-model-export，保留01～04及原生测试，接入 release/0.1 的最新纯编译包。新增 frontend.py：TensorSpec、符号缓冲、kernel包装、参数冻结、连续flatten及export_model，从调用生成真实TTIR/契约/图；不运行GPU或参考计算，不按Python函数名分类。新增 compile_source()/compile 命令，无需手写invocation；ModelCompiler.cpp对op=kernel节点调用原生compileKernel，再根据证明后的参数绑定串联，旧候选模式保留。根uv项目恢复打包、GPU依赖放dev组，CPU开发包用独立.venv-cmodel editable安装，未覆盖用户.local发布安装。compiler/results/generic-frontend-final/report.json passed：Add/ReLU、残差多输出、不同shape、Conv/MaxPool/AvgPool/Flatten/FC+4常量，共四模型CModel与受控NumPy精确；原生输出绑定/冻结角色/有限值前提拒绝检查通过，除法TTIR、原地更新、数据分支拒绝。全程CUDA_VISIBLE_DEVICES为空。原198项/5组CTest通过；generic-cli-final与generic-weighted-cli-final为纯编译CLI产物。首轮first正例通过但sine负例预期诊断错（实际math dialect拒绝），记录保留；最终改用可解析的除法TTIR反例验证语义拒绝。新接口是显式静态协议，仍不支持任意Python/PyTorch自动捕获、透明JIT、动态shape或板端执行；用户已收到硬件，但本次未在板上测试。接口及复现见docs/GENERIC_EXPORT.md。

- 2026-12-03 按用户要求整理 examples/pytorch_resnet18 整模型编译：compile.py 加载显式模型.py，通过本地 tpu_pipeline.py 准备原始 .pth/图片、BN 折叠和独立 CPU 参考，再运行 Triton 导出真实 IR/候选图/契约，调用现有 C++ triton2tpu-compile 与 OfficialBackend。triton_model.py 移除旧 adapter/run/run_conv/run_head 导入，改用本地 triton_contracts.py，仅记录候选，不在 Python 恢复计算。assets/ 已复制原始 V1权重及三图，assets.json 记来源/哈希；assets/results 忽略。默认 results/resnet18/report.json passed、48TTIR+1view+42常量、模型23,840,792字节、三图12 GPU/CPU检查点和Top/Tpu/CModel通过。pipeline_verification.json另核对42参数数组与旧折叠权重精确、三图49GPU节点与原Trition精确、CModel logits与prior native精确；复制真实stem TTIR把mulf改divf负例被C++拒绝。默认CPU infer读取本地assets；GPU infer默认--bundle results/resnet18，需先compile生成输入/权重/类别。新入口仍为ResNet18显式topology/export协议，不是任意Python自动捕获，不新增转换规则/CTest数目/板端测试。unified-first/unified-final为先前同任务中间成功记录保留，results/resnet18为当前默认路径完整运行证据。

- 2026-12-01 按用户要求新增 work_stage/README.md、CONVERSION_MATRIX.md、ROADMAP.md，作为统一转换清单和开发阶段入口。核对当前源码/历史报告，区分 parser/schema、语义恢复、codegen、CModel/板端状态，源码候选范围与直接 Pass 范围分别记录；下一轮建议 P0 契约/状态、P1 rank1/2 和组合逐元素/常量，再广播布局、归约、dot；图捕获和透明 JIT/Runtime 单列。仅文档整理，没有新增转换、未重跑实验；198项及8源码正例/4负例均引用既有证据。正式代码仍在 compiler/，该目录不复制历史产物。

- 新增用户源码入口：compiler/scripts/compile_triton.py 解析真实JIT签名及constexpr默认值（ASTSource+显式cuda sm86、关闭fusion，真实TTIR，未注册TPU Triton后端），C++ KernelCompiler.cpp/triton2tpu-kernel 只收形状/角色/grid/block/alias/finite契约，无graph或op标签；按SSA规范指针顺序，shape仅提出候选，已有原生Pass负责语义证明，返回shape二次核对及消除未用形参。支持既有pointwise/Conv/Pool/FC子集，Python kernel_backend.py只做NPZ/进程编排，官方后端仍在第二环境。results/source-entry-final/report.json passed：8例从源码重新导出（3独立改名输出在前/两指针示例+2Conv+2Pool+FC），fresh GPU/CPU/Top/Tpu/CModel受控数据精确一致；4真实源码反例在native拒绝，未GPU执行或走后端。新增67项自动入口检查+原131=198项/5组CTest通过。首轮source-entry-verified在第5例漏解析constexpr默认值停止，保留不改；已修复默认值，final才完整。新源码入口不捕获多kernel Python，不支持任意布局/控制流/dot/atomic/动态shape；仍维护受限tt/top文本schema，不宣称通用编译器完成。详情compiler/SOURCE_ENTRY.md。


- 原生C++第五步模型串联已完成：新工具compiler/build/triton2tpu-compile，ModelCompiler.cpp读取现有graph.json的候选op/shape/绑定及layers/contracts，逐个从真实TTIR调用已有Pass，检查原生结果op/shape、运行时输入类型、冻结常量角色/shape、绑定与拓扑顺序，IRMapping把局部函数拼到单一func@main；W/B映射到全局原key，中间值独立命名，支持--outputs/--dump-kernels/--report。旧graph proof和恢复opattrs不作编译依据；图连线本身是外部源程序契约，不能声称从TTIR自动推断ResNet架构。View由C++按明确contiguous契约生成tensor.collapse_shape再转换，不算TTIR。逐元素Pass新增logical-shape rank4/prod=N，默认旧1,1,1,N。最终compiler/results/resnet18-native-final/为passed：受控及真实权重各deploy/checkpoints共4完整模型，每个48 TTIR+1view+42weights；受控1输入12检查点严格相等，真实权重3图通过原有5e-4 Top/.99cos-.05rel目标规则，39组结果与旧Python TTIR路线CModel逐位一致；各模式deploy/debug logits逐位一致。131项检查=42pointwise+47Conv+26head+16model全部通过。实际修复ConvAnalysis中DenseMap插入时旧it->second引用失效，Splat和AddPtr均先复制；隔离ASan用allow_user_poisoning=0避开未instrument SDK bump注解后复现真实heap-use-after-free，修复后k7静态与CI512小循环两例通过（未宣称全模型ASan）。CMake提供TRITON2TPU_ENABLE_ASAN可选配置。初次整模型目标读原压缩NPZ失败，validate_model.py仅np.savez重新存储容器、逐数组dtype/shape/raw bytes验证一致；原权重数学值未改。resnet18-native-first失败和resnet18-native-verified中间成功保存；final才包含全部指针修复，诊断在final/diagnostics。新CPU参考重新运行TorchVision；GPU未重跑，未做10k新准确率或板端，未变BN折叠。用户目标正式编译器，下一阶段可做原生产物全量评测/工具链源码版本整合/发布封装。详情compiler/MODEL_COMPILER.md。

- 原生C++第四步已完成：新增HeadToTop.cpp的PoolPass/LinearPass/ViewPass，分别注册--convert-ttir-pool-to-top、--convert-ttir-linear-to-top、--convert-contiguous-view-to-top。PoolAnalysis.cpp验证静态MaxPool/GlobalAvgPool的SSA归约、身份值、完整窗口、缩放、padding/mask及全部lane；需NCHW/batch1/finite-values/disjoint契约。Conv的整数DAG已无语义变化抽到IntegerProgram.{h,cpp}，Pool复用。FC利用现有analyzeConv H=W=1证明K-loop和OI权重，显式冻结W/B；原生构造top.Weight W[N,K]→top.Permute order[1,0]→MatMul(right_transpose=false)，官方Top优化实测折叠Permute，最终IR没有运行时Permute，没有Python权重转置。View输入是明确标注的宿主tensor.collapse_shape描述，不是TTIR；需contiguous=true，验证静态FP32四维到二维、组[[0],[1,2,3]]、保留batch/元素数/SSA连接，然后生成Top.Input+Reshape。新增Top Pool/Permute/MatMul/Reshape schema及verifier，标准Tensor Dialect注册；MakeRange额外验证I32和end-start。compiler/results/head-native-first/首轮8模型即passed（max/avg/fc/flatten各小、真实规格），与CPU和保留GPU/NumPy及Top/Tpu/CModel精确一致；二维CVI结果严格核对[N,C,1,1]再恢复逻辑[N,C]。同一最终二进制另回归conv-after-head/23模型、pointwise-after-head/10模型，均passed。CTest112项（39+47+26），HeadInputs15输入=13真实TTIR正/负例+2显式view描述，包含原7个真实head负例。GPU未重跑，数据受控BF16精确；未重新评测训练权重，未串联C++完整分类头/ResNet18。细节见compiler/HEAD_AND_VIEWS.md。下一步C++原生图、逻辑shape和权重命名管理，不能把独立算子结果当成完整模型通过。

- 原生C++第三步已完成：新增Analysis/ConvAnalysis.{h,cpp}和Conversion/TTIRConvToTop.cpp，`--convert-ttir-conv-to-top`独立Module Pass。支持batch1 NCHW/OIHW FP32、k1/3/7、stride1/2、group1/dilation1、可选post-reduction bias、静态展开或单个i32 CI scf.for([0,Cin),step1,zero init,one carry)。整数DAG逐个核对全部grid*block输出lane，CI保持base+coefficient*ic；验证mask、窗口地址、carry/yield、输出消费循环结果、bias[oc]、有效访存及整个CI区间不溢出。严格区分i32地址运算/比较与i1 mask AND，i1 true常量解释为1；无CI枚举和lane抽样。需显式constant-weights/disjoint-io契约，W/B键在weights.npz；--print-proof=true输出C++验证后的JSON到stderr。原生tt.addptr现支持scalar ptr+i32及vector ptr/index；Top schema新增Weight/None/Conv，Top属性用普通字典而非ODS properties以兼容目标工具。SCF Dialect原生注册。最新CModel结果compiler/results/conv-native-final/为passed：6 foundation+5 reduction(Cin3/64/128/256/512)+11 ResNet18规格+1无bias共23模型，Top/Tpu/CModel与保留NumPy、GPU及新重算Torch精确一致；同时pointwise-conv-final/10例最终回归通过。CTest86项(39逐元素+47Conv)，Conv含原9份真实负例及i1类型、契约、非零init等；compiler/test/ConvInputs/provenance.json共32个真实导出fixture。validate_conv.py仅编排与数值参考，conv_options.py仅传契约，official_backend.py共用后端调用，未调用Python语义适配器。保留首轮成功conv-native-verified/pointwise-after-conv/；随后整数类型收紧后完整复跑final。单测初次失败为新负例替换了不存在的SSA名、未改变输入，修正测试后通过，日志保留。详见compiler/CONV.md。尚未迁移Pool/FC/View或C++ ResNet18串联，未做板端。两个uv环境保持不变。

- 原生C++第二步已完成：compiler/现在支持Add/Sub/Mul/ReLU/Add→ReLU。TTIRToTop.cpp按SSA保存小型计算序列并原生构造Top；Sub保留操作数顺序，ReLU零可在任一侧，maxnumf/maximumf只在显式`finite-values=true`契约下转换（默认false；不产生运行时检查，不承诺NaN/正负零位级等价），组合仅限连通Add→ReLU。输出名统一`result`，旧Add实验的sum不改。validate_pointwise.py默认5种×2长度，旧validate_add.py兼容入口默认Add，无Python语义转换。compiler/results/pointwise-native-verified/report.json为passed，10例Top/Tpu/CModel与NumPy和保存GPU精确相等。CTest39项通过，包含原有5个真实语义负例、Sub左右顺序、ReLU阈值/fastmath/有限值契约、组合断连等。测试输入15个真实TTIR的来源哈希在compiler/test/Inputs/provenance.json。当前仍未迁移Conv/Pool/FC/ResNet18到C++，下一步Conv和CI归约。原Add17项/两例的记录为历史第一步，不能覆盖旧产物。

- 2026-11-30 用户明确目标为正式C++/MLIR Pass工程。当前正式源码入口 `compiler/`（不是新增Python转换器）。已用系统LLVM/MLIR20.1.2+GCC13/CMake/Ninja编译 `compiler/build/triton2tpu-opt`；注册受限tt/top文本schema、PointerType及TableGen操作，未允许未注册操作，未链接wheel里的MLIR。`--convert-ttir-to-top`为Module OperationPass，内部OpRewritePattern<ttir::FuncOp>和原生仿射/SSA/Mask分析，目前只支持Add。参数N/grid/block/disjoint-io来自明确部署契约，输出固定[1,1,1,N]。CTest17项通过；`compiler/results/add-native-verified/`两例真实TTIR N256/1025经C++Pass→官方Top/Tpu/backend/codegen→CModel，均与NumPy和保存GPU输出精确一致。CModel驱动Python仅编排/比较，不调用旧adapter/build_top。首次失败保留add-native-first，原因是驱动错误要求Tpu NPZ仅一个key，修正读取sum（同时有sum_f32）未改容差。compiler/README详述边界及后续迁移顺序；不要将03/04的Python ResNet18能力宣称为C++已迁移。两个uv环境未变。

- 用户已学习现有 Lab0～Lab6，掌握入门 MLIR、C++ 工程与教学 NPU 编译流程，正在深入理解编译器语义。
- 新项目面向 Milk-V Duo S / SG2000，复用 TPU-MLIR 的 CV181X 后端，探索受限 Triton TTIR 到 Top IR 的适配。
- 当前已完成 Add 的真实 TTIR 导出和 NVIDIA GPU 数值基线（N=1、256、1024、1025）；记录见 [Triton 基线](01-environment-validation/results/README.md)。独立手写 Top Add 已通过 CV181X BF16 编译和 CModel 执行，三层参考/实际输出精确一致，见 [CModel 环境记录](01-environment-validation/results/cmodel-environment/README.md)。尚未验证板端执行。
- 用户暂无目标硬件；当前 WSL 有 NVIDIA RTX 3060，可复用 `/home/lzb/projects/triton/.venv/bin/python`，不改动原环境。
- 本项目环境由 uv 管理：`.python-version`、`pyproject.toml`、`uv.lock` 与 `.venv/`；Python 3.11.17、NumPy 1.24.3、Torch 2.15.0（CUDA 13.2）、Triton 3.9.0 发行包，优先使用 `uv run --locked python ...`。新环境记录见 [项目环境记录](01-environment-validation/results/project-environment/README.md)。
- 用户已恢复 CModel 环境构建。TPU-MLIR 1.30.2 使用独立 `.venv-cmodel/`（Python 3.10.22），由 `01-environment-validation/environments/cmodel/` 的 uv 配置和锁文件管理，通过 `01-environment-validation/scripts/setup_cmodel.sh` 安装、`01-environment-validation/scripts/cmodel.sh` 运行。WSL 原生库兼容处理和验证状态见 [CModel 环境记录](01-environment-validation/results/cmodel-environment/README.md)。
- 以 Add 为首个最小闭环，随后考虑 ReLU；MatMul 和优化需要依据实际可行性决定。
- 已完成 Add 四路线观察实验：PyTorch Eager GPU、torch.compile/Inductor GPU、真实 TorchScript→官方 TorchConverter→CV181X CModel、手写 Triton GPU。正式结果见 `02-four-routes/results/add-verified/`，阅读说明见 [四路线阅读指南](02-four-routes/README.md)。CModel 环境已补装 CPU Torch 2.10.0、TorchVision 0.25.0、ONNX 与 FlatBuffers；主 GPU 环境不变。该实验不表示 TTIR→Top Adapter 已实现。

- 第三阶段 `03-ttir-to-cmodel/` 已实现真实 TTIR 解析、SSA/静态索引/Mask 分析和 Top 构造。Add/Sub/Mul/ReLU/Add→ReLU 在 N=256、1025 下共 10 例完成 GPU、恢复图、Top/Tpu 参考和 CModel 执行精确对照。五个语义负例明确拒绝，另有按真实 SSA 而非标签分类的正例。结果见 [第三阶段](03-ttir-to-cmodel/README.md)。这是受限 Python 原型，通用 MatMul、动态形状及任意 FP32 特殊值语义尚未支持；后续已补充常量 FC 子集。
- 第三阶段新增 [简化残差块](03-ttir-to-cmodel/RESIDUAL.md)：固定 batch1、2 通道、3×3/s1/p1 卷积，Triton 的 static_range 乘加项逐项核对 NCHW/OIHW 地址、Mask 和 SSA 后恢复 Conv；复用逐元素适配器组成 `Conv→ReLU→Conv→Add(input)→ReLU`。8×8、7×7 两种形状各生成一个完整 cvimodel，五个检查点均与 GPU、NumPy/PyTorch CPU、Top/Tpu 参考一致。使用受控小整数和稀疏 ±1 权重，尚非训练后的 ResNet，未含 BN/分类头或实机验证。共享 Top 后端已支持权重、节点级 shape 和多输出；原有十例逐元素回归通过。
- 项目按四个阶段整理；根目录 uv GPU 入口和两个虚拟环境共用。运行命令以各阶段 README 为准。
- 已列出 [标准 ResNet18 所需语义与目标支持](03-ttir-to-cmodel/RESNET18_SUPPORT.md)。已完成 TorchVision 0.25.0 的 meta 形状库存和 TPU-MLIR 1.30.2 固定源码审阅，完整模型现已在受控权重下接通。清单固定 batch1/224×224、BN 折叠、BF16，包含 20 个 Conv 的 11 种规格及 Pool/FC/View 等差距。现已按优先级实现卷积基础、受限 CI scf.for、累加 SSA、关于 ic 的精确仿射地址证明和每批 128 program 的完整索引核对；Cin=3/64/128/256/512 及全部 11 种真实卷积规格已通过 GPU/CPU/Top/Tpu/CModel 精确对照。入口 `run_conv.py` 三组 suite；证据见 [卷积扩展](03-ttir-to-cmodel/CONV.md)。后续已完成 [MaxPool/AvgPool/View/FC、完整分类头和 stem/投影块](03-ttir-to-cmodel/HEAD_AND_BLOCKS.md)，入口 `run_head.py`、`run_blocks.py`，分别 9、6 个模型通过 CModel。共享后端为 CVI 二维输出显式处理 [N,C,1,1] ABI，并将 FC 的 OI 常量转为 KN（直接 right_transpose=true 在固定版本出现实际数值错误，失败已保留）。后续已通过 `run_resnet18.py` [完整串联](03-ttir-to-cmodel/RESNET18.md)：20 Conv/17 ReLU/8 Add/2 Pool/View/FC，48 实际 Kernel + 1 view；部署 logits-only 与 12 检查点模型均通过 CModel，独立 CPU TorchVision（受控恒等 BN）也精确一致。证据 `results/resnet18-connected-verified/`。目前使用有符号 one-hot 中心权重、零 bias、1/256 单位输入来隔离语义与 BF16 精度；不代表训练权重已验收。后续真实权重导入、eval BN 折叠与 GPU FP32 验证已在第四阶段完成（见下条）；第四阶段目标 BF16/CModel 三图片对比也已完成（见下条），更大验证集与板端仍待验收。

- 第四阶段 [04-resnet18-validation](04-resnet18-validation/README.md) 已建立真实预训练权重 PyTorch CPU FP32 基准：TorchVision ResNet18 IMAGENET1K_V1，官方 resnet18-f37072fd.pth（完整 SHA256 见 assets/manifest.json），复用 CModel uv 环境 CPU Torch/TorchVision。prepare.py 下载权重、固定 commit 的三张官方示例图片、保存源码/许可证快照和标准 RGB/resize256/crop224/normalize 输入；state_dict.npz 保留全部原参数及 BN 统计。run_pytorch.py 保留原始 20 个训练 BN，三张图片已推理，各保存 logits 与 12 检查点，报告 results/pytorch-fp32/。本阶段后续已实现 [真实权重 Triton 与 eval BN 折叠](04-resnet18-validation/TRITON.md)：prepare_folded.py 使用官方 fuse_conv_bn_eval 折叠 20 个 BN，独立 TorchVision hooks 保存49节点，12检查点相对原始CPU通过 atol/rtol=1e-4。triton_model.py 复用第三阶段48个可转换Kernel和拓扑，run_triton.py 以 atol/rtol=5e-4 对照全部49节点及原始12检查点，三张Top-5排序相同，logits对原始最大绝对误差1.431e-5。结果 results/triton-first/ 含48套真实TTIR/TTGIR/LLVM IR/PTX/cubin、graph.json、42个折叠FP32参数和逐层报告。后续已完成 [真实权重两路线 CModel 实验](04-resnet18-validation/CMODEL.md)：export_onnx.py 原始eval模型导出opset13并ORT验证；rebuild_ttir_graph.py 本次重新分析48个真实TTIR；run_cmodel.py 使用官方model_transform/OnnxConverter及共用build_top，分别生成deploy/checkpoints四个cvimodel并验证三图。结果 results/cmodel-verified/，原始失败 cwd 权重相对路径记录 cmodel-first/，首轮全通过 cmodel-compare/。预设规则 Top FP32 atol/rtol5e-4；目标vsFP32 cosine>=.99/relativeL2<=.05/Top1相同；目标vsTpu和两路线对比 cosine>=.999/relativeL2<=.02。两路线logits差异0.318%～0.384%，12检查点最大relativeL2 .4785%，各路线deploy/debug logits严格相同；非位级相等。共享tpu_backend.py只抽出build_top，旧严格验证入口保留，Add回归通过。CPU环境加入onnxruntime1.16.3/onnxsim0.4.17并锁定；仍两环境。更大验证集与Duo S板端仍未验收。资产目录本地忽略，源码代码和复现命令保留。

- 用户要求扩大测试数据后，已下载 [ImageNetV2 MatchedFrequency](04-resnet18-validation/DATASET.md)：04-resnet18-validation/datasets/imagenetv2-matched-frequency/，完整10,000张、1,000类、每类10张，另有subsets/balanced-1000.jsonl（seed42，每类一张）。HF作者下载仓库vaishaal/ImageNetV2固定revision d626240be2538720e83103a0e1178d24aca8b12c，原始归档1,264,079,360字节，SHA256 f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c与上游LFS一致。download_dataset.py分段并行/续传；首次TLS失败已续传完成并保留日志。样本清单含每图SHA、路径、类别数字标签；标签必须取父目录整数0..999，不使用ImageFolder的字符串排序编号。仅下载、索引并测试3张读取/预处理，未做批量推理或准确率评测。后续从平衡1,000张开始更合适；结果应标记ImageNetV2，不是原始ILSVRC2012验证集。数据集目录已本地忽略。

- 最新已按用户要求开启 [ImageNetV2 批量两路线测试](04-resnet18-validation/BATCH_TEST.md)：run_dataset.py 默认平衡1,000张（覆盖1,000类），复用cmodel-verified两个deploy模型；CPU原始PyTorch batch16基准已完成，Top-1 573/1000=57.3%、Top-5 782/1000=78.2%。dataset_cmodel_worker.py 每模型4个常驻CVI进程交错分片，输出共享npy不重叠写，已用旧三张图验证常驻API与model_runner逐位一致。任务进程与结果在 results/imagenetv2-balanced-1000/，主日志 /tmp/triton2tpu-imagenetv2-batch.log，实时report.json/onnx和ttir的worker JSON；现已全部完成，总墙钟3550秒。SUMMARY.md/报告已生成：ONNX Top-1 572/1000=57.2%、Top-5 78.2%；TTIR Top-1 572/1000=57.2%、Top-5 78.3%。两路线Top1一致998/1000；正确的572张完全相同，2张不同预测均为双方错误。平均跨路线相对L2 .3707%，最大 .6153%，所有数值规则通过且无超限样本。保留逐样本预测/误差、两路线不一致和数值规则超限清单。数值超限继续纳入统计不停止，不强制每张Top1同FP32；completed与numerical_policy_passed分开。当前完整10,000张未启动。

- 用户随后要求“全量测试”：已使用 run_dataset.py --subset full 启动 ImageNetV2 全部10,000张，输出 results/imagenetv2-full/，主日志 results/imagenetv2-full-run.log，主进程PID文件 results/imagenetv2-full-run.pid。通过持续exec session启动（session5350），已确认进程存活且report.json为preparing、total10000/class_count1000，正在生成FP32基准及统一输入；随后自动运行每路线4个CModel进程。参考上一轮耗时预计约10小时，不能在完成前宣称全量准确率。旧1,000张结果保留。后续状态以全量report.json和worker JSON为准，完成后自动SUMMARY.md。

## 范围与工作方式

1. 优先完成两端最小案例和版本兼容验证，再投入 Adapter 开发。
2. 保留现有 MLIR 学习工程和系统环境。采用独立环境、构建目录及固定版本，避免覆盖原有安装。
3. 本文件和计划文档不自动授权创建远程仓库、发消息、推送、发布、购买资源、刷写设备或其他外部操作；按用户当前任务执行。
4. 首选文件和进程边界解耦上游工具链，但必须明确 TTIR 解析环境与 Top IR 构造方式。
5. 每次围绕一个具体案例推进。先写清预期语义与拒绝条件，再实现、运行并记录结果。
6. 不为展示框架而提前建立大量空模块。Python 原型稳定后，按真实需求引入 C++/MLIR Pass。
7. 现有 Add 实验脚本按固定案例直接执行，不添加重复的参数/依赖/输出数量预检或缺失工具兜底；保留编译语义、数值正确性验证和失败日志。

## 必须保持的语义边界

- TTIR 必须来自真实导出；教学伪造片段只能作为示意，不能当作编译成功证据。
- 输入契约显式记录 grid、签名、形状、专门化参数、别名约束和数值规则。
- 分析索引覆盖、Mask、SSA 数据关系与写冲突；不支持的 Kernel 明确拒绝。
- 不用简单文本改名或正则匹配代替必要的语义分析。
- 生成合法 Top IR 不等于目标设备可执行，必须分别验证目标 Lowering、Codegen 和执行路径。
- 区分原 Kernel 语义验证与 BF16/INT8 目标精度验证。不得用宽松容差掩盖索引或布局错误。
- 高层张量映射可以让目标后端重新调度；不能宣称天然保留原 Triton 分块性能。

## 验证与结果记录

每个功能至少记录：

```text
上游版本和 Commit
主机环境、目标芯片、SDK/CModel/Runtime 版本
输入 Kernel、grid、类型、形状和实际数据
转换前后 IR、完整命令及退出码
参考结果、执行结果和比较规则
失败案例、诊断及已知限制
```

- 优先复用现有测试框架；文本结构检查和数值正确性检查应分别承担明确职责。
- 修改功能时增加有意义的正例和反例；故障修复保留最小复现案例。
- SDK 编译成功、模型生成成功、参考执行通过、CModel 执行通过和板端通过是不同状态，分别报告。
- 不以参考结果替换实际执行输出，不虚构性能、精度、设备运行或上游合并成果。
- 性能结论必须说明硬件、输入、版本、预热/计时方法和重复次数。无实机时只报告可测量的编译或软件模型指标。
- 不同阶段失败后保留诊断，不静默回退到其他执行方式并宣称原路径通过。

## 文档与沟通

- 使用中文说明，保留 API 和操作名称；面向初学者解释代码的语义与设计原因。
- 解释时先用一个小案例展示输入输出，再对应源码；用户询问语法时先讲语法再讲逻辑。
- 清楚区分已完成、已运行验证、计划、假设、阻塞和未支持范围。
- 更新文档时保留可复现命令与相对链接，避免写死尚未核实的目标侧配置。
- 工具链或后端支持不确定时查阅固定版本的官方源码/文档，并以实际实验确认。
- 项目范围变化时同步更新 [triton2tpu.md](triton2tpu.md) 和相应验收项。

## 开始下一次开发前

- [ ] 读取用户最新目标、本文件与项目计划。
- [ ] 检查现有源码、工作区修改、版本记录和最新失败日志。
- [ ] 找出当前最小可验证步骤，不重复已经通过且未受影响的工作。
- [ ] 明确本次修改的输入、输出、正确性条件及验证命令。
- [ ] 完成后报告实际改动、运行结果与剩余限制。

上述协作清单不代表新项目技术前提已经通过。

- 2026-11-30 已确认 ImageNetV2 全量10,000张测试完成，结果 results/imagenetv2-full/，总墙钟35631.81秒（约9小时54分）。PyTorch Top1/Top5=57.28%/79.89%，ONNX CModel=57.24%/79.82%，TTIR CModel=57.18%/79.82%；两CModel Top1一致9912/10000=99.12%，Top5集合一致96.2%。配对正确：均对5704、仅ONNX对20、仅TTIR对14、均错4262；88张预测不同。平均跨路线relativeL2 .3704%，P95 .4595%，最大 .6153%，最低cosine .999982430；所有数值规则通过，无超限。仅本次Top1 ONNX多对6张（.06个百分点），不能据此泛化优劣。SUMMARY.md、逐样本及不一致清单已自动生成。

- 2026-11-30 精度归因更新（上条排名统计已被新规则取代，原产物保留）：旧np.argsort默认排序未固定同分顺序，现run_dataset.py改为负分数stable排序，同分按类别编号升序，Top1等于np.argmax。复用原10k logits独立重统计 results/precision-analysis/reranked-full/：PyTorch/ONNX/TTIR Top1=57.28/57.28/57.21%，Top5=79.89/79.83/79.83%，两路线一致9953/10000，配对均对5716、仅ONNX对12、仅TTIR对5、均错4267。analyze_precision.py把官方ONNX的20对Conv折叠参数替换成TTIR同参数，保持官方导入和后端命令；88张旧不一致样本加verify_precision_control.py新增23张（覆盖新规则全部47张）共111张，控制输出全部与TTIR逐位一致。audit_precision_weights.py实读cnpy未压缩ZIP本地条目（不修改原ZIP64文件）核对：69/11166912个Conv BF16 W不同，lowering文件1797个FP32 bias不同，FC相同。20层公式复现均逐位吻合：ONNX W*(gamma/sqrt)、beta-mean*(gamma/sqrt)，TTIR W*(gamma*rsqrt)、(-mean)*rsqrt*gamma+beta。正式fold规则未改，未跑控制模型全10k；此控制同时统一W/B，不能分拆二者贡献。说明与复现命令见04-resnet18-validation/PRECISION_ANALYSIS.md。评测同分fixture通过，所有数值规则保持不变。
