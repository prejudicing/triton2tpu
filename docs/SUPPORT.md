# 支持范围与目标约束

当前版本 `0.2.0rc1`。目标为 CV181X BF16 `.cvimodel`，板端适配 Milk-V Duo S 对应 SDK。Python 负责静态导出和工具调度，C++/MLIR 从真实 TTIR 证明计算并生成 Top，Top 后由官方 TPU-MLIR 完成优化、lowering、地址分配和 codegen。

## 已支持的静态子集

| 计算 | 范围 |
| --- | --- |
| 逐元素表达式 | Add/Sub/Mul、有限值激活/比较/where、布尔逻辑、广播、编译期标量及连通 SSA 组合 |
| 布局 | 静态 reshape/transpose、offset、非负 stride；一般布局分析 rank1～4，非单位内维 stride 的通用 Copy 限 rank≤3；输出为独立连续缓冲 |
| 归约 | rank2/rank3 各静态轴 sum/max/mean；可证明的尾部身份值、keepdims、非连续/转置组合；每个归约组完整位于一个 program |
| Softmax / Norm | 稳定 Softmax、LayerNorm/RMSNorm、沿归约轴广播的 gamma/beta、有限 where 及源 cast 组合 |
| MatMul | IEEE FP32 源点积及 FP32 accumulator；rank2～4 batch 广播、左右转置、静态 K-loop、尾块、bias/ReLU；源 FP16/BF16 使用显式 bf16 策略 |
| Conv | 静态 NCHW/OIHW、冻结 W/[B]、batch/group/depthwise、正静态核/stride/dilation、四边 padding；CI 累加/窗口必须可证明 |
| Pool / FC | 固定窗口 MaxPool/AvgPool、GlobalAvgPool、已有常量 FC；AvgPool count_include_pad=True、ceil_mode=False |
| 模型导出 | 显式 Python 静态组合、自动记录调用/契约/权重/图连接；模型可返回多个节点，单 kernel 仍为一个输出 store |
| ResNet18 | 已适配标准模型的 topology/export 协议；batch1、3通道静态 FP32 NCHW，推理 BN 折叠到卷积 |

支持某种数学运算不表示所有 Triton 实现写法均可编译。分块、循环、Mask、布局和组合都必须落在分析器能够证明的范围内。

## 类型与精度

默认 `strict` 不提供逐位 FP32 目标执行保证；目标仍为 BF16。一般数据比较和源 FP16/BF16/cast 需要显式 `--precision-policy bf16`，表示允许目标量化带来的算术及分支差异，不能把 FP16 源指针当作设备原生 FP16 算术保证。

有限值约定由调用者保证，`--finite-values` 不扫描输入。归约顺序变化、BF16 舍入及目标 LUT 会影响结果。两个已记录的低方差 Norm 输入相对源 FP32 误差约2.43%，超过开发实验2%阈值；近值比较也可能在 BF16 量化后改变分支。本版本不保证任意输入的相对误差界或 NaN/正负零位级语义。

## 当前未支持

- 任意 Triton 程序、动态 shape/axis、数据相关地址或未知控制流。
- 负 stride、不规则 gather/scatter、输出重叠、输入输出别名、跨 program 原子操作/归约合并。
- 单 kernel 多输出、自定义 reduce combine、通用更高 rank 归约、任意融合或循环形式。
- 动态权重卷积、转置卷积、Pool ceil mode/排除 padding 的除数。
- 精确 IEEE FP16/FP32 目标执行、自动混合 PyTorch 捕获、透明 TPU JIT。

受限 tt/top 文本 schema 不等同于完整上游 SDK。当前 TTIR 导出仍使用固定版本 Triton 的 CUDA 编译链，主机需可用 NVIDIA 驱动/GPU，不能视为已经去除 NVIDIA 工具链依赖。不承诺保留 GPU 原分块优化或速度。

## 安装与使用边界

GPU 前端：Python3.11 / Triton3.9.0 / torch2.15.0；隔离后端：Python3.10 / TPU-MLIR1.30.2。原生构建使用 LLVM/MLIR20，当前开发平台 Ubuntu24.04 x86_64 / WSL。

编译命令只生成部署包。软件验证和板端加载/执行由独立示例或 Runtime 完成，部署前应以自己的业务数据和目标硬件验收。维护者已完成0.2.0rc1的全新安装与使用手动验收，通用Add→ReLU编译及Top/TPU/CModel与NumPy独立比对通过。既有更大模型/实板实验与此次发布验收分别记录。
