# 当前支持范围

当前开发版本使用 C++/MLIR 从真实 TTIR 分析索引、Mask、SSA 和归约，再构造 TPU-MLIR Top。Top 后复用官方优化、lowering、地址分配和 codegen，目标为 CV181X BF16。

| 计算 | 当前边界 |
| --- | --- |
| Add/Sub/Mul | 同 shape、rank1/rank2/rank4 连续 FP32、统一地址和 Mask；支持输入/中间结果的组合及同值复用 |
| ReLU | 零阈值 maximum/maxnum；有限值约定，源码入口可用两个指针 |
| 逐元素组合 DAG | Add/Sub/Mul/零阈值 ReLU 的多步连通组合、分支汇合、共享值；多个同 shape 输入缓冲区、单输出 |
| 标量 Add/Sub/Mul | FP32 编译期有限常量，支持左右方向及 DAG 组合；官方 BF16 标量乘减有 LUT 近似 |
| 连续 Copy | 完整扁平 load→store；显式 Top Copy，逻辑 rank 保留，目标仍为 BF16 |
| Conv | batch1、NCHW/OIHW、冻结 W/[B]、group1/dilation1；KH/KW 为1/3/7，stride1/2；静态展开或受限 CI 循环 |
| MaxPool | 静态窗口展开，已适配 k3/s2/p1，负无穷 padding |
| GlobalAvgPool | 静态全空间求和后缩放，无空间 padding，输出1×1 |
| 常量 FC | X[1,K]、冻结 OI W[N,K]、B[N]，K 循环点积；非通用 tl.dot |
| Flatten | 显式连续4D→2D宿主 view，转为 Top Reshape；不算 TTIR kernel |
| 模型串联 | 显式拓扑/契约/常量，C++ 重新验证 TTIR 并按 SSA 串联 |

单 kernel 候选入口仍是单轴 grid、静态 i32 范围索引、明确 contiguous/disjoint 契约、单输出。Conv 自动候选比直接 Pass 窄，统一双轴 stride1/2、四边相同 padding 为0或半核；不能把能解析的操作当作通用语义支持。

本项目注册受限 tt/top 文本 schema，不是完整上游 SDK。未支持任意广播/布局/控制流、动态 shape、atomic、任意访存、通用 tl.dot、自动混合模型捕获或透明 TPU JIT。不保留原 GPU 分块优化性能。

ReLU/Pool 的有限值约定由调用者保证（ReLU 包括其消费的中间值），不添加运行时扫描。FP32 语义恢复与 BF16 目标误差分别验证，不保证任意浮点输入位级一致。CV181X 的目标类型不能仅因源 Tensor 为 FP32 就视为硬件 FP32 计算。


生产使用前仍需在实际 Runtime/板卡和业务数据上验收。权重/图片由用户显式提供，不通过本仓库分发。

P1 组合表达式的范围、命令和证据见 [逐元素 DAG](POINTWISE_DAG.md)。

P2 标量、多输入、rank/ABI 与已测精度边界见 [扩展逐元素接口](POINTWISE_EXTENDED.md)。
