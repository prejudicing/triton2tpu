# 当前支持范围

本发布分支使用 C++/MLIR 从真实 TTIR 分析索引、Mask、SSA 和归约，再构造 TPU-MLIR Top。Top 后复用官方优化、lowering、地址分配和 codegen，目标为 CV181X BF16。

| 计算 | 当前边界 |
| --- | --- |
| Add/Sub/Mul | 同 shape、rank4 逻辑 Tensor、连续 FP32、两个不同输入 load、统一地址和 Mask |
| ReLU | 零阈值 maximum/maxnum；有限值约定，源码入口可用两个指针 |
| Add→ReLU | 连通的两步计算，不是任意逐元素表达式图 |
| Conv | batch1、NCHW/OIHW、冻结 W/[B]、group1/dilation1；KH/KW 为1/3/7，stride1/2；静态展开或受限 CI 循环 |
| MaxPool | 静态窗口展开，已适配 k3/s2/p1，负无穷 padding |
| GlobalAvgPool | 静态全空间求和后缩放，无空间 padding，输出1×1 |
| 常量 FC | X[1,K]、冻结 OI W[N,K]、B[N]，K 循环点积；非通用 tl.dot |
| Flatten | 显式连续4D→2D宿主 view，转为 Top Reshape；不算 TTIR kernel |
| 模型串联 | 显式拓扑/契约/常量，C++ 重新验证 TTIR 并按 SSA 串联 |

单 kernel 候选入口仍是单轴 grid、静态 i32 范围索引、明确 contiguous/disjoint 契约、单输出。Conv 自动候选比直接 Pass 窄，统一双轴 stride1/2、四边相同 padding 为0或半核；不能把能解析的操作当作通用语义支持。

本项目注册受限 tt/top 文本 schema，不是完整上游 SDK。未支持任意广播/布局/控制流、动态 shape、atomic、任意访存、通用 tl.dot、自动混合模型捕获或透明 TPU JIT。不保留原 GPU 分块优化性能。

ReLU/Pool 的有限值约定由调用者保证，不添加运行时扫描。FP32 语义恢复与 BF16 目标误差分别验证，不保证任意浮点输入位级一致。CV181X 的目标类型不能仅因源 Tensor 为 FP32 就视为硬件 FP32 计算。

核心回归保留198项：逐元素42、Conv47、Pool/FC/View26、图编译16、源码候选67。fixture 来自真实导出；其来源字段和 MLIR Location 可保留当时路径，但测试和运行不读取这些旧位置。

生产使用前仍需在实际 Runtime/板卡和业务数据上验收。权重/图片由用户显式提供，不通过本仓库分发。
