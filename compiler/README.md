# C++/MLIR 编译器源码

本目录包含发布版本的完整原生实现，使用 C++17、LLVM/MLIR20 和 CMake/TableGen 构建。根目录 `install.py` 会完成构建及安装。

| 路径 | 职责 |
| --- | --- |
| `include/triton2tpu/IR`、`lib/IR` | 受限 TTIR/Top schema、类型及验证器 |
| `include/triton2tpu/Analysis`、`lib/Analysis` | 指针/整数、窗口、Mask 和空间几何语义分析 |
| `include/triton2tpu/Conversion`、`lib/Conversion` | 逐元素、布局、归约、矩阵、卷积/池化等转换 Pass |
| `lib/Compiler` | 单 kernel 编译入口与多 kernel 图组装 |
| `tools` | `triton2tpu-opt`、`triton2tpu-kernel`、`triton2tpu-compile` |

这些原生工具通常由已安装的 `triton2tpu` Python 驱动调用。Top 之后的目标优化、lowering 和 codegen 复用官方 TPU-MLIR，不是本项目重新实现的硬件后端。

本发布源码不含开发测试夹具，CMake 默认关闭原生测试；完整测试保留在 main。源码及目标约束见[支持范围](../docs/SUPPORT.md)。
