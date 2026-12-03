# 原生 C++ / MLIR 编译器

构建依赖 LLVM/MLIR 20.1.2、CMake、Ninja 和 C++17 编译器。当前验收平台为 Ubuntu 24.04 x86_64。

```bash
cmake -S compiler -B compiler/build -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release
cmake --build compiler/build -j 3
ctest --test-dir compiler/build --output-on-failure
```

| 目录/工具 | 作用 |
| --- | --- |
| `include/`、`lib/IR/` | 本项目受限 tt/top schema、类型和校验 |
| `lib/Analysis/` | 整数索引、Mask、Conv/Pool 归约分析 |
| `lib/Conversion/` | 原生 RewritePattern / Pass |
| `lib/Compiler/KernelCompiler.cpp` | 单 kernel 自动候选及语义验证 |
| `lib/Compiler/ModelCompiler.cpp` | 显式模型包的转换、SSA 串联、权重绑定 |
| `triton2tpu-opt` | 直接执行转换 Pass |
| `triton2tpu-kernel` | TTIR + invocation → Top |
| `triton2tpu-compile` | TTIR/图/契约/常量模型包 → 完整 Top |
| `test/` | 198 项语义检查和真实导出 fixture；不是运行产物 |
| `scripts/` | 测试所需的纯契约参数序列化 helper |

完整安装与 Python CLI 见[根 README](../README.md)，精确范围见[支持清单](../docs/SUPPORT.md)。TTIR fixture 可能包含原始导出时的文件位置或来源字段；测试按内容/哈希和 SSA 验证，不需要这些旧路径存在。
