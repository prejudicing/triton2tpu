# 原生编译器实现

此目录是用户从源码构建工具所需的 C++/MLIR 实现。通常直接运行根目录 `install.py`，无需逐个启动底层工具。

- `lib/Analysis`：索引、Mask 和受限归约的语义分析。
- `lib/Conversion`：TTIR→Top 转换。
- `lib/Compiler`：单kernel候选处理、模型SSA串联及权重绑定。
- `include`：本项目受限 tt/top 类型和操作定义。
- `tools`：三个原生命令行入口，供 Python 驱动调用。

仅需独立构建原生工具时：

```bash
cmake -S compiler -B .local/native-build -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release
cmake --build .local/native-build -j 3
cmake --install .local/native-build --prefix .local/native
```

接口和支持范围见[根目录说明](../README.md)及[支持清单](../docs/SUPPORT.md)。
