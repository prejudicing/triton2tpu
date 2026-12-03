# Triton2TPU

将受支持的 Triton 代码编译为 CV181X BF16 `.cvimodel` 的编译工具。

## 安装

当前支持 Ubuntu 24.04 x86_64。系统需要 uv、CMake、Ninja、C++17 编译器和 LLVM/MLIR 20.1.2 SDK；编译采用显式 Triton 静态目标，不执行 GPU kernel；示例中的 GPU 参考推理需要兼容的 NVIDIA GPU/Driver。

```bash
git clone --depth 1 --single-branch --branch release/0.1 <仓库地址> triton2tpu
cd triton2tpu
python3 install.py
source .local/env.sh
triton2tpu --version
```

安装自动构建原生工具、创建两个固定依赖环境并安装 Python 包。构建文件、环境与日志只生成到安装目录，不属于源码交付内容。

可指定新的安装目录和 SDK 路径；已有下载缓存时可离线安装：

```bash
python3 install.py --prefix /absolute/path/install \
  --mlir-dir /absolute/path/llvm/lib/cmake/mlir --offline
source /absolute/path/install/env.sh
```

默认安装目录为 `.local/`，不可覆盖已有安装。首次安装需要下载依赖；Python 和传递依赖由 `environments/` 中的锁文件固定。

## 直接运行示例

```bash
python examples/run.py
```

示例脚本自动生成数据，依次调用编译器生成单 kernel、两 kernel 模型及受控 ResNet18，再独立执行参考推理和 CModel 数值比较。验证由 `examples/` 承担，与编译接口分离。无需额外下载权重或图片。输出位于 `output/examples-<时间>/`。

默认 ResNet18 使用合成参数，只验证计算正确性，不代表预训练模型的分类准确率。可以用 `--case add|model|resnet18` 选择单项；真实权重/图片使用方式见 [examples/README.md](examples/README.md)。

## 编译自己的 kernel

```bash
triton2tpu compile-kernel your_kernel.py \
  --function your_function --invocation invocation.json \
  --output output/my-kernel
```

调用描述指定指针角色、静态形状、constexpr、grid/block及布局/别名约定。输出目录必须为新目录，最终文件为 `output/my-kernel/model.cvimodel`。编译命令只生成部署文件，不执行参考推理、CModel 或数值比较。存在冻结常量时用 `--weights constants.npz` 提供，普通运行时输入无需提供。

## 编译模型

已有显式模型包：

```bash
triton2tpu compile-model model-package/ --output output/model
```

编译已适配的 Triton ResNet18，提供 checkpoint 和静态输入形状：

```bash
triton2tpu compile-resnet18 \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --input-shape 1 3 224 224 --output output/resnet18
```

程序加载并折叠权重，按静态形状导出真实 TTIR/图/契约，再生成部署文件。无需图片，不执行 CPU/GPU 推理或 CModel。它采用明确的 ResNet18 导出协议，不是任意 Python/PyTorch-Triton 混合模型的自动捕获器。

## 内容

```text
install.py        # 用户安装入口
src/triton2tpu/   # 编译驱动、后端调用和已适配模型实现
compiler/         # 构建所需的 C++/MLIR 实现
environments/     # 固定依赖配置
examples/         # 可直接运行的用户示例
docs/             # 支持范围和接口说明
pyproject.toml    # Python 包定义
```

- [支持范围](docs/SUPPORT.md)
- [命令和 Python API](docs/USAGE.md)
- [示例](examples/README.md)

当前是受限语义子集的工具，不保证任意 Triton 程序可编译。CModel 执行不替代真实板端及业务数据验证。项目尚未选择公开再分发许可证。
