# Triton2TPU

将受支持的 Triton 代码编译为 CV181X BF16 `.cvimodel` 的编译工具。

## 安装

当前支持 Ubuntu 24.04 x86_64。系统需要 uv、CMake、Ninja、C++17 编译器和 LLVM/MLIR 20.1.2 SDK；源码导出和 ResNet18 推理需要兼容的 NVIDIA GPU/Driver。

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

自动生成数据，依次运行单 kernel、两 kernel 模型及受控 ResNet18 的编译和 CModel 数值比较。无需额外下载权重或图片。输出位于 `output/examples-<时间>/`。

默认 ResNet18 使用合成参数，只验证计算正确性，不代表预训练模型的分类准确率。可以用 `--case add|model|resnet18` 选择单项；真实权重/图片使用方式见 [examples/README.md](examples/README.md)。

## 编译自己的 kernel

```bash
triton2tpu compile-kernel your_kernel.py \
  --function your_function --invocation invocation.json \
  --data inputs.npz --output output/my-kernel --run
```

调用描述指定指针角色、静态形状、constexpr、grid/block及布局/别名约定。输出目录必须为新目录，最终文件为 `output/my-kernel/model.cvimodel`。`--run` 同时运行官方参考和 CModel；任意用户计算的正确性还需对照独立参考。

## 编译模型

已有显式模型包：

```bash
triton2tpu compile-model model-package/ \
  --data inputs.npz --output output/model --run
```

已有 Triton ResNet18，显式提供 checkpoint 和图片：

```bash
triton2tpu compile-resnet18 \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --image /absolute/path/dog.jpg --output output/resnet18 --run
```

程序重新准备输入和折叠权重、导出真实 TTIR/图/契约，再生成部署文件。它采用明确的 ResNet18 导出协议，不是任意 Python/PyTorch-Triton 混合模型的自动捕获器。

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
