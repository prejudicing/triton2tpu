# Triton2TPU

受限 Triton TTIR → TPU-MLIR Top 编译器，目标为 CV181X BF16。当前发布候选为 **0.1.0rc2**，发布分支为 `release/0.1`。

本分支仅包含构建、安装、运行所需的源码、核心测试、示例和说明。01～04 阶段、研究计划、历史报告和本地生成产物不属于本分支；开发历史可查看 `main` 或此前版本标签。

## 从发布分支安装

```bash
git clone --depth 1 --single-branch --branch release/0.1 <仓库地址> triton2tpu
cd triton2tpu
python3 release/setup.py
source .local/env.sh
triton2tpu --version
```

`release/setup.py` 从当前 clone 构建三个 C++ 工具、运行原生测试、构建 wheel、按两个锁定 profile 安装独立 Python 环境。无需原开发目录、旧实验导出包或预先存在的 `release/dist/`。

**系统前提**：当前验证平台为 Ubuntu 24.04 x86_64；需要 uv、CMake、Ninja、C++17 编译器和 LLVM/MLIR **20.1.2 SDK**（默认 `/usr/lib/llvm-20/lib/cmake/mlir`）。GPU 源码导出/ResNet18 验证还需要兼容的 NVIDIA Driver/GPU。首次安装需要下载依赖，uv 会按锁文件校验，不把系统组件或权重隐式打进包。

可指定安装位置和 SDK；已有下载缓存时可离线：

```bash
python3 release/setup.py --prefix /absolute/path/install \
  --mlir-dir /absolute/path/llvm/lib/cmake/mlir --offline
source /absolute/path/install/env.sh
```

安装位置必须是新目录，不覆盖已有安装。默认环境和产物位于 `.local/`、`release/build/`、`release/dist/`，均由安装生成并被 Git 忽略；这些目录不会随 clone 出现。

## 编译一个 Triton kernel

激活上述配置后：

```bash
python examples/add/make_input.py
triton2tpu compile-kernel compiler/examples/user_kernels.py \
  --function residual_activation \
  --invocation compiler/examples/add_relu.json \
  --data input.npz --output output/add --run
```

最终产物为 `output/add/model.cvimodel`，输出目录同时包含真实 TTIR、Top/Tpu IR、权重、命令日志和执行结果。`--run` 执行 Top/Tpu/CModel；单 kernel API 不知道任意用户计算的参考答案，数值验证还需与独立参考比较。

## 编译已有 Triton ResNet18

```bash
triton2tpu compile-resnet18 \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --image /absolute/path/dog.jpg \
  --output output/resnet18 --run
```

原始 checkpoint、图片由用户提供，不需要先手工生成 TTIR、图、契约和折叠权重。[ResNet18 示例](examples/resnet18/README.md)说明各实现位置。当前仍使用显式拓扑和导出协议，不是任意 Python 程序或 PyTorch/Triton 混合模型自动捕获。

## 目录

```text
compiler/                 # C++/MLIR 源码、工具、198 项语义回归及真实 fixture
release/src/triton2tpu/    # 唯一 Python 包源码，包括已适配 ResNet18 实现
release/environments/     # GPU / backend 的固定依赖和锁文件
release/setup.py          # 从 clone 构建安装
release/build.py          # 构建 wheel、原生工具包、源码包及校验和
release/accept.py         # 独立目录/新环境验收
examples/                 # 用户使用示例，不含模型权重/数据集
docs/                    # 支持边界、依赖与发布规则
```

- [支持清单与限制](docs/SUPPORT.md)
- [构建、依赖与 Python API](release/README.md)
- [原生工具说明](compiler/README.md)
- [发布分支 clone 验收](docs/VERIFICATION.md)

## 验证与版本边界

```bash
python3 release/test_api.py
python3 release/build.py
python3 release/accept.py --dist release/dist \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --image /absolute/path/dog.jpg
```

上游版本固定：GPU Python 3.11.17 / Triton 3.9.0 / torch 2.15.0，后端 Python 3.10.22 / TPU-MLIR 1.30.2 / CPU torch 2.10.0+cpu。两环境通过进程边界隔离。

本项目为已定义语义子集的发布候选；CModel 通过不替代真实 TPU 板端和生产业务验收。尚未选择公开再分发许可证；本地整理和验收不自动授权公开上传。
