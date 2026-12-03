# Triton2TPU 0.1.0rc1

发布候选，目标为 Ubuntu 24.04 x86_64 / LLVM 20.1.2 / CV181X BF16。不是通用 Triton 后端，不宣称已经完成板端或生产业务验收。历史实验记录留在开发仓库，不进入发行包。

发行物：纯 Python wheel、该平台的原生工具 tar.gz、完整编译器源码 tar.gz、SHA256SUMS、manifest.json。Python wheel 不包含 LLVM、CUDA、TPU-MLIR、权重或数据集；必须安装匹配的原生包和两个固定依赖环境。

## 安装

解压原生包和源码包后，使用源码包内 release/environments 的锁文件创建独立环境：

```bash
UV_PROJECT_ENVIRONMENT=/opt/triton2tpu/gpu uv sync \
  --project release/environments/gpu --python 3.11.17 --locked
UV_PROJECT_ENVIRONMENT=/opt/triton2tpu/backend uv sync \
  --project release/environments/backend --python 3.10.22 --locked
uv pip install --python /opt/triton2tpu/gpu/bin/python --no-deps dist/triton2tpu-0.1.0rc1-py3-none-any.whl
uv pip install --python /opt/triton2tpu/backend/bin/python --no-deps dist/triton2tpu-0.1.0rc1-py3-none-any.whl
export TRITON2TPU_NATIVE_DIR=/opt/triton2tpu/native/bin
export TRITON2TPU_BACKEND_PYTHON=/opt/triton2tpu/backend/bin/python
```

路径由使用者选择。Python 版本不同是当前已验证上游依赖组合的要求，不混合两个环境中的动态库。锁文件固定直接和传递依赖；不调用 TPU-MLIR 的不受控 all extra。上游包自带依赖较多，这里优先可复现，不声称是最小依赖集合。

原生工具仍依赖系统 libLLVM.so.20.1、libstdc++、glibc 和 LLVM 的系统依赖。安装/构建 LLVM/MLIR 20.1.2 SDK 后运行；不是 manylinux 通用二进制。native/DEPENDENCIES.txt 记录构建机 ldd 信息。源码构建：

```bash
cmake -S compiler -B native-build -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release
cmake --build native-build -j 3
ctest --test-dir native-build --output-on-failure
cmake --install native-build --prefix /opt/triton2tpu/native
```

## 使用已安装的命令

单个受支持的 JIT 函数：

```bash
/opt/triton2tpu/gpu/bin/triton2tpu compile-kernel user_kernels.py \
  --function residual_activation --invocation add_relu.json \
  --data input.npz --output output/add --run
```

已有显式模型包（graph.json、layers/、weights.npz）：

```bash
/opt/triton2tpu/backend/bin/triton2tpu compile-model package/ \
  --data inputs.npz --output output/model --run
```

本项目已有 Triton ResNet18，权重/图片由用户显式提供，不读取旧实验目录：

```bash
/opt/triton2tpu/gpu/bin/triton2tpu compile-resnet18 \
  --checkpoint resnet18-f37072fd.pth --image dog.jpg \
  --output output/resnet18 --run
```

也可以提供遵循相同显式导出协议的模型源码：`--source triton_model.py --class-name TritonResNet18`。CPU 参考和 BN 准备目前针对标准 ResNet18，不是任意 Python 模型自动捕获。

三个命令均可用 --native-dir/--backend-python 覆盖环境变量。输出目录必须为新目录。--run 表示实际执行参考模型和 CModel；API 不知道任意用户函数的数学参考，编译成功与数值正确性仍分别验收。ResNet18 命令内置既有精度规则。

Python API：

```python
from triton2tpu import compile_kernel
model_path = compile_kernel(
    "user_kernels.py", "residual_activation", "add_relu.json", "output/add",
    backend_python="/opt/triton2tpu/backend/bin/python",
    native_dir="/opt/triton2tpu/native/bin", data="input.npz", run_model=True,
)
```

## 支持范围

静态 FP32 输入、单轴 grid、连续布局、明确不别名约定；逐元素 Add/Sub/Mul/ReLU/Add→ReLU，受限 batch1 NCHW Conv、MaxPool、GlobalAvgPool、常量 FC，以及显式连续 view。TTIR 来自 Triton 3.9.0；目标是 TPU-MLIR 1.30.2 的 CV181X BF16。等价但不同写法仍可能拒绝，不保留 GPU 分块性能，不保证任意 FP32/BF16 位级一致。

当前仍使用本项目受限 tt/top schema，通过独立进程接入官方工具；源码导出仍走 NVIDIA 编译链。未支持任意控制流、动态 shape、atomic、通用 tl.dot、自动混合模型捕获和透明 TPU JIT。

项目尚未选择公开再分发许可证；本候选仅作本地/内部验收，不自动授权公开上传。LLVM、Triton、PyTorch、TPU-MLIR 依赖遵循各自许可证；本发行包不重新打包其 wheel/共享库。Native 程序链接 MLIR/LLVM，其许可告知随原生包提供。

## 验收边界

干净验收是新建目录、新建两个虚拟环境、从发行物安装，脱离开发 checkout 运行。可以使用 uv 的下载缓存和已安装系统 LLVM/NVIDIA Driver；不等同于全新操作系统、容器矩阵或真实 TPU 板端验收。实际结果以 ACCEPTANCE.md 和 validation-report.json 为准，失败日志保留。
