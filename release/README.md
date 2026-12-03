# 构建与安装 0.1.0rc2

从发布分支 clone 的完整入口见[根 README](../README.md)。安装不需要开发阶段目录：

```bash
python3 release/setup.py
source .local/env.sh
```

默认在线按锁文件安装；已有缓存可添加 `--offline`。`--prefix` 指定新安装目录，`--mlir-dir` 指定 LLVM/MLIR 20.1.2 SDK。工具运行平台当前固定为 Ubuntu 24.04 x86_64。

## 依赖与交付边界

- `environments/gpu`：Python 3.11.17、Triton 3.9.0、torch 2.15.0、NumPy 1.24.3。
- `environments/backend`：Python 3.10.22、TPU-MLIR 1.30.2、torch 2.10.0+cpu、TorchVision 0.25.0+cpu、NumPy 1.24.3。
- 完整直接和传递依赖由各自 `pyproject.toml` / `uv.lock` 固定；两环境不混合 MLIR/动态库。上游包依赖较多，这里优先可复现，不声称最小依赖集合。
- 系统需要 CMake、Ninja、C++17、LLVM/MLIR 20.1.2 SDK；原生工具依赖系统 `libLLVM.so.20.1`、glibc、libstdc++ 及 LLVM 的依赖，不是任意 Linux 通用二进制。
- `.local/` 包含安装后的 gpu/backend/native 和 env.sh；`release/dist/` 包含 wheel、平台原生工具包、源码包、manifest 和 SHA256SUMS，均按需生成，不提交。
- wheel 不携带 LLVM、CUDA、TPU-MLIR、权重或数据集；源码包保留真正的语义 fixture/测试，不包含旧实验运行结果。
- ResNet18 源码直接维护在 `src/triton2tpu/_resnet/`，构建不会从教学/阶段目录复制和替换 import。

## 已安装接口

```bash
triton2tpu compile-kernel user_kernel.py --function add \
  --invocation invocation.json --data inputs.npz --output output/add --run
triton2tpu compile-model model-package/ \
  --data inputs.npz --output output/model --run
triton2tpu compile-resnet18 \
  --checkpoint resnet18-f37072fd.pth --image dog.jpg --output output/resnet18 --run
```

三个入口均支持 `--native-dir` 和 `--backend-python`，或由 `TRITON2TPU_NATIVE_DIR` / `TRITON2TPU_BACKEND_PYTHON` 提供。`env.sh` 已设置它们。输出目录必须是新目录。

```python
from triton2tpu import compile_kernel
path = compile_kernel(
    "user_kernel.py", "add", "invocation.json", "output/add",
    backend_python="/absolute/path/install/backend/bin/python",
    native_dir="/absolute/path/install/native/bin",
    data="inputs.npz", run_model=True,
)
```

`compile-model` 接收显式模型包：graph.json、layers/*/contract.json、真实 TTIR、weights.npz。`compile-resnet18` 重新准备该模型的输入、BN 折叠、真实 GPU 导出和 CPU 参考，再调用 C++ 和官方后端。`--source` / `--class-name` 可提供相同导出协议的模型，CPU 准备仍针对标准 ResNet18。

## 构建与验收

```bash
python3 release/build.py --offline
python3 release/accept.py --dist release/dist --offline \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --image /absolute/path/dog.jpg
```

不具备完整缓存时去掉 `--offline`。每次验收新建独立工作区，清理环境变量，从发行包安装/源码重建，并验证已安装 CLI、单 kernel、显式模型包和 ResNet18。报告明确区分源码 198 项与同组原生工具检查，不重复计为新增用例。

新环境验证仍共享操作系统、LLVM SDK、GPU Driver，可使用 uv 下载缓存；不等同于新操作系统/容器矩阵或真实板端通过。历史 rc1 保留原标签，本轮结构整理作为 rc2，不覆盖旧验收结论。
