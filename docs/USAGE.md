# 命令和 Python API

安装后 source 安装目录中的 `env.sh`，它配置原生工具路径、后端解释器和命令路径。无需手工调用后端内部模块。

## 命令

- `triton2tpu compile-kernel`：编译一个受支持的 JIT 函数。
- `triton2tpu compile-model`：编译已有的显式 TTIR 模型包。
- `triton2tpu compile-resnet18`：从原始 checkpoint/图片准备并编译已适配的 Triton ResNet18。

使用 `triton2tpu <命令> --help` 查看参数。三个命令均支持 `--output`、`--run`、`--native-dir` 和 `--backend-python`。通常不需要最后两个参数，安装配置已设置 `TRITON2TPU_NATIVE_DIR` 和 `TRITON2TPU_BACKEND_PYTHON`。

## Python API

```python
from triton2tpu import compile_kernel
model_path = compile_kernel(
    "your_kernel.py", "your_function", "invocation.json", "output/my-kernel",
    backend_python="/absolute/path/install/backend/bin/python",
    native_dir="/absolute/path/install/native/bin",
    data="inputs.npz", run_model=True,
)
```

同样提供 `compile_model` 和 `compile_resnet18`。这些是显式编译接口，不会透明替换原来的 `kernel[grid](...)` 调用。

## 输入与输出

单 kernel 输入包括源码、函数名、调用描述，以及所需的输入/冻结参数 NPZ。NPZ 使用参数名称作为 key；数据 shape/dtype 必须与调用描述匹配。例子见 `examples/add/`。

模型包输入包括 `graph.json`、`layers/<节点>/contract.json`、各 kernel 真实 TTIR 和 `weights.npz`。图连接与调用契约是明确输入，编译器仍会检查实际 TTIR 语义，不能仅靠标签声明计算。

编译结果目录保留 `.cvimodel`、实际 IR、输入/权重副本和命令日志。`--run` 时还保存各阶段的真实输出；编译成功、软件执行成功和数值一致分别判断。`compile-resnet18` 自带该模型的CPU/GPU/目标精度规则，普通kernel需与自己的参考结果比较。

## 依赖环境

GPU 环境为 Python3.11.17 / Triton3.9.0 / torch2.15.0；后端为 Python3.10.22 / TPU-MLIR1.30.2 / CPU torch2.10.0+cpu。两环境以独立进程通信，不混合 MLIR 库。原生工具依赖系统 libLLVM.so.20.1、glibc和libstdc++，当前平台为Ubuntu24.04 x86_64。

## 排错

- 安装失败：查看安装目录 `logs/` 和 `install-report.json`。
- 编译失败：查看输出目录 `report.json`、`logs/` 及对应后端报告。
- 不支持的IR/访存/shape会拒绝，不会静默改走其它计算路径。
- 已有输出目录不覆盖，换新目录重试。
