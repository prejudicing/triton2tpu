# 命令和 Python API

安装后 source 安装目录中的 `env.sh`，它配置原生工具路径、后端解释器和命令路径。无需手工调用后端内部模块。

## 命令

通用静态模型接口：`triton2tpu compile model.py --entry model --input x=1,1,1,1025 ...`，无需手写调用 JSON，详见 [通用导出接口](GENERIC_EXPORT.md)。

- `triton2tpu compile-kernel`：编译一个受支持的 JIT 函数。
- `triton2tpu compile-model`：编译已有的显式 TTIR 模型包。
- `triton2tpu compile-resnet18`：从 checkpoint 和静态输入形状编译已适配的 Triton ResNet18。

使用 `triton2tpu <命令> --help` 查看参数。四个命令均支持 `--output`、`--native-dir` 和 `--backend-python`。通常不需要最后两个参数，安装配置已设置 `TRITON2TPU_NATIVE_DIR` 和 `TRITON2TPU_BACKEND_PYTHON`。

## Python API

```python
from triton2tpu import compile_kernel
model_path = compile_kernel(
    "your_kernel.py", "your_function", "invocation.json", "output/my-kernel",
    backend_python="/absolute/path/install/backend/bin/python",
    native_dir="/absolute/path/install/native/bin",
)
```

同样提供 `compile_source`、`compile_model` 和 `compile_resnet18`。这些是显式编译接口，不会透明替换原来的 `kernel[grid](...)` 调用。

## 输入与输出

单 kernel 输入包括源码、函数名、调用描述，以及可选的冻结参数 NPZ（CLI `--weights` / API `weights=`）。只需提供常量，运行时输入不属于编译输入。NPZ 使用参数名称作为 key；参数 shape/dtype 必须与调用描述匹配。例子见 `examples/add/`。

模型包输入包括 `graph.json`、`layers/<节点>/contract.json`、各 kernel 真实 TTIR 和 `weights.npz`。图连接与调用契约是明确输入，编译器仍会检查实际 TTIR 语义，不能仅靠标签声明计算。

编译结果目录保留 `.cvimodel`、实际 IR、权重副本和命令日志。编译接口不执行模型、参考计算或数值比较，不提供 `--run` / `run_model`。

ResNet18 使用 `--checkpoint model.pth --input-shape 1 3 224 224`；当前仅支持 batch=1、3 通道、FP32 NCHW 静态输入，默认形状为 1×3×224×224。Python API 为 `compile_resnet18(checkpoint, output, backend_python=..., input_shape=(1, 3, 224, 224))`。自定义 `--source` 类需提供 `export(directory, input_shape=..., cuda_arch=...)` 协议。

需要验证时单独运行 `python examples/run.py`。它先调用纯编译接口，再用 `examples/` 中的独立脚本运行 CPU/GPU/Top/Tpu/CModel 并比较结果；执行需要图片和相应设备。

## 依赖环境

GPU 环境为 Python3.11.17 / Triton3.9.0 / torch2.15.0；后端为 Python3.10.22 / TPU-MLIR1.30.2 / CPU torch2.10.0+cpu。两环境以独立进程通信，不混合 MLIR 库。原生工具依赖系统 libLLVM.so.20.1、glibc和libstdc++，当前平台为Ubuntu24.04 x86_64。

## 排错

- 安装失败：查看安装目录 `logs/` 和 `install-report.json`。
- 编译失败：查看输出目录 `report.json`、`logs/` 及对应后端报告。
- 不支持的IR/访存/shape会拒绝，不会静默改走其它计算路径。
- 已有输出目录不覆盖，换新目录重试。

## 许可证与分发

自有项目代码为 [Apache-2.0](../LICENSE)，ResNet18参考实现保留BSD-3-Clause；包元数据相应声明Apache-2.0 AND BSD-3-Clause。源码及安装产物附带 [NOTICE](../NOTICE)、[第三方许可说明](../THIRD_PARTY_NOTICES.md)和licenses/。第三方SDK及CUDA组件不由本项目重新授权，SDK整包再分发授权仍待确认。
