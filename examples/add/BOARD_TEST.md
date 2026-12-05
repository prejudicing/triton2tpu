# Add + ReLU 板端手动测试

使用本目录的 [kernel.py](kernel.py)，手动走通：

```text
Triton Add + ReLU → TTIR → C++ Pass → Top IR
    → TPU-MLIR → model.cvimodel → 板端 model_runner → 输出与 NumPy 比较
```

计算内容是 `destination = maximum(left + right, 0)`，两个输入均为 FP32，形状为 `[1, 1, 1, 1025]`。`tile=256`、`grid=[5]`，最后一个 block 使用 mask 处理尾部。没有模型权重，输入数据在运行时传入。

本文沿用当前开发环境：电脑为 WSL，项目位于 `~/projects/triton2tpu`；板子地址为 `192.168.42.1`，用户为 `root`；SDK 已放到板子的 `/mnt/tpu/tpu-sdk-sg200x`，不需要重新上传 SDK。SSH/SCP 提示密码时输入板子的登录密码。

## 1. 电脑：编译样例

以下命令在 **WSL 终端**执行。使用项目已有的 `.venv`、`.venv-cmodel` 和原生编译器：

```bash
cd ~/projects/triton2tpu

uv run --locked triton2tpu compile-kernel examples/add/kernel.py \
  --function add_relu \
  --invocation examples/add/invocation.json \
  --native-dir "$PWD/compiler/build/generic" \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/add-board-manual
```

成功后打印 `model.cvimodel` 的绝对路径。该命令只编译，不运行 CModel 或板端推理。当前目标是 `cv181x`，内部计算使用 BF16，部署输入和输出接口保留 FP32。

输出目录必须尚未存在。如果重复测试，将本篇命令中的 `add-board-manual` 统一换成一个新名称，保留原来的日志和产物。

可查看这些阶段文件：

| 文件（均位于 `output/add-board-manual/`） | 内容 |
| --- | --- |
| `kernel.ttir` | 从真实 Triton 函数导出的 TTIR |
| `native-report.json` | 原生转换结果及参数到输入张量名的映射 |
| `model.top_origin.mlir` | C++ 转换产生的 Top IR |
| `model.top.mlir` | 官方优化后的 Top IR |
| `model.tpu.mlir` | 降低到 TPU 的 IR |
| `model.final.mlir` | 地址分配等后端处理后的 IR |
| `model.cvimodel` | 要传给板子的部署包 |
| `logs/` | 各编译阶段日志 |

## 2. 电脑：生成输入和预期输出

仍在 **WSL 的仓库根目录**执行：

```bash
uv run --locked python examples/add/make_input.py \
  --output output/add-board-manual/input-source.npz

uv run --locked python - <<'PY'
import json
from pathlib import Path
import numpy as np

out = Path("output/add-board-manual")
native = json.loads((out / "native-report.json").read_text())
with np.load(out / "input-source.npz") as source:
    inputs = {item["tensor"]: source[item["argument"]]
              for item in native["inputs"]}
    expected = np.maximum(source["left"] + source["right"], 0)

np.savez(out / "inputs.npz", **inputs)
np.save(out / "expected.npy", expected)
print("部署输入:", {name: (value.shape, str(value.dtype))
                      for name, value in inputs.items()})
print("预期输出:", expected.shape, expected.dtype)
PY
```

`make_input.py` 生成的小整数能被 BF16 精确表示，因此这个样例采用严格相等比较。这里的 NumPy 计算只用于测试，与编译流程分开。

注意输入名称：源码参数叫 `left/right`，编译器当前生成的部署输入名是 `X/Y`。上面的脚本读取 `native-report.json` 完成映射；板端需要的是 `inputs.npz`，不是 `input-source.npz`。

`python - <<'PY'` 表示把两行 `PY` 之间的内容交给 Python 执行。结束行 `PY` 必须独占一行，不缩进。本篇两段 Python 都在电脑执行，板子不需要安装 NumPy。

## 3. 电脑：传输部署包和输入

在 **WSL 终端**执行：

```bash
ssh root@192.168.42.1 'mkdir -p /mnt/tpu/add-board-manual'

scp -O output/add-board-manual/model.cvimodel \
  output/add-board-manual/inputs.npz \
  root@192.168.42.1:/mnt/tpu/add-board-manual/
```

首次连接时核对并接受板子的主机指纹。`scp -O` 使用传统 SCP 协议，适配当前板子没有 SFTP 服务的环境。

只传部署包和输入；`expected.npy` 留在电脑上用于比较。

## 4. 板子：执行 TPU 推理

先在 WSL 登录板子：

```bash
ssh root@192.168.42.1
```

**从这里开始，命令在板子的 SSH 终端执行：**

```bash
cd /mnt/tpu/tpu-sdk-sg200x
source ./envs_tpu_sdk.sh

./bin/model_runner \
  --model /mnt/tpu/add-board-manual/model.cvimodel \
  --input /mnt/tpu/add-board-manual/inputs.npz \
  --output /mnt/tpu/add-board-manual/outputs.npz \
  > /mnt/tpu/add-board-manual/runner.log 2>&1

echo "model_runner exit code: $?"
cat /mnt/tpu/add-board-manual/runner.log
ls -lh /mnt/tpu/add-board-manual/outputs.npz
```

应看到退出码为 `0`，并生成 `outputs.npz`。`model_runner` 调用 SDK 的 `libcviruntime.so`，由 runtime 驱动板端 TPU 执行；这是硬件运行，不是 WSL 的 CModel 仿真。

如果执行失败，先保留并查看 `runner.log`，此时不能判断板端验证通过。当前 SDK 的 runner 已确认可以启动，但这份文档编写时尚未执行模型；部署包与板端 runtime 的实际兼容性也由这次测试确认。该版 runner 不支持 `--help`，不要用它的退出码判断模型是否能运行。

退出 SSH，返回电脑终端：

```bash
exit
```

## 5. 电脑：取回真实输出和日志

在 **WSL 的仓库根目录**执行：

```bash
scp -O root@192.168.42.1:/mnt/tpu/add-board-manual/outputs.npz \
  output/add-board-manual/board-output.npz

scp -O root@192.168.42.1:/mnt/tpu/add-board-manual/runner.log \
  output/add-board-manual/board-runner.log
```

## 6. 电脑：比较板端输出与 NumPy 结果

仍在 **WSL 的仓库根目录**执行：

```bash
uv run --locked python - <<'PY'
from pathlib import Path
import numpy as np

out = Path("output/add-board-manual")
with np.load(out / "board-output.npz") as result:
    print("板端输出名称:", result.files)
    actual = result["result_f32"]
expected = np.load(out / "expected.npy")

print("实际输出:", actual.shape, actual.dtype)
print("预期输出:", expected.shape, expected.dtype)
print("最大绝对误差:", float(np.max(np.abs(actual - expected))))
np.testing.assert_equal(actual.shape, expected.shape)
np.testing.assert_equal(actual.dtype, expected.dtype)
np.testing.assert_array_equal(actual, expected)
print("板端 Add + ReLU 验证通过，1025 个元素全部精确一致")
PY
```

当前样例的部署输出名是 `result_f32`，可在 `model.final.mlir` 的 `module.outputs` 中查看。它与 Triton 输出指针名 `destination` 不同，也不是之前示意命令中的 `result`。

只有拿到板端真实输出并完成这一步比较，才能记录“板端 Add + ReLU 验证通过”。本次验证涵盖这个固定形状、固定输入的样例，不代表全部算子或模型已完成板端验收。
