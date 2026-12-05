# 板端自动测试工具

在 WSL 主机通过 SSH/SCP 上传 `.cvimodel` 和输入、调用板端官方 `model_runner`、取回真实输出。工具独立放在 `tools/board/`，供 Add、ResNet18 及后续模型复用，不属于编译器 wheel，不参与模型编译。

前提：已配置 SSH 密钥，`ssh root@192.168.42.1` 能免密登录；板端 SDK 位于 `/mnt/tpu/tpu-sdk-sg200x`。连接继承 `~/.ssh/config`，工具本身不修改主机指纹策略，使用 BatchMode 避免自动测试过程中等待密码。

## Python 接口

从仓库根目录运行自己的 Python 脚本时，可使用 `uv run --locked python -m my_test.your_test`；模块方式让仓库根目录可用于导入 `tools.board`。也可以在根目录用下面的 heredoc 直接运行：

```bash
uv run --locked python - <<'PY'
import numpy as np
from tools.board import BoardSession

board = BoardSession("192.168.42.1")
model = board.load("output/add-board-manual/model.cvimodel")
outputs = model.run("output/add-board-manual/inputs.npz")
np.testing.assert_array_equal(
    outputs["result_f32"], np.load("output/add-board-manual/expected.npy")
)
print("板端 Add + ReLU 验证通过")
print("本次结果和日志:", model.last_run)
model.close()
PY
```

`run()` 也接受 NumPy 字典；名称应使用部署输入名，而非原始 Triton 参数名：

```python
inputs = {"X": left, "Y": right}
outputs = model.run(inputs)
```

`outputs` 是 `{输出张量名: numpy.ndarray}`，保持 runner 返回的原始类型和形状，不隐式转换精度。当前 Add 样例返回 FP32 `result_f32`。其他模型的 BF16 输出若由 runner 保存为 uint16，得到的是 BF16 原始位值，需要在相应模型的比较脚本中解码。

需要分阶段计时时可使用 `model.run(inputs, profile=True)`：要求板端有 Python3，通过板端计时包装记录 runner 进程的实际墙钟时间，并取回 `timing.json`。`report.json` 同时记录目录创建、上传、SSH 执行和下载耗时。runner 时间包含进程启动、加载模型、文件读写和推理，不等于纯 TPU 推理时间。`board.measure_ssh_latency(10)` 返回 10 次 SSH 建连加空命令的耗时，日志保存在独立 probe 目录。

可多次 `model.run(inputs)`，或 `model.close()` 后再次 `board.load("新部署包.cvimodel")`。每次 load 使用唯一目录上传部署包，避免复用旧包或旧输出。输入需要预先完成对应模型的预处理；工具不调整 shape、不执行图像预处理、不计算参考值。

## 命令行

在仓库根目录运行，以下 Add 示例使用之前手动测试准备的数据：

```bash
uv run --locked python -m tools.board \
  output/add-board-manual/model.cvimodel \
  --input output/add-board-manual/inputs.npz \
  --expected output/add-board-manual/expected.npy \
  --output-name result_f32
```

省略 `--expected` / `--output-name` 就只执行推理和取回结果。`--host`、`--user`、`--sdk`、`--output` 可调整连接和本地结果位置。

## 文件与资源生命周期

- `board.load()` 上传部署包，不常驻加载 runtime 模型。每次 `run()` 启动一个官方 runner 进程，由它注册模型、执行和释放资源，因此总耗时包含模型加载。
- `model.close()` 删除这个句柄对应的板端文件，不删除其他模型、SDK 或系统库；本地输入、输出和日志一直保留在 `output/board-sessions/<模型ID>/`。
- 每次 run 的子目录包含 `inputs.npz`、`outputs.npz`、`runner.log`、传输日志和 `report.json`。`model.last_run` 指向最新一次运行目录。失败时抛出带日志路径的异常，不回退到主机或 CModel。
- `report.json` 的 passed 只表示传输和实际运行完成，精度验收由调用方单独完成。`wall_seconds` 包含输入传输、远程运行和输出取回，不等于 TPU 纯推理时间。
- 可使用 `with board.load(path) as model:`，正常退出自动 close；执行或比较出错时保留远端目录，便于排查。手动 close 可清理这些远端文件。

批量测试时，可先 load 一次部署包，再逐张 run 并收集结果。每次 `run` 仍重新启动 runner；需要常驻模型的批量计时可使用下面的 `run_batch`。

### 常驻模型的批量计时

另提供 `model.run_batch(inputs, warmup=3)`，一次上传所有预处理输入并运行板端 [resident_runner.py](resident_runner.py)。该脚本只用 Python 标准库和官方 C API，注册一次模型后逐张 Forward，结束时清理模型，不是长期运行的网络服务。

该入口限定单个 FP32 输入/输出的模型，`inputs` 是首维为测试数量的 NumPy 数组（ResNet18 为 `[N,3,224,224]`），返回 `(outputs, timing)`；输出展平成 `[N,输出元素数]`。每一行仍是一次 batch=1 推理，不会将整个 N 作为部署包的 batch。

`timing` 保存模型加载时间、逐张阻塞 forward 时间、输入复制到 runtime 缓冲到输出复制完成的时间；磁盘文件读写与网络通信不在这两个逐张计时内。结果和日志仍保存在 `model.last_run`，由 `model.close()` 清理远端文件。

## 当前验证记录

2026-12-05 最新1000张配对实板实验已完成：官方ONNX与自研TTIR路线分别完成1000张冷启动和1000张常驻推理，全部通过既定数值规则，冷/常输出uint32位模式一致。两路线Top-1均57.4%、Top-5均78.3%、预测一致率99.8%；官方/自研常驻forward平均47.678/47.688ms，冷启动进程平均161.459/160.821ms，不含SSH或解压/输入准备。

602MB输入通过gzip无损压缩，逐样本读取；[resident_runner.py](resident_runner.py)支持gzip输入，[cold_runner.py](cold_runner.py)在板端准备单样本NPZ后逐张启动官方runner，压缩处理不混入计时。完整方法及存储/计时边界见[配对实板实验](../../examples/resnet18/PAIRED_BOARD_TEST.md)。普通run/run_batch接口保持原义。

此前四平台100张实验与原始报告保留在[历史记录](../../docs/history/RESNET18_BOARD_100.md)，不再作为当前主结果。

2026-12-04 已在 `192.168.42.1` 实际验证：同一 Add 部署包上传后连续运行两次、close 后重新上传运行一次，以及更换输入再运行一次，共四次输出与 NumPy 精确一致。另用不存在的 SDK 路径验证远端执行失败会抛出异常并保留日志，随后清理该测试的远端文件。本地记录位于 `output/board-sessions/`；这段是早期Add验证；后续ResNet18实板结果见上方1000张记录。
