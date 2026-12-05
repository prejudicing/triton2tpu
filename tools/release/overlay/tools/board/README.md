# 板端运行工具

本工具与编译器分离，用 SSH/SCP 把已有 `.cvimodel` 和输入 NPZ 送到板端，通过官方 runner 执行并取回输出。需要板端 SDK、正确的动态库/loader 和事先配置的 SSH 密钥认证；连接遵循 `~/.ssh/config`。

在仓库根目录安装并 source `.local/env.sh` 后：

```bash
python -m tools.board output/add-board/model.cvimodel \
  --input output/add-board/inputs.npz \
  --host 192.168.42.1 --sdk /mnt/tpu/tpu-sdk-sg200x \
  --expected output/add-board/expected.npy --output-name destination
```

模型和输入准备见[Add 板测](../../examples/add/BOARD_TEST.md)。请按实际设备修改 host/user/sdk。SDK 不包含在 Python wheel 内，源码分支附带的版本见[第三方说明](../../third_party/README.md)。

Python 接口：

```python
from tools.board import BoardSession

board = BoardSession("192.168.42.1")
with board.load("output/add-board/model.cvimodel") as model:
    outputs = model.run("output/add-board/inputs.npz")
    print(outputs)
```

`load` 上传一次模型；普通 `run` 每次启动独立官方runner进程，因此不是常驻模型。`run_batch` 使用独立常驻runner，多次请求共享模型注册，支持分别记录拷贝和forward时间。它不改变部署包batch大小。

本地 `output/board-sessions/` 保留实际输入、输出及运行日志。`close` 清理当前会话对应的远端临时目录。Runtime执行与数值比较不会混入编译命令。

## 千图配对实验

项目最新实板对照使用1000张ImageNetV2，每类一张；官方ONNX和自研路线分别完成1000张冷启动、1000张常驻推理，全部通过既定数值规则。两路线Top-1均57.4%、Top-5均78.3%，预测一致率99.8%，冷/常输出逐位一致。

resident_runner.py支持gzip输入，cold_runner.py支持对逐样本输入启动独立官方runner；仅使用板端Python标准库。大规模输入的无损压缩、计时边界和完整实验工具见 [main的配对实板实验](https://github.com/prejudicing/triton2tpu/blob/main/examples/resnet18/PAIRED_BOARD_TEST.md)。普通BoardSession接口不改变模型输入精度或batch大小。
