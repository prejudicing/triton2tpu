# Add + ReLU 板端测试

编译发生在主机，板端官方 Runtime 加载 `.cvimodel` 并接收运行时输入。主机上的 NumPy 用来比较返回结果；板上不需要 PyTorch/Triton。

## 主机编译与准备输入

安装并 source `.local/env.sh` 后，在仓库根目录：

```bash
triton2tpu compile-kernel examples/add/kernel.py \
  --function add_relu --invocation examples/add/invocation.json \
  --output output/add-board
python examples/add/make_input.py --model-dir output/add-board \
  --output output/add-board/inputs.npz --expected output/add-board/expected.npy
```

make_input.py 读取 native-report.json，将源码 left/right 映射为部署输入名 X/Y。板端接收的是映射后的 inputs.npz。这里使用随示例提供的单 kernel AOT 契约；从用户模型调用自动生成契约见[通用接口](../../docs/GENERIC_EXPORT.md)。

## 准备板端 SDK

SDK 来源和架构要求见[第三方说明](../../third_party/README.md)。以下示例板子地址192.168.42.1，用户root；按你的实际配置修改。先确认 SSH 能连接，再执行：

```bash
ssh root@192.168.42.1 'mkdir -p /mnt/tpu'
scp -O -r third_party/tpu-sdk-sg200x root@192.168.42.1:/mnt/tpu/
```

SDK 已存在且匹配时无需重复传输。独立自动调用工具使用 SSH BatchMode，需要事先配置密钥认证；手工 scp/ssh 可按本机配置认证。

## 上传、执行、取回

```bash
ssh root@192.168.42.1 'mkdir -p /mnt/tpu/add-example'
scp -O output/add-board/model.cvimodel output/add-board/inputs.npz \
  root@192.168.42.1:/mnt/tpu/add-example/
ssh root@192.168.42.1
```

在板端终端执行：

```sh
cd /mnt/tpu/tpu-sdk-sg200x
export LD_LIBRARY_PATH="$PWD/lib:$PWD/opencv/lib:$PWD/flatbuffers/lib:${LD_LIBRARY_PATH:-}"
export PATH="$PWD/bin:$PATH"
cd /mnt/tpu/add-example
model_runner --model model.cvimodel --input inputs.npz --output outputs.npz
exit
```

回到主机终端取回并比较：

```bash
scp -O root@192.168.42.1:/mnt/tpu/add-example/outputs.npz output/add-board-output.npz
python examples/check.py --expected output/add-board/expected.npy \
  --actual output/add-board-output.npz --key destination
```

本例输出名为 destination。上述 Python/NumPy 比较在主机执行。也可使用[板端自动调用工具](../../tools/board/README.md)进行独立加载与运行。
