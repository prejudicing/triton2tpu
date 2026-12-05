# Triton ResNet18

## 官方 ONNX 路线的板端对照

[onnx_board_test.py](onnx_board_test.py) 从原始 PyTorch checkpoint 导出 ONNX，再调用 TPU-MLIR 官方 `OnnxConverter` 生成 Top IR，复用相同的 CV181X/BF16 后端参数生成新的部署包。该路线不经过本项目的 TTIR 转换 Pass，不替换 ONNX 路线的 BN 折叠参数。

先有下面两轮实验的参考结果，再运行：

```bash
uv run --locked python examples/resnet18/onnx_board_test.py \
  --reference output/resnet18-board-100 \
  --baseline output/resnet18-cold-resident-100 \
  --output output/resnet18-onnx-board-100
```

默认重用同一批 100 张预处理输入和标签。脚本用 `.venv-cmodel/bin/python` 导出静态 opset13 ONNX（原始 eval 模型，`dynamo=False`、constant folding），先运行 ONNX checker，并对全部输入执行 ONNX Runtime 与原始 CPU 参考的 atol/rtol=5e-4 比较，然后生成 `.cvimodel`。

板端分两组，各 100 次、模型 batch=1：

- 常驻：官方 C API 注册一次，预热 3 次，连续计量阻塞 forward 和含拷贝的请求时间。
- 冷启动：每张启动一个新的官方 `model_runner`，在板端直接计量整个进程，不计 SSH/SCP。

输出目录中保存 `model.onnx`、`model.top_origin.mlir`、`model.top.mlir`、`model.tpu.mlir`、`model.final.mlir`、`model.cvimodel`、各阶段日志和 `compile-report.json`。板端输出、每张误差和汇总分别在 `onnx-*-logits.npy`、`samples.jsonl`、`report.json`、`SUMMARY.md`，失败时不回退到其他执行路线。

精度规则保持不变：板端对 CPU cosine≥.99 / relative L2≤.05，ONNX 和编译器两条实板路线之间 cosine≥.999 / relative L2≤.02；ONNX 的冷启动/常驻输出还要求逐位相同。两路线的耗时来自独立轮次，原有编译器轮次明确作为历史基线保留，不把小幅波动解释为性能提升，也不重新运行 CPU/GPU 的 300 个冷启动进程。图片集合与原始 checkpoint 的一致性会核对。

2026-12-05 已完成官方 ONNX 两组各 100 次实板测试，`output/resnet18-onnx-board-100/report.json` 为 completed 且全部数值规则通过。新部署包大小 23,842,936 字节；冷启动平均 160.409 ms、常驻 forward 47.721 ms、常驻请求含拷贝 48.516 ms；Top-1/Top-5 为 59%/78%，与编译器路线的 100 张 Top-1 预测完全一致。两路线输出平均 relative L2 为 0.3657%、最大 0.5348%，最低 cosine 0.999987182；ONNX 冷/常驻输出逐位相同。ONNX 实板相对 CPU 平均 relative L2 0.8875%、最大 1.5201%，没有以精度差异推断某条路线更优。

## 冷启动与常驻模型两组测试

[board_benchmark.py](board_benchmark.py) 复用上述验收保存的同一批输入、图片标签和权重，分别测试 CPU、PyTorch GPU、Triton GPU 和实际板端 TPU。先完成上一轮 100 张验收，再运行：

```bash
uv run --locked python examples/resnet18/board_benchmark.py \
  --reference output/resnet18-board-100 \
  --output output/resnet18-cold-resident-100
```

默认 100 张；用 `--limit 1` 和新的输出目录可先做单张检查。输出目录须尚未存在。运行期间各路线依次测试，避免它们相互争用设备；不要同时运行其他推理或性能测试。

| 模式 | CPU / GPU | 板端 TPU |
| --- | --- | --- |
| 进程冷启动 | 每张创建新 Python 进程，导入框架、读取参数、初始化设备、执行一次、保存结果并退出 | 每张创建新的官方 `model_runner` 进程，加载部署包、执行并退出 |
| 常驻 forward | 加载一次、预热 3 次，逐张计量同步 forward | 用官方 C API 注册模型一次、预热 3 次，逐张计量阻塞 `CVI_NN_Forward` |
| 常驻请求 | 输入拷贝（含 GPU H2D）、forward、输出拷贝（含 GPU D2H） | 将输入复制到 runtime 缓冲、Forward、复制输出 |

所有模式均为模型 batch=1。图片预处理提前完成；常驻计时不包含文件读取、保存结果、模型加载、网络传输。冷启动计量各自机器上完整子进程的墙钟时间，不包含 SSH/SCP。CPU/GPU 的框架导入、CUDA 初始化等成本被保留，TPU 则使用官方 C++ runner，因此比较的是当前部署方案的启动成本，不能等同于硬件本身速度。各平台精度也不同：CPU/GPU FP32（关闭 TF32），TPU 内部 BF16。

这里的“冷启动”是**新进程**，不清理系统文件缓存，不清理 Triton 磁盘编译缓存；常驻组先运行，已为相同 specialization 准备编译缓存。首次无缓存 JIT 编译的成本不混进此组结果。冷启动不执行额外预热。

板端常驻 runner 是 [tools/board/resident_runner.py](../../tools/board/resident_runner.py)，只依赖板端 Python 标准库，用 `ctypes` 调用 SDK 的 `libcviruntime.so`，没有引入板端 PyTorch 或 NumPy，也没有重新实现算子。通用接口为 `BoardModel.run_batch()`，这里的 batch 指连续的一批测试请求，不改变 `.cvimodel` 的 batch 大小。

结果保存在指定输出目录：

- `SUMMARY.md`：两组平均耗时、误差与准确率对照。
- `report.json`：实时进度、每组 mean/median/P95/min/max、每张计时、版本、数值验收状态。
- `*-logits.npy` / `*-errors.json`：每组完整输出、每张相对 CPU 的数值误差。
- `*-cold-000.*` 等：每个独立冷启动子进程的日志、输出和内部阶段计时。
- `board/`：板端模型、输入上传记录、原始输出、C API 常驻日志及官方冷启动 runner 日志。

最终还核对同一路线的冷启动/常驻输出：板端要求逐位相同，CPU/GPU 使用已有 FP32 atol/rtol=5e-4；各组与 CPU 参考的数值规则和前面的 100 张验收相同。原始输入和先前实验结果保持不变。

2026-12-05 已核对完整结果：`output/resnet18-cold-resident-100/` 中四条路线的冷启动、常驻组均各完成 100 张，全部通过数值验收；同一路线两种模式的 logits 均逐位相同。

| 路线 | 冷启动完整进程平均 ms | 常驻 forward 平均 ms | 常驻请求含拷贝平均 ms |
| --- | --- | --- | --- |
| PyTorch CPU（4 线程） | 1676.720 | 25.255 | 25.316 |
| PyTorch GPU（RTX 3060） | 2742.834 | 3.133 | 3.403 |
| Triton GPU（RTX 3060） | 2616.144 | 10.264 | 10.626 |
| 板端 TPU | 160.213 | 47.704 | 48.447 |

两种模式下，CPU/GPU Top-1 均为 58%，板端为 59%，Top-5 均为 78%。板端相对 CPU 平均 relative L2 0.8896%、最大 1.4987%。CPU/GPU 冷启动的大部分耗时是 Python/框架/设备初始化，不能据此得出 TPU 算力优于 GPU 的结论。完整 P95、逐样本误差、版本和日志见输出目录。

## 实际板端验收（100 张图片）

[board_test.py](board_test.py) 复用 [BoardSession](../../tools/board/README.md)，对同一批预处理输入比较实际 TPU、原始 PyTorch CPU、PyTorch CUDA 和手写 Triton CUDA 的 logits、Top-1/Top-5 及耗时。

在 WSL 的仓库根目录执行；使用已下载的 ImageNetV2 数据和现有预训练部署包，无需重新编译：

```bash
uv run --locked python examples/resnet18/board_test.py \
  --dataset 04-resnet18-validation/datasets/imagenetv2-matched-frequency \
  --model output/resnet18-pretrained/model.cvimodel \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --output output/resnet18-board-100
```

默认从每类一张的 1,000 张平衡清单中用 seed=42 无放回选取 100 张，覆盖 100 个类别；不是反复推理同一张图片。`--limit` 改变样本数，`--seed` 改变选样。当前单次推理 batch=1。重复测试请换一个新的输出目录。

CPU 参考使用 `.venv-cmodel/bin/python`（含 Pillow/TorchVision），GPU 参考使用启动脚本的项目 Python；原始权重运行保留 BN 的 PyTorch 模型，Triton GPU 使用部署目录的 `weights.npz`（可用 `--weights` 指定），各路线必须对应同一份 checkpoint。脚本不安装依赖、不修改部署包；GPU 测试需要可用 CUDA GPU。

测试会先完成 CPU/GPU 参考，随后上传一次部署包，逐张调用板端 runner。每张记录最大/平均绝对误差、relative L2、cosine、Top-5 及计时，完成后输出：

| 文件 | 内容 |
| --- | --- |
| `SUMMARY.md` | 准确率和平均/P95 耗时 |
| `report.json` | 实时进度、误差汇总、数值规则、超限样本和最终环境信息 |
| `samples.jsonl` | 每张样本的标签、预测、误差和计时 |
| `selection.json` | 本次 100 张的固定样本清单及原始图片哈希 |
| `inputs.npy`、`*-logits.npy` | 各路线共同输入与完整输出 |
| `cpu-reference.log`、`gpu-reference.log` | 参考计算日志 |
| `ssh-latency.json` | 10 次 SSH 空命令耗时 |
| `board/<模型ID>/run-*/` | 每次实际板端运行的输入、原始输出、计时和完整 runner 日志 |

沿用项目既有目标数值规则：板端相对每条 FP32 参考的 cosine ≥ 0.99、relative L2 ≤ 0.05；GPU 相对 CPU 另用 atol/rtol=5e-4。全部样本都会记录，预测类别不一致不会提前停止；`status=completed` 表示运行结束，`numerical_policy_passed` 单独表示数值验收。Top-1/Top-5 对真实标签统计，排序同分按类别编号升序。100 张只适合作为初步验收，不代表全量数据集准确率。

### 时间如何理解

- CPU：常驻模型、预热后单张 forward 的主机墙钟时间；默认 4 线程。
- PyTorch GPU / Triton GPU：FP32、关闭 TF32，各预热 3 次；记录同步完成的 forward 墙钟时间和 CUDA Event 时间，不计 H2D/D2H、图片预处理或首次 JIT。
- 板端 runner：在板子的 Python3 中直接计量 runner 进程耗时，**不包含 SSH 网络传输**，但包含进程启动、模型加载、NPZ 读写和实际推理。这不是纯 TPU kernel 时间，也不是常驻模型推理时间。
- 板端端到端：记录目录创建、输入上传、SSH 执行、输出下载、计时文件下载和整体墙钟时间；首次部署包上传不在每张时间里。
- SSH 空命令耗时含建连、认证及远程命令执行，**不是纯网络 RTT**。脚本直接测量板端 runner 时间，因此不需要用平均 SSH 延迟去减总时间；文件传输和模型加载开销也不能通过这个减法消除。

这些数字用于解释当前开发测试链路的耗时，不据此声称 TPU 相对 CPU/GPU 的硬件加速比。`report.json` 同时记录不同路线的 PyTorch 版本和设备。

2026-12-04 已实际完成上述 100 张验收，结果在 `output/resnet18-board-100/`：全部通过既有数值规则；CPU/PyTorch GPU/Triton GPU Top-1 均 58%、Top-5 均 78%，板端 Top-1 59%、Top-5 78%；板端与 CPU Top-1 一致 97/100，平均 relative L2 0.8896%、最大 1.4987%。板端 runner 平均 162.755 ms，完整调用平均 1809.164 ms；CPU forward 24.588 ms、PyTorch GPU 3.394 ms、Triton GPU 10.345 ms。一次 Add 回归在该轮运行期间执行，原始计时全部保留，详见报告备注；这轮用于正确性验收，不作为独占性能基准。此前单张 smoke 记录在 `output/resnet18-board-smoke/`。

## 仅编译

完成安装并 source `.local/env.sh` 后，在仓库根目录下载权重并编译：

```bash
mkdir -p assets/weights
curl -fL https://download.pytorch.org/models/resnet18-f37072fd.pth \
  -o assets/weights/resnet18-f37072fd.pth

triton2tpu compile-resnet18 \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --input-shape 1 3 224 224 \
  --output output/resnet18-pretrained
```

输出为 `output/resnet18-pretrained/model.cvimodel`。权重下载约 45 MB，需要联网；重复编译需指定新的输出目录。此命令只加载参数、折叠 BN、静态导出 TTIR/图/契约，并调用 C++ 编译器和 TPU-MLIR。无需图片，不执行 CPU/GPU 推理或 CModel，不比较数值。

当前只支持 batch=1、3 通道 FP32 NCHW 输入；默认形状为 1×3×224×224。本分支不携带权重或历史导出包。

## 独立示例验证

```bash
python examples/run.py --case resnet18
```

自动生成受控权重和图片。先编译，再由示例脚本独立执行 CPU/GPU 参考及 Top/Tpu/CModel，比较数值。生成参数只用于检查计算正确性，不代表预训练模型分类准确率。

使用上述下载的预训练参数和自己的图片（将 `/absolute/path/dog.jpg` 替换为实际图片路径）：

```bash
python examples/run.py --case resnet18 \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --image /absolute/path/dog.jpg
```

编译产物在输出目录的 `resnet18/`，参考结果及验证报告在独立的 `resnet18-validation/`。`verify.py` 承担 CPU 参考和目标执行，`gpu_reference.py` 承担 GPU 参考，两者均不属于编译入口。

## 实现

[PyTorch 参考](../../src/triton2tpu/_resnet/model.py)、[Triton 网络执行/静态导出](../../src/triton2tpu/_resnet/triton_model.py)、[网络连接](../../src/triton2tpu/_resnet/triton_topology.py)、[卷积](../../src/triton2tpu/_resnet/triton_conv_kernels.py)、[池化/FC](../../src/triton2tpu/_resnet/triton_head_kernels.py)。

这是显式 topology/export 协议，不是任意 Python 模型捕获。`--source` / `--class-name` 可提供实现 `export(directory, input_shape=..., cuda_arch=...)` 的类；权重准备仍针对标准 ResNet18。
