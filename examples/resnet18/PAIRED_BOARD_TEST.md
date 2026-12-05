# ResNet18：1000张双路线实板对照

本实验用ImageNetV2 MatchedFrequency的balanced-1000子集，1000类每类一张、seed42固定顺序。batch=1、输入FP32 NCHW、内部CV181X BF16。两条路线使用同一checkpoint和同一份预处理输入。

## 执行

从main开发主线根目录执行，先将数据集参数改为实际目录；其中应含`subsets/balanced-1000.jsonl`及清单对应图片。需要已有GPU环境、独立CPU后端环境、MLIR原生工具、板端SDK和SSH密钥认证。

```bash
uv run --locked python examples/resnet18/paired_board_test.py \
  --dataset /path/to/imagenetv2-matched-frequency \
  --checkpoint assets/weights/resnet18-f37072fd.pth \
  --count 1000 \
  --output output/resnet18-paired-board-1000-reproduce
```

`--host`、`--sdk`、`--backend-python`、`--native-dir`可覆盖实际设备/工具位置。输出目录须尚未存在。

默认重新编译两条路线并运行主机参考。官方路线从原始eval模型导出opset13 ONNX，经官方OnnxConverter→Top及官方后端生成部署包，不经过TTIR Pass；自研路线从Triton导出真实TTIR，经过C++转换/图组装及同一官方后端。两者不人为统一BN折叠参数，继续观察真实部署差异。

PyTorch CPU FP32为独立数值基准；PyTorch GPU和Triton GPU参考均关闭TF32，对CPU以atol/rtol=5e-4核对。ONNX Runtime也对全部1000输入核对CPU参考。主机参考耗时不作为两条TPU路线的性能指标。

## 板端输入与计时

1000张预处理FP32输入共602,112,000字节，超过当前板端可用存储；使用gzip无损压缩，远端逐样本读取，不解压出完整大文件。两条路线采用同一压缩文件；上传SHA256及解压后完整输入SHA256均核对。输入不降采样、不降精度、不重复取少量图片。

每条路线先做两张图预检，将压缩常驻/批量冷启动的结果与原逐张runner逐位比较。预检不纳入正式1000个样本计时。

- **常驻模式**：每个模型一次注册，预热3次；通过官方CVI_NN_Forward逐张执行，单独记录阻塞forward和包含输入/输出内存拷贝的请求时间。文件读取、gzip解压在计时前。
- **进程冷启动**：每张启动一个新的官方model_runner，板端父进程直接测量spawn到exit；包含模型加载、NPZ读写和推理。gzip解压和输入NPZ准备发生在计时前；进程结束后解析输出。
- 冷启动不额外预热，但保留OS文件缓存；常驻先于冷启动，不能声称是首次无缓存启动。NPZ使用固定合法ZIP日期，兼容未设置RTC的板卡，不改变板端系统时钟。
- 不包括SSH/SCP、图片预处理和编译。不把网络均值从总耗时相减，也不把整次请求墙钟误称为纯NPU kernel时间。
- 正式测量按自研路线、官方路线依次运行，不并发争用TPU；未锁定频率，不据小幅耗时差异宣称性能提升。

## 数值与分类规则

- 各路线相对CPU：cosine≥.99、relativeL2≤.05。
- 两路线互相比较：cosine≥.999、relativeL2≤.02。
- 同一路线冷启动/常驻输出要求逐位一致。
- Top-1/Top-5与真实标签比较，使用stable负分数排序；同分按类别编号升序，Top-1等同argmax。
- 准确率差异和数值规则分别记录；预测类别不同不提前停止。数值超限不放宽阈值，仍保留所有样本供分析。

## 输出与失败记录

`report.json`与`SUMMARY.md`记录进度、准确率、每个模式计时分布、误差分布、模型/输入/脚本指纹和冷常一致性；`samples.jsonl`记录全部样本预测、标签及误差。各阶段IR、权重及编译日志在compiler/与onnx/；原始板端输出、计时与runner日志在board/。

`--prepared <先前输出目录>`显式复用已通过的编译与主机参考阶段，核对选样、checkpoint和各复用文件SHA，单独重跑板端实验；不会把未通过的编译当成成功，也不会覆盖原失败目录。首次正式复验因SSH警告混入SHA日志、板端时钟早于ZIP最小时间的两次工具失败分别保留，均发生在正式1000张测量之前。

本次最终产物位于`output/resnet18-paired-board-1000-verified/`，其主机准备来源为同次任务的`output/resnet18-paired-board-1000-final/`。旧100张报告及方法保留在[历史记录](../../docs/history/RESNET18_BOARD_100.md)，不与1000张混合统计。实际结果以最终completed报告为准。

## 本次完成结果

最终报告状态completed、数值规则true；两路线×两模式×1000张共4000次正式样本推理完成。ONNX/自研Top-1均57.4%、Top-5均78.3%；Top-1一致998/1000，不同2张均为双方错误，正确574张完全相同。冷/常驻输出通过FP32的uint32视图逐位检查。

| 路线 | 冷启动平均ms | 冷启动P95 ms | 常驻forward平均ms | 常驻forward P95 ms |
| --- | --- | --- | --- | --- |
| 官方 ONNX → TPU | 161.459 | 167.293 | 47.678 | 47.782 |
| Triton2TPU → TPU | 160.821 | 166.449 | 47.688 | 47.788 |

跨路线平均relativeL2 0.3707%、P95 0.4593%、最大0.6164%，最低cosine .999982430。Top-5集合一致率97.9%，不等同于Top-5准确率。独立重统计命令：

```bash
.venv-cmodel/bin/python examples/resnet18/analyze_paired_board.py   --directory output/resnet18-paired-board-1000-verified
```

该复核重新计算全部输出的分类/误差/计时样本数，核对报告，并生成analysis.json；不会重新执行模型或替换原始输出。
