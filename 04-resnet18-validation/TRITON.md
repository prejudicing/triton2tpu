# 真实预训练权重的 Triton ResNet18

已实现完整的 `stem → 8 BasicBlock → GlobalAvgPool → Flatten → FC`，加载第四阶段同一份官方预训练权重、使用同一批预处理输入。在 RTX 3060 上执行实际 Triton GPU Kernel，三张图片均通过逐节点 FP32 对照，Top-5 索引和排序与原始 PyTorch 基准一致。

本文记录 GPU 实现和 TTIR 部署准备。后续已完成这份真实权重的 [Top/Tpu/CModel 与官方 ONNX 路线对比](CMODEL.md)。第三阶段受控权重的 CModel 成功记录保持不变。

## 实现文件

| 文件 | 职责 |
| --- | --- |
| [prepare_folded.py](prepare_folded.py) | 在 CPU 环境折叠 20 个真实 eval BN，验证原始模型，并记录独立 TorchVision 的全部 49 个节点 |
| [triton_model.py](triton_model.py) | GPU forward；只用 Tensor 分配、搬运和 view，数值操作由 Triton Kernel 执行 |
| [run_triton.py](run_triton.py) | 串联准备、GPU 推理、数值对照与实际 IR 导出 |
| [numerics.py](numerics.py) | 固定 FP32 比较规则和误差统计 |

模型复用第三阶段已验证的拓扑、Triton Conv/Pool/FC/Add/ReLU Kernel 和 TTIR 分析器。卷积/FC 使用 FP32 乘法与累加，关闭 `enable_fp_fusion`；没有用 `torch.nn`、cuDNN 或 PyTorch 计算算子替代 GPU 网络节点。Softmax 仅在 CPU 上展示预测概率，不属于模型 logits 路径。

拓扑含 20 Conv、17 ReLU、8 Add、MaxPool/GlobalAvgPool 各一个、Flatten/FC 各一个，共 49 个计算或视图节点，执行 48 个 Triton Kernel。输入固定 batch1、NCHW `[1,3,224,224]`，输出 logits `[1,1000]`。当前优先保证转换语义，不作 GPU 性能优化或性能结论。

## 真实 BN 如何处理

原始 `assets/weights/` 和 `results/pytorch-fp32/` 保留完整训练参数及 20 个 BN，不作覆盖。`prepare_folded.py` 在新的结果目录加载原始 eval 模型，用 PyTorch 的 `fuse_conv_bn_eval` 折叠以下配对：

- stem 的 `conv1 + bn1`；
- 八个块各自的 `conv1 + bn1`、`conv2 + bn2`；
- 三个投影分支的 `downsample.0 + downsample.1`。

```text
s  = gamma / sqrt(running_var + eps)
Wf = W * s
bf = beta + (b - running_mean) * s
```

原 Conv 没有 bias，公式中的 b 为零。折叠后的 Conv 具有真实、通常非零的 bias，20 个 BN 替换为 Identity；Triton 图不新增 BN Kernel。`folded/folds.json` 保存每个绑定和实际 eps，`weights.npz` 保存折叠后的 42 个 FP32 权重/bias 数组，Conv 为 OIHW、FC 为 OI。

CPU 参考仍由独立 TorchVision ResNet18 forward 执行。通过 hooks 保存 Conv、ReLU、投影和残差输出；Add 在块内第二次 ReLU 之前捕获，避免 inplace ReLU 覆盖参考值。额外比较原始 PyTorch 的 12 个检查点，先确认真实 BN 折叠等价性，再验证 GPU 实现。

## 验证结果与规则

使用预先固定的 FP32 规则 `abs(actual-ref) <= atol + rtol*abs(ref)`：

| 比较 | atol | rtol |
| --- | ---: | ---: |
| 折叠 CPU → 原始 CPU，12 检查点 | 1e-4 | 1e-4 |
| Triton GPU → 折叠 CPU，49 节点 | 5e-4 | 5e-4 |
| Triton GPU → 原始 CPU，12 检查点 | 5e-4 | 5e-4 |

真实浮点参数的折叠和累加顺序存在舍入差异，因此不再使用受控整数实验的“误差必须为零”。这些规则只用于此处 FP32 对照，不作为未来 BF16 目标容差。

| 图片 | 全部 49 节点最大绝对误差，vs 折叠 CPU | logits 最大绝对误差，vs 原始 CPU | Top-1 |
| --- | ---: | ---: | --- |
| hub-dog | 3.207e-5 | 1.431e-5 | Samoyed |
| vision-dog1 | 2.193e-5 | 1.049e-5 | Pembroke |
| vision-dog2 | 2.861e-5 | 1.144e-5 | German shepherd |

三张图片的所有节点/检查点均通过比较，Top-5 的五个类别及顺序均一致。折叠 CPU 相对原始 CPU 的全部检查点最大绝对误差为 `3.386e-5`。这属于三张真实输入的正确性验证，不是 ImageNet 分类准确率评测。

## 部署准备产物

打开 [产物索引](results/triton-first/INDEX.md)、[GPU 报告](results/triton-first/report.json) 和 [BN 折叠报告](results/triton-first/folded/report.json)。

```text
results/triton-first/
├── folded/
│   ├── folds.json            # 20 个 Conv/BN 绑定及 eps
│   ├── weights.npz           # 折叠后的 FP32 参数
│   └── <sample>/all-nodes.npz # 独立 TorchVision CPU 的 49 节点
├── graph.json                # 已通过真实 TTIR 分析的完整 Tensor 图
├── topology.json             # 八块、identity/projection skip 的连接
├── weights.npz               # 图所引用的同一份 FP32 权重包
├── layers/<node>/
│   ├── contract.json         # grid、形状、constexpr、别名和参数绑定
│   ├── analysis.json         # 实际 SSA、地址、mask、归约证明
│   ├── kernel.ttir           # 48 个计算 Kernel 的真实 TTIR
│   ├── kernel.ttgir
│   ├── kernel.llir
│   ├── kernel.ptx
│   └── kernel.cubin
├── <sample>/
│   ├── input.npz             # 与原始 PyTorch 完全相同的输入
│   ├── all-nodes.npz         # 实际 Triton GPU 的 49 节点
│   ├── logits.npz
│   └── report.json           # 逐节点误差及 Top-5
└── sources/                  # 两侧锁文件、运行代码与第三阶段依赖快照
```

Flatten 是实际 GPU Tensor view，只有契约和分析记录，不伪造 Kernel。TTIR 交给既有分析器恢复图；TTGIR/LLVM IR/PTX/cubin 是 NVIDIA 路线产物，保留供观察，不用作 TPU 路线的输入。相同静态形状只需导出一套模型 IR，三张图片复用同一套编译 Kernel。

`graph.json` 与 `weights.npz` 延续现有 Top 后端的图和参数接口。下一步还需接入各图片的目标执行输入，并为真实权重的 Top/Tpu/CModel 建立分层精度规则；不能直接沿用第三阶段要求 BF16 与 FP32 严格相等的验证器。

## 运行

在项目根目录使用 GPU uv 环境，输出目录需为新目录：

```bash
uv run --locked python 04-resnet18-validation/run_triton.py \
  --output 04-resnet18-validation/results/my-triton
```

命令自动调用现有 CPU uv 环境准备折叠权重和参考，再在 GPU 环境运行 Triton。无需给 GPU 环境安装 TorchVision；两个环境仍通过 `.npz` 和报告文件交换数据。可用 `--assets`、`--reference` 指定其他已有资产和原始 PyTorch 基准目录。

后续可以用同一份原始权重和输入建立 ONNX→CModel 基准，再运行真实权重 TTIR→Top→CModel，逐层比较两条目标路线的误差。

后续部署已经执行：见 [CModel 两路线实验](CMODEL.md)。本文保留 GPU 阶段的独立规则与原始产物；BF16 目标使用单独规则。
