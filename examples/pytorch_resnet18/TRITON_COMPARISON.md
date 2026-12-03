# 对照阅读 PyTorch 和 Triton ResNet18

## 阅读顺序

1. [model.py](model.py)：先看 `ResNet18.forward()`，再看 `BasicBlock.forward()`。
2. [triton_topology.py](triton_topology.py)：相同的 stem、四个 stage、shortcut、池化和 FC，以有序列表表示。
3. [triton_model.py](triton_model.py)：看 `__call__()` 怎样分配输出并启动 kernel；`export` 部分保存候选图、契约和真实 IR。
4. [triton_pointwise_kernels.py](triton_pointwise_kernels.py)：先读 Add/ReLU，理解 lane、Mask、load/store。
5. [triton_conv_kernels.py](triton_conv_kernels.py)：读 `conv2d_loop` 的 NCHW/OIHW 地址和 CI 循环。
6. [triton_head_kernels.py](triton_head_kernels.py)：读 Pool 和 FC。
7. [compile.py](compile.py)：看这些代码如何接入 C++ 和官方后端，生成最终 `.cvimodel`。

## 主要对应

| PyTorch | Triton 实现 |
| --- | --- |
| `nn.Conv2d`，推理时跟随 BN | `conv2d_loop`，W/B 已离线折叠 BN |
| `nn.BatchNorm2d` | 不单独执行，准备阶段用 `fuse_conv_bn_eval` 合并 |
| `nn.ReLU` | `pointwise(..., OP=3)` 的 `tl.maximum(x,0)` |
| `out + identity` | `pointwise(..., OP=0)` |
| `nn.Sequential` / stage | `topology()` 的有序节点与绑定 |
| shortcut 1×1 Conv + BN | `layer*_0_skip` 卷积节点 |
| `nn.MaxPool2d` | `maxpool`，3×3 窗口，padding 为负无穷 |
| `nn.AdaptiveAvgPool2d((1,1))` | `global_avgpool`，全空间求和并除以面积 |
| `torch.flatten(x,1)` | 宿主侧连续 view；编译时显式转为 `top.Reshape` |
| `nn.Linear` | `linear`，K 循环点积与 bias |

三个 kernel 文件保留原实验的完整实现和测试选项，算法未改。`BAD_*`/错误步进等选项是原语义反例测试使用的，模型默认使用正确路径。来源见 [triton_sources.json](triton_sources.json)。

## 为什么 Triton 仍调用 torch

```python
result = torch.empty(output_shape, device="cuda", dtype=torch.float32)
compiled = conv2d_loop[grid](source, weight, bias, result, ...)
```

torch 分配输出 Tensor；Triton kernel 把实际结果写入显存。权重也是 GPU Tensor，通过指针传入，并不是写在 cubin 里。连续 Flatten view 仍由宿主代码表达。

Triton 网络有 49 个计算节点：20 Conv、17 ReLU、8 Add、MaxPool、GlobalAvgPool、Flatten、FC。48 项对应 kernel 调用，Flatten 不启动独立 kernel。推理脚本在 CPU 上做 softmax/Top-5 展示，模型编译默认输出 logits。

## 从运行到编译

- `infer.py`：CPU 上运行保留 BN 的 PyTorch 模型。
- `infer_triton.py`：从统一导出包读取折叠权重/输入，在 NVIDIA GPU 上运行 Triton 模型。
- `compile.py`：原始 checkpoint/图片 → 新导出包 → C++ TTIR→Top/图串联 → 官方 CV181X 后端 → `.cvimodel`。

在本目录运行：

```bash
uv run --locked python compile.py triton_model.py --run
uv run --locked python infer_triton.py --bundle results/resnet18
```

此前 Triton 学习副本复用旧实验的分析/导出 helper；当前已改用本地 `triton_contracts.py`，不再依赖旧 Python adapter。图里的操作类别只作为候选，实际语义必须经 C++ 从 TTIR 证明。这次没有新增 kernel 类型或自动捕获任意宿主 Python 的能力。

完整目录、命令、数值规则和依赖说明见 [README.md](README.md)。
