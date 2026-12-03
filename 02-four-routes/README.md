# 一个 Add，四条执行路线

四条路线均已实际执行并通过严格数值比较。先打开 [按阶段排序的产物索引](results/add-verified/INDEX.md)，再对照本文阅读。完整命令、退出码与总体结果在 [report.json](results/add-verified/report.json)。

本目录包含 `examples/`、`scripts/` 和 `results/`。安装与运行 CModel 复用 [第一阶段](../01-environment-validation/README.md) 的入口；GPU 环境使用根目录 uv 配置。目录整理后已重新运行全部路线，见 [迁移后回归索引](results/layout-check/INDEX.md) 和 [报告](results/layout-check/report.json)。原始实验快照中的旧路径保留，不改写为新执行记录。

三条 PyTorch 路线共用 [AddModel](examples/add_model.py)：

```python
class AddModel(torch.nn.Module):
    def forward(self, x, y):
        return x + y
```

手写 Triton 路线复用 [export_add.py](../01-environment-validation/scripts/export_add.py) 中的 `add_kernel`：程序实例计算下标，按 Mask 加载两个输入，逐元素相加后写回。

输入文件为同一个 `inputs.npz`，两个独立、连续的 FP32 张量，形状均为 `[1,1,1,256]`。例如首元素 `-6 + (-1.625) = -7.625`。所有输入及和都是 BF16 可精确表示的有限二进制分数；GPU 使用 FP32，CV181X 内部计算使用 BF16，不能由本案例推出任意 FP32 输入都无精度损失。

```mermaid
flowchart TD
    P[PyTorch AddModel] --> E[Eager: ATen 分派]
    E --> EK[预编译 CUDA Kernel]
    P --> D[torch.compile: Dynamo FX 图]
    D --> A[AOT forward 图]
    A --> I[Inductor IR 与生成的 Triton 代码]
    I --> G[TTIR → TTGIR → LLVM IR → PTX → cubin]
    P --> S[TorchScript .pt]
    S --> T[官方 TorchConverter → Top IR]
    T --> U[Tpu IR → 最终 IR → cvimodel]
    U --> C[CV181X CModel]
    H[手写 Triton Add Kernel] --> G
    G --> N[NVIDIA GPU]
    EK --> N
```

## 1. PyTorch Eager

阅读顺序：

1. [aten_dispatch.json](results/add-verified/eager/aten_dispatch.json)：真实调用为 `aten.add.Tensor`，记录类型、形状与 CUDA 设备。
2. [dispatch_table.txt](results/add-verified/eager/dispatch_table.txt)：ATen 各种 dispatch key 的注册信息，不等于本次调用全部执行了这些分支。
3. [profiler.txt](results/add-verified/eager/profiler.txt)、[execution_trace.json](results/add-verified/eager/execution_trace.json)：CPU 算子调用、CUDA 启动与实际 GPU Kernel 执行轨迹。JSON 可用支持 Chrome Trace 的查看器打开。
4. [eager-report.json](results/add-verified/eager/eager-report.json)：实际 Kernel 名称和数值检查结果。

本次实际 GPU Kernel 为 ATen 的 `vectorized_elementwise_kernel`，其中 Functor 是 `CUDAFunctor_add<float>`。Eager 使用预编译实现，没有为这个模型重新生成 FX/TTIR/PTX/cubin；本实验没有从 PyTorch 库中提取它的预编译二进制。没有用其他编译路线的 IR 代替 Eager 产物。

## 2. torch.compile → Inductor → NVIDIA GPU

阅读顺序：

1. `compile/dynamo_fx.txt` / `.py`：TorchDynamo 捕获的真实 FX 图，包含 Python Add 操作。
2. `compile/aot_graphs.log`：从原始日志提取的 AOT 图，Add 已表示为 `torch.ops.aten.add.Tensor`。本案例输入不求梯度，因此没有 backward 图。
3. `compile/inductor_debug/**/fx_graph_readable.py`、`fx_graph_transformed.py`：进入 Inductor 的 FX 图及后续变换结果。
4. 同目录 `ir_pre_fusion.txt`、`ir_post_fusion.txt`：Inductor 的调度和融合 IR。简单单算子可能没有显著的融合前后差异。
5. `output_code.py`：真实生成的包装代码与 Triton Kernel。可找到两个 `tl.load`、加法和 `tl.store`。
6. `compile/triton_cache/<hash>/`：该生成 Kernel 的 `.ttir`、`.ttgir`、`.llir`、`.ptx`、`.cubin`；`.sass` 是通过本机 `cuobjdump --dump-sass` 对实际 cubin 的反汇编。
7. `compile/execution_trace.json`：编译完成后单独记录的实际执行轨迹，Kernel 名称为 `triton_poi_fused_add_0`。

这些路径均有可点击链接，见 [产物索引第 2 节](results/add-verified/INDEX.md)。编译会尝试多个配置，所以存在多个 hash 目录。先看 [selected_kernel.json](results/add-verified/compile/selected_kernel.json)：从 Inductor 实际 `.best_config` 提取选定配置与 `triton_cache_hash`，再定位对应产物，不应把全部候选都当成最终执行配置。

实现中用一个薄包装保存 Dynamo 的图，然后调用注册的真实 `inductor` 后端；不是用自定义 Add 解释器替代 `torch.compile`。

## 3. PyTorch → TorchScript → TPU-MLIR → CModel

阅读顺序：

1. [torchscript.code.txt](results/add-verified/pytorch_tpu/torchscript.code.txt)、[torchscript.graph.txt](results/add-verified/pytorch_tpu/torchscript.graph.txt)：实际 `torch.jit.trace` 输出，可看到 `aten::add`；[add.pt](results/add-verified/pytorch_tpu/add.pt) 是序列化模型。
2. [loaded_torchscript.graph.txt](results/add-verified/pytorch_tpu/loaded_torchscript.graph.txt)：在 CModel 环境重新加载后的图。序列化/加载后 SSA 名称可能变化，但已分别验证数值一致。
3. [add.top_origin.mlir](results/add-verified/pytorch_tpu/add.top_origin.mlir)：官方 PyTorch 导入器生成的原始 Top IR。`module.platform = "TORCH"`，包含 `top.Add`；原始结果类型可为未排名 Tensor，后续 shape inference 再落实。
4. [add.top.mlir](results/add-verified/pytorch_tpu/add.top.mlir)：形状推导和高层优化后的 Top IR。
5. [add.tpu.mlir](results/add-verified/pytorch_tpu/add.tpu.mlir)：BF16 `tpu.Add`，以及 FP32/BF16 接口转换。
6. [add.final.mlir](results/add-verified/pytorch_tpu/add.final.mlir)：完成后端处理和地址分配的 IR。
7. [add.cvimodel](results/add-verified/pytorch_tpu/add.cvimodel)：Codegen 与模型打包后的二进制。
8. [cmodel.log](results/add-verified/pytorch_tpu/cmodel.log)、`cmodel-output.npz`：模拟器加载、执行设备命令及实际输出。日志包含 `Start TPU Simulator for cv181x` 和 `bm_run_cmdbuf`。

此次通过 `model_transform.py --model_def add.pt` 进入官方 TorchConverter，没有使用手写 Top IR 替代，也没有先转成 ONNX。导入日志里的 `load fakequant ONNX fail` 是工具对模型进行 ONNX QAT 探测失败的信息；随后明确走了 Torch 导入，命令退出 0，原始日志保留。

GPU 环境用 Torch 2.15.0+cu132 导出 `.pt`；CModel 环境用支持 Python 3.10 的 Torch 2.10.0+cpu、TorchVision 0.25.0+cpu、ONNX 1.14.1、FlatBuffers 24.12.23。简单 Add 在这组版本间加载、导入及数值验证均通过，不意味着任意新版本 TorchScript 均可向后兼容。

## 4. 手写 Triton → NVIDIA GPU

按顺序打开 `triton/` 中的文件，入口见 [索引第 4 节](results/add-verified/INDEX.md)：

| 文件 | 观察什么 |
| --- | --- |
| `kernel.py.txt`、`kernel.json` | Kernel 源码，N=256、BLOCK=256、grid=(1,)，输入契约 |
| `kernel.ttir` | 程序实例、下标、Mask、指针、load/add/store |
| `kernel.ttgir` | GPU 布局和线程映射信息 |
| `kernel.llir` | 低层 LLVM/NVVM 表示 |
| `kernel.ptx` | NVIDIA PTX，可找到 `add.f32` |
| `kernel.cubin` | 已在 NVIDIA GPU 上执行的二进制 |
| `kernel.sass` | 对该 cubin 的反汇编，可找到 `FADD` |

## 运行与验收

在项目根目录执行：

```bash
uv sync --locked
bash 01-environment-validation/scripts/setup_cmodel.sh
uv run --locked python 02-four-routes/scripts/run_four_routes.py --output 02-four-routes/results/my-four-routes
```

输出目录必须不存在。主入口会自动启动两套环境，保存输入、源文件与锁文件快照、命令、日志、各路线实际输出和产物索引。查看 `INDEX.md`，以及各目录中的 `*-report.json`。运行环境需要提供 `cuobjdump`，反汇编失败时保留工具输出并直接报告错误。

实验脚本按固定的 Add 案例直接执行，不提前检查形状、类型、依赖安装状态或单输出数量，也不为缺失的日志、调优配置和反汇编工具提供兜底。依赖和输入错误由实际使用它们的 NumPy、Triton、文件操作或子进程报告。数值正确性比较与失败日志继续保留。简化后的四路线回归见 [simplified-check/report.json](results/simplified-check/report.json)。

正式验收运行位于 `02-four-routes/results/add-verified/`：所有进程退出 0；四路实际 FP32 输出形状、类型和数值均严格匹配同一 NumPy CPU 参考；Top/Tpu/CModel 内部分层比较也均通过，最大绝对误差 0。必需的编译阶段文件已检查存在。

初次运行 `02-four-routes/results/add-initial/` 的 TPU 导入因缺少 FlatBuffers 退出 1，原始日志保留在 `failures/tpu-attempt-1/`。补装并锁定 FlatBuffers 后，单独的 TPU 重试通过，再在上述新目录完成完整验收；最初 driver 的失败报告仍保留，不将它改写为成功。

本实验用于观察编译与执行阶段，不比较性能。Profiler 和自动调优缓存中的时间不能作为四路性能结论；TPU 路线使用 CModel，并非实机。本阶段未包含 TTIR→Top 转换，后续实现与端到端结果见 [第三阶段](../03-ttir-to-cmodel/README.md)。
