# 原生模型图编译与 ResNet18

正式模型入口为 **triton2tpu-compile**，实现位于 [ModelCompiler.cpp](lib/Compiler/ModelCompiler.cpp)。它在一个C++进程中解析模型包、重新验证每层真实TTIR、调用原生Pass、组装MLIR SSA图，再由官方TPU-MLIR后端生成单一cvimodel。

完整受限ResNet18已经通过C++路线验证：受控权重严格相等；官方预训练权重的三张图片通过原有BF16精度规则，并与旧Python转换路线的CModel结果逐位一致。当前固定batch1、224×224、FP32输入/常量参数、CV181X BF16目标；不是任意Triton Python程序的自动捕获或通用后端。

## 输入协议与信任边界

模型包沿用已有实验的布局：

```text
package/
├── graph.json                 # 有序DAG：节点名、候选操作、shape、输入绑定、输出
├── weights.npz                # 已折叠、冻结的模型常量；目标运行前需stored格式
└── layers/<node>/
    ├── contract.json          # shape、grid、布局、别名、输入输出绑定等契约
    └── kernel.ttir            # 真实导出；显式View没有这个文件
```

图结构和跨Kernel绑定是源程序的一部分，不能从一组独立Kernel推断出残差连接。编译器读取这些绑定，但**不把图中的操作标签、旧proof字段或旧恢复图属性当作正确性证明**：

1. 根据候选操作选择原生Pass，从真实TTIR重新检查SSA、索引、Mask、循环和归约。
2. 核对原生结果的操作种类与shape，拒绝候选标签与实际计算不符。
3. 核对图与契约的绑定、拓扑顺序、所有运行时输入类型、常量角色和shape。
4. 将各层转换结果克隆到一个主函数，去除局部Top.Input，把它们连接到上游SSA值。
5. 将局部W/B绑定到模型的常量名；为Permute等局部中间值分配不冲突的名称。
6. 按请求的输出顺序生成返回值，并验证完整MLIR模块。

卷积等属性来自每层契约并由TTIR证明核对；graph.json中遗留的分析属性不用于直接构造算子。整个过程中不调用旧adapter.py或Python build_top，也没有ONNX中转。

显式View仍来自宿主图契约：C++构造并验证tensor.collapse_shape，再调用View Pass。它明确标记为View，不计入真实TTIR数量。权重值的BN折叠仍在编译前完成；本阶段没有修改BN算法。

## 逻辑shape和命名

逐元素Pass新增 `logical-shape`，要求静态rank4、元素数与N一致，并保持连续扁平索引的对应关系。Add/ReLU因而可以直接使用NCHW类型，避免在每条边插入人工Flatten/Reshape。

模型全局常量使用原始key，例如stem_conv_W、layer2_0_skip_B、logits_W。各Kernel内的W/B只作为局部参数角色，不能覆盖其他层。FC常量Permute的中间名称也进入独立命名空间，随后由官方优化器折叠。

默认输出取graph.json的outputs；`--outputs` 可选择中间检查点，并保持所给顺序。当前仍验证并转换整个包，没有按输出做子图裁剪。

## 使用

按 [README](README.md) 构建。生成完整Top：

```bash
compiler/build/triton2tpu-compile \
  --source 03-ttir-to-cmodel/results/resnet18-connected-verified \
  --finite-values \
  -o /tmp/resnet18.top.mlir \
  --report /tmp/resnet18.frontend.json \
  --dump-kernels /tmp/resnet18-native-kernels
```

`--finite-values` 是调用者对ReLU/Pool数值域的保证，不是运行时检查。每层有限值、连续布局、非别名和常量角色等支持范围仍以各Pass的文档为准。

多输出示例：

```bash
compiler/build/triton2tpu-compile \
  --source 03-ttir-to-cmodel/results/resnet18-connected-verified \
  --finite-values --outputs=stem_pool,layer4_1_output,logits \
  -o /tmp/resnet18-checkpoints.top.mlir
```

该命令输出Top及常量引用，不自动复制或重新编码NPZ。官方后端在模型目录中读取weights.npz。固定版本目标读取器无法读取本实验原来的压缩权重归档；验证驱动将其重新保存为未压缩NPZ，并逐数组核对dtype、shape与原始字节完全一致。这里只改变归档编码，不修改权重或转置数据。

完整验证驱动：

```bash
bash 01-environment-validation/scripts/cmodel.sh python \
  compiler/scripts/validate_model.py \
  --output compiler/results/my-native-resnet18
```

默认验证controlled/trained两种权重，各生成deploy和checkpoints模型。Python仅编排官方工具、序列化权重容器和运行独立CPU参考，实际图编译全部在C++中。

## 实际验证结果

最终记录为 [resnet18-native-final](results/resnet18-native-final/SUMMARY.md)：

| 权重 | 模型 | 输入 | 结果 |
| --- | --- | --- | --- |
| 受控权重 | logits-only | 1份原输入 | Top/Tpu/CModel与独立CPU、保留NumPy/GPU严格相等 |
| 受控权重 | 12检查点 | 同一输入 | 全部检查点严格相等 |
| 官方预训练权重 | logits-only | 3张真实图片 | 原有Top/BF16规则通过，Top1与CPU一致 |
| 官方预训练权重 | 12检查点 | 同3张图片 | 全部检查点通过原有精度规则 |

每个模型都从48个真实TTIR、1个显式View及42个常量重新编译。两个权重配置中，deploy与checkpoints的CModel logits均逐位相同。真实权重的39组输出（3张×[1+12]）与旧Python TTIR→Top路线的CModel输出全部逐位一致，最大差异0。

受控数据使用严格数组相等。真实权重预先固定规则：Top对CPU atol/rtol=5e-4；目标对CPU cosine≥.99、relativeL2≤.05；CModel对Tpu参考及旧路线cosine≥.999、relativeL2≤.02。没有为本阶段放宽容差。[完整报告](results/resnet18-native-final/report.json) 和 [policy.json](results/resnet18-native-final/policy.json) 保留逐层数据。

131项原生检查通过：逐元素42、Conv47、Pool/FC/View26、图编译16。图级负例包括错误标签、shape/绑定冲突、前向引用、重复节点、未知输出、动态权重和错误连续View。图测试还验证两个并行FC的W/B不会相互覆盖。

当前真实权重验证是三张示例图片，不是新的ImageNetV2准确率评测；没有重跑10,000张、重新运行GPU Kernel或进行板端验证。

## 本阶段修复的实际问题

图级回归暴露了Conv分析器原有的DenseMap引用失效：插入新pointer映射时可能扩容，却仍从旧bucket引用构造值。修复为在Splat和AddPtr插入前复制值，没有改变数学规则或容差。

隔离ASan诊断复现了真实heap-use-after-free，修复后k7静态卷积和Cin512循环两例通过。系统LLVM SDK未被同等instrument，默认手动poison注解先在BuiltinDialect初始化产生use-after-poison；诊断使用 `ASAN_OPTIONS=detect_leaks=0:allow_user_poisoning=0` 关闭这类混合构建注解，保留自动堆UAF检查。此结果不宣称完整LLVM或整个模型已通过全量ASan。

工程提供可选ASan配置：

```bash
cmake -S compiler -B compiler/build-asan -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir \
  -DCMAKE_BUILD_TYPE=Debug -DTRITON2TPU_ENABLE_ASAN=ON
cmake --build compiler/build-asan -j 3
ctest --test-dir compiler/build-asan --output-on-failure
```

首轮resnet18-native-first保留目标读取压缩NPZ失败的记录；resnet18-native-verified保留中途成功的数值对照，但其版本尚未包含全部pointer插入修复。最终结论使用resnet18-native-final。修复前源码、ASan报告及修复后检查记录保存在最终结果的diagnostics目录。

下一步可用原生模型产物进行更大数据集验证，再推进源码版本整合、发布封装及实机部署；当前仍是已定义子集的独立原生编译器，不是完整上游Triton后端。
