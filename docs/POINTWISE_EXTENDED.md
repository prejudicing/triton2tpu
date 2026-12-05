# P2：标量常量、多输入与普通 rank 接口

2026-12-04，在 `dev/generic-model-export` 扩展 P1。这里的 P2 对应本轮约定的“FP32 标量常量、超过两个输入、rank1/rank2 接口”，不是旧开发路线中尚未完成的广播/布局阶段。

## 已实现

| 能力 | 源码示例 | 原生 Top 表达 |
| --- | --- | --- |
| 编译期 FP32 标量 | `x*2+1`、`-2*x+.5`、`.5+x` | MulConst/AddConst，常量嵌入属性 |
| 有方向的标量减法 | `2-x`、`x-2` | SubConst，分别保留 `is_reverse=true/false` |
| 标量与 P1 DAG 组合 | `(x+1)*(x-1)`、`relu(x*2+1)` | Const 操作、普通 Mul、Relu 的 SSA 图 |
| 超过两个输入 | `(a-b)*c`、`(a+b)*(c-d)` | 多指针 ABI；逐个检查地址/Mask；Top 仍按二元 SSA 顺序构造 |
| 普通逻辑形状 | `[1025]`、`[5,205]`、`[1,1,5,205]` | 保留逻辑 rank1/rank2/rank4，不要求用户伪装成 NCHW |
| 复制与恒等 | load→store、`x*1+0` | 纯复制显式发射 Copy，避免无执行子网；常量算术按实际 TTIR 处理 |

示例源码：[pointwise_extended.py](../examples/generic_model/pointwise_extended.py)。输入输出参数的名字和排列不固定；例子中包含目的指针在第一位、第二位的情况。前端自动收集契约，C++ 仍从真实 TTIR 恢复计算。

标量是 constexpr 或源码中的 FP32 字面值，不是每次运行才传入的标量参数；不会自动把运行时值冻结。支持有限 FP32 常量，精确记录源 FP32 值后用 Top 所需的 F64 属性表示，不保留原 Python double 的额外精度。

## 开发分支上的使用

先按 [通用模型接口](GENERIC_EXPORT.md) 准备两个环境，再更新原生工具：

```bash
cmake --build compiler/build/generic -j 3
```

一维向量的标量计算，不需要权重文件或实际输入数据：

```bash
uv run --locked triton2tpu compile examples/generic_model/pointwise_extended.py \
  --entry scale_bias --input x=1025 \
  --native-dir "$PWD/compiler/build/generic" \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/p2-scale-bias
```

二维矩阵、三个输入：

```bash
uv run --locked triton2tpu compile examples/generic_model/pointwise_extended.py \
  --entry three_inputs \
  --input x=5,205 --input y=5,205 --input z=5,205 \
  --native-dir "$PWD/compiler/build/generic" \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output output/p2-three-inputs
```

四输入入口是 `four_inputs`，增加 `--input w=5,205` 即可。其它入口包括 `reverse_sub`、`subtract`、`constant_left`、`scalar_dag`、`scalar_relu`、`precise_constant`、`left_add`、`identity` 和 `copy_input`。使用 `scalar_relu` 时额外传 `--finite-values`，声明 ReLU 消费的值（包括中间结果）有限。

每次使用新输出目录。最终文件仍为目录内的 `model.cvimodel`，编译 API 不执行参考推理或 CModel。当前 `.local` 发布安装不会自动升级；以上开发命令明确使用根目录 uv 包与新原生工具。

## 逻辑形状与 CVI ABI

本版本在原生 Top、Top 优化和 Tpu IR 中保留用户逻辑形状。固定 CV181X 后端的部署张量元数据至少为四维，在末尾补 1：

| 逻辑形状 | 本轮验证的 CModel 物理形状 |
| --- | --- |
| `[1025]` | `[1025,1,1,1]` |
| `[5,205]` | `[5,205,1,1]` |
| `[1,1,5,205]` | `[1,1,5,205]` |

独立的 `examples/verify.py` 解析实际 IR 的返回名，逐个检查完整物理形状后还原逻辑形状，不按元素数盲目 reshape，也不假设返回 key 永远叫 `result`。单 kernel 的内部运行时输入名依序为 X、Y、X2、X3……，外部参数名与其映射见 `native-report.json`；通用模型输入名仍来自用户模型入口。

纯 Copy 使用已证明的连续扁平访问，以四维平铺 shape/stride 属性描述内部拷贝，输入输出的逻辑类型不变。目标计算模式仍为 BF16，不能把逻辑 Copy 解读为任意 FP32 位模式的无损搬运保证。

## 精度边界

FP32 语义恢复与 BF16 目标误差分开验收。官方固定版本的 CV18xx [MulConst lowering](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/lib/Conversion/TopToTpu/CV18xx/MulConst.cpp) 和 [SubConst lowering](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/lib/Conversion/TopToTpu/CV18xx/SubConst.cpp) 使用 LutBF16 斜率查表；因此即使输入是可精确表示的小整数，标量乘减也可能出现额外近似，官方 Tpu 解释执行与 CModel 也不一定逐位相同。

本轮检查：

1. 所有 Top FP32 输出与独立 NumPy 参考精确一致；原生检查同时核对常量值、减法方向、输入绑定和形状。
2. BF16 Tpu/CModel 各自对 FP32 的 relative L2 ≤ 0.02、cosine ≥ 0.999。
3. CModel 对 Tpu 采用已有项目中的 relative L2 ≤ 0.02、cosine ≥ 0.999 规则，记录实际误差；不把 P1 的受控精确结论扩大到 LUT 标量操作。
4. 纯张量三/四输入、恒等和复制在本轮 BF16 可精确表示的数据上仍要求目标结果精确一致。

本轮数据覆盖正负值和零，主输入为 [-32,32] 整数。它验证这些受控用例，不保证任意输入域、任意长表达式的目标误差都落在同一界限；BF16 不等于完整 FP32/IEEE 特殊值等价。

## 验证与结果

原生测试：

```bash
ctest --test-dir compiler/build/generic --output-on-failure
```

独立端到端测试：

```bash
CUDA_VISIBLE_DEVICES='' uv run --locked python compiler/test/check_pointwise_extended_e2e.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/my-pointwise-extended
```

已完成：

- 原生七组共 273 项通过，含 P2 新增 49 项：14 份真实 TTIR×3种逻辑 rank 的42个正例，以及错误形状、grid、第四输入地址、输出绑定、fast-math、非有限常量等7个拒绝例。
- `compiler/results/pointwise-extended-final-blocks/report.json` 为 passed：42 个通用模型配置、3 个 public `compile_kernel()` 独立源码入口，共45个部署及执行用例。
- 全部 Top FP32 比较精确一致；CModel 对 FP32 的最大 relative L2 为 0.00476918（约0.477%），Tpu 对 FP32 最大0.00355152，CModel 对 Tpu 最大0.00317565。
- 额外单算子用例覆盖 N=97、BLOCK=64、grid=2；与默认 BLOCK=256 的整块/尾块用例一起验证不同块宽度。
- P1 的16个模型（`pointwise-dag-after-p2`）及原通用前端四模型（`generic-after-p2`）回归均通过；未重跑完整 ResNet18。
- 输入输出 rank/ABI、源 TTIR 哈希、每例编译/执行命令、数值策略与结果均保留。编译阶段仍只有原生转换和官方编译，实际执行属于独立测试。

真实 fixture 位于 `compiler/test/PointwiseExtendedInputs/`，由 `compiler/scripts/export_pointwise_extended.py` 经通用前端重新导出。P1 中原来拒绝的 scalar fixture 在 P2 已成为合法程序，测试明确核对新行为，保留原 P1 来源记录。

## 尚未扩展

- 不是广播：所有运行时张量输入和输出仍须逻辑 shape 完全相同，相同元素数而 shape 不同仍拒绝。
- rank3、rank0、rank>4、非连续布局、多轴 grid、归约、通用除法和运行时标量不在本轮支持范围内。
- Conv/Pool/FC 的已有布局、权重和 batch 限制保持原范围，不因逐元素接口扩展而自动放开。
- 未做板端验证或性能测试，未重新评测 ImageNetV2。
