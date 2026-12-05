# 条件选择扩展：从 arith.select 恢复可部署的张量表达式

后续更新：一般比较、where、布尔输出与 AND/OR/XOR 已在 [张量扩展](TENSOR_UPGRADES.md)通过新的 C++ Pass 接通，必须显式 BF16 策略；本页保留默认策略下的惯用式恢复范围与历史验收。

2026-12-05，开发分支 `dev/generic-model-export`，在 [P3/P4 首轮](STRUCTURED_P3_P4.md)基础上扩大条件选择子集。扩展现有逐元素和行 Pass，共用 C++ [SelectAnalysis.cpp](../compiler/lib/Analysis/SelectAnalysis.cpp)；没有按入口函数名分类，也不需要为每种写法新增一个 Pass。

## 新支持的语义

下面的 `x`、`y` 代表已经证明访存正确的同形状 FP32 张量表达式，`c` 是有限 FP32 编译期常量。

| 源表达式举例 | 原生 Top 表达 | 边界 |
| --- | --- | --- |
| `where(x>0,x,0)`、`where(0>=x,0,x)` | Relu | 包含条件方向和分支反转 |
| `where(x<0,-x,x)`、`where(x<=0,-x,x)` | Abs | 也识别源负号或乘 -1；保留有限值契约 |
| `where(x>=0,x,alpha*x)`、`where(x<=0,alpha*x,x)` | LeakyRelu | alpha 为 `[0,1]` 内有限 FP32 常量，正分支保持被比较值 |
| `where(x>y,x,y)`、`where(x<y,y,x)` | Max | 两输入逐元素最大值；不是 `tl.max` 归约 |
| `where(x<=y,x,y)`、`where(x>=y,y,x)` | Min | 同形状；不支持张量间广播 |
| `where(x>=c,x,c)`、`where(x<c,c,x)` | MaxConst | 常量下界 |
| `where(x>c,c,x)` | MinConst | 常量上界 |
| 两次嵌套上下界选择 | MaxConst→MinConst | 可组成 clip；每次独立证明，不依赖 Python 函数名 |
| 比较 `x+y`、`x-y` 等中间值 | 原算术 DAG→选择操作 | 被比较值与分支按 SSA 身份核对，不随意重排算术 |
| 行选择结果接 `tl.sum` | 选择操作→Reduce | 继续证明最后一维的 mask 和 padding 身份值 |

比较支持有序 `<`、`<=`、`>`、`>=`，仅用于上述可证明选择表达式。分支交换、常量在左、相等输入等均有真实源例。所有有效输入和有效中间值要求有限；不承诺 NaN 或正负零的位级等价。没有一般布尔张量输出、任意比较或运行时 `if` 支持。

布局分为两类：

- 扁平连续程序：保留 rank1/rank2/rank4 逻辑接口，`grid=ceil(N/BLOCK)`，规范扁平地址与 mask。
- 静态行程序：多个同 shape 的连续 `[R,C]` 输入，每 program 一行，BLOCK≥C，可输出 `[R,C]` 或归约后的 `[R,1]`。只读输入可重复绑定；输出必须独立。

仍不支持一般 `where(x>y,x+y,x*y)`、用 `y` 的条件选择 `x` 的 LeakyReLU、运行时 slope、非支持范围的 slope、其他源 dtype、任意 stride/广播或数据控制流。

## 用户编译

示例源码：[conditional.py](../examples/generic_model/conditional.py)。前端自动生成图、调用契约和真实 TTIR；没有新增需要用户填写的元数据。

```bash
cmake --build compiler/build/generic -j 3

uv run --locked triton2tpu compile examples/generic_model/conditional.py \
  --entry clip --input x=97 --finite-values \
  --native-dir compiler/build/generic --backend-python .venv-cmodel/bin/python \
  --output output/clip
```

两个运行时输入的逐元素最大值：

```bash
uv run --locked triton2tpu compile examples/generic_model/conditional.py \
  --entry maximum --input x=3,13 --input y=3,13 --finite-values \
  --native-dir compiler/build/generic --backend-python .venv-cmodel/bin/python \
  --output output/maximum
```

最后一维逐元素最大值后求和：

```bash
uv run --locked triton2tpu compile examples/generic_model/conditional.py \
  --entry row_maximum_sum --input x=2,33 --input y=2,33 --finite-values \
  --native-dir compiler/build/generic --backend-python .venv-cmodel/bin/python \
  --output output/maximum-sum
```

其他公开入口为 `relu`、`leaky_relu`、`minimum`。编译命令只输出 `model.cvimodel` 及编译中间文件，不执行推理验证。参数无需运行时数据或权重文件；alpha/阈值从真实 TTIR 常量恢复。

## 实现方式

1. 现有 Pass 首先证明所有 load/store 的地址、mask、类型和输出覆盖，数据比较与整数地址比较分开处理。
2. 公共分析器检查真实 `arith.cmpf` 与 `arith.select` 的 def-use 关系。min/max 要求两个分支恰好对应比较的两个值；LeakyReLU 要求负分支乘的是同一个被比较值。
3. 在显式有限值契约下恢复可部署表达式。固定官方 CV181X 后端的一般 Greater 比较不受支持，因此不直接发射未验证的 Compare→Where。[固定版本 CompareConst lowering](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/lib/Conversion/TopToTpu/CV18xx/CompareConst.cpp)。
4. 逐元素 DAG 仅允许删除被已证明 select 包含的分支计算，仍拒绝无关算术；行路径在恢复完成后反向删除死的纯操作。普通算术的顺序、共享 SSA 依赖保留。
5. 行路径保留多个输入的真实绑定和 padding 传播。纯恒等行程序使用真实 Copy，避免输入名被输出名覆盖及官方空子网问题。C++ 报告与模型串联仍使用原来的 ABI/绑定协议。

官方固定版本有 [Max](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/lib/Conversion/TopToTpu/CV18xx/Max.cpp)、[Min](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/lib/Conversion/TopToTpu/CV18xx/Min.cpp)、[LeakyRelu](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/lib/Conversion/TopToTpu/CV18xx/LeakyRelu.cpp) BF16 lowering；本轮另通过真实 TTIR 到目标 codegen/CModel 实验确认所列配置，并不据注册操作数量推断硬件支持。

## 验收与复现

[SelectInputs](../compiler/test/SelectInputs) 保存61份真实 TTIR：49份正例、12份真实源码拒绝例，附版本、源文件/TTIR原始SHA256、只规范化安装路径的对照哈希、专门化及调用契约。负例不通过改写参考值伪造成功；另外的11次契约/IR变异检查在脚本中明确标记。

- 新增125项原生检查，包括49正例/12源码拒绝、Top重读、mask/形状/padding/fastmath/有限值语义拒绝，以及两个既有 Pass 的直接调用；原生总477项、9组CTest通过。
- `select-e2e-first/report.json`：49个模型配置、3个 `compile_source` 和2个 `compile_kernel` 共54个部署包全部通过。覆盖BLOCK16/64、尾块、多program、rank1/2/4、相等输入、条件反转、常量阈值、嵌套选择、归约与无用输入删除。
- 两个一般 where 的公开模型 API 用例在 native-model 阶段正确失败；未进入官方 lowering，也没有生成 `.cvimodel`。
- Top FP32 实测与独立 NumPy 逐元素精确一致；BF16 可表示输入上的纯选择/裁剪/Abs/ReLU/Copy用例还要求CModel精确。LeakyReLU等按既有BF16规则分别核对：相对L2≤0.02、cosine≥0.999。
- 本批 CModel 对 FP32 最大相对L2 `.0002405701`（约0.0241%）；CModel对TPU参考最大 `.0003003744`（约0.0300%），不能声称所有阶段逐位一致。这是本批数据的实测值，不是任意输入的误差上界。
- `structured-after-select/report.json`：原有54个P3/P4配置全部通过；原生CTest也覆盖已有逐元素、Conv、Pool、旧FC及模型串联。未重跑ImageNetV2 10k，未执行板端或GPU推理，未修改用户 `.local` 发布安装。

```bash
ctest --test-dir compiler/build/generic --output-on-failure
CUDA_VISIBLE_DEVICES='' uv run --locked --offline python compiler/test/check_select_e2e.py \
  --native-dir compiler/build/generic --backend-python .venv-cmodel/bin/python \
  --output compiler/results/select-reproduce
```

独立验证结果保存在每个模型目录的 `validation/`，包含 Top/TPU/CModel 输出、逻辑 shape/物理ABI检查、命令和日志；编译API没有加入执行或数值验证。
