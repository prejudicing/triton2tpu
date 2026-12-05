# 通用静态模型导出接口

静态rank2/rank3全轴归约、同kernel非连续stride/offset/转置及where/cast/仿射Norm组合见[AXIS_REDUCTIONS](AXIS_REDUCTIONS.md)。

通用前端最初在 `dev/generic-model-export` 开发，接入 `release/0.1` 的纯编译驱动，现汇总到 main 开发主线。保留 01～04 开发源码、原生测试及历史记录。模型导出和编译不执行 GPU、CPU 参考或 CModel；数值验证是独立测试。

2026-12-05 更新：静态行归约/Softmax/Norm、分块MatMul见[P3/P4](STRUCTURED_P3_P4.md)；ReLU/LeakyReLU、min/max、阈值/裁剪的条件选择见[SELECT](SELECT.md)。一般广播/布局、比较/where、源dtype及显式BF16策略见[TENSOR_UPGRADES](TENSOR_UPGRADES.md)，仍不代表任意Triton支持。

最新组合扩展：[ADVANCED_COMPOSITION](ADVANCED_COMPOSITION.md) 已接通 rank3 仿射 Norm/归约组合、Batch MatMul 与转置/batch广播、小型 Attention，以及 grouped/dilated Conv 和固定窗口 AvgPool。源码模型仍是显式静态导出；具体源精度、归约布局和池化除数限制见专题。

最新等价写法升级：[EQUIVALENT_FORMS](EQUIVALENT_FORMS.md)移除 Conv/Pool 固定 constexpr 名称依赖，增加索引/mask/循环变体与 MatMul 显式转置；前端仍需 constexpr 值和静态输入规格。

## 用户接口

模型由普通 Python 函数组合真实的 Triton kernel。用 `@triton2tpu.kernel` 包装 kernel，声明输出参数名和 tile constexpr 名；用符号张量描述输入、分配中间输出。前端在导出期间执行 Python 的组合逻辑，记录启动参数和连接，不执行张量计算。

```python
import triton
import triton.language as tl
import triton2tpu as t2t

@t2t.kernel(outputs="Z", block="BLOCK")
@triton.jit
def add(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0)
    y = tl.load(Y + i, i < N, other=0)
    tl.store(Z + i, x + y, i < N)

def model(x, y):
    z = t2t.empty_like(x)
    add[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](
        x, y, z, N=x.numel()
    )
    return z
```

`outputs` 描述哪个参数被写入，不声明这是 Add 或其它 Top 操作。`block` 是源 Triton program 的 tile 大小，不是 CUDA 线程块。契约中的 tensor role、shape、dtype、constexpr 默认值、grid/block 和连接由前端收集。

### 导出模型包

```python
from triton2tpu import TensorSpec, export_model

export_model(
    model,
    inputs={"x": TensorSpec((1, 1, 1, 1025)), "y": TensorSpec((1, 1, 1, 1025))},
    output="output/exported-model",
)
```

输入名字对应模型入口的关键字参数。`export_model()` 生成真实 TTIR、`graph.json`、`layers/*/invocation.json`、`contract.json` 和 `weights.npz`，但不承诺该 kernel 已经受目标支持；目标语义检查由随后运行的 C++ 编译器完成。输出目录必须是新目录。

### 从模型源码直接编译

完成安装后可使用 `triton2tpu compile ...`。本开发分支已有根目录 GPU uv 环境和独立 CPU 环境时，使用以下步骤；不会替换 `.local/` 中原来的发布安装：

```bash
uv sync --locked
uv pip install --python .venv-cmodel/bin/python --no-deps --editable .

cmake -S compiler -B compiler/build/generic -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release
cmake --build compiler/build/generic -j 3

uv run --locked triton2tpu compile examples/generic_model/model.py \
  --entry model \
  --input x=1,1,1,1025 --input y=1,1,1,1025 \
  --finite-values \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --native-dir "$PWD/compiler/build/generic" \
  --output output/generic-add-relu
```

如果尚无 CPU 环境，先按 [原开发环境步骤](../01-environment-validation/README.md) 建立 `.venv-cmodel`。新安装也可以使用根目录 `install.py` 构建两个环境，但不要覆盖已有安装。

不需要 `--invocation`，也不需要编写 graph 或算子标签。`--finite-values` 是用户明确声明 ReLU 消费的值（含中间结果）满足有限值约定，默认不假定，不扫描运行数据；例子里的 ReLU 转换依赖此约定。

将 `--entry model` 改为 `--entry residual`，使用另一个新输出目录，即可编译带残差连接和两个输出的不同网络结构，无需修改编译器。

### 冻结权重

模型入口接受 `weights=` 字典，用 `parameter()` 注册冻结参数；同一参数对象可在多次调用中复用。

```python
w = t2t.parameter(weights["conv_W"], name="conv_W")
b = t2t.parameter(weights["conv_B"], name="conv_B", role="bias")
```

完整示例 [weighted.py](../examples/generic_model/weighted.py) 组合 Conv、MaxPool、GlobalAvgPool、Flatten 和 FC。以下生成的是受控参数，不是预训练模型：

```bash
uv run --locked python examples/generic_model/make_weights.py \
  --output output/generic-weights.npz

uv run --locked triton2tpu compile examples/generic_model/weighted.py \
  --entry model --input x=1,2,5,5 --weights output/generic-weights.npz \
  --finite-values \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --native-dir "$PWD/compiler/build/generic" \
  --output output/generic-classifier
```

编译结果为输出目录的 `model.cvimodel`；`source/` 保留前端自动生成的完整模型包。`graph.json` 中 `output_names` 记录用户返回字典的名字与图内输出名的对应关系。

## C++ 编译职责

前端生成 `op: kernel` 的调用节点，不根据 Python 函数名猜测算子类型。模型编译器逐层调用原生 `compileKernel()`，从 TTIR 证明受支持的计算；根据证明后的参数顺序、运行时输入和冻结常量绑定，把结果串联进同一个 Top 模块。

原有带 Conv/Add 等候选标签的模型包仍可编译。通用路径也不会跳过索引、mask、类型、形状、常量和 SSA 检查，不支持的真实 TTIR 会拒绝。

## 当前支持边界

- 静态正整数维度；源 FP32/FP16/BF16/bool；rank1～4 连续或受支持的非负静态 stride view。低精度源类型需要显式 BF16 策略，模型传输 ABI 为 FP32，详见 [张量扩展](TENSOR_UPGRADES.md)。输入不需要实际数组。
- 显式包装的 Triton kernel 和普通 Python 组合函数；支持复用 kernel、静态循环/分支、残差连接、多模型输出、冻结参数。
- 每个 kernel 一个目的指针；旧逐元素/行/Conv/Pool为一维grid；新布局逐元素支持多维静态grid，受限分块MatMul为二维grid；tile constexpr 名可配置，默认 `BLOCK`。
- 新输出由 `empty()` / `empty_like()` 创建。拒绝原地写入、读未产生的缓冲区和基于张量值的 Python 分支。
- `flatten()` 复用已有 NCHW rank4→rank2 的连续 view 子集。
- 可转换的计算仍取决于已有 C++ Pass：逐元素受限模式、Conv、Pool 和冻结权重 FC 等；逐元素目标转换现支持 rank1～4、多个输入、静态广播和 FP32 标量常量，详见 [P2](POINTWISE_EXTENDED.md)。归约/数学/MatMul及条件选择范围分别见[P3/P4](STRUCTURED_P3_P4.md)、[SELECT](SELECT.md)。
- 不是任意 PyTorch/Triton 混合模型捕获，不自动截获未经包装的 `@triton.jit` 调用，不提供透明 TPU JIT 或板端 runtime。
- 当前目标后端固定 CV181X BF16，`cuda_arch` 仅用于 Triton 源端特化，不能理解为最终部署到 NVIDIA GPU。

## 验证

原生语义回归：

```bash
ctest --test-dir compiler/build/generic --output-on-failure
```

新的导出/端到端回归，需已安装上述 GPU 和 CPU 开发包；可以禁用 GPU 可见性执行，因为编译和 CModel 都不启动 GPU kernel：

```bash
CUDA_VISIBLE_DEVICES='' uv run --locked python compiler/test/check_frontend.py \
  --native-dir compiler/build/generic \
  --backend-python "$PWD/.venv-cmodel/bin/python" \
  --output compiler/results/generic-frontend-check
```

验证脚本与编译接口分离，保存完整命令、编译报告、真实 TTIR/Top/Tpu/CModel 产物和 NumPy 比较结果。结果目录必须是新的，失败记录保留。

### 首版实际结果（历史记录）

`compiler/results/generic-frontend-final/report.json` 为 passed，包含四个模型的原生编译、官方代码生成和独立 CModel 精确比较，以及契约/不支持语义的拒绝检查。原生 CTest 五组共 198 项通过。CLI 的残差和带权重分类器纯编译分别位于 `compiler/results/generic-cli-final/`、`compiler/results/generic-weighted-cli-final/`；编译报告只有编译阶段，未执行 CModel。以上为受控小模型软件验证，没有重新运行 ImageNetV2 全量，也没有板端指标。

逐元素内核的多步组合、共享值和分支汇合已在 [P1 升级](POINTWISE_DAG.md) 完成，rank/广播/常量的限制见该说明。

P2 接口和精度更新见 [扩展逐元素接口](POINTWISE_EXTENDED.md)，不再受 P1 的两输入/rank4 限制；静态广播/stride及一般where已按[张量扩展](TENSOR_UPGRADES.md)接通；动态shape仍未支持，归约/MatMul保留各自的限定范围。
