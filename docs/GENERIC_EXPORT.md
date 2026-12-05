# 通用静态模型接口

用户编写真实 `@triton.jit` kernel，以 `@triton2tpu.kernel` 声明输出参数和 tile constexpr 名，用普通 Python 组合符号张量。完整示例见 [model.py](../examples/generic_model/model.py)。

```python
import triton
import triton.language as tl
import triton2tpu as t

@t.kernel(outputs="Z")
@triton.jit
def add(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0)
    y = tl.load(Y + i, i < N, other=0)
    tl.store(Z + i, x + y, i < N)

def model(x, y):
    z = t.empty_like(x)
    add[lambda meta: (triton.cdiv(meta["N"], meta["BLOCK"]),)](x, y, z, N=x.numel())
    return z
```

`outputs` 指定真实写入参数，不指定高层算子标签。导出期间 Python 只记录静态调用及连接，不执行张量计算。输入 shape、dtype、constexpr 和 grid 共同决定专门化版本；编译器不自动捕获任意 PyTorch 调用或数据相关 Python 控制流。

## 命令行

安装并 source 安装目录的 env.sh 后，在仓库根目录：

```bash
triton2tpu compile examples/generic_model/model.py \
  --entry model --input x=1,1,1,1025 --input y=1,1,1,1025 \
  --finite-values --output output/generic-add
```

`--entry` 对应模型函数，`--input` 名字对应其参数。改为 `--entry residual` 并选择新输出目录，可以编译另一个残差/多输出模型入口。模型多输出不代表单 kernel 支持多个 store。

`--finite-values` 是有限值契约，不运行数据扫描。一般比较/where 和低精度源类型还需显式 `--precision-policy bf16`；输入类型可用 `--input-dtype x=float16` 声明。精度及支持边界见 [SUPPORT](SUPPORT.md)。

## Python API 与布局

```python
import os
import triton2tpu as t

model_path = t.compile_source(
    "examples/generic_model/axis_reductions.py", "sum1",
    {"x": t.TensorSpec((2, 3, 13), strides=(101, 29, 2), offset=3)},
    "output/strided-sum", finite_values=True,
    backend_python=os.environ["TRITON2TPU_BACKEND_PYTHON"],
    native_dir=os.environ["TRITON2TPU_NATIVE_DIR"],
)
print(model_path)
```

`TensorSpec` 的 shape 是逻辑维度；可声明非负元素 stride、offset 和物理 storage_shape。未指定布局时为连续存储；布局仍需通过 C++ 的地址与覆盖证明。

只需模型导出包时，使用 `export_model(model, inputs, output, ...)`；已有导出包可交给 `compile-model`。导出包含 graph.json、weights.npz、各层真实 TTIR、调用与绑定契约。导出完成不代表目标转换已经受支持。

## 冻结参数

模型函数接收 `weights=` 字典，使用 `parameter(array, name=..., role=...)` 注册常量。CLI 的 `--weights` 接受按参数名称索引的 NPZ。

```bash
python examples/generic_model/make_weights.py --output output/demo-weights.npz
triton2tpu compile examples/generic_model/weighted.py \
  --entry model --input x=1,2,7,7 --weights output/demo-weights.npz \
  --finite-values --output output/weighted-model
```

这是受控示例权重，不是预训练模型。运行时输入数据不属于编译输入。

## 输出与独立验证

`model.cvimodel` 是部署包；`model.top_origin.mlir`、`model.top.mlir`、`model.tpu.mlir`、`model.final.mlir` 等是实际中间产物，输出目录还保留图、契约、权重及阶段日志。输出目录须尚未存在。

编译接口不执行推理或比较。独立检查推荐先使用 [Add→ReLU 测试](../examples/generic_model/check_add.py)，其他模型可自行准备输入，通过 `examples/verify.py` 执行，再与独立参考比较。单 kernel 使用 AOT `compile-kernel` 接口时，仍需提供调用契约 JSON；通用模型接口从实际符号调用生成它。
