"""Explicit static model capture. Contracts are generated from symbolic launches.

No tensor computation is executed. Operation recovery stays in the native TTIR
compiler: graph nodes describe kernel calls, never Python-selected Top operators.
"""
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import hashlib
import inspect
import json
from math import prod
from pathlib import Path
from .dtypes import SIGNATURES, source_values

_capture = ContextVar("triton2tpu_capture", default=None)


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: str = "float32"
    strides: tuple | None = None
    offset: int = 0
    storage_shape: tuple | None = None

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        if not self.shape or any(type(n) is not int or n <= 0 for n in self.shape):
            raise ValueError("TensorSpec requires positive static dimensions")
        if self.dtype not in SIGNATURES:
            raise NotImplementedError("Source dtype must be float32, float16, bfloat16 or bool")
        contiguous = tuple(prod(self.shape[i+1:]) for i in range(len(self.shape)))
        strides = contiguous if self.strides is None else tuple(self.strides)
        if len(strides) != len(self.shape) or any(type(n) is not int or n < 0 for n in strides) or self.offset < 0:
            raise ValueError("Static views require nonnegative strides and offset")
        extent = self.offset + sum((d-1)*s for d,s in zip(self.shape,strides)) + 1
        storage = tuple(self.storage_shape) if self.storage_shape is not None else self.shape if strides == contiguous and self.offset == 0 else (extent,)
        if any(n <= 0 for n in storage) or prod(storage) < extent:
            raise ValueError("Storage shape does not contain the declared view")
        object.__setattr__(self, "strides", strides)
        object.__setattr__(self, "storage_shape", storage)


class Tensor:
    """A symbolic static tensor view; no allocation or tensor values."""
    def __init__(self, spec, owner, name=None, role="input"):
        self.shape, self.dtype = spec.shape, spec.dtype
        self.strides, self.offset, self.storage_shape = spec.strides, spec.offset, spec.storage_shape
        self.owner, self.name, self.role = owner, name, role

    def numel(self):
        return prod(self.shape)

    def stride(self, axis=None):
        return self.strides if axis is None else self.strides[axis]

    def __bool__(self):
        raise TypeError("Data-dependent Python control flow is not supported during static export")


def _builder():
    builder = _capture.get()
    if builder is None:
        raise RuntimeError("Symbolic tensor operations require export_model()")
    return builder


def empty(shape, dtype="float32"):
    return Tensor(TensorSpec(shape, dtype), _builder())


def empty_like(tensor):
    return empty(tensor.shape, tensor.dtype)


def parameter(array, *, name, role="weight", dtype=None):
    """Freeze a source-typed array as a named weight or bias, independent of shape."""
    return _builder().parameter(array, name, role, dtype)


def flatten(tensor):
    """The existing native contiguous NCHW-to-NC view subset."""
    builder = _builder()
    builder.require_value(tensor)
    if len(tensor.shape) != 4:
        raise NotImplementedError("flatten currently supports rank4 to rank2, preserving batch")
    result = empty((tensor.shape[0], prod(tensor.shape[1:])))
    result.name = builder.name("view")
    contract = dict(input_shape=list(tensor.shape), output_shape=list(result.shape),
                    layout="NCHW-contiguous", bindings=dict(inputs=[tensor.name], output=result.name))
    builder.calls.append(dict(name=result.name, contract=contract, function=None))
    builder.nodes.append(dict(name=result.name, op="Reshape", inputs=[tensor.name], shape=list(result.shape)))
    return result


class Kernel:
    def __init__(self, function, outputs, block):
        self.function, self.outputs, self.block = function, (outputs,) if isinstance(outputs, str) else tuple(outputs), block
        wraps(function.fn)(self)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            return _builder().launch(self, grid, args, kwargs)
        return launch


def kernel(function=None, *, outputs, block="BLOCK"):
    """Wrap a real @triton.jit function for symbolic launch capture.

    outputs names the destination parameters; block names the program tile
    constexpr (or is an integer). Neither describes the kernel's operation.
    """
    def decorate(fn):
        return Kernel(fn, outputs, block)
    return decorate(function) if function is not None else decorate


class _Builder:
    def __init__(self, inputs, finite_values, precision_policy):
        self.nodes, self.calls, self.weights = [], [], {}
        self.inputs = {}
        self.finite_values = finite_values
        self.precision_policy = precision_policy
        self.names = set(inputs)
        for name, spec in inputs.items():
            self.inputs[name] = Tensor(spec, self, name)
            self.nodes.append(dict(name=name, op="input", shape=list(spec.storage_shape), logical_shape=list(spec.shape), dtype=spec.dtype, strides=list(spec.strides), offset=spec.offset))

    def name(self, prefix):
        index = len(self.calls)
        name = f"{prefix}_{index}"
        while name in self.names:
            index += 1
            name = f"{prefix}_{index}"
        self.names.add(name)
        return name

    def require_value(self, tensor):
        if not isinstance(tensor, Tensor) or tensor.owner is not self or tensor.name is None:
            raise ValueError("Kernel input must be a model input, parameter or previously produced tensor")

    def parameter(self, array, name, role, dtype):
        import numpy as np
        if role not in ("weight", "bias"):
            raise ValueError("A frozen parameter role must be weight or bias")
        if name in self.names:
            raise ValueError(f"Duplicate tensor name: {name}; create a parameter once and reuse it")
        array = np.asarray(array)
        dtype = dtype or array.dtype.name
        spec = TensorSpec(array.shape, dtype)
        array = source_values(array, dtype)
        self.names.add(name)
        self.weights[name] = np.array(array, copy=True, order="C")
        self.nodes.append(dict(name=name, op="weight", shape=list(spec.shape), dtype=spec.dtype))
        return Tensor(spec, self, name, role)

    def launch(self, wrapper, grid, args, kwargs):
        fn = wrapper.function
        bound = inspect.signature(fn.fn).bind(*args, **kwargs)
        bound.apply_defaults()
        constants, tensors = {}, {}
        for parameter in fn.params:
            value = bound.arguments[parameter.name]
            if parameter.is_constexpr:
                if isinstance(value, Tensor):
                    raise TypeError(f"{parameter.name}: constexpr cannot be a symbolic tensor")
                constants[parameter.name] = value
            else:
                if not isinstance(value, Tensor) or value.owner is not self:
                    raise TypeError(f"{parameter.name}: expected a symbolic tensor from this model")
                tensors[parameter.name] = value
        if len(wrapper.outputs) != 1 or wrapper.outputs[0] not in tensors:
            raise NotImplementedError("The native kernel compiler currently requires one destination pointer")
        output_name = wrapper.outputs[0]
        destination = tensors[output_name]
        if destination.name is not None or any(destination is t for n, t in tensors.items() if n != output_name):
            raise NotImplementedError("In-place updates and overlapping kernel inputs/outputs are not supported")
        for name, tensor in tensors.items():
            if name != output_name:
                self.require_value(tensor)
        launch_grid = grid(constants) if callable(grid) else grid
        if isinstance(launch_grid, int):
            launch_grid = (launch_grid,)
        if not 1 <= len(launch_grid) <= 3 or any(type(n) is not int or n <= 0 for n in launch_grid):
            raise NotImplementedError("The native compiler currently requires a positive static grid with one to three axes")
        block = constants[wrapper.block] if isinstance(wrapper.block, str) else wrapper.block
        if type(block) is not int or block <= 0:
            raise ValueError("The program block size must be a positive compile-time integer")
        name = self.name(fn.__name__)
        destination.name = name
        ordered = sorted(((n, t) for n, t in tensors.items() if n != output_name),
                         key=lambda item: {"input": 0, "weight": 1, "bias": 2}[item[1].role])
        inputs = [t.name for _, t in ordered]
        invocation = dict(arguments=[dict(name=n, role="output" if n == output_name else t.role,
                                         shape=list(t.storage_shape), logical_shape=list(t.shape), strides=list(t.strides), offset=t.offset, dtype=t.dtype) for n, t in tensors.items()],
                          specialization=constants, grid=list(launch_grid), block=block,
                          aliasing="disjoint", layout="static-strided" if any(t.offset or t.storage_shape != t.shape or t.strides != tuple(prod(t.shape[i+1:]) for i in range(len(t.shape))) for t in tensors.values()) else "contiguous", finite_values=self.finite_values, precision_policy=self.precision_policy)
        contract = dict(bindings=dict(inputs=inputs, output=name),
                        arguments={n: t.name for n, t in tensors.items()})
        self.calls.append(dict(name=name, function=fn, invocation=invocation, contract=contract))
        self.nodes.append(dict(name=name, op="kernel", inputs=inputs, shape=list(destination.shape), dtype=destination.dtype))
        return None


def export_model(model, inputs, output, *, weights=None, finite_values=False, cuda_arch=86, precision_policy="strict"):
    """Run a model's Python composition with symbolic inputs and export real TTIR.

    model is called with keyword arguments named by inputs. Optional weights are
    passed as a weights= dictionary. No GPU kernels or reference models run.
    """
    import numpy as np
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget

    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/"layers").mkdir()
    report = dict(status="running", frontend="static-symbolic", kernels=0, explicit_views=0)
    def write(path, value):
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")
    if precision_policy not in ("strict", "bf16"):
        raise ValueError("precision_policy must be strict or bf16")
    builder = _Builder(inputs, finite_values, precision_policy)
    try:
        token = _capture.set(builder)
        try:
            arguments = dict(builder.inputs)
            if weights is not None:
                arguments["weights"] = weights
            returned = model(**arguments)
        finally:
            _capture.reset(token)
        outputs = returned if isinstance(returned, dict) else {f"output_{i}": t for i, t in enumerate(
            returned if isinstance(returned, (tuple, list)) else (returned,))}
        for tensor in outputs.values():
            builder.require_value(tensor)
        if not outputs:
            raise ValueError("Model must return at least one output tensor")
        write(out/"graph.json", dict(nodes=builder.nodes, outputs=list(dict.fromkeys(t.name for t in outputs.values())),
                                     output_names={n: t.name for n, t in outputs.items()}, finite_values=finite_values,
                                     frontend="static-symbolic-v1", precision_policy=precision_policy))
        np.savez(out/"weights.npz", **builder.weights)
        for call in builder.calls:
            layer = out/"layers"/call["name"]
            layer.mkdir(parents=True)
            write(layer/"contract.json", call["contract"])
            fn = call["function"]
            if fn is None:
                report["explicit_views"] += 1
                continue
            invocation = call["invocation"]
            write(layer/"invocation.json", invocation)
            compiled = triton.compile(ASTSource(fn, {a["name"]: SIGNATURES[a["dtype"]] for a in invocation["arguments"]},
                                               constexprs=invocation["specialization"]),
                                      target=GPUTarget("cuda", cuda_arch, 32), options={"enable_fp_fusion": False})
            text = compiled.asm["ttir"]
            (layer/"kernel.ttir").write_text(text)
            report["kernels"] += 1
            call["contract"]["ttir_sha256"] = hashlib.sha256(text.encode()).hexdigest()
            write(layer/"contract.json", call["contract"])
        report.update(status="passed", weights=len(builder.weights), outputs=len(outputs),
                      triton=triton.__version__)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write(out/"export-report.json", report)
    return out
