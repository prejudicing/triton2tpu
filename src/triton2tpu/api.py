"""Explicit compilation APIs. No repository-relative tool discovery or CPU fallback."""
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
from .dtypes import SIGNATURES
import shutil
import subprocess
import sys


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def native_tool(name, native_dir=None):
    directory = native_dir or os.environ.get("TRITON2TPU_NATIVE_DIR")
    if directory:
        tool = Path(directory).resolve()/name
        if not tool.is_file():
            raise FileNotFoundError(f"Native tool does not exist: {tool}")
        return str(tool)
    tool = shutil.which(name)
    if tool is None:
        raise FileNotFoundError(f"Install the native archive and set TRITON2TPU_NATIVE_DIR: {name}")
    return tool


def start(output, kind, backend_python, native_dir):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output/"logs").mkdir()
    request = dict(kind=kind, backend_python=str(Path(backend_python).absolute()),
                   compiler=native_tool("triton2tpu-kernel" if kind == "kernel" else "triton2tpu-compile", native_dir))
    report = dict(status="running", kind=kind, steps=[], compiler_sha256=sha(request["compiler"]))
    return output, request, report


def run(output, report, name, command):
    with (output/"logs"/(name+".log")).open("w") as log:
        process = subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT)
    report["steps"].append(dict(name=name, argv=command, exit_code=process.returncode))
    write_json(output/"report.json", report)
    if process.returncode:
        raise RuntimeError(f"{name} failed ({process.returncode}); see {output/'logs'/(name+'.log')}")


def worker(output, request, report, module, stage=None):
    command = [request["backend_python"], "-I", "-m", "triton2tpu."+module]
    if stage:
        command.append(stage)
    command += ["--directory", str(output)]
    run(output, report, stage or module, command)


def load_source(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("triton2tpu_user_source", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def compile_kernel(source, function, invocation, output, *, backend_python, native_dir=None, weights=None, cuda_arch=86):
    """Compile one supported JIT function; return its .cvimodel path."""
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    out, request, report = start(output, "kernel", backend_python, native_dir)
    try:
        source = Path(source).resolve()
        fn = getattr(load_source(source), function)
        contract = json.loads(Path(invocation).read_text()) if isinstance(invocation, (str, Path)) else dict(invocation)
        parameters = {a["name"]: a for a in contract["arguments"]}
        constants = dict(contract["specialization"])
        for parameter in fn.params:
            if parameter.is_constexpr and parameter.default is not inspect.Parameter.empty:
                constants.setdefault(parameter.name, parameter.default)
        names = [name for name in fn.arg_names if name not in constants]
        if set(names) != set(parameters) or set(constants)&set(parameters):
            raise ValueError("Bind every parameter exactly once as pointer or specialization")
        contract.update(arguments=[parameters[name] for name in names], specialization=constants)
        write_json(out/"invocation.json", contract)
        shutil.copy2(source, out/"source.py")
        compiled = triton.compile(ASTSource(fn, {name: SIGNATURES[parameters[name]["dtype"]] for name in names}, constexprs=constants),
                                 target=GPUTarget("cuda", cuda_arch, 32), options={"enable_fp_fusion": False})
        (out/"kernel.ttir").write_text(compiled.asm["ttir"])
        run(out, report, "native", [request["compiler"], "kernel.ttir", "--invocation", "invocation.json",
                                   "-o", "model.top_origin.mlir", "--report", "native-report.json"])
        if weights is not None:
            shutil.copy2(weights, out/"constants.npz")
        request.update(weights=weights is not None)
        write_json(out/"request.json", request)
        worker(out, request, report, "backend")
        report.update(status="passed", source_sha256=sha(source), triton=importlib.metadata.version("triton"),
                      model_sha256=sha(out/"model.cvimodel"))
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out/"report.json", report)
    return out/"model.cvimodel"


def _build_model(source, out, request, report, outputs=None):
    source = Path(source).resolve()
    shutil.copy2(source/"graph.json", out/"graph.json")
    shutil.copytree(source/"layers", out/"layers")
    shutil.copy2(source/"weights.npz", out/"weights.source.npz")
    graph = json.loads((out/"graph.json").read_text())
    request.update(outputs=outputs or graph["outputs"], finite_values=graph.get("finite_values", True))
    write_json(out/"request.json", request)
    worker(out, request, report, "backend")
    report.update(status="passed", model_sha256=sha(out/"model.cvimodel"))


def compile_source(source, entry, inputs, output, *, backend_python, native_dir=None,
                   weights=None, finite_values=False, cuda_arch=86, precision_policy="strict"):
    """Capture an explicit static model entry and compile it without inference."""
    from .frontend import export_model
    out, request, report = start(output, "model", backend_python, native_dir)
    try:
        model = getattr(load_source(source), entry)
        if isinstance(weights, (str, Path)):
            import numpy as np
            with np.load(weights) as arrays:
                weights = dict(arrays)
        package = export_model(model, inputs, out/"source", weights=weights,
                               finite_values=finite_values, cuda_arch=cuda_arch, precision_policy=precision_policy)
        _build_model(package, out, request, report)
        report.update(source_sha256=sha(source), entry=entry, frontend="static-symbolic")
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out/"report.json", report)
    return out/"model.cvimodel"


def compile_model(source, output, *, backend_python, native_dir=None, outputs=None):
    """Compile an explicit graph/TTIR/contract/weights model package."""
    out, request, report = start(output, "model", backend_python, native_dir)
    try:
        _build_model(source, out, request, report, outputs)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out/"report.json", report)
    return out/"model.cvimodel"


def compile_resnet18(checkpoint, output, *, backend_python, native_dir=None,
                     input_shape=(1, 3, 224, 224), source=None, class_name="TritonResNet18", cuda_arch=86):
    """Export and compile ResNet18 without executing the model or reference inference."""
    out, request, report = start(output, "resnet18", backend_python, native_dir)
    try:
        request.update(checkpoint=str(Path(checkpoint).resolve()), outputs=["logits"], input_shape=list(input_shape))
        write_json(out/"request.json", request)
        worker(out, request, report, "resnet_worker")
        if source is None:
            from ._resnet.triton_model import TritonResNet18
            factory = TritonResNet18
        else:
            factory = getattr(load_source(source), class_name)
        factory.export(out, input_shape=input_shape, cuda_arch=cuda_arch)
        worker(out, request, report, "backend")
        report.update(status="passed", model_sha256=sha(out/"model.cvimodel"))
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out/"report.json", report)
    return out/"model.cvimodel"
