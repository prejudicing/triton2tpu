"""Explicit compilation APIs. No repository-relative tool discovery or CPU fallback."""
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import os
from pathlib import Path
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


def compile_kernel(source, function, invocation, output, *, backend_python, native_dir=None, data=None, run_model=False, cuda_arch=86):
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
        compiled = triton.compile(ASTSource(fn, {name: "*fp32" for name in names}, constexprs=constants),
                                 target=GPUTarget("cuda", cuda_arch, 32), options={"enable_fp_fusion": False})
        (out/"kernel.ttir").write_text(compiled.asm["ttir"])
        run(out, report, "native", [request["compiler"], "kernel.ttir", "--invocation", "invocation.json",
                                   "-o", "model.top_origin.mlir", "--report", "native-report.json"])
        if data is not None:
            shutil.copy2(data, out/"data.npz")
        request.update(run=run_model, data=data is not None)
        write_json(out/"request.json", request)
        worker(out, request, report, "backend")
        report.update(status="passed", source_sha256=sha(source), triton=importlib.metadata.version("triton"),
                      model_sha256=sha(out/"model.cvimodel"), cmodel_executed=run_model)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out/"report.json", report)
    return out/"model.cvimodel"


def compile_model(source, output, *, backend_python, native_dir=None, outputs=None, data=None, run_model=False):
    """Compile an explicit graph/TTIR/contract/weights model package."""
    out, request, report = start(output, "model", backend_python, native_dir)
    try:
        source = Path(source).resolve()
        shutil.copy2(source/"graph.json", out/"graph.json")
        shutil.copytree(source/"layers", out/"layers")
        shutil.copy2(source/"weights.npz", out/"weights.source.npz")
        if data is not None:
            shutil.copy2(data, out/"inputs.npz")
        graph = json.loads((out/"graph.json").read_text())
        request.update(outputs=outputs or graph["outputs"], run=run_model)
        write_json(out/"request.json", request)
        worker(out, request, report, "backend")
        report.update(status="passed", model_sha256=sha(out/"model.cvimodel"), cmodel_executed=run_model)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out/"report.json", report)
    return out/"model.cvimodel"


def compile_resnet18(checkpoint, images, output, *, backend_python, native_dir=None, source=None, class_name="TritonResNet18", run_model=False):
    """Compile the explicit ResNet18 export protocol; not arbitrary Python capture."""
    import numpy as np
    import torch
    out, request, report = start(output, "resnet18", backend_python, native_dir)
    try:
        request.update(checkpoint=str(Path(checkpoint).resolve()), images=[str(Path(p).resolve()) for p in images],
                       outputs=["logits"], run=run_model)
        write_json(out/"request.json", request)
        worker(out, request, report, "resnet_worker", "prepare")
        if source is None:
            from ._resnet.triton_model import TritonResNet18
            factory = TritonResNet18
        else:
            factory = getattr(load_source(source), class_name)
        network = factory(dict(np.load(out/"weights.npz")))
        preparation = json.loads((out/"preparation.json").read_text())
        policy = json.loads((out/"policy.json").read_text())
        report["gpu_samples"] = []
        for index, sample in enumerate(preparation["samples"]):
            case = out/"samples"/sample["name"]
            x = torch.from_numpy(np.load(case/"inputs.npz")["X"]).cuda()
            values = network(x, export=out if index == 0 else None)
            actual = {name: value.cpu().numpy() for name, value in values.items()}
            np.savez_compressed(case/"gpu.npz", **actual)
            reference = np.load(case/"cpu.npz")
            for name in reference.files:
                assert actual[name].shape == reference[name].shape
                np.testing.assert_allclose(actual[name], reference[name], **policy["gpu_vs_cpu"])
            report["gpu_samples"].append(dict(name=sample["name"], checkpoints=len(reference.files)))
        del network, values
        torch.cuda.empty_cache()
        worker(out, request, report, "resnet_worker", "build")
        report.update(status="passed", model_sha256=sha(out/"model.cvimodel"), cmodel_executed=run_model)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        write_json(out/"report.json", report)
    return out/"model.cvimodel"
