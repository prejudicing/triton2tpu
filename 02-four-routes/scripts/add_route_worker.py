"""四条 Add 路线的独立进程；由 run_four_routes.py 调用。"""

import argparse
from dataclasses import asdict
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / "02-four-routes/examples"))
sys.path.insert(0, str(PROJECT / "01-environment-validation/scripts"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def check(actual, expected):
    result = {"shape": list(actual.shape), "dtype": str(actual.dtype),
              "exact_equal": bool(actual.dtype == expected.dtype and np.array_equal(actual, expected)),
              "max_abs_error": float(np.max(np.abs(actual - expected)))}
    if not result["exact_equal"]:
        raise AssertionError(result)
    return result


def profile_call(function, out):
    import torch
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as prof:
        result = function()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(out / "execution_trace.json"))
    (out / "profiler.txt").write_text(prof.key_averages().table(row_limit=50))
    return result, sorted({e.name for e in prof.events() if "CUDA" in str(e.device_type)})


def disassemble(out):
    records = []
    for binary in sorted(out.rglob("*.cubin")):
        command = ["cuobjdump", "--dump-sass", str(binary)]
        result = subprocess.run(command, capture_output=True, text=True)
        binary.with_suffix(".sass").write_text(result.stdout)
        binary.with_suffix(".sass.log").write_text(result.stderr)
        result.check_returncode()
        records.append({"binary": str(binary.relative_to(out)), "exit_code": result.returncode})
    return records


def gpu_route(route, root, out, report):
    import torch
    from add_model import AddModel

    data = np.load(root / "inputs.npz")
    x = torch.from_numpy(data["x"]).cuda()
    y = torch.from_numpy(data["y"]).cuda()
    model = AddModel().eval().cuda()
    if route == "eager":
        from torch.utils._python_dispatch import TorchDispatchMode

        operations = []

        class RecordDispatch(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                operations.append({"operation": str(func), "inputs": [
                    {"shape": list(v.shape), "dtype": str(v.dtype), "device": str(v.device)}
                    for v in args if isinstance(v, torch.Tensor)]})
                return func(*args, **(kwargs or {}))

        with RecordDispatch():
            actual = model(x, y)
        torch.cuda.synchronize()
        write_json(out / "aten_dispatch.json", operations)
        (out / "dispatch_table.txt").write_text(torch._C._dispatch_dump_table("aten::add.Tensor"))
        actual, kernels = profile_call(lambda: model(x, y), out)
        report["gpu_kernels"] = kernels
        report["scope"] = "Eager 调用预编译 ATen CUDA 实现；没有为本模型新生成 TTIR/PTX/cubin"
    elif route == "compile":
        import torch._inductor.config as config
        from torch._dynamo.backends.registry import lookup_backend

        config.trace.enabled = True
        config.trace.debug_dir = str(out / "inductor_debug")
        config.fx_graph_cache = False
        backend = lookup_backend("inductor")

        def save_dynamo_graph(graph, inputs):
            (out / "dynamo_fx.txt").write_text(str(graph.graph))
            (out / "dynamo_fx.py").write_text(graph.code)
            return backend(graph, inputs)

        compiled = torch.compile(model, backend=save_dynamo_graph, fullgraph=True, dynamic=False)
        actual = compiled(x, y)
        torch.cuda.synchronize()
        # 编译完成后单独记录执行，避免将编译辅助 Kernel 当作 Add Kernel。
        actual, kernels = profile_call(lambda: compiled(x, y), out)
        report["gpu_kernels"] = kernels
        report["scope"] = "Dynamo 捕获后调用真实 Inductor 后端；无梯度，只有推理 forward 图"
        report["disassembly"] = disassemble(out)
    else:
        import triton
        from export_add import add_kernel

        actual = torch.full_like(x, float("nan"))
        grid = (1,)
        compiled = add_kernel[grid](x, y, actual, 256, 256)
        torch.cuda.synchronize()
        (out / "kernel.py.txt").write_text(add_kernel.src)
        for name, value in compiled.asm.items():
            if isinstance(value, bytes):
                (out / f"kernel.{name}").write_bytes(value)
            else:
                (out / f"kernel.{name}").write_text(value)
        metadata = compiled.metadata._asdict()
        metadata["target"] = asdict(compiled.metadata.target)
        write_json(out / "kernel.json", {"grid": grid, "N": 256, "BLOCK": 256,
                   "signature": ["*fp32", "*fp32", "*fp32"],
                   "shape": [1, 1, 1, 256], "layout": "contiguous", "aliasing": "disjoint",
                   "target": asdict(triton.runtime.driver.active.get_current_target()),
                   "asm_keys": list(compiled.asm), "metadata": metadata})
        report["disassembly"] = disassemble(out)
        report["scope"] = "手写 Triton Kernel，真实编译、运行并保存 compiled.asm 的各阶段产物"
    actual_host = actual.detach().cpu().numpy()
    np.save(out / "actual.npy", actual_host)
    report["comparison"] = check(actual_host, data["reference"])


def export_torchscript(root, out, report):
    import torch
    from add_model import AddModel
    data = np.load(root / "inputs.npz")
    x, y = torch.from_numpy(data["x"]), torch.from_numpy(data["y"])
    traced = torch.jit.trace(AddModel().eval(), (x, y))
    traced.save(str(out / "add.pt"))
    (out / "torchscript.code.txt").write_text(traced.code)
    (out / "torchscript.graph.txt").write_text(str(traced.graph))
    (out / "torchscript.inlined_graph.txt").write_text(str(traced.inlined_graph))
    actual = traced(x, y).numpy()
    np.save(out / "export-reference.npy", actual)
    report["comparison"] = check(actual, data["reference"])


def tpu_route(root, out, report):
    import torch
    data = np.load(root / "inputs.npz")
    model = torch.jit.load(str(out / "add.pt"), map_location="cpu").eval()
    (out / "loaded_torchscript.graph.txt").write_text(str(model.inlined_graph))
    x, y = torch.from_numpy(data["x"]), torch.from_numpy(data["y"])
    actual = model(x, y).detach().numpy()
    np.save(out / "loaded-torchscript-output.npy", actual)
    report["torchscript_comparison"] = check(actual, data["reference"])
    names = [v.debugName() for v in list(model.inlined_graph.inputs())[1:]]
    np.savez(out / "import-inputs.npz", **dict(zip(names, (data["x"], data["y"]))))
    toolkit = Path(importlib.util.find_spec("tpu_mlir").origin).parent
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = f"/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:{toolkit}/lib:{toolkit}/lib/third_party"
    env["PATH"] = f"{toolkit}/bin:{env['PATH']}"
    env["PYTHONPATH"] = f"{toolkit}:{toolkit}/python:{toolkit}/lib"
    # wheel 初始化会重写 LD_LIBRARY_PATH；先导入、恢复，再进入官方工具。
    bootstrap = ("import os,runpy,sys; safe=os.environ['LD_LIBRARY_PATH']; "
                 "import tpu_mlir; os.environ['LD_LIBRARY_PATH']=safe; "
                 "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
    opt = str(toolkit / "bin/tpuc-opt")

    def tool(name, *args):
        return [sys.executable, "-c", bootstrap, str(toolkit / "python/tools" / name), *args]

    report["steps"] = []

    def run(name, command):
        with (out / f"{name}.log").open("w") as log:
            completed = subprocess.run(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
        report["steps"].append({"name": name, "argv": command, "exit_code": completed.returncode})
        write_json(out / "tpu-progress.json", report)
        if completed.returncode:
            raise RuntimeError(f"{name}: exit={completed.returncode}; see {out / (name+'.log')}")

    run("import", tool("model_transform.py", "--model_name", "add", "--model_def", "add.pt",
        "--input_shapes", "[[1,1,1,256],[1,1,1,256]]", "--mlir", "add.top.mlir", "--debug"))
    run("top-reference", tool("model_runner.py", "--input", "import-inputs.npz", "--model", "add.top.mlir", "--output", "top-output.npz"))
    run("lowering", [opt, "add.top.mlir", "--processor-assign=chip=cv181x mode=BF16", "--processor-top-optimize", "--convert-top-to-tpu=weightFileName=add.bf16.weights.npz asymmetric=false", "--canonicalize", "--weight-fold", "-o", "add.tpu.mlir"])
    run("tpu-reference", tool("model_runner.py", "--input", "import-inputs.npz", "--model", "add.tpu.mlir", "--output", "tpu-output.npz"))
    run("backend", [opt, "add.tpu.mlir", "--mlir-disable-threading", "--strip-io-quant", "--processor-tpu-optimize", "--dev-parallel", "--weight-reorder", "--subnet-divide=dynamic=false", "--op-reorder", "--topo-sort", "--layer-group=opt=2", "--core-parallel", "--after-layergroup-weight-reorder", "--address-assign", "-o", "add.final.mlir"])
    run("codegen", [opt, "add.final.mlir", "--codegen=model_file=add.cvimodel model_version=latest", "-o", "/dev/null"])
    run("cmodel", tool("model_runner.py", "--input", "import-inputs.npz", "--model", "add.cvimodel", "--output", "cmodel-output.npz"))
    from tpu_mlir.python.utils.mlir_parser import MlirParser
    comparisons = {}
    for stage, ir in (("top", "add.top.mlir"), ("tpu", "add.tpu.mlir"), ("cmodel", "add.tpu.mlir")):
        declared = MlirParser(str(out / ir)).get_output_op_names_n_shapes()
        name = next(iter(declared))
        with np.load(out / f"{stage}-output.npz") as values:
            comparisons[stage] = {"output_name": name, **check(values[name], data["reference"])}
    with np.load(out / "cmodel-output.npz") as values:
        np.save(out / "actual.npy", values[next(iter(declared))])
    report["comparisons"] = comparisons
    report["scope"] = "真实 PyTorch TorchScript → 官方 TorchConverter → Top → CV181X BF16 → CModel；无手写 Top 替代"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=("eager", "compile", "triton", "torchscript", "tpu"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    name = "pytorch_tpu" if args.route in ("torchscript", "tpu") else args.route
    out = root / name
    out.mkdir(exist_ok=True)
    if args.route == "compile":
        os.environ.update({"TORCHINDUCTOR_CACHE_DIR": str(out / "inductor_cache"),
            "TRITON_CACHE_DIR": str(out / "triton_cache"), "TRITON_KERNEL_DUMP": "1",
            "TRITON_DUMP_DIR": str(out / "triton_dump"), "TORCH_LOGS": "graph_code,aot_graphs,output_code"})
    import torch
    report = {"route": args.route, "python": sys.version, "executable": sys.executable,
        "platform": platform.platform(), "torch": torch.__version__, "torch_git": torch.version.git_version,
        "torch_cuda": torch.version.cuda, "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": hashlib.sha256((root / "inputs.npz").read_bytes()).hexdigest(), "status": "running"}
    if args.route in ("eager", "compile", "triton"):
        report["gpu"] = torch.cuda.get_device_name(0)
        report["triton"] = importlib.metadata.version("triton")
    try:
        if args.route == "torchscript":
            export_torchscript(root, out, report)
        elif args.route == "tpu":
            report["tpu_mlir"] = importlib.metadata.version("tpu-mlir")
            tpu_route(root, out, report)
        else:
            gpu_route(args.route, root, out, report)
        report["status"] = "passed"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        write_json(out / f"{args.route}-report.json", report)
    print(f"{args.route}: passed", flush=True)


if __name__ == "__main__":
    main()
