"""Installed backend worker; runs only in the pinned CPU Python environment."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import numpy as np

from .runtime_env import configure_backend
from .api import write_json, sha
from .official_backend import OfficialBackend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    out = args.directory.resolve()
    configure_backend()
    request = json.loads((out/"request.json").read_text())
    report = dict(status="running", steps=[], chip="cv181x", mode="BF16", cmodel_executed=False,
                  versions={n: importlib.metadata.version(n) for n in ("tpu-mlir", "numpy")})
    def save():
        write_json(out/"backend-report.json", report)
    def run(name, command):
        with (out/"logs"/(name+".log")).open("w") as log:
            process = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        report["steps"].append(dict(name=name, argv=command, exit_code=process.returncode))
        save()
        process.check_returncode()
    try:
        if request["kind"] == "kernel":
            native = json.loads((out/"native-report.json").read_text())
            invocation = json.loads((out/"invocation.json").read_text())
            arguments = {a["name"]: a for a in invocation["arguments"]}
            data = dict(np.load(out/"data.npz")) if request["data"] else {}
            def value(name):
                array = data[name]
                if array.dtype != np.float32 or list(array.shape) != arguments[name]["shape"]:
                    raise ValueError(f"{name}: data dtype/shape differs from invocation")
                return array
            np.savez(out/"weights.npz", **{c["tensor"]: value(c["argument"]) for c in native["constants"]})
            if request["run"]:
                np.savez(out/"inputs.npz", **{a["tensor"]: value(a["argument"]) for a in native["inputs"]})
        else:
            arrays = dict(np.load(out/"weights.source.npz"))
            np.savez(out/"weights.npz", **arrays)
            run("native-model", [request["compiler"], "--source", str(out), "--finite-values",
                "--outputs="+",".join(request["outputs"]), "-o", "model.top_origin.mlir", "--report", "frontend.json"])
        backend = OfficialBackend()
        backend.compile(run)
        if request["run"]:
            for stage in ("top", "tpu", "cmodel"):
                run(stage, backend.inference_command(stage))
            if request["kind"] == "kernel":
                raw = np.load(out/"cmodel.npz")["result"]
                shape = tuple(arguments[native["output"]]["shape"])
                runtime_shape = shape+(1, 1) if len(shape) == 2 else shape
                if raw.shape != runtime_shape:
                    raise ValueError(f"CVI output ABI: expected {runtime_shape}, got {raw.shape}")
                np.savez(out/"cmodel.logical.npz", **{native["output"]: raw.reshape(shape)})
            if request["kind"] == "model":
                import os
                safe = os.environ["LD_LIBRARY_PATH"]
                import tpu_mlir
                os.environ["LD_LIBRARY_PATH"] = safe
                from utils.mlir_parser import MlirParser, Operation as ParsedOperation
                parsed = MlirParser(str(out/"model.tpu.mlir"))
                physical = [ParsedOperation.outputs(v.owner)[list(v.owner.results).index(v)] for v in parsed.return_op.operands]
                assert len(physical) == len(request["outputs"])
                shapes = {n["name"]: tuple(n["shape"]) for n in json.loads((out/"graph.json").read_text())["nodes"]}
                raw, logical = np.load(out/"cmodel.npz"), {}
                for name, runtime in zip(request["outputs"], physical):
                    array, shape = raw[runtime], shapes[name]
                    abi = shape+(1, 1) if len(shape) == 2 else shape
                    if array.shape != abi:
                        raise ValueError(f"CVI output ABI mismatch for {name}: {array.shape} != {abi}")
                    logical[name] = array.reshape(shape)
                np.savez(out/"cmodel.logical.npz", **logical)
            report["cmodel_executed"] = True
        report.update(status="passed", model_sha256=sha(out/"model.cvimodel"), model_bytes=(out/"model.cvimodel").stat().st_size)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
