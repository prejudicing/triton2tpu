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
from .dtypes import source_values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    out = args.directory.resolve()
    configure_backend()
    request = json.loads((out/"request.json").read_text())
    report = dict(status="running", steps=[], chip="cv181x", mode="BF16",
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
            data = dict(np.load(out/"constants.npz")) if request["weights"] else {}
            def value(name):
                array = data[name]
                if array.dtype not in (np.float32,np.float16,np.bool_) or list(array.shape) != arguments[name]["shape"]:
                    raise ValueError(f"{name}: data dtype/shape differs from invocation")
                return source_values(array,arguments[name]["dtype"])
            np.savez(out/"weights.npz", **{c["tensor"]: value(c["argument"]) for c in native["constants"]})
        else:
            if request["kind"] == "model":
                arrays = dict(np.load(out/"weights.source.npz"))
                np.savez(out/"weights.npz", **{k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()})
            run("native-model", [request["compiler"], "--source", str(out),
                *(["--finite-values"] if request.get("finite_values", True) else []),
                "--outputs="+",".join(request["outputs"]), "-o", "model.top_origin.mlir", "--report", "frontend.json"])
        proof = native if request["kind"] == "kernel" else json.loads((out/"frontend.json").read_text())
        generated = proof.get("generated_constants", [])
        if generated:
            arrays = dict(np.load(out/"weights.npz"))
            for item in generated:
                arrays[item["name"]] = np.full(item["shape"], item["value"], dtype=np.float32)
            np.savez(out/"weights.npz", **{k:np.asarray(v,dtype=np.float32) for k,v in arrays.items()})
        backend = OfficialBackend()
        backend.compile(run,global_codegen=proof.get("global_codegen",False))
        report.update(global_codegen=proof.get("global_codegen",False),precision_policy=proof.get("precision_policy","strict"),status="passed", model_sha256=sha(out/"model.cvimodel"), model_bytes=(out/"model.cvimodel").stat().st_size)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
