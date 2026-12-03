"""独立验证手写 Top Add → CV181X BF16 → CVI CModel，不进行 TTIR 转换。"""

import argparse
import hashlib
import importlib.util
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import sysconfig

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="已保存的 Add data.npz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = np.load(args.input)
    shape = (1, 1, 1, 256)
    root_spec = importlib.util.find_spec("tpu_mlir")
    root = Path(root_spec.origin).parent
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logs = output / "logs"
    logs.mkdir()
    env = os.environ.copy()
    # The wheel bundles Ubuntu 22.04 glibc. Prefer host libraries on WSL Ubuntu 24.04.
    multiarch = sysconfig.get_config_var("MULTIARCH")
    host_libs = [f"/lib/{multiarch}", f"/usr/lib/{multiarch}"]
    env.update({
        "TPUC_ROOT": str(root),
        "OMP_NUM_THREADS": "4",
        "PATH": str(root / "bin") + os.pathsep + env.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join((str(root), str(root / "python"), str(root / "lib"))),
        "LD_LIBRARY_PATH": os.pathsep.join((*host_libs, str(root / "lib"), str(root / "lib/third_party"))),
    })
    report = {
        "scope": "独立手写 Top Add 基线；不是 TTIR Adapter 产物",
        "command": [sys.executable, *sys.argv],
        "platform": platform.platform(),
        "python": sys.version,
        "toolchain_root": str(root),
        "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"],
        "tpu_mlir_version": importlib.metadata.version("tpu_mlir"),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "chip": "cv181x",
        "precision": "BF16",
        "shape": shape,
        "input_file": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "steps": [],
        "status": "running",
    }

    def save():
        (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    def run(name, command):
        with (logs / (name + ".log")).open("w") as log:
            result = subprocess.run(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
        report["steps"].append({"name": name, "argv": list(map(str, command)), "exit_code": result.returncode})
        save()
        print(f"{name}: exit={result.returncode}", flush=True)
        if result.returncode:
            raise RuntimeError(f"{name} 失败，见 {logs / (name + '.log')}")

    np.savez(output / "inputs.npz", X=data["x"].reshape(shape), Y=data["y"].reshape(shape))
    np.savez(output / "reference.npz", Z=data["reference"].reshape(shape))
    np.savez(output / "weights.npz")
    (output / "add.origin.mlir").write_text('''module @add attributes {module.weight_file = "weights.npz", module.platform = "ONNX", module.state = "TOP_F32", module.chip = "ALL"} {
  func.func @main(%arg0: tensor<1x1x1x256xf32>, %arg1: tensor<1x1x1x256xf32>) -> tensor<1x1x1x256xf32> {
    %x = "top.Input"(%arg0) : (tensor<1x1x1x256xf32>) -> tensor<1x1x1x256xf32> loc("X")
    %y = "top.Input"(%arg1) : (tensor<1x1x1x256xf32>) -> tensor<1x1x1x256xf32> loc("Y")
    %z = "top.Add"(%x, %y) {do_relu = false} : (tensor<1x1x1x256xf32>, tensor<1x1x1x256xf32>) -> tensor<1x1x1x256xf32> loc("Z")
    return %z : tensor<1x1x1x256xf32>
  }
}
''')
    opt = str(root / "bin/tpuc-opt")
    runner = [sys.executable, str(root / "python/tools/model_runner.py")]
    try:
        run("version", [opt, "--version"])
        run("top-opt", [opt, "add.origin.mlir", "--struct-optimize", "--shape-infer", "--canonicalize", "--extra-optimize", "-o", "add.top.mlir"])
        run("top-reference", [*runner, "--input", "inputs.npz", "--model", "add.top.mlir", "--output", "top-output.npz"])
        run("lowering", [opt, "add.top.mlir", "--processor-assign=chip=cv181x mode=BF16", "--processor-top-optimize", "--convert-top-to-tpu=weightFileName=add.bf16.weights.npz asymmetric=false", "--canonicalize", "--weight-fold", "-o", "add.tpu.mlir"])
        run("tpu-reference", [*runner, "--input", "inputs.npz", "--model", "add.tpu.mlir", "--output", "tpu-output.npz"])
        run("backend", [opt, "add.tpu.mlir", "--mlir-disable-threading", "--strip-io-quant", "--processor-tpu-optimize", "--dev-parallel", "--weight-reorder", "--subnet-divide=dynamic=false", "--op-reorder", "--topo-sort", "--layer-group=opt=2", "--core-parallel", "--after-layergroup-weight-reorder", "--address-assign", "-o", "add.final.mlir"])
        run("codegen", [opt, "add.final.mlir", "--codegen=model_file=add.cvimodel model_version=latest", "-o", "/dev/null"])
        run("cmodel", [*runner, "--input", "inputs.npz", "--model", "add.cvimodel", "--output", "cmodel-output.npz"])
        reference = data["reference"].reshape(shape)
        comparisons = {}
        for stage, output_name in (("top", "Z"), ("tpu", "Z_f32"), ("cmodel", "Z_f32")):
            with np.load(output / f"{stage}-output.npz") as values:
                actual = values[output_name]
                comparisons[stage] = {
                    "output_name": output_name,
                    "shape": list(actual.shape),
                    "exact_equal": bool(np.array_equal(actual, reference)),
                    "max_abs_error": float(np.max(np.abs(actual - reference))),
                }
        report["comparison_rule"] = "严格形状与逐元素精确相等；本组输入及和均可由 BF16 精确表示"
        report["comparisons"] = comparisons
        if not all(v["exact_equal"] for v in comparisons.values()):
            raise RuntimeError("数值比较失败")
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = str(error)
        raise
    finally:
        save()
    print(json.dumps(report["comparisons"], indent=2))


if __name__ == "__main__":
    main()
