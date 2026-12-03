"""用相同 Add 输入运行四条路线；输出目录必须不存在。"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def index_artifacts(root):
    """为真实生成的文件建立阅读顺序，不生成或伪造任何 IR。"""
    config = next((root / "compile/inductor_cache").rglob("*.best_config"))
    selection = json.loads(config.read_text())
    cache = root / "compile/triton_cache" / selection["triton_cache_hash"]
    selection["best_config_file"] = str(config.relative_to(root))
    selection["selected_artifacts"] = [str(p.relative_to(root)) for p in sorted(cache.iterdir()) if p.is_file()]
    (root / "compile/selected_kernel.json").write_text(json.dumps(selection, indent=2))
    compile_log = root / "compile.log"
    aot = [line for line in compile_log.read_text().splitlines() if "[__aot_graphs]" in line]
    (root / "compile/aot_graphs.log").write_text("\n".join(aot) + "\n")
    lines = ["# Add 四条路线产物索引", "", "共同输入见 [inputs.npz](inputs.npz)，执行与比较结果见 [report.json](report.json)。", "",
             "各条路线只列实际生成的产物；Eager 没有为本模型重新生成编译 IR。", ""]
    groups = {
        "1. PyTorch Eager → NVIDIA GPU": ["eager/aten_dispatch.json", "eager/dispatch_table.txt", "eager/profiler.txt", "eager/execution_trace.json", "eager/actual.npy"],
        "2. torch.compile → Inductor → Triton → NVIDIA GPU": ["compile/dynamo_fx.*", "compile/aot_graphs.log", "compile/inductor_debug/**/fx_graph_readable.py", "compile/inductor_debug/**/fx_graph_transformed.py", "compile/inductor_debug/**/ir_pre_fusion.txt", "compile/inductor_debug/**/ir_post_fusion.txt", "compile/inductor_debug/**/output_code.py", "compile/selected_kernel.json", "compile/inductor_cache/**/*.best_config", "compile/triton_cache/**/*.ttir", "compile/triton_cache/**/*.ttgir", "compile/triton_cache/**/*.llir", "compile/triton_cache/**/*.ptx", "compile/triton_cache/**/*.cubin", "compile/triton_cache/**/*.sass", "compile/execution_trace.json", "compile/actual.npy"],
        "3. PyTorch → TorchScript → TPU-MLIR → CV181X CModel": ["pytorch_tpu/torchscript.code.txt", "pytorch_tpu/torchscript.graph.txt", "pytorch_tpu/add.pt", "pytorch_tpu/loaded_torchscript.graph.txt", "pytorch_tpu/add.top_origin.mlir", "pytorch_tpu/add.top.mlir", "pytorch_tpu/add.tpu.mlir", "pytorch_tpu/add.final.mlir", "pytorch_tpu/add.cvimodel", "pytorch_tpu/cmodel.log", "pytorch_tpu/actual.npy"],
        "4. 手写 Triton → NVIDIA GPU": ["triton/kernel.py.txt", "triton/kernel.json", "triton/kernel.ttir", "triton/kernel.ttgir", "triton/kernel.llir", "triton/kernel.ptx", "triton/kernel.cubin", "triton/kernel.sass", "triton/actual.npy"],
    }
    for title, patterns in groups.items():
        lines.extend([f"## {title}", ""])
        for pattern in patterns:
            for path in sorted(root.glob(pattern)):
                relative = path.relative_to(root).as_posix()
                lines.append(f"- [{relative}]({relative})")
        lines.append("")
    lines.extend(["compile 的缓存含自动调优候选配置，不能把所有 cubin 都当成最终执行配置。查看 `.best_config` 和 profiler 中的实际 Kernel 名称。", "",
                  "这里只验证推理 Add：GPU 为 FP32，CV181X 内部计算为 BF16，输入及其和可由 BF16 精确表示。没有反向图，也没有实机性能结论。", ""])
    (root / "INDEX.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    project = Path(__file__).resolve().parents[2]
    (root / "sources").mkdir()
    for source in (Path(__file__), project / "02-four-routes/scripts/add_route_worker.py", project / "01-environment-validation/scripts/export_add.py", project / "02-four-routes/examples/add_model.py"):
        shutil.copy2(source, root / "sources" / source.name)
    for prefix, directory in (("gpu", project), ("cmodel", project / "01-environment-validation/environments/cmodel")):
        for name in ("pyproject.toml", "uv.lock", ".python-version"):
            shutil.copy2(directory / name, root / "sources" / f"{prefix}-{name.lstrip('.')}")
    host = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    (root / "nvidia-smi.txt").write_text(host.stdout + host.stderr)
    i = np.arange(256, dtype=np.int64)
    x = (((i % 97) - 48).astype(np.float32) / 8).reshape(1, 1, 1, 256)
    y = (((i % 53) - 26).astype(np.float32) / 16).reshape(x.shape)
    np.savez(root / "inputs.npz", x=x, y=y, reference=x+y)
    report = {"command": [sys.executable, *sys.argv], "shape": list(x.shape), "dtype": "float32",
              "comparison": "strict shape and element equality; finite dyadic inputs and sums exactly representable in BF16",
              "input_sha256": hashlib.sha256((root / "inputs.npz").read_bytes()).hexdigest(), "steps": []}
    worker = str(project / "02-four-routes/scripts/add_route_worker.py")
    failed = False
    for route in ("eager", "compile", "triton", "torchscript", "tpu"):
        if route == "tpu":
            command = ["bash", str(project / "01-environment-validation/scripts/cmodel.sh"), "python", worker, "--route", route, "--root", str(root)]
        else:
            command = [sys.executable, worker, "--route", route, "--root", str(root)]
        with (root / f"{route}.log").open("w") as log:
            completed = subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT)
        report["steps"].append({"route": route, "argv": command, "exit_code": completed.returncode})
        failed |= completed.returncode != 0
        (root / "report.json").write_text(json.dumps(report, indent=2))
        print(f"{route}: exit={completed.returncode}", flush=True)
    if not failed:
        values = [np.load(root / route / "actual.npy") for route in ("eager", "compile", "triton", "pytorch_tpu")]
        reference = x+y
        report["all_four_exact_equal"] = all(v.dtype == reference.dtype and np.array_equal(reference, v) for v in values)
        failed = not report["all_four_exact_equal"]
    report["status"] = "failed" if failed else "passed"
    (root / "report.json").write_text(json.dumps(report, indent=2))
    if not failed:
        index_artifacts(root)
    report["artifacts"] = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
    (root / "report.json").write_text(json.dumps(report, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
