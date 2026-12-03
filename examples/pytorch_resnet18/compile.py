"""一个入口：Triton ResNet18 Python 源码 → 完整 CV181X BF16 .cvimodel。"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

from triton_contracts import write_json

EXAMPLE = Path(__file__).resolve().parent
PROJECT = EXAMPLE.parents[1]
ASSETS = EXAMPLE / "assets"
CHECKPOINTS = (["stem_pool"] + [f"layer{s}_{b}_output" for s in range(1, 5) for b in range(2)]
               + ["avg", "flatten", "logits"])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(source, class_name, weights):
    # 模型模块必须提供 weights → instance、instance(x, export=directory) 接口。
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("triton2tpu_example_model", source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name)(weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?", default=EXAMPLE / "triton_model.py")
    parser.add_argument("--class-name", default="TritonResNet18")
    parser.add_argument("--checkpoint", type=Path, default=ASSETS / "weights/resnet18-f37072fd.pth")
    parser.add_argument("--image", type=Path, nargs="+", default=[ASSETS / "images" / (n+".jpg")
                        for n in ("hub-dog", "vision-dog1", "vision-dog2")])
    parser.add_argument("--output", type=Path, default=EXAMPLE / "results/resnet18")
    parser.add_argument("--outputs", nargs="+", choices=CHECKPOINTS, default=["logits"])
    parser.add_argument("--compiler", type=Path, default=PROJECT / "compiler/build/triton2tpu-compile")
    parser.add_argument("--run", action="store_true", help="编译后运行 Top/Tpu/CModel，并与 CPU 参考比较")
    args = parser.parse_args()
    source, output = args.model.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    request = dict(model=str(source), class_name=args.class_name, checkpoint=str(args.checkpoint.resolve()),
                   images=[str(p.resolve()) for p in args.image], outputs=args.outputs,
                   compiler=str(args.compiler.resolve()), run=args.run)
    write_json(output / "request.json", request)
    report = dict(status="running", steps=[], gpu_samples=[], target="cv181x BF16", cmodel_executed=False,
                  source=str(source), source_sha256=sha(source), compiler_sha256=sha(args.compiler),
                  versions={name: importlib.metadata.version(name) for name in ("torch", "triton", "numpy")})
    def save():
        write_json(output / "report.json", report)
    def run(name, command):
        print(name+" ...", flush=True)
        log_path = output / "logs" / (name+".log")
        with log_path.open("w") as log:
            result = subprocess.run(command, cwd=output, stdout=log, stderr=subprocess.STDOUT)
        report["steps"].append(dict(name=name, argv=command, exit_code=result.returncode))
        save()
        if result.returncode:
            print(log_path.read_text()[-6000:], file=sys.stderr)
        result.check_returncode()
    def cpu_stage(stage):
        run(stage, ["bash", str(PROJECT / "01-environment-validation/scripts/cmodel.sh"), "python",
                    str(EXAMPLE / "tpu_pipeline.py"), stage, "--directory", str(output)])
    save()
    try:
        # 保存本次源码与工具链配置；编译算法继续复用正式 compiler/。
        sources = output / "sources"
        for p in EXAMPLE.glob("*.py"):
            target = sources / "example" / p.name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, target)
        shutil.copy2(source, sources / "input-model.py")
        for folder in ("include", "lib", "tools", "scripts"):
            shutil.copytree(PROJECT / "compiler" / folder, sources / "compiler" / folder,
                            ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(PROJECT / "compiler/CMakeLists.txt", sources / "compiler/CMakeLists.txt")
        for label, folder in (("gpu", PROJECT), ("cpu", PROJECT / "01-environment-validation/environments/cmodel")):
            for filename in ("pyproject.toml", "uv.lock"):
                shutil.copy2(folder / filename, sources / f"{label}-{filename}")
        write_json(output / "source-hashes.json", {str(p.relative_to(sources)): sha(p)
                   for p in sorted(sources.rglob("*")) if p.is_file()})

        # 1. 原始 .pth 和图片 → 折叠权重、标准输入、独立原始 BN CPU 参考。
        cpu_stage("prepare")
        preparation = json.loads((output / "preparation.json").read_text())
        policy = json.loads((output / "policy.json").read_text())
        with np.load(output / "weights.npz") as archive:
            network = load_model(source, args.class_name, dict(archive))
        report["gpu"] = torch.cuda.get_device_name(0)

        # 2. 实际运行本次模型源码；首个输入同时导出真实 TTIR、候选图及契约。
        print("export TTIR / graph / contracts ...", flush=True)
        for index, sample in enumerate(preparation["samples"]):
            case = output / "samples" / sample["name"]
            with np.load(case / "inputs.npz") as archive:
                x = torch.from_numpy(archive["X"]).cuda()
            values = network(x, export=output if index == 0 else None)
            actual = {name: value.cpu().numpy() for name, value in values.items()}
            np.savez_compressed(case / "gpu.npz", **actual)
            reference = np.load(case / "cpu.npz")
            errors = {}
            for name in reference.files:
                assert actual[name].shape == reference[name].shape
                np.testing.assert_allclose(actual[name], reference[name], **policy["gpu_vs_cpu"])
                errors[name] = float(np.max(np.abs(actual[name]-reference[name])))
            report["gpu_samples"].append(dict(name=sample["name"], checkpoints=len(errors), max_abs_errors=errors))
            save()
            print(sample["name"]+": GPU/CPU checkpoints passed", flush=True)
        del network, values
        torch.cuda.empty_cache()

        # 3. 真实 TTIR → 原生 C++ Pass / 模型串联 → 官方后端 → .cvimodel。
        cpu_stage("build")
        frontend = json.loads((output / "frontend.json").read_text())
        backend = json.loads((output / "backend-report.json").read_text())
        report.update(status="passed", real_ttir_kernels=frontend["real_ttir_kernels"],
                      explicit_views=frontend["explicit_views"], weights=frontend["weights"],
                      outputs=frontend["outputs"], cmodel_executed=backend["cmodel_executed"],
                      model_bytes=backend["model_bytes"], model_sha256=backend["model_sha256"])
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save()
    print(f"Model: {output / 'model.cvimodel'}", flush=True)
    print(f"Size: {report['model_bytes']:,} bytes; CModel executed: {report['cmodel_executed']}", flush=True)


if __name__ == "__main__":
    main()
