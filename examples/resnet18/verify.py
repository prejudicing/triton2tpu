"""Independent ResNet18 reference inference and CModel validation for examples."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn.utils import fuse_conv_bn_eval
from torchvision.models import ResNet18_Weights

from triton2tpu._resnet.model import ResNet18
from triton2tpu._resnet.triton_contracts import write_json

from triton2tpu.runtime_env import configure_backend
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference import Inference

CHECKPOINTS = (["stem_pool"] + [f"layer{s}_{b}_output" for s in range(1, 5) for b in range(2)]
               + ["avg", "flatten", "logits"])
POLICY = {"gpu_vs_cpu": {"atol": 5e-4, "rtol": 5e-4},
          "top_vs_cpu": {"atol": 5e-4, "rtol": 5e-4},
          "target_vs_cpu": {"min_cosine": .99, "max_relative_l2": .05},
          "cmodel_vs_tpu": {"min_cosine": .999, "max_relative_l2": .02}}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cpu_outputs(model, x):
    values, hooks = {}, []
    def capture(name):
        def hook(module, inputs, output):
            values[name] = output.detach().numpy().copy()
        return hook
    modules = {"stem_pool": model.maxpool, "avg": model.avgpool, "logits": model.fc}
    modules.update({f"layer{s}_{b}_output": block for s in range(1, 5)
                    for b, block in enumerate(getattr(model, f"layer{s}"))})
    for name, module in modules.items():
        hooks.append(module.register_forward_hook(capture(name)))
    with torch.inference_mode():
        model(x)
    for hook in hooks:
        hook.remove()
    values["flatten"] = values["avg"].reshape(1, 512).copy()
    return values


def prepare(directory, request):
    """从原始 checkpoint 和图片开始；不读取旧实验的 TTIR/图/折叠权重。"""
    assets = directory / "assets"
    assets.mkdir()
    checkpoint = assets / "checkpoint.pth"
    shutil.copy2(request["checkpoint"], checkpoint)
    model = ResNet18().eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
    samples = []
    for image_path in map(Path, request["images"]):
        sample = directory / "samples" / image_path.stem
        sample.mkdir(parents=True)
        image_copy = assets / image_path.name
        shutil.copy2(image_path, image_copy)
        with Image.open(image_copy) as image:
            x = transform(image.convert("RGB")).unsqueeze(0).contiguous()
        np.savez(sample / "inputs.npz", X=x.numpy())
        np.savez_compressed(sample / "cpu.npz", **cpu_outputs(model, x))
        samples.append(dict(name=image_path.stem, input=f"samples/{image_path.stem}/inputs.npz",
                            image_sha256=sha(image_copy), input_sha256=sha(sample / "inputs.npz")))

    # 顺序与原实验一致：官方 fuse_conv_bn_eval，保留 FP32 数值。
    pairs = [("stem_conv", "conv1", "bn1")]
    for stage in range(1, 5):
        for index in range(2):
            key, path = f"layer{stage}_{index}", f"layer{stage}.{index}"
            pairs += [(key+"_conv1", path+".conv1", path+".bn1"),
                      (key+"_conv2", path+".conv2", path+".bn2")]
            if stage > 1 and index == 0:
                pairs.append((key+"_skip", path+".downsample.0", path+".downsample.1"))
    weights, folds = {}, []
    for key, conv_path, bn_path in pairs:
        fused = fuse_conv_bn_eval(model.get_submodule(conv_path), model.get_submodule(bn_path))
        weights[key+"_W"] = fused.weight.detach().numpy().copy()
        weights[key+"_B"] = fused.bias.detach().numpy().copy()
        folds.append(dict(node=key, conv=conv_path, bn=bn_path))
    weights["logits_W"] = model.fc.weight.detach().numpy().copy()
    weights["logits_B"] = model.fc.bias.detach().numpy().copy()
    np.savez(directory / "weights.npz", **weights)
    write_json(directory / "folds.json", folds)
    write_json(directory / "categories.json", ResNet18_Weights.IMAGENET1K_V1.meta["categories"])
    write_json(directory / "policy.json", POLICY)
    write_json(directory / "preparation.json", dict(status="passed", samples=samples, folds=len(folds),
               weights=len(weights), checkpoint_sha256=sha(checkpoint), weights_sha256=sha(directory / "weights.npz"),
               versions={n: importlib.metadata.version(n) for n in ("torch", "torchvision", "numpy")}))
    print(f"Prepared {len(samples)} images, {len(folds)} BN folds, {len(weights)} constants", flush=True)


def compare(actual, reference, rule):
    assert actual.shape == reference.shape, (actual.shape, reference.shape)
    a, b = actual.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    metrics = dict(max_abs_error=float(np.max(np.abs(a-b))),
                   relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30)),
                   cosine=float(np.dot(a, b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30)))
    if "atol" in rule:
        np.testing.assert_allclose(actual, reference, **rule)
    else:
        assert metrics["cosine"] >= rule["min_cosine"] and metrics["relative_l2"] <= rule["max_relative_l2"], metrics
    return metrics


def verify(directory, request, model_dir):
    backend = Inference()
    report = dict(status="running", steps=[], samples=[], cmodel_executed=False,
                  chip="cv181x", mode="BF16", versions={n: importlib.metadata.version(n) for n in ("tpu-mlir", "torch", "numpy")})
    def save():
        write_json(directory / "backend-report.json", report)
    def run(name, command):
        with (directory / "logs" / (name+".log")).open("w") as log:
            result = subprocess.run(command, cwd=model_dir, stdout=log, stderr=subprocess.STDOUT)
        report["steps"].append(dict(name=name, argv=command, exit_code=result.returncode))
        save()
        result.check_returncode()
    try:
        # 导入官方 parser 时恢复包装脚本安排的宿主 glibc 路径。
        safe = os.environ["LD_LIBRARY_PATH"]
        import tpu_mlir
        os.environ["LD_LIBRARY_PATH"] = safe
        from utils.mlir_parser import MlirParser, Operation as ParsedOperation
        preparation = json.loads((directory / "preparation.json").read_text())
        for sample in preparation["samples"]:
            case = directory / "samples" / sample["name"]
            reference = dict(np.load(case / "cpu.npz"))
            item = dict(name=sample["name"], stages={})
            report["samples"].append(item)
            stages = {}
            for stage in ("top", "tpu", "cmodel"):
                command = backend.inference_command(stage)
                command[command.index("--input")+1] = str(case / "inputs.npz")
                command[command.index("--output")+1] = str(case / (stage+"-raw.npz"))
                run(sample["name"]+"-"+stage, command)
                parsed = MlirParser(str(model_dir / ("model.top.mlir" if stage == "top" else "model.tpu.mlir")))
                runtime_names = [ParsedOperation.outputs(v.owner)[list(v.owner.results).index(v)] for v in parsed.return_op.operands]
                assert len(runtime_names) == len(request["outputs"])
                raw = np.load(case / (stage+"-raw.npz"))
                values, checks, bindings = {}, {}, {}
                for logical, physical in zip(request["outputs"], runtime_names):
                    actual, expected = raw[physical], reference[logical]
                    runtime_shape = list(actual.shape)
                    if stage == "cmodel" and expected.ndim == 2:
                        assert actual.shape == expected.shape+(1, 1), actual.shape
                        actual = actual.reshape(expected.shape)
                    rule = POLICY["top_vs_cpu" if stage == "top" else "target_vs_cpu"]
                    checks[logical] = compare(actual, expected, rule)
                    values[logical] = actual.copy()
                    bindings[logical] = dict(runtime_name=physical, runtime_shape=runtime_shape, logical_shape=list(expected.shape))
                np.savez(case / (stage+".npz"), **values)
                stages[stage] = values
                item["stages"][stage] = dict(comparisons=checks, bindings=bindings)
            item["cmodel_vs_tpu"] = {key: compare(stages["cmodel"][key], stages["tpu"][key], POLICY["cmodel_vs_tpu"])
                                     for key in request["outputs"]}
            if "logits" in request["outputs"]:
                assert int(stages["cmodel"]["logits"].argmax()) == int(reference["logits"].argmax())
                item["top1"] = int(stages["cmodel"]["logits"].argmax())
            print(sample["name"]+": Top/Tpu/CModel checks passed", flush=True)
        report["cmodel_executed"] = True
        report.update(status="passed", model_sha256=sha(model_dir / "model.cvimodel"),
                      model_bytes=(model_dir / "model.cvimodel").stat().st_size)
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'verify'])
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--image', nargs='+', type=Path)
    args = parser.parse_args()
    configure_backend()
    torch.set_num_threads(4)
    directory = args.directory.resolve()
    if args.stage == 'prepare':
        directory.mkdir(parents=True)
        (directory/'logs').mkdir()
        request = dict(checkpoint=str(args.checkpoint.resolve()), images=[str(p.resolve()) for p in args.image], outputs=['logits'])
        write_json(directory/'request.json', request)
        prepare(directory, request)
    else:
        request = json.loads((directory/'request.json').read_text())
        verify(directory, request, args.model_dir.resolve())


if __name__ == '__main__':
    main()
