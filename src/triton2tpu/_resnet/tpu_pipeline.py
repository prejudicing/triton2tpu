"""Prepare frozen ResNet18 parameters for compilation; no inference or validation."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import fuse_conv_bn_eval

from .model import ResNet18
from .triton_contracts import write_json


def prepare(directory, request):
    model = ResNet18().eval()
    model.load_state_dict(torch.load(request["checkpoint"], map_location="cpu", weights_only=True), strict=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory.resolve()
    torch.set_num_threads(4)
    prepare(directory, json.loads((directory / "request.json").read_text()))


if __name__ == "__main__":
    main()
