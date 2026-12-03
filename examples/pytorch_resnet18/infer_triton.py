"""使用已有预处理输入、BN 折叠权重，运行 Triton ResNet18 GPU 推理。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from triton_model import TritonResNet18

PROJECT = Path(__file__).resolve().parents[2]
EXAMPLE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", default="hub-dog",
                        choices=["hub-dog", "vision-dog1", "vision-dog2"])
    parser.add_argument("--bundle", type=Path, default=EXAMPLE / "results/resnet18",
                        help="compile.py 生成的完整输出目录")
    parser.add_argument("--weights", type=Path, help="覆盖导出包中的折叠权重文件")
    args = parser.parse_args()

    # 复用同一官方 checkpoint 离线折叠 BN 后的 FP32 权重。
    with np.load(args.weights or args.bundle / "weights.npz") as archive:
        model = TritonResNet18(dict(archive))

    # 输入在 CPU 上已完成与 PyTorch 示例相同的预处理。
    with np.load(args.bundle / f"samples/{args.sample}/inputs.npz") as archive:
        x = torch.from_numpy(archive["X"]).cuda()

    # 内部依次启动 Triton kernel；保留原版本的逐节点输出接口。
    outputs = model(x)
    logits = outputs["logits"].cpu()
    probabilities = torch.softmax(logits, dim=1)
    scores, indices = probabilities.topk(5, dim=1)

    categories = json.loads((args.bundle / "categories.json").read_text())
    print(f"device: {torch.cuda.get_device_name(0)}")
    print(f"input: {tuple(x.shape)}, output: {tuple(logits.shape)}")
    print(f"nodes: {len(outputs)} (48 Triton kernels + 1 host view)")
    for index, score in zip(indices[0].tolist(), scores[0].tolist()):
        print(f"{index:4d}  {categories[index]:24s}  {score:.2%}")


if __name__ == "__main__":
    main()
