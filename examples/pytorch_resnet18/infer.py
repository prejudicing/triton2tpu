"""加载本地 ResNet18 权重，对一张图片执行 PyTorch eager 推理。"""
import argparse
from pathlib import Path

from PIL import Image
import torch
from torchvision.models import ResNet18_Weights

from model import ResNet18

PROJECT = Path(__file__).resolve().parents[2]
ASSETS = Path(__file__).resolve().parent / "assets"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path,
                        default=ASSETS / "images/hub-dog.jpg")
    parser.add_argument("--checkpoint", type=Path,
                        default=ASSETS / "weights/resnet18-f37072fd.pth")
    parser.add_argument("--device", default="cpu", help="cpu 或 cuda:0")
    parser.add_argument("--print-model", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)

    # 1. 创建网络结构，加载单独存储的预训练权重。
    model = ResNet18()
    state_dict = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(args.device)
    model.eval()  # BatchNorm 使用训练时保存的统计量。
    if args.print_model:
        print(model)

    # 2. 官方 V1 预处理：RGB → resize 256 → crop 224 → FP32 → normalize。
    weights = ResNet18_Weights.IMAGENET1K_V1
    preprocess = weights.transforms()
    with Image.open(args.image) as image:
        x = preprocess(image.convert("RGB")).unsqueeze(0).to(args.device)

    # 3. 调用 forward()：这里就是普通的 PyTorch eager 推理。
    with torch.inference_mode():
        logits = model(x)
        probabilities = torch.softmax(logits, dim=1)
        scores, indices = probabilities.topk(5, dim=1)

    # 4. 将类别索引映射到 ImageNet 类别名称。
    categories = weights.meta["categories"]
    print(f"device: {args.device}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"input: {tuple(x.shape)}, output: {tuple(logits.shape)}")
    for index, score in zip(indices[0].tolist(), scores[0].tolist()):
        print(f"{index:4d}  {categories[index]:24s}  {score:.2%}")


if __name__ == "__main__":
    main()
