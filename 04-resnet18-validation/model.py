"""两条后续部署路线共用的原始 PyTorch eval 模型；保留真实 BatchNorm。"""
from pathlib import Path

import torch
from torchvision.models import resnet18


def load_model(checkpoint: Path):
    model = resnet18(weights=None)
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    model.load_state_dict(state,strict=True)
    return model.eval()


def checkpoint_modules(model):
    modules = {'stem_pool':model.maxpool}
    for stage in range(1,5):
        for index,block in enumerate(getattr(model,f'layer{stage}')):
            modules[f'layer{stage}_{index}_output'] = block
    modules.update(avg=model.avgpool,logits=model.fc)
    return modules
