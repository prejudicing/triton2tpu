"""在 CPU 环境中用独立 TorchVision ResNet18 验证完整拓扑和受控权重。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
import torchvision
from torchvision.models import resnet18


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',type=Path,required=True)
    args = parser.parse_args()
    directory = args.case.resolve()
    torch.set_num_threads(4)
    model = resnet18(weights=None).eval()
    weights = np.load(directory/'weights.npz')
    values = {}

    def observe(name):
        def hook(module,inputs,output):
            values[name] = output.detach().numpy().copy()
        return hook

    with torch.no_grad():
        for name,module in model.named_modules():
            if isinstance(module,nn.Conv2d):
                key = 'stem_conv' if name == 'conv1' else name.replace('.downsample.0','_skip').replace('.','_')
                module.weight.copy_(torch.from_numpy(weights[key+'_W']))
                # 原始 TorchVision Conv 无 bias；当前整网受控权重的 bias 全为零。
                assert np.count_nonzero(weights[key+'_B']) == 0,key
            elif isinstance(module,nn.BatchNorm2d):
                module.weight.fill_(1)
                module.bias.zero_()
                module.running_mean.zero_()
                module.running_var.fill_(1-module.eps)
        model.fc.weight.copy_(torch.from_numpy(weights['logits_W']))
        model.fc.bias.copy_(torch.from_numpy(weights['logits_B']))
        model.maxpool.register_forward_hook(observe('stem_pool'))
        model.avgpool.register_forward_hook(observe('avg'))
        model.fc.register_forward_hook(observe('logits'))
        for stage in range(1,5):
            for index,block in enumerate(getattr(model,f'layer{stage}')):
                block.register_forward_hook(observe(f'layer{stage}_{index}_output'))
        x = np.load(directory/'inputs.npz')['X']
        model(torch.from_numpy(x))
    values['flatten'] = values['avg'].reshape(1,512)
    reference = np.load(directory/'reference-all.npz')
    comparisons = {}
    for name,actual in values.items():
        np.testing.assert_array_equal(actual,reference[name])
        comparisons[name] = {'shape':list(actual.shape),'exact_equal':True,'max_abs_error':0.0}
    np.savez_compressed(directory/'torchvision-outputs.npz',**values)
    report = {'command':[sys.executable,*sys.argv],'python':sys.version,
              'torch':torch.__version__,'torchvision':torchvision.__version__,
              'model':'torchvision.models.resnet18(weights=None).eval()',
              'batch_norm':'identity eval statistics: gamma=1, beta=mean=0, running_var=1-eps; not trained BN folding',
              'parameter_count':sum(parameter.numel() for parameter in model.parameters()),
              'comparisons':comparisons,'status':'passed'}
    (directory/'torchvision-report.json').write_text(json.dumps(report,indent=2))
    print('TorchVision ResNet18: all 12 checkpoints exact',flush=True)


if __name__ == '__main__':
    main()
