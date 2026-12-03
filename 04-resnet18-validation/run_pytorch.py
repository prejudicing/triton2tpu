"""原始训练权重和真实 BN 的 PyTorch FP32 基准，保存 logits 和 12 个检查点。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import torch
import torchvision

from model import load_model,checkpoint_modules

STAGE = Path(__file__).resolve().parent
PROJECT = STAGE.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=STAGE/'assets')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assets,output = args.assets.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    sources = output/'sources'
    sources.mkdir()
    for path in STAGE.glob('*.py'):
        shutil.copy2(path,sources/path.name)
    environment = PROJECT/'01-environment-validation/environments/cmodel'
    for name in ('pyproject.toml','uv.lock','.python-version'):
        shutil.copy2(environment/name,sources/name)
    shutil.copy2(assets/'manifest.json',output/'assets-manifest.json')
    manifest = json.loads((assets/'manifest.json').read_text())
    categories = json.loads((assets/'categories.json').read_text())
    torch.set_num_threads(4)
    model = load_model(assets/manifest['checkpoint']['path'])
    values = {}

    def observe(name):
        def hook(module,inputs,result):
            values[name] = result.detach().cpu().numpy().copy()
        return hook

    for name,module in checkpoint_modules(model).items():
        module.register_forward_hook(observe(name))
    report = {'command':[sys.executable,*sys.argv],'python':sys.version,'platform':platform.platform(),
              'torch':torch.__version__,'torch_git':torch.version.git_version,'torchvision':torchvision.__version__,
              'device':'cpu','dtype':'FP32','mode':'eval / inference_mode',
              'bn':'original trained gamma/beta/running_mean/running_var/eps; no folding',
              'weights':manifest['weights'],'checkpoint_sha256':manifest['checkpoint']['sha256'],
              'parameter_count':sum(p.numel() for p in model.parameters()),
              'bn_modules':sum(isinstance(m,torch.nn.BatchNorm2d) for m in model.modules()),
              'status':'running','samples':[]}
    try:
        with torch.inference_mode():
            for sample in manifest['samples']:
                case = output/sample['name']
                case.mkdir()
                data = np.load(assets/sample['input'])['input']
                values.clear()
                logits = model(torch.from_numpy(data)).numpy().copy()
                values['flatten'] = values['avg'].reshape(1,512).copy()
                assert logits.shape == (1,1000)
                np.testing.assert_array_equal(values['logits'],logits)
                np.savez(case/'input.npz',input=data)
                np.savez(case/'logits.npz',logits=logits)
                np.savez_compressed(case/'checkpoints.npz',**values)
                probabilities = torch.from_numpy(logits).softmax(dim=1)
                scores,indices = probabilities.topk(5,dim=1)
                top5 = [{'index':int(index),'category':categories[index],'probability':float(score)}
                        for index,score in zip(indices[0].tolist(),scores[0].tolist())]
                item = {'name':sample['name'],'input_tensor_sha256':hashlib.sha256(data.tobytes()).hexdigest(),
                        'logits_shape':list(logits.shape),'logits_sha256':hashlib.sha256(logits.tobytes()).hexdigest(),
                        'checkpoints':{name:{'shape':list(value.shape),'min':float(value.min()),'max':float(value.max())}
                                       for name,value in values.items()},'top5':top5,'status':'passed'}
                assert item['input_tensor_sha256'] == sample['tensor_sha256']
                (case/'report.json').write_text(json.dumps(item,indent=2)+'\n')
                report['samples'].append(item)
                print(sample['name']+': '+top5[0]['category']+f" ({top5[0]['probability']:.2%}); 12 checkpoints saved",flush=True)
        report['status'] = 'passed'
        lines = ['# 真实权重 PyTorch FP32 基准','',
                 '| 图片 | Top-1 预测 | 输入 Tensor | Logits | 检查点 | 报告 |',
                 '| --- | --- | --- | --- | --- | --- |']
        for sample in report['samples']:
            name = sample['name']
            lines.append(f"| {name} | {sample['top5'][0]['category']} | [input]({name}/input.npz) | [logits]({name}/logits.npz) | [checkpoints]({name}/checkpoints.npz) | [report]({name}/report.json) |")
        (output/'INDEX.md').write_text('\n'.join(lines)+'\n')
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')


if __name__ == '__main__':
    main()
