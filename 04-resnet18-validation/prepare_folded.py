"""真实 eval BN 折叠及独立 TorchVision CPU 逐节点参考，用于 Triton 导出。"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn.utils import fuse_conv_bn_eval
import torchvision

from model import load_model
from numerics import compare,FOLD_RULE

STAGE = Path(__file__).resolve().parent


def fold(model):
    pairs = [('stem_conv','conv1','bn1')]
    for stage in range(1,5):
        for index in range(2):
            prefix = f'layer{stage}.{index}'
            key = f'layer{stage}_{index}'
            pairs += [(key+'_conv1',prefix+'.conv1',prefix+'.bn1'),
                      (key+'_conv2',prefix+'.conv2',prefix+'.bn2')]
            if stage>1 and index == 0:
                pairs.append((key+'_skip',prefix+'.downsample.0',prefix+'.downsample.1'))
    parameters,records = {},[]
    for key,conv_path,bn_path in pairs:
        conv,bn = model.get_submodule(conv_path),model.get_submodule(bn_path)
        fused = fuse_conv_bn_eval(conv,bn)
        parent,_,leaf = conv_path.rpartition('.')
        setattr(model.get_submodule(parent) if parent else model,leaf,fused)
        parent,_,leaf = bn_path.rpartition('.')
        setattr(model.get_submodule(parent) if parent else model,leaf,nn.Identity())
        parameters[key+'_W'] = fused.weight.detach().numpy().copy()
        parameters[key+'_B'] = fused.bias.detach().numpy().copy()
        records.append({'node':key,'conv':conv_path,'bn':bn_path,'eps':bn.eps,
                        'weight_shape':list(fused.weight.shape),
                        'formula':'s=gamma/sqrt(running_var+eps); Wf=W*s; bf=beta+(b-running_mean)*s'})
    parameters['logits_W'] = model.fc.weight.detach().numpy().copy()
    parameters['logits_B'] = model.fc.bias.detach().numpy().copy()
    assert len(records)==20 and not any(isinstance(module,nn.BatchNorm2d) for module in model.modules())
    return parameters,records


def register_nodes(model,values,calls):
    def capture(name):
        def hook(module,inputs,result):
            values[name] = result.detach().numpy().copy()
        return hook

    model.conv1.register_forward_hook(capture('stem_conv'))
    model.relu.register_forward_hook(capture('stem_relu'))
    model.maxpool.register_forward_hook(capture('stem_pool'))
    model.avgpool.register_forward_hook(capture('avg'))
    model.fc.register_forward_hook(capture('logits'))
    for stage in range(1,5):
        for index,block in enumerate(getattr(model,f'layer{stage}')):
            prefix = f'layer{stage}_{index}'
            block.conv1.register_forward_hook(capture(prefix+'_conv1'))
            block.conv2.register_forward_hook(capture(prefix+'_conv2'))
            if len(block.downsample or ()):
                block.downsample[0].register_forward_hook(capture(prefix+'_skip'))

            def before(module,inputs,prefix=prefix):
                # 第二次调用同一 ReLU 前，输入即残差 Add 的实际输出。
                if calls.get(prefix,0)==1:
                    values[prefix+'_add'] = inputs[0].detach().numpy().copy()

            def after(module,inputs,result,prefix=prefix):
                index = calls.get(prefix,0)
                values[prefix+('_relu1' if index==0 else '_output')] = result.detach().numpy().copy()
                calls[prefix] = index+1

            block.relu.register_forward_pre_hook(before)
            block.relu.register_forward_hook(after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=STAGE/'assets')
    parser.add_argument('--reference',type=Path,default=STAGE/'results/pytorch-fp32')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assets,reference,output = args.assets.resolve(),args.reference.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    sources = output/'sources'
    sources.mkdir()
    for file in ('prepare_folded.py','model.py','numerics.py'):
        shutil.copy2(STAGE/file,sources/file)
    shutil.copy2(inspect.getfile(fuse_conv_bn_eval),sources/'torch_fusion.py')
    for file in ('pyproject.toml','uv.lock'):
        shutil.copy2(STAGE.parent/'01-environment-validation/environments/cmodel'/file,sources/file)
    manifest = json.loads((assets/'manifest.json').read_text())
    shutil.copy2(assets/'manifest.json',output/'assets-manifest.json')
    torch.set_num_threads(4)
    model = load_model(assets/manifest['checkpoint']['path'])
    weights,folds = fold(model)
    np.savez_compressed(output/'weights.npz',**weights)
    (output/'folds.json').write_text(json.dumps(folds,indent=2)+'\n')
    values,calls = {},{}
    register_nodes(model,values,calls)
    report = {'command':[sys.executable,*sys.argv],'torch':torch.__version__,'torchvision':torchvision.__version__,
              'checkpoint_sha256':manifest['checkpoint']['sha256'],'folds':20,'remaining_bn':0,
              'weights_sha256':hashlib.sha256((output/'weights.npz').read_bytes()).hexdigest(),
              'rule':FOLD_RULE,'device':'cpu','dtype':'FP32','status':'running','samples':[]}
    try:
        with torch.inference_mode():
            for sample in manifest['samples']:
                case = output/sample['name']
                case.mkdir()
                data = np.load(assets/sample['input'])['input']
                values.clear()
                calls.clear()
                model(torch.from_numpy(data))
                values['flatten'] = values['avg'].reshape(1,512).copy()
                assert len(values)==49
                original = np.load(reference/sample['name']/'checkpoints.npz')
                checks = {name:compare(values[name],original[name],FOLD_RULE) for name in original.files}
                np.savez_compressed(case/'all-nodes.npz',**values)
                np.savez(case/'logits.npz',logits=values['logits'])
                item = {'name':sample['name'],'nodes':49,'original_checkpoints':checks,'status':'passed'}
                report['samples'].append(item)
                (case/'report.json').write_text(json.dumps(item,indent=2)+'\n')
                print(sample['name']+': 20 real BN folded; 12 original checkpoints match; 49 CPU nodes saved',flush=True)
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
