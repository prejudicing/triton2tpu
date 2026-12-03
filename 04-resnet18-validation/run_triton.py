"""真实权重 Triton ResNet18 的逐节点验证和部署准备，不调用目标 CModel。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch
import triton

from numerics import compare,TRITON_RULE
from triton_model import TritonResNet18,ADAPTER

STAGE = Path(__file__).resolve().parent
PROJECT = STAGE.parent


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
    for file in STAGE.glob('*.py'):
        shutil.copy2(file,sources/file.name)
    adapter_sources = sources/'adapter'
    adapter_sources.mkdir()
    for file in ADAPTER.glob('*.py'):
        shutil.copy2(file,adapter_sources/file.name)
    shutil.copy2(PROJECT/'uv.lock',sources/'gpu-uv.lock')
    shutil.copy2(assets/'manifest.json',output/'assets-manifest.json')
    manifest = json.loads((assets/'manifest.json').read_text())
    categories = json.loads((assets/'categories.json').read_text())
    report = {'command':[sys.executable,*sys.argv],'python':sys.version,'platform':platform.platform(),
              'torch':torch.__version__,'torch_git':torch.version.git_version,'triton':triton.__version__,
              'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'dtype':'FP32',
              'enable_fp_fusion':False,'rule':TRITON_RULE,'checkpoint_sha256':manifest['checkpoint']['sha256'],
              'status':'running','samples':[]}
    try:
        command = ['bash',str(PROJECT/'01-environment-validation/scripts/cmodel.sh'),'python',
                   str(STAGE/'prepare_folded.py'),'--assets',str(assets),'--reference',str(reference),
                   '--output',str(output/'folded')]
        with (output/'folded.log').open('w') as log:
            result = subprocess.run(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
        report['folded_command'] = {'argv':command,'exit_code':result.returncode}
        result.check_returncode()
        print('folded TorchVision CPU reference: all three images passed',flush=True)
        weights = dict(np.load(output/'folded/weights.npz'))
        network = TritonResNet18(weights)
        # weights.npz 与 graph.json 是现有 Top 后端的模型接口；不改变参数布局。
        shutil.copy2(output/'folded/weights.npz',output/'weights.npz')
        for index,sample in enumerate(manifest['samples']):
            case = output/sample['name']
            case.mkdir()
            data = np.load(assets/sample['input'])['input']
            assert hashlib.sha256(data.tobytes()).hexdigest()==sample['tensor_sha256']
            tensors = network(torch.from_numpy(data).cuda(),export=output if index==0 else None)
            torch.cuda.synchronize()
            actual = {name:value.cpu().numpy() for name,value in tensors.items()}
            np.savez_compressed(case/'all-nodes.npz',**actual)
            np.savez(case/'input.npz',input=data)
            np.savez(case/'logits.npz',logits=actual['logits'])
            folded = np.load(output/'folded'/sample['name']/'all-nodes.npz')
            original = np.load(reference/sample['name']/'checkpoints.npz')
            checks = {name:compare(actual[name],folded[name],TRITON_RULE) for name in folded.files}
            original_checks = {name:compare(actual[name],original[name],TRITON_RULE) for name in original.files}
            expected_top5 = np.argsort(original['logits'][0])[-5:][::-1]
            top5 = np.argsort(actual['logits'][0])[-5:][::-1]
            np.testing.assert_array_equal(top5,expected_top5)
            probabilities = torch.from_numpy(actual['logits']).softmax(dim=1).numpy()[0]
            item = {'name':sample['name'],'nodes':checks,'original_checkpoints':original_checks,
                    'input_tensor_sha256':sample['tensor_sha256'],
                    'logits_shape':list(actual['logits'].shape),
                    'top5':[{'index':int(i),'category':categories[i],'probability':float(probabilities[i])} for i in top5],
                    'top5_matches_pytorch':True,'status':'passed'}
            report['samples'].append(item)
            (case/'report.json').write_text(json.dumps(item,indent=2)+'\n')
            print(sample['name']+': 49 Triton nodes match folded CPU; 12 checkpoints match original; top5 unchanged',flush=True)
        graph = json.loads((output/'graph.json').read_text())
        counts = Counter(node['op'] for node in graph['nodes'] if node['op'] not in ('input','weight'))
        assert counts==Counter(Conv=20,Relu=17,Add=8,MaxPool=1,AvgPool=1,Reshape=1,MatMul=1)
        report.update(status='passed',graph_counts=dict(counts),real_ttir_kernels=48,
                      deployment_status='TTIR/graph/FP32 weights ready; no real-weight TPU lowering or CModel execution yet')
        lines = ['# 真实预训练权重 Triton ResNet18','',
                 '- [运行与精度报告](report.json)','- [BN 折叠验证](folded/report.json)',
                 '- [20 处折叠公式与绑定](folded/folds.json)','- [完整恢复图](graph.json)',
                 '- [八个块的拓扑](topology.json)','- [折叠后 FP32 权重](weights.npz)',
                 '- [48 个 Kernel 的 TTIR/TTGIR/LLVM IR/PTX/cubin 与契约](layers/)','',
                 '| 样本 | Top-1 | 全部节点 | Logits | 对照报告 |',
                 '| --- | --- | --- | --- | --- |']
        for sample in report['samples']:
            name = sample['name']
            lines.append(f"| {name} | {sample['top5'][0]['category']} | [49 nodes]({name}/all-nodes.npz) | [logits]({name}/logits.npz) | [report]({name}/report.json) |")
        (output/'INDEX.md').write_text('\n'.join(lines)+'\n')
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
