"""从原始训练权重导出标准 ONNX，并用 ONNX Runtime 对照原始 PyTorch。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from model import load_model
from numerics import compare,TRITON_RULE


class CheckpointModel(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model = model

    def forward(self,x):
        m = self.model
        x = m.maxpool(m.relu(m.bn1(m.conv1(x))))
        values = [x]
        for stage in (m.layer1,m.layer2,m.layer3,m.layer4):
            for block in stage:
                x = block(x)
                values.append(x)
        avg = m.avgpool(x)
        flat = torch.flatten(avg,1)
        return tuple(values+[avg,flat,m.fc(flat)])


def checkpoint_names():
    return ['stem_pool']+[f'layer{s}_{b}_output' for s in range(1,5) for b in range(2)]+['avg','flatten','logits']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,required=True)
    parser.add_argument('--reference',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assets,reference,output = args.assets.resolve(),args.reference.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    manifest = json.loads((assets/'manifest.json').read_text())
    torch.set_num_threads(4)
    model = load_model(assets/manifest['checkpoint']['path'])
    first = np.load(assets/manifest['samples'][0]['input'])['input']
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    report = {'torch':torch.__version__,'onnx':onnx.__version__,'onnxruntime':ort.__version__,
              'checkpoint_sha256':manifest['checkpoint']['sha256'],'opset':13,
              'exporter':'torch.onnx.export(dynamo=False), constant_folding=True; original eval BN',
              'variants':[],'status':'running'}
    try:
        for variant,names,network in [('deploy',['logits'],model),
                                      ('checkpoints',checkpoint_names(),CheckpointModel(model).eval())]:
            file = output/(variant+'.onnx')
            with torch.inference_mode():
                torch.onnx.export(network,torch.from_numpy(first),str(file),dynamo=False,opset_version=13,
                                  input_names=['input'],output_names=names,do_constant_folding=True)
            exported = onnx.load(str(file))
            onnx.checker.check_model(exported)
            session = ort.InferenceSession(str(file),sess_options=options,providers=['CPUExecutionProvider'])
            item = {'name':variant,'file':file.name,'outputs':names,
                    'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
                    'operations':dict(Counter(node.op_type for node in exported.graph.node)),'samples':[]}
            for sample in manifest['samples']:
                case = output/(variant+'-'+sample['name'])
                case.mkdir()
                data = np.load(assets/sample['input'])['input']
                actual = dict(zip(names,session.run(names,{'input':data})))
                original = np.load(reference/sample['name']/'checkpoints.npz')
                checks = {name:compare(actual[name],original[name],TRITON_RULE) for name in names}
                np.savez(case/'outputs.npz',**actual)
                item['samples'].append({'name':sample['name'],'comparisons':checks})
            report['variants'].append(item)
            print('ONNX '+variant+': checker and three ONNX Runtime comparisons passed',flush=True)
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
