"""Optional independent GPU execution of the exact new source kernels and inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from triton2tpu.api import load_source


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--results',type=Path,required=True);args=p.parse_args()
    root=Path(__file__).resolve().parents[2];out=args.results.resolve()
    report=dict(status='running',device=torch.cuda.get_device_name(),samples=[])
    modules={name:load_source(root/'examples/generic_model'/name) for name in ('tensor_features.py','matmul.py')}
    failure=[]
    for record in json.loads((out/'report.json').read_text())['cases']:
        name=record['name'];folder=out/name;item=dict(name=name,status='running');report['samples'].append(item)
        try:
            graph=json.loads((folder/'graph.json').read_text());nodes={n['name']:n for n in graph['nodes']}
            arrays=np.load(folder/'input.npz');buffers={}
            for n in graph['nodes']:
                dtype={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16,'bool':torch.bool}[n['dtype']]
                buffers[n['name']]=torch.tensor(arrays[n['name']],device='cuda',dtype=dtype) if n['op']=='input' else torch.empty(n['shape'],device='cuda',dtype=dtype)
            for layer in (folder/'layers').iterdir():
                inv=json.loads((layer/'invocation.json').read_text());contract=json.loads((layer/'contract.json').read_text());pointers=[]
                for a in inv['arguments']:
                    tensor=buffers[contract['arguments'][a['name']]]
                    if a.get('offset',0):tensor=tensor.reshape(-1)[a['offset']:]
                    pointers.append(tensor)
                fnname=layer.name.rsplit('_',1)[0]
                module=modules['matmul.py' if fnname=='tiled' else 'tensor_features.py']
                getattr(module,fnname).function[tuple(inv['grid'])](*pointers,**inv['specialization'],enable_fp_fusion=False)
            torch.cuda.synchronize()
            expected=np.load(folder/'source-expected.npy');actual=buffers[graph['outputs'][0]].float().cpu().numpy()
            np.testing.assert_allclose(actual,expected,rtol=5.e-5,atol=5.e-6)
            np.save(folder/'gpu-source.npy',actual)
            item.update(status='passed',max_abs=float(np.max(np.abs(actual-expected))))
        except Exception as e:item.update(status='failed',error=str(e));failure.append(name)
        (out/'gpu-report.json').write_text(json.dumps(report,indent=2)+'\n');print(name,item['status'],item.get('error',''),flush=True)
    report.update(status='failed' if failure else 'passed',failures=failure)
    (out/'gpu-report.json').write_text(json.dumps(report,indent=2)+'\n');assert not failure,failure

if __name__=='__main__':main()
