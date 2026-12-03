"""Real source entry -> native inference -> official backend -> CModel, with fresh GPU/CPU references."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import torch.nn.functional as F
from compile_triton import PROJECT,load_kernel


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    cases=[];example=PROJECT/'compiler/examples/user_kernels.py';base=json.loads((PROJECT/'compiler/examples/add_relu.json').read_text())
    x=((np.arange(1025)%17)-8).astype(np.float32).reshape(1,1,1,1025)
    y=((np.arange(1025)%7)-3).astype(np.float32).reshape(x.shape)
    for function,reference in [('residual_activation',np.maximum(x+y,0)),('difference',x-y),('activation',np.maximum(x,0))]:
        c=json.loads(json.dumps(base));data={'left':x,'right':y}
        if function=='activation':
            c['arguments']=[c['arguments'][0],dict(name='source',role='input',shape=list(x.shape),dtype='float32')];data={'source':x}
        cases.append(dict(name=function,source=example,function=function,invocation=c,data=data,reference=reference))
    for family,name,function in [('ConvInputs','foundation-stem-k7-s2','conv2d'),
                                 ('ConvInputs','reduction-ci64-k3-loop','conv2d_loop'),
                                 ('HeadInputs','max-small','maxpool'),('HeadInputs','avg-small','global_avgpool'),
                                 ('HeadInputs','fc-small','linear')]:
        fixtures=PROJECT/'compiler/test'/family
        record=next(r for r in json.loads((fixtures/'provenance.json').read_text()) if r['name']==name)
        c=json.loads((fixtures/name/'contract.json').read_text())
        source=PROJECT/'03-ttir-to-cmodel'/('conv_kernels.py' if family=='ConvInputs' else 'head_kernels.py')
        old=PROJECT/record.get('case',record['source']);data=dict(np.load(old/'inputs.npz'))
        data.update(dict(np.load(old/'weights.npz')))
        inv={key:c[key] for key in ('arguments','specialization','grid','block','aliasing')}
        inv.update(layout='contiguous',finite_values=True)
        for a in inv['arguments']:
            a['role']={'constant_weight':'weight','constant_bias':'bias'}.get(a['role'],a['role']);a['dtype']='float32'
        tensor=torch.from_numpy(data['X'])
        if family=='ConvInputs':reference=F.conv2d(tensor,torch.from_numpy(data['W']),torch.from_numpy(data['B']),c['strides'],c['pads'][:2]).numpy()
        elif function=='maxpool':reference=F.max_pool2d(tensor,c['kernel_shape'],c['strides'],c['pads'][:2]).numpy()
        elif function=='global_avgpool':reference=F.adaptive_avg_pool2d(tensor,1).numpy()
        else:reference=F.linear(tensor,torch.from_numpy(data['W']),torch.from_numpy(data['B'])).numpy()
        cases.append(dict(name=name,source=source,function=function,invocation=inv,data=data,reference=reference))
    report={'status':'running','cases':[],'negative_cases':[],
            'policy':'exact shape and array equality; controlled BF16-exact data',
            'versions':{n:importlib.metadata.version(n) for n in ('triton','torch','numpy')}}
    def save():(root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    save()
    for case in cases:
        directory=root/case['name'];directory.mkdir();invocation=case['invocation']
        manifest=directory/'invocation.json';manifest.write_text(json.dumps(invocation,indent=2)+'\n')
        np.savez(directory/'data.npz',**case['data']);np.save(directory/'reference.npy',case['reference'])
        command=[sys.executable,str(PROJECT/'compiler/scripts/compile_triton.py'),str(case['source']),'--function',case['function'],
                 '--invocation',str(manifest),'--output',str(directory/'compiled'),'--data',str(directory/'data.npz'),'--run']
        with (directory/'compile.log').open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        item={'name':case['name'],'argv':command,'compile_exit_code':result.returncode};report['cases'].append(item);save()
        if result.returncode:
            item['status']='failed';report['status']='failed';save()
        result.check_returncode()
        # Launch only after the native compiler proved the kernel's memory semantics.
        fn=load_kernel(case['source'],case['function']);device={};arguments=[];output=None
        for a in invocation['arguments']:
            if a['role']=='output':tensor=torch.empty(a['shape'],dtype=torch.float32,device='cuda');output=tensor
            else:tensor=torch.from_numpy(case['data'][a['name']]).cuda()
            arguments.append(tensor);device[a['name']]=tensor
        fn[tuple(invocation['grid'])](*arguments,**invocation['specialization'],enable_fp_fusion=False)
        gpu=output.cpu().numpy();np.save(directory/'gpu.npy',gpu)
        np.testing.assert_array_equal(gpu,case['reference'])
        actual=np.load(directory/'compiled/cmodel.logical.npz')[next(a['name'] for a in invocation['arguments'] if a['role']=='output')]
        np.testing.assert_array_equal(actual,case['reference'])
        for stage in ('top','tpu'):
            np.testing.assert_array_equal(np.load(directory/'compiled'/f'{stage}.npz')['result'],case['reference'])
        item.update(status='passed',gpu_cpu_exact=True,top_tpu_cmodel_cpu_exact=True,shape=list(actual.shape));save()
        print(case['name']+': source / native / fresh GPU / CPU / Top / Tpu / CModel exact',flush=True)
    for function in ('strided','sine','reduction','incomplete_store'):
        directory=root/('reject-'+function);directory.mkdir();c=json.loads(json.dumps(base))
        c['arguments']=[dict(name=n,role=r,shape=list(x.shape),dtype='float32') for n,r in [('X','input'),('Y','input'),('Z','output')]]
        c['specialization']={'N':1025,'BLOCK':256};manifest=directory/'invocation.json';manifest.write_text(json.dumps(c,indent=2)+'\n')
        command=[sys.executable,str(PROJECT/'compiler/scripts/compile_triton.py'),str(PROJECT/'03-ttir-to-cmodel/kernels.py'),
                 '--function',function,'--invocation',str(manifest),'--output',str(directory/'compiled')]
        with (directory/'compile.log').open('w') as log:result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        assert result.returncode!=0 and (directory/'compiled/kernel.ttir').exists()
        assert not (directory/'compiled/model.top_origin.mlir').exists() and not (directory/'compiled/model.cvimodel').exists()
        report['negative_cases'].append({'name':function,'argv':command,'exit_code':result.returncode,'rejected_before_backend':True,'gpu_launched':False});save()
    report['status']='passed';save()

if __name__=='__main__':main()
