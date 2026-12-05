"""Native row composition / batch dot / attention / spatial extensions to CModel.

NumPy/PyTorch source oracle, promoted Top oracle, BF16 deployment checks, and
optional real GPU execution are separate from the pure compilation API.
"""
import argparse
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
import triton2tpu as t
from triton2tpu.api import load_source

DTYPES={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16,'bool':torch.bool}

def relative(x,y):return float(np.linalg.norm(x-y)/max(float(np.linalg.norm(y)),1.e-30))
def cosine(x,y):
    norm=float(np.linalg.norm(x)*np.linalg.norm(y))
    return float(np.vdot(x,y)/norm) if norm else float(np.array_equal(x,y))
def rounded(a,dtype):return torch.from_numpy(a.copy()).to(DTYPES[dtype]).float().numpy()

def reference(entry,data,weights,specialization):
    x=data.get('x');result=None
    if entry in ('layer_norm','frozen_layer_norm','rms_norm','transpose_norm'):
        if entry=='transpose_norm':x=x.T
        g=data['g'] if 'g' in data else weights['g'];b=data['b'] if 'b' in data else weights['b']
        d=x-x.mean(-1,keepdims=True) if entry!='rms_norm' else x
        y=d/np.sqrt((d*d).mean(-1,keepdims=True)+1.e-5)
        result=y*g+b
    elif entry=='masked_sum':result=np.where(x>0,x*x,x+1).sum(-1,keepdims=True)
    elif entry=='reduce_sum':result=x.sum(-1,keepdims=True)
    elif entry=='reduce_max':result=x.max(-1,keepdims=True)
    elif entry=='reduce_mean':result=x.mean(-1,keepdims=True)
    elif entry=='reduce_squeeze':result=x.sum(-1)
    elif entry=='softmax':
        e=np.exp(x-x.max(-1,keepdims=True));result=e/e.sum(-1,keepdims=True)
    elif entry.startswith('batch_matmul'):
        a,b=data['a'],data['b']
        if entry.endswith('_lt'):a=a.swapaxes(-1,-2)
        if entry.endswith('_rt'):b=b.swapaxes(-1,-2)
        result=a@b
    elif entry=='attention':
        score=(data['q']@data['k'].swapaxes(-1,-2))*np.float32(1/math.sqrt(data['q'].shape[-1]))+data['mask']
        e=np.exp(score-score.max(-1,keepdims=True));prob=e/e.sum(-1,keepdims=True)
        return dict(output=prob@data['v'],probabilities=prob)
    else:
        c=specialization;pads=(c['PL'],c['PR'],c['PT'],c['PB']);xt=torch.from_numpy(x)
        if 'conv' in entry:
            result=F.conv2d(F.pad(xt,pads),torch.from_numpy(weights['w']),torch.from_numpy(weights['b']),stride=(c['SH'],c['SW']),dilation=(c['DH'],c['DW']),groups=c['GROUPS']).numpy()
        else:
            padded=F.pad(xt,pads,value=0 if entry=='avg_pool' else -float('inf'))
            result=(F.avg_pool2d(padded,(c['KH'],c['KW']),(c['SH'],c['SW'])) if entry=='avg_pool' else F.max_pool2d(padded,(c['KH'],c['KW']),(c['SH'],c['SW']))).numpy()
    return {'output_0':result}


def gpu(folder,module,arrays,weights,expected):
    graph=json.loads((folder/'graph.json').read_text());buffers={}
    for n in graph['nodes']:
        dtype=DTYPES[n['dtype']]
        if n['op']=='input':buffers[n['name']]=torch.tensor(arrays[n['name']],dtype=dtype,device='cuda')
        elif n['op']=='weight':buffers[n['name']]=torch.tensor(weights[n['name']],dtype=dtype,device='cuda')
        else:
            buffers[n['name']]=torch.empty(n['shape'],dtype=dtype,device='cuda')
            layer=folder/'layers'/n['name'];inv=json.loads((layer/'invocation.json').read_text());bindings=json.loads((layer/'contract.json').read_text())['arguments']
            args=[buffers[bindings[a['name']]] for a in inv['arguments']]
            fn=getattr(module,n['name'].rsplit('_',1)[0]).function
            fn[tuple(inv['grid'])](*args,**inv['specialization'],enable_fp_fusion=False)
    torch.cuda.synchronize();outputs={}
    for name,key in graph['output_names'].items():
        actual=buffers[key].float().cpu().numpy();np.testing.assert_allclose(actual,expected[name],atol=1.e-5,rtol=1.e-4);outputs[name]=actual
    np.savez(folder/'gpu-source.npz',**outputs)
    return {k:relative(outputs[k],expected[k]) for k in outputs}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--backend-python',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',action='store_true');p.add_argument('--case',action='append')
    a=p.parse_args();root=Path(__file__).resolve().parents[2];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',cases=[],failures=[],versions={n:importlib.metadata.version(n) for n in ('triton','torch','numpy')},target='cv181x BF16',policy=dict(top_atol=1.e-5,top_rtol=1.e-5,target_relative_l2=.02,target_cosine=.999,cmodel_tpu_relative_l2=.005),gpu=torch.cuda.get_device_name() if a.gpu else None)
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    spec=t.TensorSpec;cases=[]
    def add(name,entry,specs,weights=None,profile='varied'):
        source='spatial_extended.py' if 'conv' in entry or entry in ('max_pool','avg_pool') else 'advanced.py'
        cases.append(dict(name=name,entry=entry,specs=specs,weights=weights,profile=profile,source=source))
    for shape in ((3,13),(2,3,13)):
        label='rank'+str(len(shape))
        for entry in ('layer_norm','rms_norm'):
            for dtype in ('float32','float16','bfloat16'):
                add(label+'-'+entry+'-'+dtype,entry,{'x':spec(shape,dtype),'g':spec((13,),dtype),'b':spec((13,),dtype)})
        for entry in ('reduce_sum','reduce_max','reduce_mean','reduce_squeeze','masked_sum','softmax'):
            add(label+'-'+entry,entry,{'x':spec(shape)})
    add('transpose-norm','transpose_norm',{'x':spec((13,3)),'g':spec((13,)),'b':spec((13,))})
    for profile in ('zero','constant','large'):
        add('norm-'+profile,'layer_norm',{'x':spec((2,3,13)),'g':spec((13,)),'b':spec((13,))},profile=profile)
    add('norm-frozen','frozen_layer_norm',{'x':spec((2,3,13))},weights={'g':np.ones(13,np.float32),'b':np.full(13,.25,np.float32)})
    for name,entry,ash,bsh in [('batch-tail','batch_matmul',(2,19,23),(2,23,21)),('batch-broadcast','batch_matmul',(2,5,23),(1,23,7)),('batch-right-transpose','batch_matmul_rt',(2,5,23),(1,7,23)),('batch-left-transpose','batch_matmul_lt',(2,23,5),(2,23,7)),('batch-rank4','batch_matmul',(2,3,5,23),(2,3,23,7)),('batch-both-broadcast','batch_matmul',(2,1,5,23),(1,3,23,7)),('batch-rank2-right','batch_matmul',(2,5,23),(23,7))]:
        add(name,entry,{'a':spec(ash),'b':spec(bsh)})
    for dtype in ('float16','bfloat16'):add('batch-'+dtype,'batch_matmul',{'a':spec((2,19,23),dtype),'b':spec((2,23,21),dtype)})
    for shape,label,profile in [((2,5,7,16,9),'tail','varied'),((1,16,16,16,16),'aligned','varied'),((2,3,5,23,7),'scale','varied'),((2,3,5,16,7),'uniform','zero')]:
        batch,m,n,k,d=shape
        add('attention-'+label,'attention',{'q':spec((batch,m,k)),'k':spec((batch,n,k)),'v':spec((batch,n,d)),'mask':spec((n,))},profile=profile)
    for entry,shape,wshape in [('asymmetric_conv',(2,2,9,10),(3,2,2,3)),('grouped_conv',(2,4,5,7),(6,2,3,3)),('depthwise_conv',(2,3,5,7),(3,1,3,3)),('pointwise_conv',(2,2,5,7),(3,2,1,1))]:
        for dtype in ('float32','float16','bfloat16'):
            w=((np.arange(math.prod(wshape)).reshape(wshape)%7-3)/16).astype(np.float32);b=np.arange(wshape[0],dtype=np.float32)/8
            # BF16 weights use FP32 carriers with an explicit parameter dtype
            # only when exactly representable; f16 arrays preserve source typing.
            if dtype=='float16':w=w.astype(np.float16);b=b.astype(np.float16)
            add(entry+'-'+dtype,entry,{'x':spec(shape,dtype)},weights={'w':w,'b':b})
    for entry in ('max_pool','avg_pool'):
        for dtype in ('float32','float16','bfloat16'):add(entry+'-'+dtype,entry,{'x':spec((2,3,7,9),dtype)})
    for c in cases:
        if a.case and c['name'] not in a.case:continue
        name=c['name'];folder=out/name;item=dict(name=name,entry=c['entry'],status='running');report['cases'].append(item);save()
        try:
            arrays={};data={}
            for index,(key,s) in enumerate(c['specs'].items()):
                i=np.arange(math.prod(s.shape)).reshape(s.shape)
                array=((i*(7+index*2)%23-11)/16+(i//23%5)/32).astype(np.float32)
                if key=='g' and len(s.shape)==1:array=np.full(s.shape,1.25,np.float32)
                elif key=='b' and len(s.shape)==1:array=np.full(s.shape,.25,np.float32)
                elif key=='mask':array=np.zeros(s.shape,np.float32) if c['profile']=='zero' else np.where(i%3==1,-4.,0.).astype(np.float32)
                elif c['profile']=='zero' and key in ('x','q','k'):array=np.zeros(s.shape,np.float32)
                elif c['profile']=='constant' and key=='x':array=np.full(s.shape,2.,np.float32)
                elif c['profile']=='large' and key=='x':array*=128
                elif s.dtype!='float32':array+=np.float32(.00031)
                arrays[key]=array;data[key]=rounded(array,s.dtype)
            source=root/'examples/generic_model'/c['source'];policy='bf16' if c['entry']=='masked_sum' or any(s.dtype!='float32' for s in c['specs'].values()) else 'strict'
            t.compile_source(source,c['entry'],c['specs'],folder,weights=c['weights'],backend_python=a.backend_python,native_dir=a.native_dir,finite_values=True,precision_policy=policy)
            (folder/'source-code.py').write_bytes(source.read_bytes())
            graph=json.loads((folder/'graph.json').read_text());weight_nodes={n['name']:n for n in graph['nodes'] if n['op']=='weight'}
            weights={key:rounded(np.asarray(value,dtype=np.float32),weight_nodes[key]['dtype']) for key,value in (c['weights'] or {}).items()}
            first=next((folder/'layers').iterdir());specialization=json.loads((first/'invocation.json').read_text())['specialization']
            expected=reference(c['entry'],data,weights,specialization)
            source_expected={k:rounded(v,next(n for n in graph['nodes'] if n['name']==graph['output_names'][k])['dtype']) for k,v in expected.items()}
            np.savez(folder/'input.npz',**arrays);np.savez(folder/'source-expected.npz',**source_expected);np.savez(folder/'promoted-expected.npz',**expected)
            with (folder/'verify.log').open('w') as log:subprocess.run([str(a.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'input.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
            metrics={}
            for stage in ('top','tpu','cmodel'):
                actual=np.load(folder/'validation'/(stage+'.logical.npz'))
                for label,key in graph['output_names'].items():
                    result=actual[key];ref=expected[label] if stage=='top' else source_expected[label]
                    err=relative(result,ref);cos=cosine(result,ref);metrics[stage+'-'+label]=dict(relative_l2=err,cosine=cos)
                    if stage=='top':np.testing.assert_allclose(result,ref,atol=1.e-5,rtol=1.e-5)
                    else:assert err<=.02 and cos>=.999,(name,stage,label,err,cos)
            for label,key in graph['output_names'].items():
                actual=np.load(folder/'validation/cmodel.logical.npz')[key];tpu=np.load(folder/'validation/tpu.logical.npz')[key]
                err=relative(actual,tpu);metrics['cmodel-tpu-'+label]=dict(relative_l2=err);assert err<=.005,(name,label,err)
            for ir in folder.glob('model.*.mlir'):assert 'GenericCpu' not in ir.read_text(),ir
            if a.gpu:item['gpu']=gpu(folder,load_source(source),arrays,weights,source_expected)
            native=json.loads((folder/'frontend.json').read_text());assert native['status']=='passed'
            if c['entry'].startswith('batch_matmul') or c['entry']=='attention':assert any(k['native_proof']['fp32_accumulator'] for k in native['kernels'])
            item.update(status='passed',metrics=metrics,source=str(source.relative_to(root)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),kernels=native['real_ttir_kernels'])
        except Exception as e:
            import traceback
            traceback.print_exc();item.update(status='failed',error=str(e));report['failures'].append(name)
        save();print(name,item['status'],item.get('error',''),flush=True)
    report['status']='failed' if report['failures'] else 'passed';save();assert report['status']=='passed',report['failures']

if __name__=='__main__':main()
