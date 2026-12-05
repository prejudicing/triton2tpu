"""Single-kernel strided/static-axis reductions and expression combinations."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
import triton2tpu as t
from triton2tpu.api import load_source
from check_advanced_e2e import relative,cosine,rounded,DTYPES


def cases():
    s=t.TensorSpec;items=[]
    def add(name,entry,spec,axis,mode,trans=False,keep=False,profile='varied'):
        shape=spec.shape[::-1] if trans and len(spec.shape)==2 else (spec.shape[2],spec.shape[0],spec.shape[1]) if trans else spec.shape
        specs={'x':spec}
        if mode in ('norm','rms'):specs.update(g=s((shape[axis],),spec.dtype),b=s((shape[axis],),spec.dtype))
        items.append(dict(name=name,entry=entry,specs=specs,axis=axis,mode=mode,trans=trans,keep=keep,profile=profile))
    modes=('sum','max','mean','where_sum','norm','rms','softmax')
    for shape in ((3,13),(2,3,13)):
        for axis in range(len(shape)):
            for mode in modes:add(f'rank{len(shape)}-{mode}{axis}',mode+str(axis),s(shape),axis,mode)
    for label,spec in [('view2',s((3,13),strides=(32,2),offset=1)),('view3',s((2,3,13),strides=(101,29,2),offset=3))]:
        for axis in range(len(spec.shape)):
            for mode in ('sum','max','mean','norm','softmax'):add(label+'-'+mode+str(axis),mode+str(axis),spec,axis,mode)
    for dtype in ('float16','bfloat16'):
        for shape in ((3,13),(2,3,13)):
            for axis in range(len(shape)):
                for mode in ('mean','norm'):add(dtype+f'-rank{len(shape)}-'+mode+str(axis),mode+str(axis),s(shape,dtype),axis,mode)
        for mode in ('where_sum','rms','softmax'):add(dtype+'-view-'+mode+'1',mode+'1',s((2,3,13),dtype,strides=(101,29,2),offset=3),1,mode)
    for shape in ((3,13),(2,3,13)):
        for axis in range(len(shape)):
            for mode in modes:
                entry='transpose_'+mode+str(axis)
                add('rank'+str(len(shape))+'-'+entry,entry,s(shape),axis,mode,trans=True)
        add('rank'+str(len(shape))+'-keep','keep_sum1',s(shape),1,'sum',keep=True)
    for label,spec in [('contiguous',s((2,3,13))),('view',s((2,3,13),strides=(101,29,2),offset=3))]:
        for mode in ('sum','norm'):add('grouped-'+label+'-'+mode,'grouped_'+mode+'1',spec,1,mode)
    for mode in ('sum','norm'):
        add('readonly-overlap-'+mode,mode+'1',s((3,13),strides=(12,1),storage_shape=(3,13)),1,mode)
        add('zero-stride-'+mode,mode+'0',s((2,3,13),strides=(0,13,1)),0,mode)
    for profile in ('zero','constant','large'):
        for axis in (0,1):add('norm-'+profile+str(axis),'norm'+str(axis),s((2,3,13)),axis,'norm',profile=profile)
    for axis,shape in [(0,(1,3,13)),(1,(2,1,13)),(2,(2,3,1))]:
        for mode in ('sum','max','mean','norm','softmax'):add('singleton-'+mode+str(axis),mode+str(axis),s(shape),axis,mode)
    return items


def gpu(folder,module,arrays,expected):
    graph=json.loads((folder/'graph.json').read_text());buffers={}
    for n in graph['nodes']:
        if n['op']=='input':buffers[n['name']]=torch.tensor(arrays[n['name']],device='cuda',dtype=DTYPES[n['dtype']])
        else:
            buffers[n['name']]=torch.empty(n['shape'],device='cuda',dtype=DTYPES[n['dtype']]);layer=folder/'layers'/n['name']
            inv=json.loads((layer/'invocation.json').read_text());bindings=json.loads((layer/'contract.json').read_text())['arguments'];args=[]
            for a in inv['arguments']:
                value=buffers[bindings[a['name']]]
                if a.get('offset',0):value=value.reshape(-1)[a['offset']:]
                args.append(value)
            getattr(module,n['name'].rsplit('_',1)[0]).function[tuple(inv['grid'])](*args,**inv['specialization'],enable_fp_fusion=False)
    torch.cuda.synchronize();actual=buffers[graph['outputs'][0]].float().cpu().numpy()
    np.testing.assert_allclose(actual,expected,atol=1.e-5,rtol=1.e-4);np.save(folder/'gpu-source.npy',actual)
    return dict(relative_l2=relative(actual,expected),max_abs=float(np.max(np.abs(actual-expected))))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--backend-python',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',action='store_true');p.add_argument('--case',action='append')
    a=p.parse_args();root=Path(__file__).resolve().parents[2];source=root/'examples/generic_model/axis_reductions.py';module=load_source(source);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',cases=[],failures=[],versions={n:importlib.metadata.version(n) for n in ('torch','triton','numpy')},policy=dict(top_atol=1.e-5,top_rtol=1.e-5,target_relative_l2=.02,target_cosine=.999,cmodel_tpu_relative_l2=.005))
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for c in cases():
        if a.case and c['name'] not in a.case:continue
        folder=out/c['name'];item={k:c[k] for k in ('name','axis','mode','trans','keep','profile')};item['status']='running';report['cases'].append(item);save()
        try:
            arrays={};logical={}
            for index,(name,spec) in enumerate(c['specs'].items()):
                v=(np.random.default_rng(42+index).integers(-24,25,size=spec.storage_shape)/16).astype(np.float32)
                if name=='g':v.fill(1.25)
                elif name=='b':v.fill(.25)
                elif c['profile']=='zero':v.fill(0)
                elif c['profile']=='constant':v.fill(2)
                elif c['profile']=='large':v*=128
                elif spec.dtype!='float32':v+=np.float32(.00031)
                arrays[name]=v;carrier=rounded(v,spec.dtype)
                logical[name]=np.lib.stride_tricks.as_strided(carrier.reshape(-1)[spec.offset:],shape=spec.shape,strides=tuple(4*n for n in spec.strides)).copy()
            x=logical['x'];axis=c['axis'];mode=c['mode']
            if c['trans']:x=x.T if x.ndim==2 else x.transpose(2,0,1)
            if mode=='sum':expected=x.sum(axis=axis,keepdims=c['keep'])
            elif mode=='max':expected=x.max(axis=axis,keepdims=c['keep'])
            elif mode=='mean':expected=x.mean(axis=axis,keepdims=c['keep'])
            elif mode=='where_sum':expected=np.where(x>0,x*x,x+1).sum(axis=axis)
            elif mode in ('norm','rms'):
                d=x-x.mean(axis=axis,keepdims=True) if mode=='norm' else x
                shape=[1]*x.ndim;shape[axis]=x.shape[axis]
                expected=d/np.sqrt((d*d).mean(axis=axis,keepdims=True)+1.e-5)*logical['g'].reshape(shape)+logical['b'].reshape(shape)
            else:
                e=np.exp(x-x.max(axis=axis,keepdims=True));expected=e/e.sum(axis=axis,keepdims=True)
            low=any(spec.dtype!='float32' for spec in c['specs'].values())
            t.compile_source(source,c['entry'],c['specs'],folder,backend_python=a.backend_python,native_dir=a.native_dir,finite_values=True,precision_policy='bf16' if low or mode=='where_sum' else 'strict')
            (folder/'source-code.py').write_bytes(source.read_bytes());np.savez(folder/'input.npz',**arrays);np.save(folder/'source-expected.npy',expected)
            with (folder/'verify.log').open('w') as log:subprocess.run([str(a.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'input.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
            graph=json.loads((folder/'graph.json').read_text());key=graph['outputs'][0];values={s:np.load(folder/'validation'/(s+'.logical.npz'))[key] for s in ('top','tpu','cmodel')};metrics={}
            np.testing.assert_allclose(values['top'],expected,atol=1.e-5,rtol=1.e-5)
            for stage,v in values.items():
                metrics[stage]=dict(relative_l2=relative(v,expected),cosine=cosine(v,expected))
                if stage!='top':assert metrics[stage]['relative_l2']<=.02 and metrics[stage]['cosine']>=.999,(c['name'],stage,metrics)
            metrics['cmodel_tpu_relative_l2']=relative(values['cmodel'],values['tpu']);assert metrics['cmodel_tpu_relative_l2']<=.005,(c['name'],metrics)
            text=(folder/'model.top_origin.mlir').read_text();assert 'GenericCpu' not in text and 'top.Gather' not in text
            if not c['name'].startswith('singleton'):assert 'top.Reduce' in text
            if mode in ('norm','rms','mean') and not c['name'].startswith('singleton'):assert 'ReduceMean' in text,(c['name'],'mean not recovered')
            if a.gpu:item['gpu']=gpu(folder,module,arrays,expected)
            item.update(status='passed',metrics=metrics,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        except Exception as e:
            import traceback
            traceback.print_exc();item.update(status='failed',error=str(e));report['failures'].append(c['name'])
        save();print(c['name'],item['status'],item.get('error',''),flush=True)
    report['status']='failed' if report['failures'] else 'passed';save();assert not report['failures'],report['failures']

if __name__=='__main__':main()
