"""Three tensor upgrades: real TTIR, native proof, Top/TPU/CModel and source oracles.

Run with the Triton environment. Only examples/verify.py executes models, in the
separate CPU environment. Compiler API calls never perform inference.
"""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import triton2tpu as t


def relative(actual, expected):
    return float(np.linalg.norm(actual-expected)/max(float(np.linalg.norm(expected)),1.e-30))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-dir',type=Path,required=True)
    p.add_argument('--backend-python',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=Path(__file__).resolve().parents[2]
    source=root/'examples/generic_model/tensor_features.py'
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',cases=[],rejections=[],precision_probe={},transport='float32',target='cv181x BF16',
                versions={n:importlib.metadata.version(n) for n in ('torch','triton','numpy')},
                policy=dict(top_atol=5.e-6,top_rtol=5.e-6,max_source_relative_l2=.025,max_cmodel_tpu_relative_l2=.005,exact_predicates=True))
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    cases=[]
    def case(name,entry,spec,policy='strict',oracle=None):cases.append((name,entry,spec,policy,oracle))
    spec=lambda shape,dtype='float32',**kw:t.TensorSpec(shape,dtype,**kw)
    pair=lambda shape,dtype='float32':{k:spec(shape,dtype) for k in ('x','y')}
    case('bias','add_bias',{'x':spec((3,13)),'bias':spec((13,))})
    case('bias-rank3','add_bias',{'x':spec((2,3,13)),'bias':spec((13,))})
    case('rank3','add',pair((2,3,13)))
    for name,entry in [('transpose','transpose'),('local-transpose','transpose_local')]:case(name,entry,{'x':spec((5,13))})
    case('transpose-rank3','rank3_transpose',{'x':spec((4,4,4))})
    case('stride-offset','strided_copy',{'x':spec((3,5),strides=(20,2),offset=1)})
    case('stride-zero','strided_copy',{'x':spec((3,5),strides=(0,2))})
    case('stride-column-major','strided_copy',{'x':spec((3,5),strides=(1,3))})
    case('outer','outer_add',{'a':spec((5,1)),'b':spec((1,13))})
    for entry in ('general_where','greater','greater_equal','less','less_equal','equal','not_equal','logical_and','logical_or','logical_xor','boolean_output'):
        case(entry,entry,pair((97,)),'bf16')
    for dtype in ('float16','bfloat16'):
        case(dtype+'-accumulate','fp32_accumulate',pair((97,),dtype),'bf16')
        case(dtype+'-output','half_output' if dtype=='float16' else 'bf16_output',pair((97,),dtype),'bf16')
        case(dtype+'-matmul','matmul',{k:spec(s,dtype) for k,s in [('a',(19,23)),('b',(23,21))]},'bf16')
    case('cast_f16','cast_f16',{'x':spec((97,))},'bf16')
    case('cast_bf16','cast_bf16',{'x':spec((97,))},'bf16')
    case('boolean-input','add',pair((97,),'bool'),'bf16')
    failure=[]
    for name,entry,specs,policy,_ in cases:
        folder=out/name;item=dict(name=name,status='running');report['cases'].append(item);save()
        try:
            src=root/'examples/generic_model/matmul.py' if entry=='matmul' else source
            t.compile_source(src,entry,specs,folder,backend_python=a.backend_python,native_dir=a.native_dir,finite_values=True,precision_policy=policy)
            arrays={};logical={}
            for index,(key,s) in enumerate(specs.items()):
                i=np.arange(np.prod(s.storage_shape)).reshape(s.storage_shape)
                # Independent operands, ties, positive/negative zero. Arithmetic is
                # BF16-representable except explicit source-precision experiments.
                v=(((i*(7 if index else 1))%29-14)/8).astype(np.float32)
                if index and v.shape==next(iter(arrays.values())).shape:v.flat[::7]=next(iter(arrays.values())).flat[::7]
                if s.dtype in ('float16','bfloat16') or entry.startswith('cast_'):v=v+np.float32(.00317)
                if s.dtype=='bool':v=(i%3==index).astype(np.float32)
                v.flat[0]=np.float32(-0. if index else 0.)
                dtype={'float32':torch.float32,'float16':torch.float16,'bfloat16':torch.bfloat16,'bool':torch.bool}[s.dtype]
                carrier=torch.from_numpy(v.copy()).to(dtype).float().numpy()
                arrays[key]=v
                def view(x):return np.lib.stride_tricks.as_strided(x.reshape(-1)[s.offset:],shape=s.shape,strides=tuple(n*4 for n in s.strides)).copy()
                logical[key]=view(carrier)
            x=logical.get('x');y=logical.get('y');expected=None;source_expected=None
            if entry in ('add','half_output','bf16_output'):expected=x+y
            elif entry=='add_bias':expected=x+logical['bias']
            elif entry in ('transpose','transpose_local'):expected=x.T
            elif entry=='rank3_transpose':expected=x.transpose(2,0,1)
            elif entry=='strided_copy':expected=x
            elif entry=='outer_add':expected=logical['a']+logical['b']
            elif entry=='fp32_accumulate':expected=(x+y)*x
            elif entry=='matmul':expected=logical['a']@logical['b']
            elif entry.startswith('cast_'):
                expected=x
                source_expected=torch.from_numpy(x.copy()).to(torch.float16 if entry=='cast_f16' else torch.bfloat16).float().numpy()
            elif entry in ('greater','greater_equal','less','less_equal','equal','not_equal','boolean_output'):
                fn={'greater':np.greater,'boolean_output':np.greater,'greater_equal':np.greater_equal,'less':np.less,'less_equal':np.less_equal,'equal':np.equal,'not_equal':np.not_equal}[entry]
                expected=fn(x,y).astype(np.float32)
            else:
                predicate=x>y if entry=='general_where' else (x>0)&(y<1) if entry=='logical_and' else (x>0)|(y<1) if entry=='logical_or' else (x>0)^(y<1)
                expected=np.where(predicate,x+y,x*y)
            if source_expected is None:
                source_expected=expected
                if entry in ('half_output','bf16_output'):source_expected=torch.from_numpy(expected.copy()).to(torch.float16 if entry=='half_output' else torch.bfloat16).float().numpy()
            np.savez(folder/'input.npz',**arrays);np.save(folder/'source-expected.npy',source_expected);np.save(folder/'promoted-expected.npy',expected)
            with (folder/'verify.log').open('w') as log:subprocess.run([str(a.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'input.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
            graph=json.loads((folder/'graph.json').read_text());key=graph['outputs'][0]
            stages={s:np.load(folder/'validation'/(s+'.logical.npz'))[key] for s in ('top','tpu','cmodel')}
            np.testing.assert_allclose(stages['top'],expected,rtol=5.e-6,atol=5.e-6)
            errors={s+'_vs_source':relative(v,source_expected) for s,v in stages.items()}
            errors['cmodel_vs_tpu']=relative(stages['cmodel'],stages['tpu'])
            for stage in ('tpu','cmodel'):assert errors[stage+'_vs_source']<.025,(name,errors)
            assert errors['cmodel_vs_tpu']<.005,(name,errors)
            if entry in ('greater','greater_equal','less','less_equal','equal','not_equal','boolean_output'):
                for v in stages.values():np.testing.assert_array_equal(v,source_expected)
            native=json.loads((folder/'frontend.json').read_text())
            assert all(k['native_proof']['status']=='passed' for k in native['kernels'])
            if entry=='matmul':assert native['kernels'][0]['native_proof']['fp32_accumulator']
            for file in folder.glob('model.*.mlir'):assert 'GenericCpu' not in file.read_text() and 'top.Gather' not in file.read_text()
            assert not (folder/'validation.npz').exists()
            item.update(status='passed',metrics=errors,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest())
        except Exception as e:item.update(status='failed',error=str(e));failure.append(name)
        save();print(name,item['status'],item.get('error',''),flush=True)
    # Strict mode must not silently erase casts or authorize approximate predicates.
    for entry,specs in [('general_where',pair((97,))),('cast_f16',{'x':spec((97,))}),('fp32_accumulate',pair((97,),'float16'))]:
        try:t.compile_source(source,entry,specs,out/('reject-'+entry),backend_python=a.backend_python,native_dir=a.native_dir,finite_values=True)
        except RuntimeError:report['rejections'].append(entry)
        else:failure.append('strict-'+entry)
    # Explicitly demonstrate, rather than conceal, a BF16 comparison branch flip.
    f=out/'greater';data=np.load(f/'input.npz');values={k:data[k].copy() for k in data.files};values['x'].flat[0]=1.0003;values['y'].flat[0]=1.
    np.savez(f/'precision-probe.npz',**values)
    # Run in a fresh validation directory using a separate copy of the artifact.
    import shutil
    probe=out/'precision-probe';shutil.copytree(f,probe,ignore=shutil.ignore_patterns('validation'))
    with (probe/'verify.log').open('w') as log:subprocess.run([str(a.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(probe),'--input',str(probe/'precision-probe.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
    key=json.loads((probe/'graph.json').read_text())['outputs'][0]
    got={s:float(np.load(probe/'validation'/(s+'.logical.npz'))[key].flat[0]) for s in ('top','tpu','cmodel')}
    assert got['top']==1 and got['cmodel']==0,got
    report['precision_probe']=dict(x=1.0003,y=1.,source=1,**got,explanation='BF16 rounds both operands to 1; explicit bf16 policy required')
    report.update(status='failed' if failure else 'passed',failures=failure);save();assert not failure,failure

if __name__=='__main__':main()
