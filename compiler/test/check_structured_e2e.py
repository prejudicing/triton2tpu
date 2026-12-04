"""P3/P4 source -> native passes -> official CV181X BF16 -> independent CModel checks."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import subprocess
import importlib.metadata

import numpy as np
import triton
import triton2tpu as t2t
from triton2tpu.api import load_source


def reference(entry, arrays, weights):
    if 'a' in arrays:
        result=arrays['a'] @ arrays.get('b',weights.get('b'))
        if 'bias_relu' in entry: result=np.maximum(result+arrays.get('bias',weights.get('bias')),0)
        return result
    x=arrays['x']
    if entry=='sum_rows': return x.sum(axis=1,keepdims=True)
    if entry=='max_rows': return x.max(axis=1,keepdims=True)
    if entry in ('exp','log','sqrt','abs'): return getattr(np,entry)(x)
    if entry=='rsqrt': return np.float32(1)/np.sqrt(x)
    if entry=='select': return np.where(x>0,x,-x)
    if entry=='softmax':
        e=np.exp(x-x.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)
    if entry=='layer_norm':
        d=x-x.mean(axis=1,keepdims=True)
        return d/np.sqrt((d*d).mean(axis=1,keepdims=True)+np.float32(1.e-5))
    if entry=='rms_norm': return x/np.sqrt((x*x).mean(axis=1,keepdims=True)+np.float32(1.e-5))
    raise ValueError(entry)


def metrics(actual,expected):
    a,b=actual.astype(np.float64).ravel(),expected.astype(np.float64).ravel()
    norm=np.linalg.norm(b);anorm=np.linalg.norm(a)
    return dict(max_abs=float(np.max(np.abs(a-b))),relative_l2=float(np.linalg.norm(a-b)/max(norm,1.e-30)),
                cosine=float(a@b/(anorm*norm)) if anorm*norm else float(np.array_equal(a,b)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-dir',type=Path,required=True)
    parser.add_argument('--backend-python',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    fixtures=root/'compiler/test/StructuredInputs'
    records=json.loads((fixtures/'provenance.json').read_text())['kernels']
    report=dict(status='running',chip='cv181x',mode='BF16',samples=[],versions={n:importlib.metadata.version(n) for n in ('triton','torch','numpy')},
                policy=dict(top_atol=5.e-6,top_rtol=5.e-6,target_relative_l2=.02,target_cosine=.999,
                            note='FP32 reduction/dot ordering and math implementations may differ; no bitwise claim'))
    def save(): (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def check(folder,case,data,weights,key):
        expected=reference(case['entry'],data,weights).astype(np.float32)
        np.savez(folder/'data-for-validation.npz',**data);np.save(folder/'expected.npy',expected)
        cmd=[str(args.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'data-for-validation.npz')]
        with (folder/'independent-validation.log').open('w') as log: subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        stages={s:np.load(folder/'validation'/(s+'.logical.npz'))[key] for s in ('top','tpu','cmodel')}
        np.testing.assert_allclose(stages['top'],expected,atol=5.e-6,rtol=5.e-6)
        comparisons={s+'_vs_fp32':metrics(a,expected) for s,a in stages.items()}
        comparisons['cmodel_vs_tpu']=metrics(stages['cmodel'],stages['tpu'])
        for name in ('tpu_vs_fp32','cmodel_vs_fp32','cmodel_vs_tpu'):
            m=comparisons[name]
            assert m['relative_l2']<=.02 and m['cosine']>=.999,(case['name'],name,m)
        return dict(metrics=comparisons,command=cmd,shape=list(expected.shape))
    failures=[]
    for case in records:
        folder=out/case['name'];source=root/'examples/generic_model'/case['source']
        arrays={name:((np.arange(np.prod(shape)).reshape(shape)%23-11)/8).astype(np.float32) for name,shape in case['inputs'].items()}
        if case['entry'] in ('log','sqrt','rsqrt'): arrays['x']=np.abs(arrays['x'])+np.float32(.125)
        weights={n:((np.arange(np.prod(s)).reshape(s)%7-3)/4).astype(np.float32) for n,s in case.get('weight_shapes',{}).items()}
        sample=dict(name=case['name'],status='running');report['samples'].append(sample);save()
        try:
            t2t.compile_source(source,case['entry'],{n:t2t.TensorSpec(s) for n,s in case['inputs'].items()},folder,
                               backend_python=args.backend_python,native_dir=args.native_dir,finite_values=True,weights=weights or None)
            layer=next((folder/'source/layers').iterdir());text=(layer/'kernel.ttir').read_text()
            canonical=text.replace(str(Path(triton.__file__).parent),'$TRITON').replace(str(root),'$PROJECT')
            assert hashlib.sha256(canonical.encode()).hexdigest()==case['canonical_sha256'],'real TTIR operations/provenance changed'
            sample['fresh_ttir_sha256']=hashlib.sha256(text.encode()).hexdigest()
            key=json.loads((folder/'graph.json').read_text())['outputs'][0]
            sample.update(check(folder,case,arrays,weights,key),status='passed')
        except Exception as e:
            sample.update(status='failed',error=str(e));failures.append(case['name'])
        save();print(case['name'],sample['status'],flush=True)
    # Public standalone AOT API, including native-generated scalar weights and frozen B/bias.
    for name in ('layer_norm-3x13','matmul-19x23x21','frozen-19x23x21','frozen_bias_relu-19x23x21'):
        case=next(c for c in records if c['name']==name);folder=out/('standalone-'+name)
        sample=dict(name=folder.name,status='running');report['samples'].append(sample);save()
        try:
            source=root/'examples/generic_model'/case['source'];module=load_source(source)
            wrapper=module.rows if case['source']=='reductions.py' else module.tiled_bias if 'bias' in name else module.tiled
            fn=wrapper.function;raw=inspect.getsource(fn.fn)
            raw='\n'.join(line for line in raw.splitlines() if not line.startswith('@t2t.kernel'))
            path=out/(folder.name+'.py');path.write_text('import triton\nimport triton.language as tl\n'+raw+'\n')
            logical={n:((np.arange(np.prod(s)).reshape(s)%23-11)/8).astype(np.float32) for n,s in case['inputs'].items()}
            weights={n:((np.arange(np.prod(s)).reshape(s)%7-3)/4).astype(np.float32) for n,s in case.get('weight_shapes',{}).items()}
            names={'x':'X','a':'A','b':'B','bias':'Bias'}
            const=out/(folder.name+'-weights.npz');np.savez(const,**{names[n]:a for n,a in weights.items()})
            t2t.compile_kernel(path,fn.__name__,case['invocation'],folder,backend_python=args.backend_python,
                               native_dir=args.native_dir,weights=const if weights else None)
            source_arrays={names[n]:a for n,a in logical.items()}
            # The numerical oracle uses logical model names; verifier uses real pointer names.
            expected=reference(case['entry'],logical,weights)
            np.save(folder/'expected.npy',expected)
            # Store input pointer NPZ, then use a separate oracle translation.
            np.savez(folder/'data-for-validation.npz',**source_arrays)
            cmd=[str(args.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'data-for-validation.npz')]
            with (folder/'independent-validation.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            stages={s:np.load(folder/'validation'/(s+'.logical.npz'))['Z'] for s in ('top','tpu','cmodel')}
            np.testing.assert_allclose(stages['top'],expected,atol=5.e-6,rtol=5.e-6)
            comparisons={s:metrics(a,expected) for s,a in stages.items()}
            comparisons['cmodel_vs_tpu']=metrics(stages['cmodel'],stages['tpu'])
            for key,m in comparisons.items():
                if key!='top':assert m['relative_l2']<=.02 and m['cosine']>=.999,(name,key,m)
            sample.update(status='passed',metrics=comparisons)
        except Exception as e:sample.update(status='failed',error=str(e));failures.append(folder.name)
        save();print(folder.name,sample['status'],flush=True)
    report.update(status='failed' if failures else 'passed',failed=failures,total=len(report['samples']))
    save()
    if failures:raise SystemExit(f'Failed: {failures}')

if __name__=='__main__':main()
