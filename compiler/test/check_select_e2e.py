"""Real Triton selections -> native C++ proofs -> CV181X BF16 -> independent numerical checks."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import triton2tpu as t2t
from triton2tpu.api import load_source
from check_structured_e2e import metrics


def reference(mode,x,y,reduce=False):
    if mode in (0,1):z=np.maximum(x,0)
    elif mode in (2,16,19):z=np.abs(x)
    elif mode in (3,14):z=np.where(x>=0,x,x*np.float32(.125 if mode==3 else .25))
    elif mode==4:z=np.where(x>0,x,x*np.float32(.1))
    elif mode in (5,12):z=np.maximum(x,y)
    elif mode in (6,13,18):z=np.minimum(x,y)
    elif mode in (7,17):z=np.maximum(x,np.float32(1.5))
    elif mode==8:z=np.minimum(x,np.float32(-1.5))
    elif mode==9:z=np.clip(x,np.float32(-.5),np.float32(1.5))
    elif mode==10:
        a=x+y;z=np.where(a>0,a,a*np.float32(.25))
    elif mode==11:z=np.maximum(x-y,x+y)
    elif mode==15:z=x.copy()
    else:raise ValueError(mode)
    return z.sum(axis=1,keepdims=True) if reduce else z


def data(shape):
    i=np.arange(np.prod(shape)).reshape(shape)
    x=((i%33-16)/8).astype(np.float32);y=((i*7%29-14)/8).astype(np.float32)
    y.flat[::7]=x.flat[::7]  # Equal operands exercise strict/inclusive comparisons.
    return x,y


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-dir',type=Path,required=True);parser.add_argument('--backend-python',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'compiler/scripts'))
    from export_select import capture,canonical,BINARY
    source=root/'examples/generic_model/conditional.py';fixtures=root/'compiler/test/SelectInputs'
    records=json.loads((fixtures/'provenance.json').read_text())['kernels']
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);(out/'packages').mkdir()
    report=dict(status='running',samples=[],rejections=[],chip='cv181x',mode='BF16',
                versions={n:importlib.metadata.version(n) for n in ('triton','torch','numpy')},
                policy=dict(top_atol=5.e-6,top_rtol=5.e-6,max_relative_l2=.02,min_cosine=.999))
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def verify(folder,case,x,y,standalone=False):
        expected=reference(case['mode'],x,y,case['reduce'])
        arrays={'X':x,'Y':y} if standalone else {'x':x,**({'y':y} if case['mode'] in BINARY else {})}
        np.savez(folder/'data-for-validation.npz',**arrays);np.save(folder/'expected.npy',expected)
        command=[str(args.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'data-for-validation.npz')]
        with (folder/'independent-validation.log').open('w') as log:subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,check=True)
        key='Z' if standalone else json.loads((folder/'graph.json').read_text())['outputs'][0]
        stages={s:np.load(folder/'validation'/(s+'.logical.npz'))[key] for s in ('top','tpu','cmodel')}
        np.testing.assert_allclose(stages['top'],expected,atol=5.e-6,rtol=5.e-6)
        comparisons={s+'_vs_fp32':metrics(a,expected) for s,a in stages.items()};comparisons['cmodel_vs_tpu']=metrics(stages['cmodel'],stages['tpu'])
        for name,m in comparisons.items():
            if name!='top_vs_fp32':assert m['relative_l2']<=.02 and m['cosine']>=.999,(folder.name,name,m)
        # Plain selection of already-BF16-representable values needs no arithmetic
        # rounding budget: min/max, bounds, clip, ReLU/Abs/copy are exact here.
        if case['mode'] in (0,1,2,5,6,7,8,9,12,13,15,16,17,18,19) and not case['reduce']:
            np.testing.assert_array_equal(stages['cmodel'],expected)
        return dict(metrics=comparisons,command=command,shape=list(expected.shape))
    failed=[]
    for case in (c for c in records if c['accepted']):
        folder=out/case['name'];sample=dict(name=case['name'],status='running');report['samples'].append(sample);save()
        try:
            package=capture(case,out/'packages'/case['name']);layer=next((package/'layers').iterdir());text=(layer/'kernel.ttir').read_text()
            assert hashlib.sha256(canonical(text).encode()).hexdigest()==case['canonical_sha256']
            t2t.compile_model(package,folder,backend_python=args.backend_python,native_dir=args.native_dir)
            sample.update(verify(folder,case,*data(case['shape'])),status='passed',fresh_ttir_sha256=hashlib.sha256(text.encode()).hexdigest())
        except Exception as e:sample.update(status='failed',error=str(e));failed.append(case['name'])
        save();print(sample['name'],sample['status'],flush=True)
    for entry,mode,shape,reduce in [('clip',9,(1,1,1,97),False),('minimum',6,(3,13),False),('row_maximum_sum',5,(2,33),True)]:
        name='source-api-'+entry;folder=out/name;sample=dict(name=name,status='running');report['samples'].append(sample);save()
        case=dict(mode=mode,reduce=reduce)
        try:
            specs={n:t2t.TensorSpec(shape) for n in (('x','y') if mode in BINARY else ('x',))}
            t2t.compile_source(source,entry,specs,folder,backend_python=args.backend_python,native_dir=args.native_dir,finite_values=True)
            sample.update(verify(folder,case,*data(shape)),status='passed')
        except Exception as e:sample.update(status='failed',error=str(e));failed.append(name)
        save();print(name,sample['status'],flush=True)
    raw=out/'standalone.py';raw.write_text(source.read_text().replace("@t2t.kernel(outputs='Z')\n",''))
    for name in ('maximum-flat','leaky-rows'):
        case=next(c for c in records if c['name']==name);folder=out/('standalone-'+name)
        sample=dict(name=folder.name,status='running');report['samples'].append(sample);save()
        try:
            t2t.compile_kernel(raw,'flat' if case['layout']=='flat' else 'rows',case['invocation'],folder,
                               backend_python=args.backend_python,native_dir=args.native_dir)
            sample.update(verify(folder,case,*data(case['shape']),standalone=True),status='passed')
        except Exception as e:sample.update(status='failed',error=str(e));failed.append(folder.name)
        save();print(folder.name,sample['status'],flush=True)
    for name in ('reject_general-flat','reject_general-rows'):
        case=next(c for c in records if c['name']==name);folder=out/name
        package=capture(case,out/'packages'/name);item=dict(name=name,status='failed')
        try:t2t.compile_model(package,folder,backend_python=args.backend_python,native_dir=args.native_dir)
        except RuntimeError:
            backend=json.loads((folder/'backend-report.json').read_text())
            assert len(backend['steps'])==1 and backend['steps'][0]['name']=='native-model' and backend['steps'][0]['exit_code']!=0
            assert 'select semantics:' in (folder/'logs/native-model.log').read_text()
            assert not (folder/'model.cvimodel').exists();item['status']='passed'
        report['rejections'].append(item)
        if item['status']!='passed':failed.append(name)
        save()
    report.update(status='failed' if failed else 'passed',total=len(report['samples']),failed=failed)
    save()
    if failed:raise SystemExit(f'Failed: {failed}')

if __name__=='__main__':main()
