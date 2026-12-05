"""Equivalent real Triton source forms -> canonical Top -> GPU/TPU/CModel."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
import triton2tpu as t
from triton2tpu.api import load_source
from check_advanced_e2e import gpu,rounded,relative,cosine


def cases():
    result=[];s=t.TensorSpec
    for dtype in ('float32','float16','bfloat16'):
        specs={'x':s((2,2,9,10),dtype)};weights={'w':(np.arange(36).reshape(3,2,2,3)%7-3).astype(np.float32)/16,'b':np.arange(3,dtype=np.float32)/8}
        for entry in ('conv_reference','conv_renamed','conv_shift_mask','conv_reordered'):result.append(dict(name=entry+'-'+dtype,entry=entry,specs=specs,weights=weights,family='conv',group='conv-'+dtype))
        for family in ('max','avg'):
            for suffix in ('reference','renamed'):
                entry=family+'_pool_'+suffix;result.append(dict(name=entry+'-'+dtype,entry=entry,specs={'x':s((2,3,7,9),dtype)},weights=None,family=family,group=family+'-'+dtype))
    for entry in ('conv_reference','conv_reordered'):
        weights={'w':(np.arange(72).reshape(6,2,2,3)%7-3).astype(np.float32)/16,'b':np.arange(6,dtype=np.float32)/8}
        result.append(dict(name=entry+'-grouped',entry=entry,specs={'x':s((2,4,9,10))},weights=weights,family='conv',group='conv-grouped'))
    for entry in ('conv_wide_pad_reference','conv_wide_pad'):
        result.append(dict(name=entry,entry=entry,specs={'x':s((2,2,9,10))},weights={'w':(np.arange(36).reshape(3,2,2,3)%7-3).astype(np.float32)/16,'b':np.arange(3,dtype=np.float32)/8},family='conv',group='conv-wide-pad'))
    for label,m,k,n in [('tail',19,23,21),('aligned',16,16,16),('wide',19,23,37)]:
        for entry in ('matmul_reference','matmul_address','matmul_transpose','matmul_inverse_mask')+ (('matmul_transpose_wide',) if label=='wide' else ()):
            result.append(dict(name=entry+'-'+label,entry=entry,specs={'a':s((m,k)),'b':s((n,k))},weights=None,family='matmul',group='matmul-'+label))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-dir',type=Path,required=True);p.add_argument('--backend-python',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--gpu',action='store_true');a=p.parse_args()
    root=Path(__file__).resolve().parents[2];source=root/'examples/generic_model/equivalent_forms.py';module=load_source(source);out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',cases=[],failures=[],versions={n:importlib.metadata.version(n) for n in ('torch','triton','numpy')},policy=dict(top_atol=1e-5,top_rtol=1e-5,target_relative_l2=.02,target_cosine=.999,cmodel_tpu_relative_l2=.005),equivalence='same canonical Top within each shape/dtype group; separate source and deployment references')
    canonical={};deployments={}
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for c in cases():
        folder=out/c['name'];item=dict(name=c['name'],entry=c['entry'],group=c['group'],status='running');report['cases'].append(item);save()
        try:
            arrays={};data={}
            for j,(name,spec) in enumerate(c['specs'].items()):
                i=np.arange(np.prod(spec.shape)).reshape(spec.shape);array=((i*(7+j*2)%23-11)/16+(i//23%5)/32).astype(np.float32)
                if spec.dtype!='float32':array+=np.float32(.00031)
                arrays[name]=array;data[name]=rounded(array,spec.dtype)
            low=any(s.dtype!='float32' for s in c['specs'].values())
            t.compile_source(source,c['entry'],c['specs'],folder,weights=c['weights'],backend_python=a.backend_python,native_dir=a.native_dir,finite_values=True,precision_policy='bf16' if low else 'strict')
            (folder/'source-code.py').write_bytes(source.read_bytes());graph=json.loads((folder/'graph.json').read_text());weight_nodes={n['name']:n for n in graph['nodes'] if n['op']=='weight'}
            weights={k:rounded(v,weight_nodes[k]['dtype']) for k,v in (c['weights'] or {}).items()}
            if c['family']=='conv':
                x=torch.from_numpy(data['x']);w=torch.from_numpy(weights['w']);b=torch.from_numpy(weights['b']);expected=F.conv2d(F.pad(x,(12 if c['group']=='conv-wide-pad' else 2,1,1,0)),w,b,stride=(2,3),dilation=(2,1),groups=x.shape[1]//w.shape[1]).numpy()
            elif c['family'] in ('max','avg'):
                x=F.pad(torch.from_numpy(data['x']),(1,1,1,0),value=0 if c['family']=='avg' else -float('inf'))
                expected=(F.avg_pool2d(x,(2,3),(2,1)) if c['family']=='avg' else F.max_pool2d(x,(2,3),(2,1))).numpy()
            else:expected=data['a']@data['b'].T
            dtype=next(n['dtype'] for n in graph['nodes'] if n['name']==graph['outputs'][0]);source_expected=rounded(expected,dtype)
            np.savez(folder/'input.npz',**arrays);np.savez(folder/'source-expected.npz',output_0=source_expected);np.savez(folder/'promoted-expected.npz',output_0=expected)
            with (folder/'verify.log').open('w') as log:subprocess.run([str(a.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'input.npz')],stdout=log,stderr=subprocess.STDOUT,check=True)
            key=graph['outputs'][0];metrics={};values={s:np.load(folder/'validation'/(s+'.logical.npz'))[key] for s in ('top','tpu','cmodel')}
            np.testing.assert_allclose(values['top'],expected,rtol=1e-5,atol=1e-5)
            for stage,v in values.items():
                ref=expected if stage=='top' else source_expected;metrics[stage]=dict(relative_l2=relative(v,ref),cosine=cosine(v,ref))
                if stage!='top':assert metrics[stage]['relative_l2']<=.02 and metrics[stage]['cosine']>=.999,(c['name'],metrics)
            metrics['cmodel_tpu_relative_l2']=relative(values['cmodel'],values['tpu']);assert metrics['cmodel_tpu_relative_l2']<=.005
            # C++ printer/parser strips debug locations; no text-based TTIR translation.
            native_ir=folder/'model.top_origin.mlir';p=subprocess.run([str(a.native_dir/'triton2tpu-opt'),str(native_ir)],text=True,capture_output=True,check=True)
            text=p.stdout;assert 'GenericCpu' not in text
            # Model names differ; compare the native single-kernel module,
            # whose IO/result SSA names are stable and independent of source names.
            layer=next((folder/'layers').iterdir());direct=folder/'canonical.top.mlir';proof=folder/'kernel-proof.json'
            subprocess.run([str(a.native_dir/'triton2tpu-kernel'),str(layer/'kernel.ttir'),'--invocation',str(layer/'invocation.json'),'-o',str(direct),'--report',str(proof)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
            normalized=subprocess.run([str(a.native_dir/'triton2tpu-opt'),str(direct)],text=True,capture_output=True,check=True).stdout
            (folder/'canonical.top.txt').write_text(normalized)
            if c['group'] in canonical:assert canonical[c['group']]==normalized,('different Top',c['name'])
            else:canonical[c['group']]=normalized
            if c['group'] in deployments:np.testing.assert_array_equal(values['cmodel'],deployments[c['group']])
            else:deployments[c['group']]=values['cmodel']
            proof_json=json.loads(proof.read_text())
            if c['family']!='matmul':assert proof_json['geometry_source']=='ttir-address-mask-proof'
            if a.gpu:item['gpu']=gpu(folder,module,arrays,weights,{'output_0':source_expected})
            item.update(status='passed',metrics=metrics,canonical_top_sha256=hashlib.sha256(normalized.encode()).hexdigest(),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        except Exception as e:
            import traceback
            traceback.print_exc();item.update(status='failed',error=str(e));report['failures'].append(c['name'])
        save();print(c['name'],item['status'],item.get('error',''),flush=True)
    report['status']='failed' if report['failures'] else 'passed';save();assert not report['failures'],report['failures']

if __name__=='__main__':main()
