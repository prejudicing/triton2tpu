"""C++ Pool/FC/explicit View passes through the official backend and CModel."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import numpy as np
import torch
import torch.nn.functional as F
from head_options import head_options
from official_backend import OfficialBackend

PROJECT=Path(__file__).resolve().parents[2]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compiler',type=Path,default=PROJECT/'compiler/build/triton2tpu-opt')
    args=parser.parse_args();output=args.output.resolve();compiler=args.compiler.resolve();output.mkdir(parents=True,exist_ok=False)
    sources=output/'sources'
    for folder in ('include','lib','tools','scripts','test'): shutil.copytree(PROJECT/'compiler'/folder,sources/folder,ignore=shutil.ignore_patterns('__pycache__'))
    for file in ('CMakeLists.txt','build/CMakeCache.txt'): shutil.copy2(PROJECT/'compiler'/file,sources/Path(file).name)
    for file in ('uv.lock','pyproject.toml'): shutil.copy2(PROJECT/'01-environment-validation/environments/cmodel'/file,sources/file)
    report={'status':'running','compiler_sha256':sha(compiler),'compiler_version':subprocess.check_output([str(compiler),'--version'],text=True),
            'versions':{name:importlib.metadata.version(name) for name in ('tpu-mlir','torch','numpy')},
            'chip':'cv181x','mode':'BF16','cases':[],'upstream_commit':'ecc9dd6c32e79517807610c51a9bbfdd66c41029',
            'conversion':'C++ passes; View is explicit tensor.collapse_shape, not TTIR; FC weight transpose is native Top Permute',
            'numeric_scope':'controlled BF16-exact finite data; no arbitrary FP32 bit-level equivalence claimed'}
    def save(): (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    backend=OfficialBackend();env=os.environ.copy();torch.set_num_threads(4)
    root=PROJECT/'compiler/test/HeadInputs'
    for record in json.loads((root/'provenance.json').read_text()):
        if record['expected']!='accept':continue
        fixture=root/record['name'];source=PROJECT/record['case'];directory=output/record['name'];directory.mkdir()
        for file in (record['file'],'contract.json'):shutil.copy2(fixture/file,directory/file)
        for file in ('inputs.npz','weights.npz'):shutil.copy2(source/file,directory/file)
        c=json.loads((directory/'contract.json').read_text());kind=record['kind']
        item={'name':record['name'],'kind':kind,'status':'running','steps':[],
              'input_ir_sha256':sha(directory/record['file']),'inputs_sha256':sha(directory/'inputs.npz'),'weights_sha256':sha(directory/'weights.npz')}
        report['cases'].append(item);save()
        def run(name,command):
            with (directory/(name+'.log')).open('w') as log:p=subprocess.run(command,cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT)
            item['steps'].append({'name':name,'argv':command,'exit_code':p.returncode});save();p.check_returncode()
        try:
            x=np.load(directory/'inputs.npz')['X'];reference=np.load(source/'reference.npz')['output'];gpu=np.load(source/'triton-outputs.npz')['output']
            if kind=='view':independent=torch.from_numpy(x).flatten(1).numpy()
            elif kind=='linear':
                weights=np.load(directory/'weights.npz');independent=F.linear(torch.from_numpy(x),torch.from_numpy(weights['W']),torch.from_numpy(weights['B'])).numpy()
            elif record['op']=='MaxPool':independent=F.max_pool2d(torch.from_numpy(x),c['kernel_shape'],c['strides'],c['pads'][:2]).numpy()
            else:independent=F.adaptive_avg_pool2d(torch.from_numpy(x),1).numpy()
            for value in (gpu,independent):np.testing.assert_array_equal(value,reference)
            run('native-pass',[str(compiler),record['file'],head_options(kind,c),'--mlir-print-debuginfo','-o','model.top_origin.mlir'])
            backend.compile(run)
            if kind=='linear':
                assert '"top.Permute"' not in (directory/'model.top.mlir').read_text(),'FC constant transpose was not folded'
                assert '"tpu.Permute"' not in (directory/'model.final.mlir').read_text()
            item['comparisons']={}
            for stage in ('top','tpu','cmodel'):
                run(stage,backend.inference_command(stage));raw=np.load(directory/(stage+'.npz'))['result'];actual=raw
                if stage=='cmodel' and reference.ndim==2:
                    assert raw.shape==reference.shape+(1,1),raw.shape
                    actual=raw.reshape(reference.shape)
                np.testing.assert_array_equal(actual,reference)
                item['comparisons'][stage]={'exact_equal':True,'logical_shape':list(actual.shape),'runtime_shape':list(raw.shape),'max_abs_error':float(np.max(np.abs(actual-reference)))}
            item.update(status='passed',gpu_exact=True,torch_exact=True,model_sha256=sha(directory/'model.cvimodel'))
            print(record['name']+': native / CPU / saved GPU / Top / Tpu / CModel exact',flush=True)
        except Exception as error:
            item.update(status='failed',error=str(error));report.update(status='failed',error=str(error));save();raise
        save()
    report['status']='passed';save()

if __name__=='__main__':main()
