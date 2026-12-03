"""Real convolution TTIR -> native C++ proof/Top -> official CV181X CModel."""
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

from conv_options import conv_options
from official_backend import OfficialBackend

PROJECT=Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler',type=Path,default=PROJECT/'compiler/build/triton2tpu-opt')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--suites',nargs='+',choices=['foundation','reduction','resnet18','residual'],
                        default=['foundation','reduction','resnet18','residual'])
    args=parser.parse_args()
    output,compiler=args.output.resolve(),args.compiler.resolve()
    output.mkdir(parents=True,exist_ok=False)
    sources=output/'sources'
    for folder in ('include','lib','tools','scripts','test'):
        shutil.copytree(PROJECT/'compiler'/folder,sources/folder,ignore=shutil.ignore_patterns('__pycache__'))
    for file in ('CMakeLists.txt','build/CMakeCache.txt'):
        shutil.copy2(PROJECT/'compiler'/file,sources/Path(file).name)
    for file in ('pyproject.toml','uv.lock'):
        shutil.copy2(PROJECT/'01-environment-validation/environments/cmodel'/file,sources/file)
    report={'status':'running','compiler_sha256':sha(compiler),
            'compiler_version':subprocess.check_output([str(compiler),'--version'],text=True),
            'versions':{name:importlib.metadata.version(name) for name in ('tpu-mlir','numpy','torch')},
            'upstream_commit':'ecc9dd6c32e79517807610c51a9bbfdd66c41029',
            'chip':'cv181x','mode':'BF16','conversion':'native C++ Conv analysis and rewrite; no Python adapter/build_top',
            'numeric_scope':'controlled small integers and sparse +/-1 weights; exact FP32/BF16 comparisons',
            'cases':[]}
    backend=OfficialBackend()
    env=os.environ.copy()
    torch.set_num_threads(4)

    def save():
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')

    records=json.loads((PROJECT/'compiler/test/ConvInputs/provenance.json').read_text())
    for record in records:
        if record['expected']!='accept' or record['suite'] not in args.suites: continue
        source=PROJECT/record['source']
        directory=output/record['name'];directory.mkdir()
        for file in ('kernel.ttir','contract.json'): shutil.copy2(source/file,directory/file)
        contract=json.loads((directory/'contract.json').read_text())
        if record['suite']=='residual':
            # The retained no-bias kernel is the first convolution of a block.
            np.savez(directory/'weights.npz',W=np.load(source.parent/'weights.npz')['w1'])
            shutil.copy2(source.parent/'inputs.npz',directory/'inputs.npz')
            reference=np.load(source.parent/'reference.npz')['conv1']
            gpu=np.load(source.parent/'triton-outputs.npz')['conv1']
            saved_torch=np.load(source.parent/'torch-reference.npz')['conv1']
        else:
            for file in ('weights.npz','inputs.npz'): shutil.copy2(source/file,directory/file)
            reference=np.load(source/'reference.npz')['output']
            gpu=np.load(source/'triton-output.npz')['output']
            saved_torch=np.load(source/'torch-reference.npz')['output']
        np.savez(directory/'reference.npz',result=reference)
        item={'name':record['name'],'suite':record['suite'],'source':str(source),'status':'running','steps':[],
              'ttir_sha256':sha(directory/'kernel.ttir'),'inputs_sha256':sha(directory/'inputs.npz'),
              'weights_sha256':sha(directory/'weights.npz')}
        report['cases'].append(item);save()

        def run(name,command):
            with (directory/(name+'.log')).open('w') as log:
                p=subprocess.run(command,cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT)
            item['steps'].append({'name':name,'argv':command,'exit_code':p.returncode})
            save();p.check_returncode()

        try:
            # Independent arithmetic reference on the exact frozen input/weights.
            x=np.load(directory/'inputs.npz')['X'];w=np.load(directory/'weights.npz')
            pt,pl,pb,pr=contract['pads']
            bias=torch.from_numpy(w['B']) if contract['bias'] else None
            actual_torch=F.conv2d(F.pad(torch.from_numpy(x),(pl,pr,pt,pb)),torch.from_numpy(w['W']),
                                 bias,stride=contract['strides']).numpy()
            for baseline in (actual_torch,gpu,saved_torch): np.testing.assert_array_equal(baseline,reference)
            run('native-pass',[str(compiler),'kernel.ttir',conv_options(contract),'--mlir-print-debuginfo',
                               '-o','model.top_origin.mlir'])
            native_log=(directory/'native-pass.log').read_text()
            item['proof']=json.loads(next(s.split('triton2tpu-conv-proof: ',1)[1] for s in native_log.splitlines()
                                          if s.startswith('triton2tpu-conv-proof: ')))
            backend.compile(run)
            item['comparisons']={}
            for stage in ('top','tpu','cmodel'):
                run(stage,backend.inference_command(stage))
                actual=np.load(directory/(stage+'.npz'))['result']
                np.testing.assert_array_equal(actual,reference)
                item['comparisons'][stage]={'exact_equal':True,'shape':list(actual.shape),
                                           'max_abs_error':float(np.max(np.abs(actual-reference)))}
            item.update(status='passed',gpu_exact=True,torch_exact=True,model_sha256=sha(directory/'model.cvimodel'))
            print(f"{record['name']}: native proof / Torch / saved GPU / Top / Tpu / CModel exact",flush=True)
        except Exception as error:
            item.update(status='failed',error=str(error));report.update(status='failed',error=str(error));save()
            raise
        save()
    report['status']='passed';save()


if __name__=='__main__':
    main()
