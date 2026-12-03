"""Native C++ model assembly and end-to-end ResNet18 validation."""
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
from torch import nn
from torchvision.models import resnet18
from official_backend import OfficialBackend

PROJECT=Path(__file__).resolve().parents[2]
CHECKPOINTS=['stem_pool']+[f'layer{s}_{b}_output' for s in range(1,5) for b in range(2)]+['avg','flatten','logits']
RULES={'top_fp32':{'atol':5e-4,'rtol':5e-4},'target_fp32':{'min_cosine':.99,'max_relative_l2':.05},
       'target_vs_tpu':{'min_cosine':.999,'max_relative_l2':.02},'native_vs_python_cmodel':{'min_cosine':.999,'max_relative_l2':.02}}

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def metrics(actual,reference):
    a=actual.astype(np.float64).ravel();b=reference.astype(np.float64).ravel()
    return {'max_abs_error':float(np.max(np.abs(a-b))),
            'relative_l2':float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-30)),
            'cosine':float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-30)),
            'exact_equal':bool(np.array_equal(actual,reference))}

def check(actual,reference,mode,rule):
    assert actual.shape==reference.shape,(actual.shape,reference.shape)
    value=metrics(actual,reference)
    if mode=='controlled':np.testing.assert_array_equal(actual,reference)
    elif 'atol' in rule:np.testing.assert_allclose(actual,reference,**rule)
    else:assert value['cosine']>=rule['min_cosine'] and value['relative_l2']<=rule['max_relative_l2'],value
    return value

def cpu_model(mode,source,assets):
    net=resnet18(weights=None).eval()
    if mode=='trained':
        manifest=json.loads((assets/'manifest.json').read_text())
        net.load_state_dict(torch.load(assets/manifest['checkpoint']['path'],map_location='cpu',weights_only=True))
    else:
        weights=np.load(source/'weights.npz')
        def conv(module,key):
            module.weight=nn.Parameter(torch.from_numpy(weights[key+'_W']))
            module.bias=nn.Parameter(torch.from_numpy(weights[key+'_B']))
        conv(net.conv1,'stem_conv');net.bn1=nn.Identity()
        for s in range(1,5):
            for b,block in enumerate(getattr(net,f'layer{s}')):
                key=f'layer{s}_{b}'
                conv(block.conv1,key+'_conv1');conv(block.conv2,key+'_conv2');block.bn1=nn.Identity();block.bn2=nn.Identity()
                if block.downsample is not None:conv(block.downsample[0],key+'_skip');block.downsample[1]=nn.Identity()
        net.fc.weight=nn.Parameter(torch.from_numpy(weights['logits_W']));net.fc.bias=nn.Parameter(torch.from_numpy(weights['logits_B']))
    return net

def cpu_outputs(net,data):
    values={};hooks=[]
    def capture(name):
        def hook(module,args,value):values[name]=value.detach().numpy().copy()
        return hook
    hooks.append(net.maxpool.register_forward_hook(capture('stem_pool')))
    for s in range(1,5):
        for b,block in enumerate(getattr(net,f'layer{s}')):hooks.append(block.register_forward_hook(capture(f'layer{s}_{b}_output')))
    hooks.append(net.avgpool.register_forward_hook(capture('avg')));hooks.append(net.fc.register_forward_hook(capture('logits')))
    with torch.inference_mode():net(torch.from_numpy(data))
    for hook in hooks:hook.remove()
    values['flatten']=values['avg'].reshape(1,512).copy();return values

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--compiler',type=Path,default=PROJECT/'compiler/build/triton2tpu-compile')
    parser.add_argument('--modes',nargs='+',choices=['controlled','trained'],default=['controlled','trained'])
    args=parser.parse_args();output=args.output.resolve();compiler=args.compiler.resolve();output.mkdir(parents=True,exist_ok=False)
    for folder in ('include','lib','tools','scripts','test'):shutil.copytree(PROJECT/'compiler'/folder,output/'sources'/folder,ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(PROJECT/'compiler/CMakeLists.txt',output/'sources/CMakeLists.txt')
    shutil.copy2(PROJECT/'compiler/build/CMakeCache.txt',output/'sources/CMakeCache.txt')
    for f in ('uv.lock','pyproject.toml'):shutil.copy2(PROJECT/'01-environment-validation/environments/cmodel'/f,output/'sources'/f)
    report={'status':'running','compiler_sha256':sha(compiler),'compiler_version':subprocess.check_output([str(compiler),'--version'],text=True),
            'versions':{name:importlib.metadata.version(name) for name in ('tpu-mlir','torch','torchvision','numpy')},
            'upstream_commit':'ecc9dd6c32e79517807610c51a9bbfdd66c41029','chip':'cv181x','mode':'BF16',
            'rules':RULES,'conversion':'C++ kernel parsing, passes, graph composition and weight namespaces; Python only orchestration/reference',
            'models':[],'variant_comparisons':[]}
    def save():(output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    (output/'policy.json').write_text(json.dumps(RULES,indent=2)+'\n')
    backend=OfficialBackend();env=os.environ.copy();torch.set_num_threads(4)
    safe=os.environ['LD_LIBRARY_PATH']
    import tpu_mlir
    os.environ['LD_LIBRARY_PATH']=safe
    from utils.mlir_parser import MlirParser,Operation as ParsedOperation
    assets=PROJECT/'04-resnet18-validation/assets';manifest=json.loads((assets/'manifest.json').read_text())
    native_logits={}
    try:
        for mode in args.modes:
            source=PROJECT/('03-ttir-to-cmodel/results/resnet18-connected-verified' if mode=='controlled' else '04-resnet18-validation/results/triton-first')
            net=cpu_model(mode,source,assets);samples=[]
            for sample in ([{'name':'controlled'}] if mode=='controlled' else manifest['samples']):
                name=sample['name']
                if mode=='controlled':
                    data=np.load(source/'inputs.npz')['X'];saved=np.load(source/'reference-all.npz');gpu=np.load(source/'triton-all.npz')
                else:
                    data=np.load(assets/sample['input'])['input'];saved=np.load(PROJECT/'04-resnet18-validation/results/pytorch-fp32'/name/'checkpoints.npz');gpu=np.load(source/name/'all-nodes.npz')
                reference=cpu_outputs(net,data)
                for key in CHECKPOINTS:
                    check(reference[key],saved[key],mode,RULES['top_fp32'])
                    check(gpu[key],reference[key],mode,RULES['top_fp32'])
                samples.append((name,data,reference))
            for variant,names in [('deploy',['logits']),('checkpoints',CHECKPOINTS)]:
                directory=output/(mode+'-'+variant);directory.mkdir()
                # The target cnpy reader expects stored NPZ entries. Preserve every
                # parameter byte while changing only the archive container format.
                arrays=dict(np.load(source/'weights.npz'));np.savez(directory/'weights.npz',**arrays)
                stored=np.load(directory/'weights.npz')
                for key,value in arrays.items():assert stored[key].dtype==value.dtype and stored[key].shape==value.shape and stored[key].tobytes()==value.tobytes()
                item={'name':directory.name,'status':'running','steps':[],'samples':[],
                      'weights_sha256':sha(directory/'weights.npz'),'source_weights_sha256':sha(source/'weights.npz'),
                      'weight_arrays_bitwise_preserved':True,'source_graph_sha256':sha(source/'graph.json')}
                report['models'].append(item);save()
                def run(name,command,logdir=directory):
                    with (logdir/(name+'.log')).open('w') as log:p=subprocess.run(command,cwd=directory,env=env,stdout=log,stderr=subprocess.STDOUT)
                    item['steps'].append({'name':name,'argv':command,'cwd':str(directory),'exit_code':p.returncode});save();p.check_returncode()
                run('native-model',[str(compiler),'--source',str(source),'--finite-values','--outputs='+','.join(names),
                                    '-o',str(directory/'model.top_origin.mlir'),'--report',str(directory/'frontend.json'),
                                    '--dump-kernels',str(directory/'native-kernels')])
                frontend=json.loads((directory/'frontend.json').read_text());assert frontend['real_ttir_kernels']==48 and frontend['explicit_views']==1 and frontend['weights']==42
                item['frontend']=frontend;backend.compile(run)
                for name,data,reference in samples:
                    case=directory/name;case.mkdir();np.savez(case/'inputs.npz',X=data);np.savez_compressed(case/'cpu.npz',**reference)
                    sample_item={'name':name,'input_sha256':hashlib.sha256(data.tobytes()).hexdigest(),'stages':{}};item['samples'].append(sample_item)
                    stages={}
                    for stage in ('top','tpu','cmodel'):
                        command=backend.inference_command(stage);command[command.index('--input')+1]=str(case/'inputs.npz');command[command.index('--output')+1]=str(case/(stage+'-raw.npz'))
                        run(stage,command,case)
                        parsed=MlirParser(str(directory/('model.top.mlir' if stage=='top' else 'model.tpu.mlir')))
                        runtime=[ParsedOperation.outputs(v.owner)[list(v.owner.results).index(v)] for v in parsed.return_op.operands]
                        assert len(runtime)==len(names),(runtime,names)
                        raw=np.load(case/(stage+'-raw.npz'));values={};bindings={};stats={}
                        for logical,physical in zip(names,runtime):
                            actual=raw[physical];expected=reference[logical];shape=list(actual.shape)
                            if stage=='cmodel' and expected.ndim==2:
                                assert actual.shape==expected.shape+(1,1),actual.shape;actual=actual.reshape(expected.shape)
                            stats[logical]=check(actual,expected,mode,RULES['top_fp32' if stage=='top' else 'target_fp32'])
                            values[logical]=actual.copy();bindings[logical]={'runtime_name':physical,'runtime_shape':shape,'logical_shape':list(expected.shape)}
                        np.savez_compressed(case/(stage+'.npz'),**values);stages[stage]=values
                        sample_item['stages'][stage]={'comparisons':stats,'bindings':bindings};save()
                    sample_item['cmodel_vs_tpu']={key:check(stages['cmodel'][key],stages['tpu'][key],mode,RULES['target_vs_tpu']) for key in names}
                    if mode=='trained':
                        old=PROJECT/'04-resnet18-validation/results/cmodel-verified'/('ttir-'+variant)/name/'cmodel.npz'
                        baseline=np.load(old);sample_item['native_vs_python_cmodel']={key:check(stages['cmodel'][key],baseline[key],mode,RULES['native_vs_python_cmodel']) for key in names}
                        assert int(stages['cmodel']['logits'].argmax())==int(reference['logits'].argmax())
                    native_logits[mode,variant,name]=stages['cmodel']['logits']
                    print(f'{mode}/{variant}/{name}: {len(names)} outputs passed native Top/Tpu/CModel comparisons',flush=True);save()
                item.update(status='passed',model_sha256=sha(directory/'model.cvimodel'));save()
            for name,_,_ in samples:
                np.testing.assert_array_equal(native_logits[mode,'deploy',name],native_logits[mode,'checkpoints',name])
                report['variant_comparisons'].append({'mode':mode,'sample':name,'deploy_vs_checkpoints_logits_exact':True})
        report['status']='passed';save()
    except Exception as error:
        report.update(status='failed',error=str(error));save();raise

if __name__=='__main__':main()
