"""相同真实 ResNet18 权重/输入的官方 ONNX 与 TTIR→Top CModel 实验。"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np

from export_onnx import checkpoint_names
from numerics import compare,TRITON_RULE

STAGE = Path(__file__).resolve().parent
PROJECT = STAGE.parent
ADAPTER = PROJECT/'03-ttir-to-cmodel'
POLICY = {'top_vs_fp32':TRITON_RULE,
          'target_vs_fp32':{'min_cosine':0.99,'max_relative_l2':0.05},
          'cmodel_vs_tpu':{'min_cosine':0.999,'max_relative_l2':0.02},
          'route_vs_route':{'min_cosine':0.999,'max_relative_l2':0.02},
          'require_top1':True}


def write_json(file,value):
    file.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')


def metrics(actual,reference):
    a,b = actual.astype(np.float64).ravel(),reference.astype(np.float64).ravel()
    norm_a,norm_b = np.linalg.norm(a),np.linalg.norm(b)
    return {'max_abs_error':float(np.max(np.abs(a-b))),
            'relative_l2_error':float(np.linalg.norm(a-b)/max(norm_b,1e-30)),
            'cosine':float(np.dot(a,b)/max(norm_a*norm_b,1e-30)),
            'exact_equal':bool(np.array_equal(actual,reference))}


def bf16_compare(actual,reference,rule):
    values = metrics(actual,reference)
    assert values['cosine']>=rule['min_cosine'] and values['relative_l2_error']<=rule['max_relative_l2'],values
    return {**values,'rule':rule,'passed':True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=STAGE/'assets')
    parser.add_argument('--reference',type=Path,default=STAGE/'results/pytorch-fp32')
    parser.add_argument('--triton',type=Path,default=STAGE/'results/triton-first')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    assets,reference,triton_source,output = [path.resolve() for path in (args.assets,args.reference,args.triton,args.output)]
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/'policy.json',POLICY)
    sources = output/'sources'
    sources.mkdir()
    for file in STAGE.glob('*.py'):
        shutil.copy2(file,sources/file.name)
    shutil.copy2(ADAPTER/'tpu_backend.py',sources/'tpu_backend.py')
    for name in ('pyproject.toml','uv.lock'):
        shutil.copy2(PROJECT/'01-environment-validation/environments/cmodel'/name,sources/name)
    manifest = json.loads((assets/'manifest.json').read_text())
    original_report = json.loads((reference/'report.json').read_text())
    triton_report = json.loads((triton_source/'report.json').read_text())
    assert triton_report['status']=='passed' and original_report['checkpoint_sha256']==triton_report['checkpoint_sha256']==manifest['checkpoint']['sha256']
    shutil.copy2(assets/'manifest.json',output/'assets-manifest.json')
    # 与原型使用相同的宿主 glibc 优先级；每个官方工具在独立进程执行。
    toolkit = Path(importlib.util.find_spec('tpu_mlir').origin).parent
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = f'/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:{toolkit}/lib:{toolkit}/lib/third_party'
    env['PATH'] = f'{toolkit}/bin:'+env['PATH']
    import tpu_mlir
    os.environ['LD_LIBRARY_PATH'] = env['LD_LIBRARY_PATH']
    bootstrap = ("import os,runpy,sys; safe=os.environ['LD_LIBRARY_PATH']; import tpu_mlir; "
                 "os.environ['LD_LIBRARY_PATH']=safe; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
    sys.path.insert(0,str(ADAPTER))
    from tpu_backend import build_top
    from utils.mlir_parser import MlirParser,Operation as ParsedOperation
    report = {'command':[sys.executable,*sys.argv],'python':sys.version,'platform':platform.platform(),
              'versions':{name:importlib.metadata.version(name) for name in ['tpu-mlir','torch','torchvision','onnx','onnxruntime','onnxsim']},
              'upstream_commit':'ecc9dd6c32e79517807610c51a9bbfdd66c41029',
              'libraries':{name:hashlib.sha256((toolkit/'lib'/name).read_bytes()).hexdigest()
                           for name in ['libcviruntime.so','libcvicmodel.so','libcvikernel.so']},
              'checkpoint_sha256':manifest['checkpoint']['sha256'],'chip':'cv181x','mode':'BF16',
              'policy':POLICY,'status':'running','models':[],'comparisons':[]}

    def save():
        write_json(output/'report.json',report)

    def run(directory,name,command,steps,cwd=None):
        with (directory/(name+'.log')).open('w') as log:
            result = subprocess.run(command,cwd=directory if cwd is None else cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
        steps.append({'name':name,'argv':command,'cwd':str(directory if cwd is None else cwd),'exit_code':result.returncode})
        save()
        result.check_returncode()

    def tool(name,*arguments):
        return [sys.executable,'-c',bootstrap,str(toolkit/'python/tools'/name),*map(str,arguments)]

    def read_outputs(case,stage,ir_path,names):
        parser = MlirParser(str(ir_path))
        runtime = [ParsedOperation.outputs(v.owner)[list(v.owner.results).index(v)] for v in parser.return_op.operands]
        shapes = {name:list(np.load(reference/manifest['samples'][0]['name']/'checkpoints.npz')[name].shape) for name in names}
        values,bindings = {},{}
        with np.load(case/(stage+'-raw.npz')) as raw:
            for logical,physical in zip(names,runtime):
                actual = raw[physical]
                bindings[logical] = {'runtime_name':physical,'runtime_shape':list(actual.shape),'logical_shape':shapes[logical]}
                if stage=='cmodel' and len(shapes[logical])==2:
                    assert list(actual.shape)==shapes[logical]+[1,1],actual.shape
                    actual = actual.reshape(shapes[logical])
                values[logical] = actual.copy()
        np.savez_compressed(case/(stage+'.npz'),**values)
        return values,bindings

    try:
        export_steps = []
        report['export_steps'] = export_steps
        run(output,'export-onnx',[sys.executable,str(STAGE/'export_onnx.py'),'--assets',str(assets),
             '--reference',str(reference),'--output',str(output/'onnx-export')],export_steps)
        frontend_steps = []
        report['ttir_frontend_steps'] = frontend_steps
        run(output,'rebuild-ttir',[str(PROJECT/'.venv/bin/python'),str(STAGE/'rebuild_ttir_graph.py'),
            '--source',str(triton_source),'--output',str(output/'ttir-frontend')],frontend_steps)
        base_graph = json.loads((output/'ttir-frontend/graph.json').read_text())
        opt = str(toolkit/'bin/tpuc-opt')
        for variant,names in [('deploy',['logits']),('checkpoints',checkpoint_names())]:
            for route in ('onnx','ttir'):
                directory = output/(route+'-'+variant)
                directory.mkdir()
                item = {'name':directory.name,'route':route,'variant':variant,'outputs':names,
                        'steps':[],'legalizations':[],'samples':[],'status':'running'}
                report['models'].append(item)
                steps = item['steps']
                if route=='onnx':
                    run(directory,'import-onnx',tool('model_transform.py','--model_name','resnet18',
                        '--model_def',output/'onnx-export'/(variant+'.onnx'),
                        '--input_shapes','[[1,3,224,224]]','--mlir','model.top.mlir','--debug'),steps)
                    input_name = 'input'
                else:
                    graph = {**base_graph,'outputs':names}
                    write_json(directory/'graph.json',graph)
                    weights = dict(np.load(triton_source/'weights.npz'))
                    shutil.copy2(triton_source/'weights.npz',directory/'weights.npz')
                    # MLIRImporter 的权重文件名相对当前目录。
                    os.chdir(directory)
                    text,weight_file = build_top(graph,weights,item)
                    (directory/'model.top_origin.mlir').write_text(text)
                    np.savez(directory/weight_file,**weights)
                    os.chdir(PROJECT)
                    item['ttir_source'] = str(triton_source)
                    item['graph_sha256'] = hashlib.sha256((directory/'graph.json').read_bytes()).hexdigest()
                    item['weights_sha256'] = hashlib.sha256((directory/'weights.npz').read_bytes()).hexdigest()
                    run(directory,'top-opt',[opt,'model.top_origin.mlir','--struct-optimize','--shape-infer','--canonicalize',
                                             '--extra-optimize','-o','model.top.mlir'],steps)
                    input_name = 'X'
                run(directory,'lowering',[opt,'model.top.mlir','--processor-assign=chip=cv181x mode=BF16','--processor-top-optimize',
                    '--convert-top-to-tpu=weightFileName=model.bf16.weights.npz asymmetric=false','--canonicalize','--weight-fold',
                    '-o','model.tpu.mlir'],steps)
                run(directory,'backend',[opt,'model.tpu.mlir','--mlir-disable-threading','--strip-io-quant','--processor-tpu-optimize',
                    '--dev-parallel','--weight-reorder','--subnet-divide=dynamic=false','--op-reorder','--topo-sort','--layer-group=opt=2',
                    '--core-parallel','--after-layergroup-weight-reorder','--address-assign','-o','model.final.mlir'],steps)
                run(directory,'codegen',[opt,'model.final.mlir','--codegen=model_file=model.cvimodel model_version=latest','-o','/dev/null'],steps)
                item['model_sha256'] = hashlib.sha256((directory/'model.cvimodel').read_bytes()).hexdigest()
                item['model_bytes'] = (directory/'model.cvimodel').stat().st_size
                for sample in manifest['samples']:
                    case = directory/sample['name']
                    case.mkdir()
                    x = np.load(assets/sample['input'])['input']
                    assert hashlib.sha256(x.tobytes()).hexdigest()==sample['tensor_sha256']
                    np.savez(case/'inputs.npz',**{input_name:x})
                    original = np.load(reference/sample['name']/'checkpoints.npz')
                    inferred,bindings = {},{}
                    sample_item = {'name':sample['name'],'input_tensor_sha256':sample['tensor_sha256'],'steps':[],
                                   'top_vs_fp32':{},'target_vs_fp32':{},'cmodel_vs_tpu':{}}
                    item['samples'].append(sample_item)
                    for stage,model,ir in [('top','model.top.mlir','model.top.mlir'),
                                          ('tpu','model.tpu.mlir','model.tpu.mlir'),
                                          ('cmodel','model.cvimodel','model.tpu.mlir')]:
                        run(case,stage,tool('model_runner.py','--input',case/'inputs.npz','--model',directory/model,
                                           '--output',case/(stage+'-raw.npz')),sample_item['steps'],cwd=directory)
                        inferred[stage],bindings[stage] = read_outputs(case,stage,directory/ir,names)
                    write_json(case/'output-bindings.json',bindings)
                    for name in names:
                        sample_item['top_vs_fp32'][name] = compare(inferred['top'][name],original[name],POLICY['top_vs_fp32'])
                        sample_item['target_vs_fp32'][name] = bf16_compare(inferred['cmodel'][name],original[name],POLICY['target_vs_fp32'])
                        sample_item['cmodel_vs_tpu'][name] = bf16_compare(inferred['cmodel'][name],inferred['tpu'][name],POLICY['cmodel_vs_tpu'])
                    top5 = np.argsort(inferred['cmodel']['logits'][0])[-5:][::-1]
                    expected = np.argsort(original['logits'][0])[-5:][::-1]
                    sample_item.update(top5=top5.tolist(),top1_matches_fp32=bool(top5[0]==expected[0]),
                                       top5_overlap=len(set(top5)&set(expected)),status='passed')
                    assert sample_item['top1_matches_fp32']
                    write_json(case/'report.json',sample_item)
                    save()
                    print(directory.name+'/'+sample['name']+': Top semantic / BF16 / CModel checks passed',flush=True)
                item['status'] = 'passed'
                write_json(directory/'report.json',item)
                save()
        for variant,names in [('deploy',['logits']),('checkpoints',checkpoint_names())]:
            for sample in manifest['samples']:
                a = np.load(output/('onnx-'+variant)/sample['name']/'cmodel.npz')
                b = np.load(output/('ttir-'+variant)/sample['name']/'cmodel.npz')
                checks = {name:bf16_compare(b[name],a[name],POLICY['route_vs_route']) for name in names}
                report['comparisons'].append({'variant':variant,'sample':sample['name'],'ttir_vs_onnx':checks})
        report['deployment_debug'] = []
        for route in ('onnx','ttir'):
            for sample in manifest['samples']:
                a = np.load(output/(route+'-deploy')/sample['name']/'cmodel.npz')['logits']
                b = np.load(output/(route+'-checkpoints')/sample['name']/'cmodel.npz')['logits']
                report['deployment_debug'].append({'route':route,'sample':sample['name'],
                    **bf16_compare(b,a,POLICY['route_vs_route'])})
        report['status'] = 'passed'
        lines = ['# 官方 ONNX 与 TTIR 编译器 CModel 对比','',
                 '- [完整比较报告](report.json)','- [预先规定的验证规则](policy.json)',
                 '- [ONNX 导出与 ONNX Runtime 验证](onnx-export/report.json)','',
                 '| 模型 | Top | Tpu | 最终 IR | cvimodel | 报告 |','| --- | --- | --- | --- | --- | --- |']
        for item in report['models']:
            name=item['name']
            files=[('Top','model.top.mlir'),('Tpu','model.tpu.mlir'),('final','model.final.mlir'),('CVI','model.cvimodel'),('report','report.json')]
            lines.append('| '+name+' | '+' | '.join(f'[{label}]({name}/{file})' for label,file in files)+' |')
        (output/'INDEX.md').write_text('\n'.join(lines)+'\n')
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        save()


if __name__=='__main__':
    main()
