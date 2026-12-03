"""ResNet18 池化、Flatten、FC 的逐算子与完整分类头 CModel 验证。"""
import argparse
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
import triton

from adapter import Unsupported
from head_adapter import analyze_pool, analyze_linear, flatten_node
from head_kernels import maxpool, global_avgpool, linear
from run import write_json
from run_conv import numpy_conv

PROJECT = Path(__file__).resolve().parents[1]


def pool_contract(kind, shape, block=64):
    _,c,h,w = shape
    k,s,p = ([3,3],[2,2],[1]*4) if kind == 'max' else ([h,w],[1,1],[0]*4)
    ho,wo = (h+2*p[0]-k[0])//s[0]+1,(w+2*p[1]-k[1])//s[1]+1
    spec = dict(C=c,HI=h,WI=w,BLOCK=block)
    if kind == 'max':
        spec.update(HO=ho,WO=wo,BAD_PADDING=False,BAD_STRIDE=False)
    else:
        spec.update(BAD_DIVISOR=False,BAD_CHANNEL=False)
    out = [1,c,ho,wo]
    return dict(input_shape=shape,output_shape=out,kernel_shape=k,strides=s,pads=p,
                grid=[triton.cdiv(int(np.prod(out)),block)],block=block,layout='NCHW',
                aliasing='disjoint',signature=['*fp32']*2,specialization=spec,
                arguments=[{'name':'X','role':'input','shape':shape},
                           {'name':'Z','role':'output','shape':out}],
                enable_fp_fusion=False, numeric_scope='finite controlled BF16-exact data')


def linear_contract(k,n,block=64):
    shapes = [[1,k],[n,k],[n],[1,n]]
    return dict(input_shape=shapes[0],weight_shape=shapes[1],output_shape=shapes[3],
                layout='contiguous',weight_layout='OI',aliasing='disjoint',
                signature=['*fp32']*4,grid=[triton.cdiv(n,block)],block=block,
                arguments=[{'name':name,'role':role,'shape':shape} for name,role,shape in
                           zip(['X','W','B','Z'],['input','constant_weight','constant_bias','output'],shapes)],
                specialization=dict(K=k,N=n,BLOCK=block,BAD_TRANSPOSE=False,BAD_BIAS=False,STEP=1),
                enable_fp_fusion=False,numeric_scope='small integer input/bias, sparse +/-1 weight')


def pool_data(kind, shape):
    indices = np.arange(np.prod(shape)).reshape(shape)
    if kind == 'max':
        # 所有窗口均为负数，边缘的错误 zero-padding 会直接改变最大值。
        return (-1-(indices*5+indices//shape[-1])%17).astype(np.float32)
    _,c,h,w = shape
    spatial = np.arange(h*w).reshape(h,w).astype(np.float32)-(h*w-1)/2
    # 非常量窗口、零和空间扰动；每通道的均值为不同的可精确表示整数。
    return np.broadcast_to((np.arange(c)%7-3).reshape(1,c,1,1)+spatial,shape).astype(np.float32).copy()


def linear_weights(k,n):
    weight = np.zeros((n,k),dtype=np.float32)
    for oc in range(n):
        for j in range(min(k,5)):
            weight[oc,(oc*3+j*7)%k] = 1 if (oc+j)%2 == 0 else -1
    bias = ((np.arange(n)%4)*2-3).astype(np.float32)
    return weight,bias


def numpy_pool(x,node):
    kh,kw = node['kernel_shape']
    sh,sw = node['strides']
    pt,pl,pb,pr = node['pads']
    _,c,ho,wo = node['shape']
    padded = np.pad(x,((0,0),(0,0),(pt,pb),(pl,pr)),
                    constant_values=-np.inf if node['op'] == 'MaxPool' else 0)
    windows = [padded[:,:,h:h+ho*sh:sh,w:w+wo*sw:sw] for h in range(kh) for w in range(kw)]
    if node['op'] == 'MaxPool':
        return np.maximum.reduce(windows)
    return np.add.reduce(windows,dtype=np.float32)/np.float32(kh*kw)


def evaluate_graph(graph,x,weights):
    values = {'X':x,**weights}
    for node in graph['nodes']:
        op,name = node['op'],node['name']
        if op in ('input','weight'):
            continue
        args = [values[key] for key in node['inputs']]
        if op in ('MaxPool','AvgPool'):
            values[name] = numpy_pool(args[0],node)
        elif op == 'Reshape':
            values[name] = args[0].reshape(node['shape'])
        elif op == 'MatMul':
            right = args[1].T if node['right_transpose'] else args[1]
            values[name] = args[0]@right+args[2]
        elif op == 'Conv':
            values[name] = numpy_conv(*args,node['strides'],node['pads'])
        elif op == 'Add':
            values[name] = args[0]+args[1]
        elif op == 'Relu':
            values[name] = np.maximum(args[0],0)
        else:
            raise Unsupported('分类头恢复图未知操作：'+op)
    return {name:values[name] for name in graph['outputs']}


def export_kernel(directory,kind,interface,arrays,gpu_input=None):
    directory.mkdir()
    function = {'max':maxpool,'avg':global_avgpool,'fc':linear}[kind]
    gpu = [gpu_input if i == 0 and gpu_input is not None else torch.from_numpy(a).cuda()
           for i,a in enumerate(arrays)]
    gpu.append(torch.empty(interface['output_shape'],device='cuda',dtype=torch.float32))
    compiled = function[tuple(interface['grid'])](*gpu,**interface['specialization'],enable_fp_fusion=False)
    torch.cuda.synchronize()
    actual = gpu[-1].cpu().numpy()
    ttir = directory/'kernel.ttir'
    ttir.write_text(compiled.asm['ttir'])
    write_json(directory/'contract.json',interface)
    node = analyze_linear(ttir,interface) if kind == 'fc' else analyze_pool(ttir,interface)
    write_json(directory/'analysis.json',node)
    if kind == 'fc':
        reference = arrays[0]@arrays[1].T+arrays[2]
        independent = F.linear(*[torch.from_numpy(a) for a in arrays]).numpy()
    else:
        reference = numpy_pool(arrays[0],node)
        independent = (F.max_pool2d(torch.from_numpy(arrays[0]),3,2,1) if kind == 'max'
                       else F.adaptive_avg_pool2d(torch.from_numpy(arrays[0]),1)).numpy()
    np.testing.assert_array_equal(actual,reference)
    np.testing.assert_array_equal(independent,reference)
    for name,value in [('triton-output',actual),('reference',reference),('torch-reference',independent)]:
        np.savez(directory/(name+'.npz'),output=value)
    node['proof']['ttir_sha256'] = hashlib.sha256(ttir.read_bytes()).hexdigest()
    return node,reference,gpu[-1]


def target(case,graph,x,weights,reference,gpu_outputs,item):
    write_json(case/'graph.json',graph)
    np.savez(case/'inputs.npz',X=x)
    np.savez(case/'weights.npz',**weights)
    np.savez(case/'reference.npz',**reference)
    np.savez(case/'triton-outputs.npz',**gpu_outputs)
    restored = evaluate_graph(graph,x,weights)
    for name in graph['outputs']:
        np.testing.assert_array_equal(restored[name],reference[name])
        np.testing.assert_array_equal(gpu_outputs[name],reference[name])
    np.savez(case/'restored-outputs.npz',**restored)
    command = ['bash',str(PROJECT/'01-environment-validation/scripts/cmodel.sh'),
               'python',str(PROJECT/'03-ttir-to-cmodel/tpu_backend.py'),'--case',str(case)]
    with (case/'target.log').open('w') as log:
        result = subprocess.run(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    item.update(target_command=command,target_exit_code=result.returncode)
    result.check_returncode()
    actual = np.load(case/'actual-outputs.npz')
    for name in graph['outputs']:
        np.testing.assert_array_equal(actual[name],gpu_outputs[name])
    item.update(status='passed',outputs=graph['outputs'],max_abs_error=0.0,
                gpu_restored_top_tpu_cmodel_exact_equal=True)


def run_case(case,kind,shape,item):
    x = pool_data('avg' if kind in ('avg','head','flatten') else 'max',shape) if kind != 'fc' else (
        (np.arange(np.prod(shape))%7-3).astype(np.float32).reshape(shape))
    graph = {'nodes':[{'name':'X','op':'input','shape':list(x.shape)}]}
    weights,reference,gpu_outputs = {},{},{}
    if kind in ('max','avg','head'):
        pool_kind = 'avg' if kind == 'head' else kind
        node,y,feature_gpu = export_kernel(case/'pool',pool_kind,pool_contract(pool_kind,shape),[x])
        gpu = feature_gpu.cpu().numpy()
        name = 'avg' if kind == 'head' else 'output'
        graph['nodes'].append({**node,'name':name,'inputs':['X']})
        reference[name],gpu_outputs[name] = y,gpu
    if kind in ('flatten','head'):
        source,source_shape = ('avg',list(y.shape)) if kind == 'head' else ('X',shape)
        name = 'flatten' if kind == 'head' else 'output'
        node = flatten_node(name,source,source_shape,'NCHW-contiguous')
        graph['nodes'].append(node)
        y = (y if kind == 'head' else x).reshape(node['shape'])
        # 真正的 GPU view，无单独 launch；不伪造 Flatten TTIR。
        feature_gpu = (feature_gpu if kind == 'head' else torch.from_numpy(x).cuda()).flatten(1)
        gpu = feature_gpu.cpu().numpy()
        np.testing.assert_array_equal(y,gpu)
        reference[name],gpu_outputs[name] = y,gpu
        write_json(case/'view.json',node)
    if kind in ('fc','head'):
        if kind == 'fc':
            y = x
        k,n = y.shape[1],1000 if kind == 'head' or y.shape[1] == 512 else 5
        weight,bias = linear_weights(k,n)
        weights.update(W=weight,B=bias)
        graph['nodes'] += [{'name':name,'op':'weight','shape':list(value.shape)} for name,value in weights.items()]
        node,output,output_gpu = export_kernel(case/'fc','fc',linear_contract(k,n),[y,weight,bias],
                                               gpu_input=feature_gpu if kind == 'head' else None)
        gpu = output_gpu.cpu().numpy()
        name = 'logits' if kind == 'head' else 'output'
        graph['nodes'].append({**node,'name':name,'inputs':['flatten' if kind == 'head' else 'X','W','B']})
        reference[name],gpu_outputs[name] = output,gpu
    graph.update(outputs=list(reference),result=name,shape=graph['nodes'][-1]['shape'],
                 numeric_scope='controlled BF16-exact finite data; strict equality at every stage')
    target(case,graph,x,weights,reference,gpu_outputs,item)


def semantic_checks(output):
    output.mkdir()
    report = []
    tests = [('max-zero-padding','max',{'BAD_PADDING':True},'padding other'),
             ('max-wrong-stride','max',{'BAD_STRIDE':True},'padding other'),
             ('max-incomplete-grid','max',{},'未完整覆盖'),
             ('avg-wrong-divisor','avg',{'BAD_DIVISOR':True},'除数'),
             ('avg-wrong-channel','avg',{'BAD_CHANNEL':True},'padding other'),
             ('fc-wrong-transpose','fc',{'BAD_TRANSPOSE':True},'不符合 NCHW/OIHW'),
             ('fc-wrong-bias','fc',{'BAD_BIAS':True},'bias 未按 Cout'),
             ('fc-wrong-step','fc',{'STEP':2},'step1')]
    for name,kind,changes,diagnosis in tests:
        case = output/name
        case.mkdir()
        if kind == 'fc':
            interface = linear_contract(16,5)
            arrays = [np.zeros((1,16),np.float32),*linear_weights(16,5)]
        else:
            interface = pool_contract(kind,[1,3,7,9] if kind == 'max' else [1,3,7,7])
            if name == 'max-incomplete-grid':
                interface = pool_contract(kind,[1,5,7,9])
                interface['grid'] = [1]
            arrays = [pool_data(kind,interface['input_shape'])]
        interface['specialization'].update(changes)
        gpu = [torch.from_numpy(a).cuda() for a in arrays]+[
            torch.empty(interface['output_shape'],device='cuda',dtype=torch.float32)]
        function = {'max':maxpool,'avg':global_avgpool,'fc':linear}[kind]
        compiled = function.warmup(*gpu,**interface['specialization'],grid=tuple(interface['grid']),enable_fp_fusion=False)
        ttir = case/'kernel.ttir'
        ttir.write_text(compiled.asm['ttir'])
        write_json(case/'contract.json',interface)
        try:
            (analyze_linear if kind == 'fc' else analyze_pool)(ttir,interface)
        except Unsupported as error:
            assert diagnosis in str(error),str(error)
            (case/'diagnosis.txt').write_text(str(error)+'\n')
            report.append({'name':name,'rejected':True,'diagnosis':str(error)})
        else:
            raise AssertionError(name+' should be rejected')
    try:
        flatten_node('bad','X',[1,3,7,7],'NHWC-contiguous')
    except Unsupported as error:
        report.append({'name':'flatten-wrong-layout','rejected':True,'diagnosis':str(error)})
    else:
        raise AssertionError('non-NCHW Flatten should be rejected')
    write_json(output/'report.json',{'status':'passed','cases':report,
                                     'export':'real TTIR warmup; invalid kernels not launched; Flatten is host metadata'})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    sources = output/'sources'
    sources.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copy2(path,sources/path.name)
    for prefix,path in [('gpu',PROJECT),('cmodel',PROJECT/'01-environment-validation/environments/cmodel')]:
        shutil.copy2(path/'uv.lock',sources/(prefix+'-uv.lock'))
    report = {'command':[sys.executable,*sys.argv],'python':sys.version,'platform':platform.platform(),
              'torch':torch.__version__,'torch_git':torch.version.git_version,'triton':triton.__version__,
              'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'status':'running','cases':[]}
    cases = [('max-small','max',[1,3,7,9]),('max-real','max',[1,64,112,112]),
             ('avg-small','avg',[1,3,3,3]),('avg-real','avg',[1,512,7,7]),
             ('flatten-small','flatten',[1,3,2,5]),('flatten-real','flatten',[1,512,1,1]),
             ('fc-small','fc',[1,16]),('fc-real','fc',[1,512]),
             ('head-real','head',[1,512,7,7])]
    try:
        report['semantic_checks'] = semantic_checks(output/'semantics')
        for name,kind,shape in cases:
            case = output/name
            case.mkdir()
            item = {'name':name,'kind':kind,'input_shape':shape,'status':'running'}
            report['cases'].append(item)
            run_case(case,kind,shape,item)
            write_json(case/'report.json',item)
            write_json(output/'report.json',report)
            print(name+': GPU / restored / Top / Tpu / CModel exact',flush=True)
        report['status'] = 'passed'
        lines = ['# 池化与分类头验证','', '| 案例 | 图 | Top | Tpu | 最终 IR | 模型 | 目标报告 |',
                 '| --- | --- | --- | --- | --- | --- | --- |']
        for item in report['cases']:
            name = item['name']
            files = [('graph','graph.json'),('Top','kernel.top_origin.mlir'),('Tpu','kernel.tpu.mlir'),
                     ('final','kernel.final.mlir'),('CVI','kernel.cvimodel'),('report','target-report.json')]
            lines.append('| '+name+' | '+' | '.join(f'[{label}]({name}/{file})' for label,file in files)+' |')
        (output/'INDEX.md').write_text('\n'.join(lines)+'\n')
    except Exception as error:
        report.update(status='failed',error=str(error))
        if report['cases'] and report['cases'][-1]['status'] == 'running':
            report['cases'][-1].update(status='failed',error=str(error))
        raise
    finally:
        write_json(output/'report.json',report)


if __name__ == '__main__':
    main()
