"""两个真实 Triton Conv 与逐元素 Kernel → 一个残差模型 → 一个 cvimodel。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
import triton

from adapter import analyze
from conv_adapter import analyze_conv
from kernels import pointwise
from residual_kernels import conv3x3
from run import contract, write_json

PROJECT = Path(__file__).resolve().parents[1]
LAYERS = [('conv1', 'conv', ['X', 'w1']),
          ('relu1', 'relu', ['conv1']),
          ('conv2', 'conv', ['relu1', 'w2']),
          ('add', 'add', ['conv2', 'X']),
          ('output', 'relu', ['add'])]


def write_index(output, report):
    lines = ['# 简化残差块产物索引', '',
             '每种形状使用一个完整模型，输出 conv1、relu1、conv2、add、output 五个检查点。', '',
             '| 案例 | 模型图 | 原始 Top | Tpu IR | 最终 IR | cvimodel | 分层报告 |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for case in report['cases']:
        name = case['name']
        files = [('graph','graph.json'),('Top','kernel.top_origin.mlir'),('Tpu','kernel.tpu.mlir'),
                 ('final','kernel.final.mlir'),('model','kernel.cvimodel'),('report','target-report.json')]
        lines.append('| '+name+' | '+' | '.join(f'[{label}]({name}/{file})' for label,file in files)+' |')
    for case in report['cases']:
        name = case['name']
        lines += ['', '## '+name, '']
        for layer,_,_ in LAYERS:
            lines.append(f'- {layer}: [TTIR]({name}/{layer}/kernel.ttir)、[契约]({name}/{layer}/contract.json)、[语义分析]({name}/{layer}/analysis.json)')
        for label,file in [('输入','inputs.npz'),('权重','weights.npz'),('NumPy 参考','reference.npz'),
                           ('PyTorch CPU 参考','torch-reference.npz'),('Triton GPU 输出','triton-outputs.npz'),
                           ('恢复图输出','restored-outputs.npz'),('CModel 实际输出','actual-outputs.npz'),('CModel 日志','cmodel.log')]:
            lines.append(f'- [{label}]({name}/{file})')
    (output/'INDEX.md').write_text('\n'.join(lines)+'\n')


def fixed_weights():
    first = np.zeros((2, 2, 3, 3), dtype=np.float32)
    second = np.zeros_like(first)
    for tensor, entries in [(first, [(0,0,0,1,1),(0,1,1,2,-1),(0,0,2,0,1),
                                     (1,1,0,2,-1),(1,0,1,0,1),(1,1,2,1,1)]),
                            (second, [(0,1,0,0,1),(0,0,1,2,1),(0,1,2,1,-1),
                                      (1,0,0,1,1),(1,1,1,0,-1),(1,0,2,2,1)])]:
        for oc, ic, kh, kw, value in entries:
            tensor[oc, ic, kh, kw] = value
    return {'w1': first, 'w2': second}


def numpy_conv(x, weight):
    _, channels, height, width = x.shape
    padded = np.pad(x, ((0,0),(0,0),(1,1),(1,1)))
    result = np.zeros_like(x)
    for oc in range(channels):
        for ic in range(channels):
            for kh in range(3):
                for kw in range(3):
                    result[:,oc] += padded[:,ic,kh:kh+height,kw:kw+width]*weight[oc,ic,kh,kw]
    return result


def references(x, weights):
    a = numpy_conv(x, weights['w1'])
    b = np.maximum(a, 0)
    c = numpy_conv(b, weights['w2'])
    d = c+x
    return {'conv1': a, 'relu1': b, 'conv2': c, 'add': d, 'output': np.maximum(d,0)}


def torch_references(x, weights):
    a = F.conv2d(torch.from_numpy(x), torch.from_numpy(weights['w1']), padding=1)
    b = torch.relu(a)
    c = F.conv2d(b, torch.from_numpy(weights['w2']), padding=1)
    d = c+torch.from_numpy(x)
    return {name: value.numpy() for name,value in
            [('conv1',a),('relu1',b),('conv2',c),('add',d),('output',torch.relu(d))]}


def conv_contract(shape, grid, block):
    channels = shape[1]
    return {'input_shape': shape, 'output_shape': shape, 'bias': False, 'dilations': [1,1],
            'weight_shape': [channels,channels,3,3],
            'layout': 'NCHW', 'weight_layout': 'OIHW', 'strides': [1,1],
            'pads': [1,1,1,1], 'group': 1, 'grid': list(grid), 'block': block,
            'aliasing': 'disjoint', 'signature': ['*fp32','*fp32','*fp32'],
            'arguments': [{'name':'X','role':'input','shape':shape},
                          {'name':'W','role':'constant_weight','shape':[channels,channels,3,3]},
                          {'name':'Z','role':'output','shape':shape}],
            'specialization': {'C':channels,'H':shape[2],'WIDTH':shape[3],
                               'BLOCK':block,'BAD_WEIGHT':False},
            'weights': 'fixed immutable model constants', 'enable_fp_fusion': False}


def evaluate_graph(graph, x, weights):
    values = {'X': x, **weights}
    for node in graph['nodes']:
        if node['op'] in ('input','weight'):
            continue
        args = [values[name] for name in node['inputs']]
        values[node['name']] = {'Conv': numpy_conv, 'Add': np.add,
                               'Relu': lambda v: np.maximum(v,0)}[node['op']](*args)
    return {name: values[name] for name in graph['outputs']}


def run_case(case, size, report):
    shape, block = [1,2,size,size], 64
    n = int(np.prod(shape))
    x = (((np.arange(n)*7+3)%13)-6).astype(np.float32).reshape(shape)
    weights = fixed_weights()
    reference = references(x, weights)
    torch_reference = torch_references(x, weights)
    for name in reference:
        np.testing.assert_array_equal(torch_reference[name], reference[name])
    np.savez(case/'inputs.npz', X=x)
    np.savez(case/'weights.npz', **weights)
    np.savez(case/'reference.npz', **reference)
    np.savez(case/'torch-reference.npz', **torch_reference)
    graph = {'shape': shape, 'result': 'output', 'outputs': list(reference),
             'nodes': [{'name':'X','op':'input','shape':shape},
                       *[{'name':name,'op':'weight','shape':list(value.shape)} for name,value in weights.items()]],
             'topology': LAYERS,
             'numeric_scope': 'controlled integer input and sparse +/-1 weights; every intermediate is BF16-exact'}
    gpu = {name: torch.from_numpy(value).cuda() for name,value in {'X':x, **weights}.items()}
    gpu_outputs = {}
    report.update({'shape':shape, 'layers':[], 'checkpoints':list(reference)})
    for name, kind, inputs in LAYERS:
        layer = case/name
        layer.mkdir()
        output = torch.empty(tuple(shape), device='cuda', dtype=torch.float32)
        grid = (triton.cdiv(n,block),)
        if kind == 'conv':
            compiled = conv3x3[grid](gpu[inputs[0]],gpu[inputs[1]],output,2,size,size,block,
                                    enable_fp_fusion=False)
            interface = conv_contract(shape,grid,block)
            interface['bindings'] = {'X':inputs[0], 'W':inputs[1], 'Z':name}
        else:
            y = gpu[inputs[1]] if kind == 'add' else torch.empty_like(output)
            compiled = pointwise[grid](gpu[inputs[0]],y,output,n,block,0 if kind == 'add' else 3)
            interface = contract(n,grid)
            interface['block'] = block
            interface['logical_shape'] = shape
            interface['specialization'] = {'N':n,'BLOCK':block,'OP':0 if kind == 'add' else 3}
            interface['bindings'] = {'X':inputs[0], 'Y':inputs[1] if kind == 'add' else '_unused', 'Z':name}
        torch.cuda.synchronize()
        ttir = layer/'kernel.ttir'
        ttir.write_text(compiled.asm['ttir'])
        write_json(layer/'contract.json',interface)
        actual = output.cpu().numpy()
        np.testing.assert_array_equal(actual,reference[name])
        gpu[name] = output
        gpu_outputs[name] = actual
        if kind == 'conv':
            analysis = analyze_conv(ttir,interface)
            graph['nodes'].append({**analysis,'name':name,'inputs':inputs})
        else:
            analysis = analyze(ttir,interface)
            bindings = {key:value for key,value in interface['bindings'].items() if key != 'Z'}
            for node in analysis['nodes']:
                if node['op'] == 'input':
                    continue
                global_name = name if node['name'] == analysis['result'] else name+'_'+node['name']
                graph['nodes'].append({**node,'name':global_name,'shape':shape,
                                       'inputs':[bindings[v] for v in node['inputs']]})
                bindings[node['name']] = global_name
        write_json(layer/'analysis.json',analysis)
        report['layers'].append({'name':name,'gpu_exact_equal':True,'ssa_conversion':'passed',
                                 'ttir_sha256':hashlib.sha256(ttir.read_bytes()).hexdigest()})
    np.savez(case/'triton-outputs.npz',**gpu_outputs)
    restored = evaluate_graph(graph,x,weights)
    for name in reference:
        np.testing.assert_array_equal(restored[name],reference[name])
    np.savez(case/'restored-outputs.npz',**restored)
    write_json(case/'graph.json',graph)
    command = ['bash',str(PROJECT/'01-environment-validation/scripts/cmodel.sh'),
               'python',str(PROJECT/'03-ttir-to-cmodel/tpu_backend.py'),'--case',str(case)]
    with (case/'target.log').open('w') as log:
        completed = subprocess.run(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    report.update({'target_command':command,'target_exit_code':completed.returncode})
    completed.check_returncode()
    comparisons = {}
    with np.load(case/'actual-outputs.npz') as actual:
        for name in reference:
            np.testing.assert_array_equal(actual[name],reference[name])
            np.testing.assert_array_equal(actual[name],gpu_outputs[name])
            comparisons[name] = {'exact_equal':True,'max_abs_error':float(np.max(np.abs(actual[name]-reference[name])))}
    report.update({'comparisons':comparisons,'status':'passed'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--sizes',type=int,nargs='+',default=[8,7])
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
              'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),
              'model':'Conv3x3 → ReLU → Conv3x3 → Add(input) → ReLU',
              'outputs':'one whole-model cvimodel per shape, with five observable checkpoints',
              'status':'running','cases':[]}
    try:
        for size in args.sizes:
            case = output/f'residual-{size}x{size}'
            case.mkdir()
            item = {'name':case.name,'status':'running'}
            report['cases'].append(item)
            run_case(case,size,item)
            write_json(case/'report.json',item)
            write_json(output/'report.json',report)
            print(case.name+': all five checkpoints match on GPU/Top/Tpu/CModel',flush=True)
        report['status'] = 'passed'
        write_index(output,report)
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error)
        raise
    finally:
        write_json(output/'report.json',report)


if __name__ == '__main__':
    main()
