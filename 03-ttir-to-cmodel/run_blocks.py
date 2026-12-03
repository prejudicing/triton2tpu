"""真实 Triton stem 和 stride2 投影 BasicBlock → 单个 cvimodel。"""
import argparse
import copy
import hashlib
from pathlib import Path
import platform
import shutil
import sys

import numpy as np
import torch
import torch.nn.functional as F
import triton

from adapter import analyze
from conv_adapter import analyze_conv
from conv_kernels import conv2d_loop
from head_adapter import analyze_pool
from head_kernels import maxpool
from kernels import pointwise
from run import contract,write_json
from run_conv import conv_contract,data,numpy_conv
from run_head import pool_contract,target,evaluate_graph

PROJECT = Path(__file__).resolve().parents[1]


def layers(stem,co):
    if stem:
        return [('conv','conv',['X'],(co,7,2,3)),
                ('relu','relu',['conv'],()),('output','pool',['relu'],())]
    return [('conv1','conv',['X'],(co,3,2,1)),
            ('relu1','relu',['conv1'],()),('conv2','conv',['relu1'],(co,3,1,1)),
            ('skip','conv',['X'],(co,1,2,0)),
            ('add','add',['conv2','skip'],()),('output','relu',['add'],())]


def run_case(case,stem,shape,co,item):
    indices = np.arange(np.prod(shape))
    x = ((indices*5+indices//shape[-1])%7-3).astype(np.float32).reshape(shape)
    graph = {'nodes':[{'name':'X','op':'input','shape':shape}]}
    refs,gpu,cpu = {'X':x},{'X':torch.from_numpy(x).cuda()},{'X':torch.from_numpy(x)}
    weights,observed,gpu_outputs = {},{},{}
    for name,kind,inputs,params in layers(stem,co):
        layer = case/name
        layer.mkdir()
        source = refs[inputs[0]]
        if kind == 'conv':
            out_channels,kernel,stride,pad = params
            interface = conv_contract(source.shape[1],out_channels,*source.shape[2:],kernel,stride,pad)
            _,weight,bias = data(interface)
            w_name,b_name = name+'_W',name+'_B'
            inputs = inputs+[w_name,b_name]
            weights.update({w_name:weight,b_name:bias})
            gpu.update({w_name:torch.from_numpy(weight).cuda(),b_name:torch.from_numpy(bias).cuda()})
            graph['nodes'] += [{'name':key,'op':'weight','shape':list(value.shape)}
                               for key,value in [(w_name,weight),(b_name,bias)]]
            reference = numpy_conv(source,weight,bias,interface['strides'],interface['pads'])
            independent = F.conv2d(cpu[inputs[0]],torch.from_numpy(weight),torch.from_numpy(bias),
                                    stride=stride,padding=pad)
            output = torch.empty(interface['output_shape'],device='cuda',dtype=torch.float32)
            compiled = conv2d_loop[tuple(interface['grid'])](*[gpu[key] for key in inputs],output,
                         **interface['specialization'],enable_fp_fusion=False)
        elif kind == 'pool':
            interface = pool_contract('max',list(source.shape))
            reference = F.max_pool2d(torch.from_numpy(source),3,2,1).numpy()
            independent = F.max_pool2d(cpu[inputs[0]],3,2,1)
            output = torch.empty(interface['output_shape'],device='cuda',dtype=torch.float32)
            compiled = maxpool[tuple(interface['grid'])](gpu[inputs[0]],output,
                         **interface['specialization'],enable_fp_fusion=False)
        else:
            n,block = source.size,64
            grid = (triton.cdiv(n,block),)
            interface = contract(n,grid)
            interface.update(block=block,logical_shape=list(source.shape),
                             specialization=dict(N=n,BLOCK=block,OP=0 if kind == 'add' else 3))
            reference = source+refs[inputs[1]] if kind == 'add' else np.maximum(source,0)
            independent = cpu[inputs[0]]+cpu[inputs[1]] if kind == 'add' else torch.relu(cpu[inputs[0]])
            output = torch.empty(source.shape,device='cuda',dtype=torch.float32)
            other = gpu[inputs[1]] if kind == 'add' else torch.empty_like(output)
            compiled = pointwise[grid](gpu[inputs[0]],other,output,**interface['specialization'],enable_fp_fusion=False)
        torch.cuda.synchronize()
        actual = output.cpu().numpy()
        np.testing.assert_array_equal(actual,reference)
        np.testing.assert_array_equal(independent.numpy(),reference)
        interface['bindings'] = {'inputs':inputs,'output':name}
        ttir = layer/'kernel.ttir'
        ttir.write_text(compiled.asm['ttir'])
        write_json(layer/'contract.json',interface)
        if kind in ('conv','pool'):
            analysis = (analyze_conv if kind == 'conv' else analyze_pool)(ttir,interface)
            graph['nodes'].append({**analysis,'name':name,'inputs':inputs})
        else:
            analysis = analyze(ttir,interface)
            bindings = {'X':inputs[0],'Y':inputs[1] if kind == 'add' else '_unused'}
            for node in analysis['nodes']:
                if node['op'] == 'input':
                    continue
                mapped = name if node['name'] == analysis['result'] else name+'_'+node['name']
                graph['nodes'].append({**node,'name':mapped,'shape':list(source.shape),
                                       'inputs':[bindings[key] for key in node['inputs']]})
                bindings[node['name']] = mapped
        write_json(layer/'analysis.json',analysis)
        refs[name],gpu[name],cpu[name] = reference,output,independent
        observed[name],gpu_outputs[name] = reference,actual
        item.setdefault('layers',[]).append({'name':name,'shape':list(reference.shape),
                                            'ttir_sha256':hashlib.sha256(ttir.read_bytes()).hexdigest(),
                                            'gpu_and_torch_exact_equal':True})
    graph.update(outputs=list(observed),result='output',shape=list(refs['output'].shape),
                 numeric_scope='controlled integers with sparse +/-1 weights, bounded bias; exact BF16')
    np.savez(case/'torch-reference.npz',**{name:cpu[name].numpy() for name in observed})
    if not stem:
        # 同形状错误连接：把已算出的投影支路换成 conv1，确认测试数据能识别分支误连。
        wrong = copy.deepcopy(graph)
        next(node for node in wrong['nodes'] if node['name']=='add')['inputs'] = ['conv2','conv1']
        changed = evaluate_graph(wrong,x,weights)
        assert not np.array_equal(changed['output'],observed['output'])
        item['wrong_projection_connection_changes_output'] = True
        write_json(case/'wrong-projection-graph.json',wrong)
    target(case,graph,x,weights,observed,gpu_outputs,item)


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
    cases = [('stem-small',True,[1,3,15,17],4),('stem-real',True,[1,3,224,224],64),
             ('projection-small',False,[1,2,7,9],3),
             ('layer2-block',False,[1,64,56,56],128),
             ('layer3-block',False,[1,128,28,28],256),
             ('layer4-block',False,[1,256,14,14],512)]
    try:
        for name,stem,shape,co in cases:
            case = output/name
            case.mkdir()
            item = {'name':name,'input_shape':shape,'output_channels':co,'status':'running'}
            report['cases'].append(item)
            run_case(case,stem,shape,co,item)
            write_json(case/'report.json',item)
            write_json(output/'report.json',report)
            print(name+': whole cvimodel; all checkpoints exact',flush=True)
        report['status'] = 'passed'
        lines = ['# stem 与投影残差块','', '| 案例 | 图 | Top | Tpu | 模型 | 目标报告 |',
                 '| --- | --- | --- | --- | --- | --- |']
        for item in report['cases']:
            name = item['name']
            files = [('graph','graph.json'),('Top','kernel.top_origin.mlir'),('Tpu','kernel.tpu.mlir'),
                     ('CVI','kernel.cvimodel'),('report','target-report.json')]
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
