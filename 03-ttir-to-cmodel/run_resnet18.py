"""完整 ResNet18 拓扑：真实 Triton TTIR → 一个部署模型和一个检查点模型。"""
import argparse
from collections import Counter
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
from conv_kernels import conv2d_loop
from head_adapter import analyze_pool,analyze_linear,flatten_node
from head_kernels import maxpool,global_avgpool,linear
from kernels import pointwise
from run import contract,write_json
from run_conv import conv_contract
from run_head import pool_contract,linear_contract,numpy_pool

PROJECT = Path(__file__).resolve().parents[1]


def topology():
    layers = [('stem_conv','conv',['X'],(64,7,2,3)),
              ('stem_relu','relu',['stem_conv'],()),
              ('stem_pool','max',['stem_relu'],())]
    blocks = []
    source = 'stem_pool'
    for stage,co in enumerate((64,128,256,512),1):
        for index in range(2):
            name = f'layer{stage}_{index}'
            stride = 2 if stage > 1 and index == 0 else 1
            conv1,relu1,conv2 = name+'_conv1',name+'_relu1',name+'_conv2'
            skip = name+'_skip' if stride == 2 else source
            add,output = name+'_add',name+'_output'
            layers += [(conv1,'conv',[source],(co,3,stride,1)),
                       (relu1,'relu',[conv1],()),(conv2,'conv',[relu1],(co,3,1,1))]
            if stride == 2:
                layers.append((skip,'conv',[source],(co,1,2,0)))
            layers += [(add,'add',[conv2,skip],()),(output,'relu',[add],())]
            blocks.append(dict(name=name,input=source,conv1=conv1,conv2=conv2,
                               skip=skip,add=add,output=output,stride=stride))
            source = output
    layers += [('avg','avg',[source],()),('flatten','view',['avg'],()),
               ('logits','fc',['flatten'],(1000,))]
    return layers,blocks


def controlled_input():
    # stem 的中心采样得到棋盘图；MaxPool 后每通道为 0 或 1/256。
    # 输入含空间和通道差异，而不是全零或空间常量。
    h,w = np.indices((224,224))
    checker = ((h//2+w//2)%2).astype(np.float32)
    offsets = np.array([-1,0,0],dtype=np.float32).reshape(1,3,1,1)
    return np.ascontiguousarray((checker[None,None]+offsets)/np.float32(256))


def controlled_conv(shape,seed,projection):
    co,ci,kh,kw = shape
    weight = np.zeros(shape,dtype=np.float32)
    outputs = np.arange(co)
    channels = (outputs*5+seed)%ci
    signs = np.ones(co,np.float32) if projection else np.where((outputs+seed)%7 == 0,-1,1).astype(np.float32)
    weight[outputs,channels,kh//2,kw//2] = signs
    return weight,np.zeros(co,dtype=np.float32)


def controlled_fc(k,n):
    weight = np.zeros((n,k),dtype=np.float32)
    outputs = np.arange(n)
    weight[outputs,(outputs*13+7)%k] = np.where(outputs%2 == 0,1,-1)
    return weight,np.zeros(n,dtype=np.float32)


def numpy_sparse_conv(x,weight,bias,strides,pads):
    """有限数据的独立 NumPy 参考；省略零权重乘法，不改变 GPU/TPU 编译。"""
    co,ci,kh,kw = weight.shape
    sh,sw = strides
    pt,pl,pb,pr = pads
    ho,wo = (x.shape[2]+pt+pb-kh)//sh+1,(x.shape[3]+pl+pr-kw)//sw+1
    padded = np.pad(x,((0,0),(0,0),(pt,pb),(pl,pr)))
    result = np.zeros((1,co,ho,wo),dtype=np.float32)
    for oc,ic,h,w in zip(*np.nonzero(weight)):
        result[:,oc] += padded[:,ic,h:h+ho*sh:sh,w:w+wo*sw:sw]*weight[oc,ic,h,w]
    return result+bias.reshape(1,co,1,1)


def evaluate_graph(graph,x,weights):
    values = {'X':x,**weights}
    for node in graph['nodes']:
        name,op = node['name'],node['op']
        if op in ('input','weight'):
            continue
        args = [values[key] for key in node['inputs']]
        if op == 'Conv':
            values[name] = numpy_sparse_conv(*args,node['strides'],node['pads'])
        elif op in ('MaxPool','AvgPool'):
            values[name] = numpy_pool(args[0],node)
        elif op == 'Relu':
            values[name] = np.maximum(args[0],0)
        elif op == 'Add':
            values[name] = args[0]+args[1]
        elif op == 'Reshape':
            values[name] = args[0].reshape(node['shape'])
        elif op == 'MatMul':
            values[name] = args[0]@(args[1].T if node['right_transpose'] else args[1])+args[2]
        else:
            raise ValueError('unsupported restored graph operation: '+op)
    return {node['name']:values[node['name']] for node in graph['nodes'] if node['op'] not in ('input','weight')}


def export_network(output,report):
    plan,blocks = topology()
    x = controlled_input()
    graph = {'nodes':[{'name':'X','op':'input','shape':list(x.shape)}],
             'outputs':['logits'],'result':'logits','shape':[1,1000],
             'numeric_scope':'controlled signed one-hot center weights; zero bias; input multiples of 1/256; not trained weights',
             'batch_norm':'post-fold topology with controlled constants; no checkpoint BN folding performed'}
    refs,cpu,gpu = {'X':x},{'X':torch.from_numpy(x)},{'X':torch.from_numpy(x).cuda()}
    weights,gpu_outputs = {},{}
    layers_dir = output/'layers'
    layers_dir.mkdir()
    for sequence,(name,kind,bindings,params) in enumerate(plan):
        layer = layers_dir/name
        layer.mkdir()
        inputs = list(bindings)
        source = refs[inputs[0]]
        if kind == 'view':
            node = flatten_node(name,inputs[0],list(source.shape),'NCHW-contiguous')
            reference = source.reshape(node['shape'])
            independent = cpu[inputs[0]].flatten(1)
            result = gpu[inputs[0]].flatten(1)
            interface = node['proof']
            compiled = None
            analysis = node
        else:
            if kind == 'conv':
                co,k,stride,pad = params
                interface = conv_contract(source.shape[1],co,*source.shape[2:],k,stride,pad)
                weight,bias = controlled_conv(interface['weight_shape'],sequence,name.endswith('_skip'))
            elif kind == 'fc':
                interface = linear_contract(source.shape[1],params[0])
                weight,bias = controlled_fc(source.shape[1],params[0])
            if kind in ('conv','fc'):
                w_name,b_name = name+'_W',name+'_B'
                inputs += [w_name,b_name]
                weights.update({w_name:weight,b_name:bias})
                gpu.update({w_name:torch.from_numpy(weight).cuda(),b_name:torch.from_numpy(bias).cuda()})
                graph['nodes'] += [{'name':key,'op':'weight','shape':list(value.shape)}
                                   for key,value in [(w_name,weight),(b_name,bias)]]
                result = torch.empty(interface['output_shape'],device='cuda',dtype=torch.float32)
                function = conv2d_loop if kind == 'conv' else linear
                compiled = function[tuple(interface['grid'])](*[gpu[key] for key in inputs],result,
                            **interface['specialization'],enable_fp_fusion=False)
                if kind == 'conv':
                    reference = numpy_sparse_conv(source,weight,bias,interface['strides'],interface['pads'])
                    independent = F.conv2d(cpu[bindings[0]],torch.from_numpy(weight),torch.from_numpy(bias),
                                             stride=stride,padding=pad)
                else:
                    reference = source@weight.T+bias
                    independent = F.linear(cpu[bindings[0]],torch.from_numpy(weight),torch.from_numpy(bias))
            elif kind in ('max','avg'):
                interface = pool_contract(kind,list(source.shape))
                result = torch.empty(interface['output_shape'],device='cuda',dtype=torch.float32)
                function = maxpool if kind == 'max' else global_avgpool
                compiled = function[tuple(interface['grid'])](gpu[inputs[0]],result,
                            **interface['specialization'],enable_fp_fusion=False)
                candidate = {'op':'MaxPool' if kind == 'max' else 'AvgPool','shape':interface['output_shape'],
                             **{key:interface[key] for key in ('kernel_shape','strides','pads')}}
                reference = numpy_pool(source,candidate)
                independent = (F.max_pool2d(cpu[inputs[0]],3,2,1) if kind == 'max'
                               else F.adaptive_avg_pool2d(cpu[inputs[0]],1))
            else:
                n,block = source.size,64
                grid = (triton.cdiv(n,block),)
                interface = contract(n,grid)
                interface.update(block=block,logical_shape=list(source.shape),
                                 specialization=dict(N=n,BLOCK=block,OP=0 if kind == 'add' else 3))
                result = torch.empty(source.shape,device='cuda',dtype=torch.float32)
                other = gpu[inputs[1]] if kind == 'add' else torch.empty_like(result)
                compiled = pointwise[grid](gpu[inputs[0]],other,result,**interface['specialization'],enable_fp_fusion=False)
                reference = source+refs[inputs[1]] if kind == 'add' else np.maximum(source,0)
                independent = cpu[inputs[0]]+cpu[inputs[1]] if kind == 'add' else torch.relu(cpu[inputs[0]])
            ttir = layer/'kernel.ttir'
            ttir.write_text(compiled.asm['ttir'])
            if kind in ('conv','fc','max','avg'):
                analyzer = analyze_conv if kind == 'conv' else analyze_linear if kind == 'fc' else analyze_pool
                analysis = analyzer(ttir,interface)
                node = {**analysis,'name':name,'inputs':inputs}
            else:
                analysis = analyze(ttir,interface)
                local = [node for node in analysis['nodes'] if node['op'] != 'input']
                assert len(local) == 1
                mapping = {'X':inputs[0],'Y':inputs[1] if kind == 'add' else '_unused'}
                node = {**local[0],'name':name,'shape':list(source.shape),
                        'inputs':[mapping[key] for key in local[0]['inputs']]}
        torch.cuda.synchronize()
        actual = result.cpu().numpy()
        np.testing.assert_array_equal(actual,reference)
        np.testing.assert_array_equal(independent.numpy(),reference)
        # 这是当前受控数据的正确性断言，不改变输入或放宽比较阈值。
        assert torch.equal(torch.from_numpy(reference).bfloat16().float(),torch.from_numpy(reference)),name
        interface['numeric_scope'] = graph['numeric_scope']
        interface['bindings'] = {'inputs':inputs,'output':name}
        write_json(layer/'contract.json',interface)
        write_json(layer/'analysis.json',analysis)
        graph['nodes'].append(node)
        refs[name],cpu[name],gpu[name] = reference,independent,result
        gpu_outputs[name] = actual
        item = {'name':name,'kind':kind,'shape':list(actual.shape),'gpu_torch_numpy_exact_equal':True,
                'min':float(actual.min()),'max':float(actual.max()),'nonzero':int(np.count_nonzero(actual))}
        if compiled is not None:
            item['ttir_sha256'] = hashlib.sha256((layer/'kernel.ttir').read_bytes()).hexdigest()
        report['layers'].append(item)
        print(f'{sequence+1:02d}/{len(plan)} {name}: GPU / Torch / NumPy / TTIR proof passed',flush=True)
    observed = {name:refs[name] for name in gpu_outputs}
    restored = evaluate_graph(graph,x,weights)
    for name in observed:
        np.testing.assert_array_equal(restored[name],observed[name])
    np.savez_compressed(output/'reference-all.npz',**observed)
    np.savez_compressed(output/'torch-reference-all.npz',**{name:cpu[name].numpy() for name in observed})
    np.savez_compressed(output/'triton-all.npz',**gpu_outputs)
    np.savez_compressed(output/'restored-all.npz',**restored)
    np.savez_compressed(output/'weights.npz',**weights)
    np.savez(output/'inputs.npz',X=x)
    write_json(output/'graph.json',graph)
    write_json(output/'topology.json',{'layers':plan,'blocks':blocks})
    report['structure'] = check_structure(graph,blocks,observed)
    assert observed['logits'].min() < 0 < observed['logits'].max()
    report['logits'] = {'shape':list(observed['logits'].shape),
                        'min':float(observed['logits'].min()),'max':float(observed['logits'].max()),
                        'nonzero':int(np.count_nonzero(observed['logits']))}
    return graph,x,weights,observed,gpu_outputs,blocks


def check_structure(graph,blocks,observed):
    inventory = json.loads((Path(__file__).parent/'results/resnet18-inventory/inventory.json').read_text())
    counts = Counter(node['op'] for node in graph['nodes'] if node['op'] not in ('input','weight'))
    assert counts == Counter(Conv=20,Relu=17,Add=8,MaxPool=1,AvgPool=1,Reshape=1,MatMul=1),counts
    shapes = {node['name']:node['shape'] for node in graph['nodes']}
    actual = Counter((shapes[node['inputs'][0]][1],node['shape'][1],tuple(node['kernel_shape']),
                       tuple(node['strides']),tuple(node['pads']),tuple(shapes[node['inputs'][0]][2:]))
                      for node in graph['nodes'] if node['op'] == 'Conv')
    expected = Counter()
    for config in inventory['convolution_configs']:
        key = (config['cin'],config['cout'],tuple(config['kernel']),tuple(config['stride']),
               tuple(config['padding']*2),tuple(config['input'][2:]))
        expected[key] += config['count']
    assert actual == expected,(actual,expected)
    nodes = {node['name']:node for node in graph['nodes']}
    connections = []
    for block in blocks:
        add = nodes[block['add']]
        assert add['inputs'] == [block['conv2'],block['skip']]
        assert shapes[block['conv2']] == shapes[block['skip']]
        # 在 Add 的同形状候选中误用 conv1；检查块输出对这个错误是否敏感。
        wrong = np.maximum(observed[block['conv2']]+observed[block['conv1']],0)
        difference = float(np.max(np.abs(wrong-observed[block['output']])))
        assert difference > 0,block['name']
        connections.append({**block,'wrong_skip':block['conv1'],'block_output_max_abs_difference':difference})
    return {'counts':dict(counts),'blocks':len(blocks),'projection_branches':3,
            'inventory_match':True,'inventory':'TorchVision 0.25.0 saved meta inventory',
            'skip_connection_checks':connections,'kernel_launches':48,'host_views':1}


def run_target(case,graph,outputs,x,weights,reference,gpu_outputs,item):
    case.mkdir()
    graph = {**graph,'outputs':outputs}
    write_json(case/'graph.json',graph)
    np.savez(case/'inputs.npz',X=x)
    np.savez_compressed(case/'weights.npz',**weights)
    np.savez(case/'reference.npz',**{name:reference[name] for name in outputs})
    command = ['bash',str(PROJECT/'01-environment-validation/scripts/cmodel.sh'),
               'python',str(PROJECT/'03-ttir-to-cmodel/tpu_backend.py'),'--case',str(case)]
    with (case/'target.log').open('w') as log:
        result = subprocess.run(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    item.update(command=command,exit_code=result.returncode,outputs=outputs)
    result.check_returncode()
    actual = np.load(case/'actual-outputs.npz')
    for name in outputs:
        np.testing.assert_array_equal(actual[name],gpu_outputs[name])
    item.update(status='passed',max_abs_error=0.0,model_bytes=(case/'kernel.cvimodel').stat().st_size)
    write_json(case/'report.json',item)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    # 固定 CPU 参考的线程数，避免小模型参考调用过度订阅宿主线程。
    torch.set_num_threads(4)
    sources = output/'sources'
    sources.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copy2(path,sources/path.name)
    for prefix,path in [('gpu',PROJECT),('cmodel',PROJECT/'01-environment-validation/environments/cmodel')]:
        shutil.copy2(path/'uv.lock',sources/(prefix+'-uv.lock'))
    shutil.copy2(Path(__file__).parent/'results/resnet18-inventory/inventory.json',sources/'inventory.json')
    report = {'command':[sys.executable,*sys.argv],'python':sys.version,'platform':platform.platform(),
              'torch':torch.__version__,'torch_git':torch.version.git_version,'triton':triton.__version__,
              'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'status':'running','layers':[],'models':[]}
    try:
        graph,x,weights,reference,gpu_outputs,blocks = export_network(output,report)
        reference_command = ['bash',str(PROJECT/'01-environment-validation/scripts/cmodel.sh'),
                             'python',str(Path(__file__).parent/'check_resnet18_torchvision.py'),
                             '--case',str(output)]
        with (output/'torchvision.log').open('w') as log:
            result = subprocess.run(reference_command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
        report['torchvision_reference'] = {'command':reference_command,'exit_code':result.returncode}
        result.check_returncode()
        write_json(output/'report.json',report)
        checkpoints = ['stem_pool']+[block['output'] for block in blocks]+['avg','flatten','logits']
        for name,outputs in [('deploy',['logits']),('checkpoints',checkpoints)]:
            item = {'name':name,'status':'running'}
            report['models'].append(item)
            run_target(output/name,graph,outputs,x,weights,reference,gpu_outputs,item)
            write_json(output/'report.json',report)
            print(name+': full ResNet18 cvimodel / CModel passed',flush=True)
        deploy = np.load(output/'deploy/actual.npy')
        debug = np.load(output/'checkpoints/actual.npy')
        np.testing.assert_array_equal(deploy,debug)
        report.update(status='passed',deployment_debug_logits_exact_equal=True)
        (output/'INDEX.md').write_text('\n'.join([
            '# 完整 ResNet18 串联验证','',
            '受控权重与输入；未使用训练 checkpoint 或 BN 折叠。', '',
            '- [结构与分层报告](report.json)', '- [全部层图](graph.json)',
            '- [拓扑与八个残差块](topology.json)', '- [逐层真实 TTIR 和证明](layers/)',
            '- [部署 Top](deploy/kernel.top_origin.mlir)', '- [部署 Tpu](deploy/kernel.tpu.mlir)',
            '- [部署最终 IR](deploy/kernel.final.mlir)', '- [部署 cvimodel](deploy/kernel.cvimodel)',
            '- [部署目标报告](deploy/target-report.json)', '- [部署 CModel 日志](deploy/cmodel.log)',
            '- [12 个检查点模型](checkpoints/kernel.cvimodel)',
            '- [检查点目标报告](checkpoints/target-report.json)',
            '- [检查点实际输出](checkpoints/actual-outputs.npz)',
            '- [NumPy 参考](reference-all.npz)', '- [PyTorch CPU 参考](torch-reference-all.npz)',
            '- [独立 TorchVision ResNet18 对照](torchvision-report.json)',
            '- [Triton GPU 输出](triton-all.npz)', '- [恢复图输出](restored-all.npz)',
        ])+'\n')
    except Exception as error:
        report.update(status='failed',error=str(error))
        if report['models'] and report['models'][-1]['status'] == 'running':
            report['models'][-1].update(status='failed',error=str(error))
        raise
    finally:
        write_json(output/'report.json',report)


if __name__ == '__main__':
    main()
