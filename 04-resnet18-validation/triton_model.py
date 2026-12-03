"""真实权重 ResNet18：GPU 数值操作全部由第三阶段的可转换 Triton Kernel 执行。"""
from pathlib import Path
import sys

import numpy as np
import torch
import triton

ADAPTER = Path(__file__).resolve().parents[1]/'03-ttir-to-cmodel'
sys.path.insert(0,str(ADAPTER))
from adapter import analyze
from conv_adapter import analyze_conv
from conv_kernels import conv2d_loop
from head_adapter import analyze_pool,analyze_linear,flatten_node
from head_kernels import maxpool,global_avgpool,linear
from kernels import pointwise
from run import contract,write_json
from run_conv import conv_contract
from run_head import pool_contract,linear_contract
from run_resnet18 import topology


class TritonResNet18:
    def __init__(self,weights):
        self.weights = {name:torch.from_numpy(np.ascontiguousarray(value)).cuda()
                        for name,value in weights.items()}
        self.plan,self.blocks = topology()

    @torch.inference_mode()
    def __call__(self,x,export=None):
        values = {'X':x}
        graph = {'nodes':[{'name':'X','op':'input','shape':list(x.shape)}],
                 'outputs':['logits'],'result':'logits','shape':[1,1000],
                 'numeric_scope':'real pretrained FP32 parameters; eval BN folded offline; finite image inputs',
                 'enable_fp_fusion':False,'batch_norm':'20 eval BN folded into Conv weights/bias'}
        for name,kind,bindings,params in self.plan:
            inputs = list(bindings)
            source = values[inputs[0]]
            shape = list(source.shape)
            if kind == 'view':
                result = source.flatten(1)
                node = flatten_node(name,inputs[0],shape,'NCHW-contiguous')
                interface,compiled = {**node['proof']},None
            else:
                if kind in ('conv','fc'):
                    interface = (conv_contract(shape[1],params[0],*shape[2:],*params[1:]) if kind=='conv'
                                 else linear_contract(shape[1],params[0]))
                    inputs += [name+'_W',name+'_B']
                    result = torch.empty(interface['output_shape'],device=x.device,dtype=torch.float32)
                    function = conv2d_loop if kind=='conv' else linear
                    compiled = function[tuple(interface['grid'])](source,self.weights[inputs[1]],self.weights[inputs[2]],
                               result,**interface['specialization'],enable_fp_fusion=False)
                elif kind in ('max','avg'):
                    interface = pool_contract(kind,shape)
                    result = torch.empty(interface['output_shape'],device=x.device,dtype=torch.float32)
                    function = maxpool if kind=='max' else global_avgpool
                    compiled = function[tuple(interface['grid'])](source,result,
                               **interface['specialization'],enable_fp_fusion=False)
                else:
                    n,block = source.numel(),64
                    grid = (triton.cdiv(n,block),)
                    interface = contract(n,grid)
                    interface.update(block=block,logical_shape=shape,
                                     specialization=dict(N=n,BLOCK=block,OP=0 if kind=='add' else 3))
                    result = torch.empty_like(source)
                    other = values[inputs[1]] if kind=='add' else torch.empty_like(source)
                    compiled = pointwise[grid](source,other,result,**interface['specialization'],enable_fp_fusion=False)
            values[name] = result
            if export is None:
                continue
            layer = export/'layers'/name
            layer.mkdir(parents=True)
            interface.update(bindings={'inputs':inputs,'output':name},numeric_scope=graph['numeric_scope'])
            write_json(layer/'contract.json',interface)
            if compiled is not None:
                for format in ('ttir','ttgir','llir','ptx'):
                    (layer/('kernel.'+format)).write_text(compiled.asm[format])
                (layer/'kernel.cubin').write_bytes(compiled.asm['cubin'])
                ttir = layer/'kernel.ttir'
                if kind in ('conv','fc','max','avg'):
                    analyzer = analyze_conv if kind=='conv' else analyze_linear if kind=='fc' else analyze_pool
                    analysis = analyzer(ttir,interface)
                    node = {**analysis,'name':name,'inputs':inputs}
                else:
                    analysis = analyze(ttir,interface)
                    local = [node for node in analysis['nodes'] if node['op']!='input']
                    assert len(local)==1
                    mapping = {'X':inputs[0],'Y':inputs[1] if kind=='add' else '_unused'}
                    node = {**local[0],'name':name,'shape':shape,
                            'inputs':[mapping[key] for key in local[0]['inputs']]}
            else:
                analysis = node
            write_json(layer/'analysis.json',analysis)
            if kind in ('conv','fc'):
                graph['nodes'] += [{'name':key,'op':'weight','shape':list(self.weights[key].shape)} for key in inputs[1:]]
            graph['nodes'].append(node)
        if export is not None:
            write_json(export/'graph.json',graph)
            write_json(export/'topology.json',{'layers':self.plan,'blocks':self.blocks})
        return {name:values[name] for name,_,_,_ in self.plan}
