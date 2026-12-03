"""Triton ResNet18：本地拓扑、启动契约和真实 kernel 导出。

沿用原实验的 GPU kernel 与网络执行顺序；export 记录候选图和调用信息，
不调用旧 Python adapter。TTIR 语义恢复与 Top 构造由正式 C++ 编译器完成。
BN 已离线折叠进卷积参数；torch 负责显存分配、数据搬运与连续 view。
"""
import numpy as np
import torch

from .triton_conv_kernels import conv2d_loop
from .triton_head_kernels import maxpool, global_avgpool, linear
from .triton_pointwise_kernels import pointwise
from .triton_contracts import (conv_contract, pool_contract, linear_contract,
                              pointwise_contract, write_json)
from .triton_topology import topology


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
                interface = dict(origin='explicit host view; not TTIR',
                                 input_shape=shape, output_shape=list(result.shape),
                                 layout='NCHW-contiguous')
                compiled = None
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
                    interface = pointwise_contract(shape, kind)
                    grid = tuple(interface['grid'])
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
            # 这里只声明候选和模型连接；C++ 必须从 TTIR 重新证明实际计算。
            operation = dict(conv='Conv', fc='MatMul', max='MaxPool', avg='AvgPool',
                             add='Add', relu='Relu', view='Reshape')[kind]
            node = dict(name=name, op=operation, inputs=inputs, shape=list(result.shape))
            if kind in ('conv','fc'):
                graph['nodes'] += [{'name':key,'op':'weight','shape':list(self.weights[key].shape)} for key in inputs[1:]]
            graph['nodes'].append(node)
        if export is not None:
            write_json(export/'graph.json',graph)
            write_json(export/'topology.json',{'layers':self.plan,'blocks':self.blocks})
        return {name:values[name] for name,_,_,_ in self.plan}
