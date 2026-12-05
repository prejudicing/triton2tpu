"""Static Triton ResNet18 export and a separate GPU execution interface.

export() builds TTIR and graph contracts without executing kernels. __call__()
provides GPU execution for callers such as the independent example verifier.
BN parameters are folded offline; C++ recovers TTIR semantics and builds Top IR.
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
    @classmethod
    def export(cls, directory, *, input_shape=(1, 3, 224, 224), cuda_arch=86):
        """Export TTIR and graph from static contracts without launching GPU kernels."""
        import triton
        import inspect
        from triton.compiler import ASTSource
        from triton.backends.compiler import GPUTarget

        shape = list(input_shape)
        if len(shape) != 4 or shape[:2] != [1, 3]:
            raise ValueError("ResNet18 export supports NCHW input with batch=1 and channels=3")
        weights = np.load(directory/'weights.npz')
        plan, blocks = topology()
        shapes = {'X': shape}
        graph = dict(nodes=[dict(name='X', op='input', shape=shape)],
                     outputs=['logits'], result='logits', shape=[1, 1000],
                     numeric_scope='FP32 parameters; eval BN folded offline; finite inputs',
                     enable_fp_fusion=False, batch_norm='20 eval BN folded into Conv weights/bias')
        for name, kind, bindings, params in plan:
            inputs = list(bindings)
            shape = shapes[inputs[0]]
            function = None
            if kind == 'view':
                result_shape = [shape[0], int(np.prod(shape[1:]))]
                interface = dict(origin='explicit host view; not TTIR', input_shape=shape,
                                 output_shape=result_shape, layout='NCHW-contiguous')
            elif kind in ('conv', 'fc'):
                interface = (conv_contract(shape[1], params[0], *shape[2:], *params[1:])
                             if kind == 'conv' else linear_contract(shape[1], params[0]))
                inputs += [name+'_W', name+'_B']
                function = conv2d_loop if kind == 'conv' else linear
                result_shape = interface['output_shape']
            elif kind in ('max', 'avg'):
                interface = pool_contract(kind, shape)
                function = maxpool if kind == 'max' else global_avgpool
                result_shape = interface['output_shape']
            else:
                interface = pointwise_contract(shape, kind)
                function = pointwise
                result_shape = shape
            layer = directory/'layers'/name
            layer.mkdir(parents=True)
            interface.update(bindings=dict(inputs=inputs, output=name), numeric_scope=graph['numeric_scope'])
            if function is not None:
                for parameter in function.params:
                    if parameter.is_constexpr and parameter.default is not inspect.Parameter.empty:
                        interface['specialization'].setdefault(parameter.name, parameter.default)
                signature = {a['name']: a['signature'] for a in interface['arguments']}
                compiled = triton.compile(ASTSource(function, signature, constexprs=interface['specialization']),
                                          target=GPUTarget('cuda', cuda_arch, 32),
                                          options={'enable_fp_fusion': False})
                (layer/'kernel.ttir').write_text(compiled.asm['ttir'])
            write_json(layer/'contract.json', interface)
            operation = dict(conv='Conv', fc='MatMul', max='MaxPool', avg='AvgPool',
                             add='Add', relu='Relu', view='Reshape')[kind]
            if kind in ('conv', 'fc'):
                graph['nodes'] += [dict(name=key, op='weight', shape=list(weights[key].shape)) for key in inputs[1:]]
            graph['nodes'].append(dict(name=name, op=operation, inputs=inputs, shape=result_shape))
            shapes[name] = result_shape
        write_json(directory/'graph.json', graph)
        write_json(directory/'topology.json', dict(layers=plan, blocks=blocks))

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
