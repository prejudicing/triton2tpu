"""Export two real TTIR kernels and an explicit Add -> ReLU graph; no stored test IR."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    path=Path(__file__).with_name('kernels.py')
    spec=importlib.util.spec_from_file_location('example_model_kernels',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    shape=[1,1,1,1025]
    nodes=[dict(name=n,op='input',shape=shape) for n in ('X','Y')]
    for name,fn,op,inputs in [('sum',module.add,'Add',['X','Y']),('activation',module.relu,'Relu',['sum'])]:
        layer=out/'layers'/name;layer.mkdir(parents=True)
        compiled=triton.compile(ASTSource(fn,{n:'*fp32' for n in ('X','Y','Z')},constexprs={'N':1025,'BLOCK':256}),
                                target=GPUTarget('cuda',86,32),options={'enable_fp_fusion':False})
        (layer/'kernel.ttir').write_text(compiled.asm['ttir'])
        contract=dict(n=1025,block=256,grid=[5],layout='contiguous',logical_shape=shape,aliasing='disjoint',
                      bindings=dict(inputs=inputs,output=name),specialization=dict(N=1025,BLOCK=256))
        (layer/'contract.json').write_text(json.dumps(contract,indent=2)+'\n')
        nodes.append(dict(name=name,op=op,inputs=inputs,shape=shape))
    (out/'graph.json').write_text(json.dumps(dict(nodes=nodes,outputs=['activation']),indent=2)+'\n')
    np.savez(out/'weights.npz')


if __name__=='__main__':main()
