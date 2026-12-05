"""Export real TTIR fixtures for composed rows, batched dot and spatial kernels."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import triton2tpu as t
from triton2tpu.api import load_source


def main():
    root=Path(__file__).resolve().parents[2];p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=root/'compiler/test/AdvancedInputs');args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    s=t.TensorSpec;cases=[]
    def add(name,entry,specs,policy='strict',weights=None,source='advanced.py'):cases.append((name,entry,specs,policy,weights,source))
    add('norm','layer_norm',{'x':s((2,3,13)),'g':s((13,)),'b':s((13,))})
    add('transpose-norm','transpose_norm',{'x':s((13,3)),'g':s((13,)),'b':s((13,))})
    add('norm-half','layer_norm',{'x':s((2,3,13),'float16'),'g':s((13,),'float16'),'b':s((13,),'float16')},'bf16')
    for entry in ('masked_sum','reduce_sum','reduce_max','reduce_mean','reduce_squeeze','softmax'):add(entry,entry,{'x':s((2,3,13))},'bf16' if entry=='masked_sum' else 'strict')
    add('batch','batch_matmul',{'a':s((2,19,23)),'b':s((2,23,21))})
    add('batch-rt','batch_matmul_rt',{'a':s((2,5,23)),'b':s((1,7,23))})
    add('batch-lt','batch_matmul_lt',{'a':s((2,23,5)),'b':s((2,23,7))})
    add('batch-rank4','batch_matmul',{'a':s((2,1,5,23)),'b':s((1,3,23,7))})
    add('batch-half','batch_matmul',{'a':s((2,19,23),'float16'),'b':s((2,23,21),'float16')},'bf16')
    add('attention','attention',{'q':s((2,5,16)),'k':s((2,7,16)),'v':s((2,7,9)),'mask':s((7,))})
    for entry,shape,wshape,dtype in [('asymmetric_conv',(2,2,9,10),(3,2,2,3),'float32'),('grouped_conv',(2,4,5,7),(6,2,3,3),'float32'),('depthwise_conv',(2,3,5,7),(3,1,3,3),'float32'),('pointwise_conv',(2,2,5,7),(3,2,1,1),'bfloat16')]:
        add(entry,entry,{'x':s(shape,dtype)},'strict' if dtype=='float32' else 'bf16',{'w':np.zeros(wshape,np.float32),'b':np.zeros(wshape[0],np.float32)},'spatial_extended.py')
    for entry,dtype in [('max_pool','float32'),('avg_pool','float16')]:add(entry,entry,{'x':s((2,3,7,9),dtype)},'strict' if dtype=='float32' else 'bf16',source='spatial_extended.py')
    records=[]
    with tempfile.TemporaryDirectory() as tmp:
        for name,entry,specs,policy,weights,file in cases:
            source=root/'examples/generic_model'/file;package=Path(tmp)/name
            t.export_model(getattr(load_source(source),entry),specs,package,weights=weights,finite_values=True,precision_policy=policy)
            dest=out/name;shutil.copytree(package,dest,ignore=shutil.ignore_patterns('*.npz','export-report.json'))
            files={str(f.relative_to(dest)):hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.rglob('*') if f.is_file()}
            records.append(dict(name=name,entry=entry,source=str(source.relative_to(root)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sha256=files))
    (out/'provenance.json').write_text(json.dumps(dict(versions={n:importlib.metadata.version(n) for n in ('torch','triton')},kernels=records),indent=2)+'\n')

if __name__=='__main__':main()
