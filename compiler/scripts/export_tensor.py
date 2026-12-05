"""Regenerate real-Triton tensor-upgrade fixtures; no inference or hand-edited IR."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import tempfile
import triton2tpu as t
from triton2tpu.api import load_source
from triton2tpu.frontend import export_model


def main():
    root=Path(__file__).resolve().parents[2]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=root/'compiler/test/TensorInputs')
    args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    s=t.TensorSpec;pair=lambda shape,dtype='float32':{k:s(shape,dtype) for k in ('x','y')}
    cases=[('bias','add_bias',{'x':s((3,13)),'bias':s((13,))},'strict'),
           ('rank3','add',pair((2,3,13)),'strict'),
           ('transpose','transpose_local',{'x':s((5,13))},'strict'),
           ('transpose3','rank3_transpose',{'x':s((4,4,4))},'strict'),
           ('stride','strided_copy',{'x':s((3,5),strides=(20,2),offset=1)},'strict'),
           ('outer','outer_add',{'a':s((5,1)),'b':s((1,13))},'strict'),
           ('where','general_where',pair((97,)),'bf16'),
           ('and','logical_and',pair((97,)),'bf16'),
           ('bool','boolean_output',pair((97,)),'bf16'),
           ('half','fp32_accumulate',pair((97,),'float16'),'bf16'),
           ('bf16','fp32_accumulate',pair((97,),'bfloat16'),'bf16'),
           ('cast','cast_f16',{'x':s((97,))},'bf16'),
           ('half-matmul','matmul',{'a':s((19,23),'float16'),'b':s((23,21),'float16')},'bf16')]
    records=[]
    with tempfile.TemporaryDirectory() as temp:
        for name,entry,specs,policy in cases:
            source=root/'examples/generic_model'/('matmul.py' if entry=='matmul' else 'tensor_features.py')
            package=Path(temp)/name
            export_model(getattr(load_source(source),entry),specs,package,finite_values=True,precision_policy=policy)
            layer=next((package/'layers').iterdir());dest=out/name;dest.mkdir()
            files=('kernel.ttir','invocation.json')
            for f in files:shutil.copyfile(layer/f,dest/f)
            records.append(dict(name=name,entry=entry,source=str(source.relative_to(root)),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                sha256={f:hashlib.sha256((dest/f).read_bytes()).hexdigest() for f in files}))
    (out/'provenance.json').write_text(json.dumps(dict(versions={k:importlib.metadata.version(k) for k in ('torch','triton')},kernels=records),indent=2)+'\n')

if __name__=='__main__':main()
