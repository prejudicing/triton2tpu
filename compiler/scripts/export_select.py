"""Export real selection TTIR through symbolic model capture, including rejected programs."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import triton
import triton2tpu as t2t
from triton2tpu.api import load_source

NAMES=('relu_gt','relu_reversed','abs_lt','leaky','leaky_decimal','maximum','minimum_le',
       'lower_bound','upper_bound','clip','leaky_dag','maximum_dag','maximum_reversed',
       'minimum_reversed','leaky_negative_test','identity','abs_le','lower_reversed','minimum_gt','abs_multiply',
       'reject_general','reject_condition_base','reject_equal','reject_branch_base','reject_slope','reject_nonfinite')
EXPECTED=('Relu','Relu','Abs','LeakyRelu','LeakyRelu','Max','Min','MaxConst','MinConst','MaxConst',
          'LeakyRelu','Max','Max','Min','LeakyRelu','Copy','Abs','MaxConst','Min','Abs')
BINARY={5,6,10,11,12,13,18,20,21,22,23}


def cases():
    for mode,name in enumerate(NAMES):
        for layout,shape in [('flat',(97,)),('rows',(3,13))]:
            yield dict(name=f'{name}-{layout}',mode=mode,layout=layout,shape=shape,reduce=False,
                       accepted=mode<20,operation=EXPECTED[mode] if mode<20 else None)
    for mode in (3,5,9):
        for shape in ((4,16),(1,1,1,97)):
            yield dict(name=f'{NAMES[mode]}-rank{len(shape)}',mode=mode,layout='flat',shape=shape,reduce=False,
                       accepted=True,operation=EXPECTED[mode])
        yield dict(name=f'{NAMES[mode]}-reduce',mode=mode,layout='rows',shape=(2,33),reduce=True,
                   accepted=True,operation='Reduce')


def capture(case,output):
    root=Path(__file__).resolve().parents[2];module=load_source(root/'examples/generic_model/conditional.py')
    def model(x,y=None):
        return module.apply(x,x if y is None else y,case['mode'],case['layout']=='rows',case['reduce'])
    inputs={name:t2t.TensorSpec(tuple(case['shape'])) for name in (('x','y') if case['mode'] in BINARY else ('x',))}
    return t2t.export_model(model,inputs,output,finite_values=True)


def canonical(text):
    root=Path(__file__).resolve().parents[2]
    return text.replace(str(Path(triton.__file__).parent),'$TRITON').replace(str(root),'$PROJECT')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();root=Path(__file__).resolve().parents[2];args.output.mkdir(parents=True,exist_ok=False)
    source=root/'examples/generic_model/conditional.py';records=[]
    with tempfile.TemporaryDirectory(prefix='t2t-select-export-') as tmp:
        for case in cases():
            package=capture(case,Path(tmp)/case['name']);layer=next((package/'layers').iterdir())
            text=(layer/'kernel.ttir').read_text();filename=case['name']+'.ttir';(args.output/filename).write_text(text)
            records.append(dict(**case,file=filename,sha256=hashlib.sha256(text.encode()).hexdigest(),
                                canonical_sha256=hashlib.sha256(canonical(text).encode()).hexdigest(),
                                invocation=json.loads((layer/'invocation.json').read_text())))
    result=dict(source='examples/generic_model/conditional.py',source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                triton=triton.__version__,enable_fp_fusion=False,kernels=records)
    (args.output/'provenance.json').write_text(json.dumps(result,indent=2)+'\n');print(f'Exported {len(records)} real select fixtures')

if __name__=='__main__':main()
