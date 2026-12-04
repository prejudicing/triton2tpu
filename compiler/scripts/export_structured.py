"""Export P3/P4 fixtures from real Triton programs and generated launch contracts."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import triton
import triton2tpu as t2t
from triton2tpu.api import load_source


def cases():
    for shape in ((1,16), (3,13), (2,33)):
        for entry in ('sum_rows','max_rows','exp','log','sqrt','rsqrt','abs','select','softmax','layer_norm','rms_norm'):
            yield dict(name=f'{entry}-{shape[0]}x{shape[1]}', source='reductions.py', entry=entry,
                       inputs={'x': shape})
    for m,k,n in ((16,16,16), (19,23,21), (3,7,5), (33,35,17)):
        for entry in ('matmul','frozen','bias_relu','frozen_bias_relu'):
            inputs={'a':(m,k)}
            frozen=entry.startswith('frozen')
            if not frozen:
                inputs['b']=(k,n)
                if entry=='bias_relu': inputs['bias']=(n,)
            yield dict(name=f'{entry}-{m}x{k}x{n}', source='matmul.py', entry=entry, inputs=inputs,
                       weight_shapes={'b':(k,n), **({'bias':(n,)} if entry=='frozen_bias_relu' else {})} if frozen else {})

    yield dict(name='matmul_tiled32-35x37x21',source='matmul.py',entry='matmul_tiled32',inputs={'a':(35,37),'b':(37,21)},weight_shapes={})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    args.output.mkdir(parents=True,exist_ok=False)
    records=[]
    with tempfile.TemporaryDirectory(prefix='t2t-structured-') as tmp:
        for case in cases():
            source=root/'examples/generic_model'/case['source']
            module=load_source(source)
            package=t2t.export_model(getattr(module,case['entry']),{n:t2t.TensorSpec(s) for n,s in case['inputs'].items()},
                                    Path(tmp)/case['name'],finite_values=True,
                                    weights={n:np.ones(s,np.float32) for n,s in case.get('weight_shapes',{}).items()} or None)
            layer=next((package/'layers').iterdir())
            text=(layer/'kernel.ttir').read_text()
            filename=case['name']+'.ttir'
            (args.output/filename).write_text(text)
            records.append(dict(**case,file=filename,sha256=hashlib.sha256(text.encode()).hexdigest(),
                                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                canonical_sha256=hashlib.sha256(text.replace(str(Path(triton.__file__).parent),'$TRITON').replace(str(root),'$PROJECT').encode()).hexdigest(),
                                invocation=json.loads((layer/'invocation.json').read_text())))
    (args.output/'provenance.json').write_text(json.dumps(dict(triton=triton.__version__,enable_fp_fusion=False,kernels=records),indent=2)+'\n')
    print(f'Exported {len(records)} genuine TTIR fixtures')

if __name__=='__main__': main()
