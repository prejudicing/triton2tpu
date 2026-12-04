"""Export P2 fixtures through the generic frontend and real Triton compilation."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import triton
import triton2tpu as t2t
from triton2tpu.api import load_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = root/'examples/generic_model/pointwise_extended.py'
    module = load_source(source)
    cases = [
        ('scale_bias', ['x'], ['MulConst', 'AddConst'], [2.0, 1.0]),
        ('reverse_sub', ['x'], ['SubConst'], [2.0]),
        ('subtract', ['x'], ['SubConst'], [2.0]),
        ('constant_left', ['x'], ['MulConst', 'AddConst'], [-2.0, .5]),
        ('scalar_dag', ['x'], ['AddConst', 'SubConst', 'Mul'], [1.0, 1.0]),
        ('scalar_relu', ['x'], ['MulConst', 'AddConst', 'Relu'], [2.0, 1.0]),
        ('precise_constant', ['x'], ['AddConst'], [3.1415927410125732]),
        ('left_add', ['x'], ['AddConst'], [.5]),
        ('identity', ['x'], ['AddConst'], [0.0]),
        ('copy_input', ['x'], ['Copy'], []),
        ('three_inputs', ['x', 'y', 'z'], ['Sub', 'Mul'], []),
        ('four_inputs', ['x', 'y', 'z', 'w'], ['Add', 'Sub', 'Mul'], []),
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    with tempfile.TemporaryDirectory(prefix='triton2tpu-p2-export-') as temporary:
        for entry, inputs, operations, scalars in cases:
            for n in ([256, 1025] if entry in ('scale_bias', 'four_inputs') else [1025]):
                package = t2t.export_model(getattr(module, entry), {key: t2t.TensorSpec((n,)) for key in inputs},
                                           Path(temporary)/f'{entry}-{n}', finite_values='Relu' in operations)
                layer = next((package/'layers').iterdir())
                text = (layer/'kernel.ttir').read_text()
                filename = f'{entry}-{n}.ttir'
                (args.output/filename).write_text(text)
                records.append(dict(file=filename, entry=entry, n=n, inputs=inputs, operations=operations,
                                    scalar_values=scalars, invocation=json.loads((layer/'invocation.json').read_text()),
                                    sha256=hashlib.sha256(text.encode()).hexdigest()))
    provenance = dict(source=str(source.relative_to(root)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      triton=triton.__version__, frontend='static-symbolic', enable_fp_fusion=False, kernels=records)
    (args.output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'Exported {len(records)} real P2 fixtures')


if __name__ == '__main__':
    main()
