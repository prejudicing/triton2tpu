"""Generate checked-in P1 fixtures through the real Triton compiler, never handwritten IR."""
import argparse
import hashlib
import json
from pathlib import Path

import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
from triton2tpu.api import load_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source = root/'examples/generic_model/pointwise_dag.py'
    fn = load_source(source).expression.function
    # Each operand refers to X/Y or a prior computation's ordinal.
    cases = [
        ('mul_chain', [('Add', ['X', 'Y']), ('Mul', [0, 'Y'])]),
        ('sub_relu', [('Sub', ['X', 'Y']), ('Relu', [0])]),
        ('fork_join', [('Add', ['X', 'Y']), ('Sub', ['X', 'Y']), ('Mul', [0, 1]), ('Relu', [2])]),
        ('shared_value', [('Add', ['X', 'Y']), ('Mul', [0, 0]), ('Sub', ['X', 'Y']), ('Add', [1, 2])]),
        ('parallel_relu', [('Add', ['X', 'Y']), ('Relu', [0]), ('Sub', ['X', 'Y']), ('Relu', [2]), ('Add', [1, 3])]),
        ('relu_mul', [('Relu', ['X']), ('Mul', [0, 'Y'])]),
        ('square', [('Mul', ['X', 'X'])]),
        ('ordered_sub', [('Sub', ['Y', 'X']), ('Add', ['X', 'Y']), ('Mul', [0, 1])]),
    ]
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    configurations = [(name, mode, n, dag, {}, None) for mode, (name, dag) in enumerate(cases) for n in (256, 1025)]
    configurations += [
        ('reject-address', 2, 1025, [], dict(BAD_ADDRESS=True), 'load must read'),
        ('reject-mask', 2, 1025, [], dict(BAD_MASK=True), 'requires exact mask'),
        ('reject-threshold', 2, 1025, [], dict(THRESHOLD=1), 'ReLU requires maximum'),
        ('reject-scalar', 8, 1025, [], {}, 'tensor expressions'),
    ]
    for name, mode, n, dag, overrides, diagnostic in configurations:
        constants = dict(N=n, MODE=mode, BLOCK=256, BAD_ADDRESS=False, BAD_MASK=False, THRESHOLD=0)
        constants.update(overrides)
        compiled = triton.compile(ASTSource(fn, {a: '*fp32' for a in ('X', 'Y', 'Z')}, constexprs=constants),
                                  target=GPUTarget('cuda', 86, 32), options={'enable_fp_fusion': False})
        text = compiled.asm['ttir']
        filename = f'{name}-{n}.ttir'
        (args.output/filename).write_text(text)
        records.append(dict(file=filename, sha256=hashlib.sha256(text.encode()).hexdigest(), entry=name,
                            constants=constants, n=n, grid=[triton.cdiv(n, 256)], block=256, dag=dag,
                            expected='reject' if diagnostic else 'accept', diagnostic=diagnostic))
    provenance = dict(source=str(source.relative_to(root)), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      triton=triton.__version__, target='cuda:86', enable_fp_fusion=False, kernels=records)
    (args.output/'provenance.json').write_text(json.dumps(provenance, indent=2)+'\n')
    print(f'Exported {len(records)} real TTIR fixtures to {args.output}')


if __name__ == '__main__':
    main()
