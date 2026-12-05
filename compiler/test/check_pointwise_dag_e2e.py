"""P1 end-to-end checks against independent NumPy expressions; separate from compilation."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import triton2tpu as t2t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-dir', type=Path, required=True)
    parser.add_argument('--backend-python', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', samples=[], python=sys.version, chip='cv181x', mode='BF16',
                  versions={n: importlib.metadata.version(n) for n in ('triton', 'torch', 'numpy')})
    def save():
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    references = {
        'mul_chain': lambda x, y: (x+y)*y,
        'sub_relu': lambda x, y: np.maximum(x-y, 0),
        'fork_join': lambda x, y: np.maximum((x+y)*(x-y), 0),
        'shared_value': lambda x, y: (x+y)*(x+y)+(x-y),
        'parallel_relu': lambda x, y: np.maximum(x+y, 0)+np.maximum(x-y, 0),
        'relu_mul': lambda x, y: np.maximum(x, 0)*y,
        'square': lambda x, y: x*x,
        'ordered_sub': lambda x, y: (y-x)*(x+y),
    }
    fixtures = root/'compiler/test/PointwiseDAGInputs'
    cases = json.loads((fixtures/'provenance.json').read_text())['kernels']
    source = root/'examples/generic_model/pointwise_dag.py'
    try:
        for case in cases:
            if case['expected'] != 'accept':
                continue
            entry, n = case['entry'], case['n']
            folder = out/f'{entry}-{n}'
            shape = (1, 1, 1, n)
            finite = any(op == 'Relu' for op, _ in case['dag'])
            t2t.compile_source(source, entry, {'x': t2t.TensorSpec(shape), 'y': t2t.TensorSpec(shape)}, folder,
                               backend_python=args.backend_python, native_dir=args.native_dir, finite_values=finite)
            graph = json.loads((folder/'graph.json').read_text())
            output = graph['output_names']['result']
            exported = folder/'layers'/output/'kernel.ttir'
            assert hashlib.sha256(exported.read_bytes()).hexdigest() == case['sha256']
            native = json.loads((folder/'frontend.json').read_text())
            assert native['real_ttir_kernels'] == 1 and native['explicit_views'] == 0
            proof = native['kernels'][0]['native_proof']
            assert [op[4:] for op in proof['operations'] if op != 'top.Input'] == [op for op, _ in case['dag']]
            locations = [f'loc("__t2t_{output}_{i}")' for i in range(len(case['dag'])-1)]
            text = (folder/'model.top_origin.mlir').read_text()
            assert all(location in text for location in locations)
            # Small signed integers keep all intermediates exactly representable
            # in BF16: target rounding cannot conceal a wrong SSA binding.
            x = ((np.arange(n)%7)-3).astype(np.float32).reshape(shape)
            y = ((np.arange(n)%5)-2).astype(np.float32).reshape(shape)
            np.savez(folder/'inputs-for-validation.npz', x=x, y=y)
            expected = references[entry](x, y)
            np.save(folder/'expected.npy', expected)
            command = [str(args.backend_python), '-I', str(root/'examples/verify.py'),
                       '--model-dir', str(folder), '--input', str(folder/'inputs-for-validation.npz')]
            with (folder/'independent-validation.log').open('w') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            comparisons = {}
            for stage in ('top', 'tpu', 'cmodel'):
                actual = np.load(folder/'validation'/(stage+'.logical.npz'))[output]
                np.testing.assert_array_equal(actual, expected)
                comparisons[stage] = dict(comparison='exact', max_abs_error=float(np.max(np.abs(actual-expected))))
            backend = json.loads((folder/'backend-report.json').read_text())
            assert [s['name'] for s in backend['steps']] == ['native-model', 'top-opt', 'lowering', 'backend', 'codegen']
            assert not (folder/'cmodel.npz').exists()
            report['samples'].append(dict(entry=entry, n=n, comparisons=comparisons,
                                          validation_command=command, ttir_sha256=case['sha256']))
            save()
            print(f'{entry}-{n}: Top/Tpu/CModel exact', flush=True)
        report.update(status='passed', models=len(report['samples']))
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
