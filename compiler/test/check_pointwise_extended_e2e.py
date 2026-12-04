"""P2: source-to-CModel checks with separate FP32 and BF16 numerical policies."""
import argparse
import copy
import hashlib
import importlib.metadata
import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import triton2tpu as t2t
from triton2tpu.api import load_source

POLICY = dict(top='exact FP32', cmodel_vs_tpu=dict(max_relative_l2=.02, min_cosine=.999),
              target_vs_fp32=dict(max_relative_l2=.02, min_cosine=.999),
              tensor_only='exact on controlled BF16-representable data')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-dir', type=Path, required=True)
    parser.add_argument('--backend-python', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', samples=[], policy=POLICY, chip='cv181x', mode='BF16', python=sys.version,
                  versions={n: importlib.metadata.version(n) for n in ('triton', 'torch', 'numpy')})
    def save():
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    references = {
        'scale_bias': lambda a: a['x']*2+1,
        'reverse_sub': lambda a: 2-a['x'],
        'subtract': lambda a: a['x']-2,
        'constant_left': lambda a: -2*a['x']+.5,
        'scalar_dag': lambda a: (a['x']+1)*(a['x']-1),
        'scalar_relu': lambda a: np.maximum(a['x']*2+1, 0),
        'precise_constant': lambda a: a['x']+np.float32(3.1415927410125732),
        'left_add': lambda a: np.float32(.5)+a['x'],
        'identity': lambda a: a['x'],
        'copy_input': lambda a: a['x'],
        'three_inputs': lambda a: (a['x']-a['y'])*a['z'],
        'four_inputs': lambda a: (a['x']+a['y'])*(a['z']-a['w']),
    }
    source = root/'examples/generic_model/pointwise_extended.py'
    module = load_source(source)
    fixtures = root/'compiler/test/PointwiseExtendedInputs'
    records = json.loads((fixtures/'provenance.json').read_text())['kernels']
    def arrays(record, shape):
        index = np.arange(record['n'])
        values = [(index%65)-32, (index%7)-3, (index%5)-2, (index%3)-1]
        return {name: v.astype(np.float32).reshape(shape) for name, v in zip(record['inputs'], values)}
    def verify(folder, data, expected, key, tensor_only):
        np.savez(folder/'data-for-validation.npz', **data)
        np.save(folder/'expected.npy', expected)
        command = [str(args.backend_python), '-I', str(root/'examples/verify.py'),
                   '--model-dir', str(folder), '--input', str(folder/'data-for-validation.npz')]
        with (folder/'independent-validation.log').open('w') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        stages = {stage: np.load(folder/'validation'/(stage+'.logical.npz'))[key] for stage in ('top', 'tpu', 'cmodel')}
        np.testing.assert_array_equal(stages['top'], expected)
        def compare(actual, reference):
            a, b = actual.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
            metrics = dict(max_abs_error=float(np.max(np.abs(a-b))),
                           relative_l2=float(np.linalg.norm(a-b)/max(np.linalg.norm(b), 1e-30)),
                           cosine=float(np.dot(a, b)/max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30)))
            assert metrics['relative_l2'] <= .02 and metrics['cosine'] >= .999, metrics
            return metrics
        metrics = compare(stages['cmodel'], expected)
        tpu_metrics = compare(stages['tpu'], expected)
        # CV181X scalar Mul/Sub use LUTBF16. Official TPU inference and CModel
        # can also differ at BF16 rounding boundaries; use the existing project's
        # cmodel_vs_tpu policy, not P1's controlled tensor-only exact assumption.
        agreement = compare(stages['cmodel'], stages['tpu'])
        if tensor_only:
            np.testing.assert_array_equal(stages['cmodel'], expected)
            np.testing.assert_array_equal(stages['cmodel'], stages['tpu'])
        # Validate the raw CVI ABI as well as logical values; never reshape solely by element count.
        raw = np.load(folder/'validation/cmodel.npz')
        expected_abi = expected.shape+(1,)*(4-expected.ndim)
        assert any(v.shape == expected_abi for v in raw.values())
        return dict(target_vs_fp32=metrics, tpu_vs_fp32=tpu_metrics, top='exact', cmodel_vs_tpu=agreement,
                    logical_shape=list(expected.shape), runtime_shape=list(expected_abi), command=command)
    try:
        for record in records:
            shapes = [(256,), (16, 16), (1, 1, 16, 16)] if record['n']==256 else [(1025,), (5, 205), (1, 1, 5, 205)]
            for shape in shapes:
                name = record['file'].removesuffix('.ttir')+'-rank'+str(len(shape))
                folder = out/name
                t2t.compile_source(source, record['entry'], {k: t2t.TensorSpec(shape) for k in record['inputs']}, folder,
                                   backend_python=args.backend_python, native_dir=args.native_dir,
                                   finite_values='Relu' in record['operations'])
                graph = json.loads((folder/'graph.json').read_text())
                key = graph['output_names']['result']
                assert hashlib.sha256((folder/'layers'/key/'kernel.ttir').read_bytes()).hexdigest() == record['sha256']
                native = json.loads((folder/'frontend.json').read_text())['kernels'][0]['native_proof']
                assert [op[4:] for op in native['operations'] if op!='top.Input'] == record['operations']
                data = arrays(record, shape)
                checks = verify(folder, data, references[record['entry']](data), key,
                                record['entry'] in ('three_inputs', 'four_inputs', 'identity', 'copy_input'))
                report['samples'].append(dict(entry=record['entry'], n=record['n'], rank=len(shape), kind='model', **checks))
                save()
                print(name+': FP32 exact, BF16 policy passed; relativeL2='+str(checks['target_vs_fp32']['relative_l2']), flush=True)
        # Exercise the public standalone-kernel API with genuine source, separately
        # from the model frontend; destination pointers appear first in this ABI.
        for entry, wrapper_name, n, block in [('scale_bias', 'scalar', 1025, 256),
                                               ('three_inputs', 'three', 1025, 256),
                                               ('scale_bias', 'scalar', 97, 64)]:
            record = next(r for r in records if r['entry']==entry and r['n']==1025)
            invocation = copy.deepcopy(record['invocation'])
            invocation['specialization'].update(N=n, BLOCK=block)
            invocation.update(block=block, grid=[(n+block-1)//block])
            for argument in invocation['arguments']:
                argument['shape'] = [n]
            text = inspect.getsource(getattr(module, wrapper_name).function.fn)
            text = text[text.index('@triton.jit'):]
            name = f'{entry}-standalone-{n}-block{block}'
            path = out/(name+'.py')
            path.write_text('import triton\nimport triton.language as tl\n\n'+text)
            folder = out/name
            t2t.compile_kernel(path, wrapper_name, invocation, folder,
                               backend_python=args.backend_python, native_dir=args.native_dir)
            data = arrays(dict(record, n=n), (n,))
            arguments = [a['name'] for a in invocation['arguments'] if a['role']=='input']
            runtime = dict(zip(arguments, data.values()))
            destination = next(a['name'] for a in invocation['arguments'] if a['role']=='output')
            checks = verify(folder, runtime, references[entry](data), destination, entry=='three_inputs')
            report['samples'].append(dict(entry=entry, kind='standalone', n=n, rank=1, block=block, **checks))
            save()
            print(name+': passed', flush=True)
        report.update(status='passed', models=len(report['samples']))
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
