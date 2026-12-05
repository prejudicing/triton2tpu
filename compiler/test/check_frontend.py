"""Generic frontend regression: real TTIR, native semantics, and independent CModel execution."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import triton
import triton.language as tl
import triton2tpu as t2t
from triton2tpu.api import load_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-dir', type=Path, required=True)
    parser.add_argument('--backend-python', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', checks=[], target='cv181x', mode='BF16',
                  python=sys.version, versions={name: importlib.metadata.version(name)
                  for name in ('triton', 'torch', 'numpy')})
    def save():
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    def record(name):
        report['checks'].append(name)
        save()
        print(name, flush=True)
    common = dict(backend_python=args.backend_python, native_dir=args.native_dir, finite_values=True)
    shape = (1, 1, 1, 1025)
    inputs = {'x': t2t.TensorSpec(shape), 'y': t2t.TensorSpec(shape)}
    x = ((np.arange(1025)%17)-8).astype(np.float32).reshape(shape)
    y = ((np.arange(1025)%7)-3).astype(np.float32).reshape(shape)
    def execute(folder, arrays, expected):
        data = folder/'example-input.npz'
        np.savez(data, **arrays)
        with (folder/'example-execution.log').open('w') as log:
            subprocess.run([str(args.backend_python), '-I', str(root/'examples/verify.py'),
                            '--model-dir', str(folder), '--input', str(data)],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        actual = np.load(folder/'validation/cmodel.logical.npz')
        graph = json.loads((folder/'graph.json').read_text())
        for label, values in expected.items():
            np.testing.assert_array_equal(actual[graph['output_names'][label]], values)
        backend = json.loads((folder/'backend-report.json').read_text())
        assert [s['name'] for s in backend['steps']] == ['native-model', 'top-opt', 'lowering', 'backend', 'codegen']
        assert not (folder/'cmodel.npz').exists()  # execution is confined to the example validation directory
    try:
        for entry, expected, count in [
            ('model', {'prediction': np.maximum(x+y, 0)}, 2),
            ('residual', {'prediction': np.maximum(x+y, 0)+x, 'branch': np.maximum(x+y, 0)}, 3),
        ]:
            folder = out/entry
            t2t.compile_source(root/'examples/generic_model/model.py', entry, inputs, folder, **common)
            native = json.loads((folder/'frontend.json').read_text())
            assert native['real_ttir_kernels'] == count
            assert all(n['op'] == 'kernel' for n in json.loads((folder/'graph.json').read_text())['nodes'][2:])
            assert all(k['native_proof']['status'] == 'passed' for k in native['kernels'])
            execute(folder, {'x': x, 'y': y}, expected)
            record(entry+' native/codegen/CModel exact')
        weights = dict(conv_W=np.zeros((2, 2, 3, 3), dtype=np.float32), conv_B=np.array([1, 2], dtype=np.float32),
                       fc_W=np.array([[1, 0], [0, 1], [1, -1]], dtype=np.float32), fc_B=np.array([0, 1, -2], dtype=np.float32))
        weights['conv_W'][0, 0, 1, 1] = weights['conv_W'][1, 1, 1, 1] = 1
        wx = np.broadcast_to(np.array([-2, 3], dtype=np.float32).reshape(1, 2, 1, 1), (1, 2, 5, 5)).copy()
        folder = out/'weighted'
        np.savez(out/'weights.npz', **weights)
        t2t.compile_source(root/'examples/generic_model/weighted.py', 'model', {'x': t2t.TensorSpec(wx.shape)},
                           folder, weights=out/'weights.npz', **common)
        native = json.loads((folder/'frontend.json').read_text())
        assert native['weights'] == 4 and native['real_ttir_kernels'] == 4 and native['explicit_views'] == 1
        execute(folder, {'x': wx}, {'logits': np.array([[-1, 6, -8]], dtype=np.float32),
                                   'features': np.array([[-1, 5]], dtype=np.float32)})
        record('Conv/MaxPool/AvgPool/flatten/FC frozen parameters exact')
        # Shared kernels, callable grid, different shape and constexpr defaults.
        folder = out/'different-shape'
        t2t.compile_source(root/'examples/generic_model/model.py', 'model',
                           {'x': t2t.TensorSpec((1, 1, 2, 128)), 'y': t2t.TensorSpec((1, 1, 2, 128))}, folder, **common)
        execute(folder, {'x': x[..., :256].reshape(1, 1, 2, 128), 'y': y[..., :256].reshape(1, 1, 2, 128)},
                {'prediction': np.maximum(x[..., :256]+y[..., :256], 0).reshape(1, 1, 2, 128)})
        record('static shape specialization without compiler edits')
        def native_rejection(label, source, mutate, diagnostic, finite=True):
            folder = out/label
            shutil.copytree(source, folder)
            mutate(folder)
            command = [str(args.native_dir.resolve()/'triton2tpu-compile'), '--source', str(folder),
                       '-o', str(folder/'rejected.mlir')]
            if finite:
                command.append('--finite-values')
            process = subprocess.run(command, capture_output=True, text=True)
            (folder/'diagnostic.log').write_text(process.stderr)
            assert process.returncode != 0 and diagnostic in process.stderr, process.stderr
            assert not (folder/'rejected.mlir').exists()
        def mutate_json(path, change):
            data = json.loads(path.read_text())
            change(data)
            path.write_text(json.dumps(data))
        first = json.loads((out/'model/source/graph.json').read_text())['nodes'][2]['name']
        native_rejection('wrong-destination', out/'model/source',
                         lambda p: mutate_json(p/'layers'/first/'contract.json',
                                               lambda c: c['arguments'].update(destination='x')),
                         'output argument binding')
        native_rejection('missing-finite-contract', out/'model/source', lambda p: None,
                         'model finite-values contract', finite=False)
        native_rejection('dynamic-constant', out/'weighted/source',
                         lambda p: mutate_json(p/'graph.json',
                                               lambda g: next(n for n in g['nodes'] if n['name']=='conv_W').update(op='input')),
                         'frozen graph weight')
        record('native output bindings, finite contracts and frozen parameter roles enforced')
        # Unsupported actual TTIR must fail in C++, even with a valid graph contract.
        @t2t.kernel(outputs='Z')
        @triton.jit
        def misleading_add(X, Z, N: tl.constexpr, BLOCK: tl.constexpr = 256):
            i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
            value = tl.load(X+i, i < N, other=0)
            tl.store(Z+i, value/(value+1), i < N)
        def unsupported(x):
            z = t2t.empty_like(x)
            misleading_add[(triton.cdiv(x.numel(), 256),)](x, z, N=x.numel())
            return z
        package = t2t.export_model(unsupported, {'x': inputs['x']}, out/'unsupported-source', finite_values=True)
        try:
            t2t.compile_model(package, out/'unsupported', backend_python=args.backend_python, native_dir=args.native_dir)
        except RuntimeError:
            assert 'unsupported Triton kernel' in (out/'unsupported/logs/native-model.log').read_text()
            assert not (out/'unsupported/model.cvimodel').exists()
        else:
            raise AssertionError('Unsupported division TTIR was accepted')
        record('unsupported TTIR rejected by native semantics')
        # No finite-value assumption is inferred merely from tensor shape or dtype.
        source = load_source(root/'examples/generic_model/model.py')
        package = t2t.export_model(source.model, inputs, out/'nonfinite-source')
        assert not json.loads((package/'graph.json').read_text())['finite_values']
        try:
            t2t.compile_model(package, out/'nonfinite', backend_python=args.backend_python, native_dir=args.native_dir)
        except RuntimeError:
            assert not (out/'nonfinite/model.cvimodel').exists()
        else:
            raise AssertionError('ReLU accepted without finite-values contract')
        record('finite-value assumptions remain explicit')
        def inplace(x):
            source.add[(5,)](x, x, x, N=x.numel())
            return x
        try:
            t2t.export_model(inplace, {'x': inputs['x']}, out/'inplace')
        except NotImplementedError as error:
            assert 'In-place' in str(error)
        else:
            raise AssertionError('In-place write accepted')
        def data_branch(x):
            if x:
                return x
        try:
            t2t.export_model(data_branch, {'x': inputs['x']}, out/'data-branch')
        except TypeError as error:
            assert 'Data-dependent' in str(error)
        else:
            raise AssertionError('Data-dependent control flow accepted')
        record('in-place updates and data-dependent control flow rejected')
        report['status'] = 'passed'
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        save()
    print('Passed: '+str(out/'report.json'), flush=True)


if __name__ == '__main__':
    main()
