"""Run real TTIR through the C++ pass, official Top/Tpu backend, and CModel."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from official_backend import OfficialBackend

PROJECT = Path(__file__).resolve().parents[2]


OPS = {'add':np.add, 'sub':np.subtract, 'mul':np.multiply,
       'relu':lambda x,y:np.maximum(x,0), 'add_relu':lambda x,y:np.maximum(x+y,0)}


def main(default_ops=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiler', type=Path, default=PROJECT/'compiler/build/triton2tpu-opt')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ops', nargs='+', choices=list(OPS), default=list(OPS) if default_ops is None else default_ops)
    args = parser.parse_args()
    output, compiler = args.output.resolve(), args.compiler.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = output/'sources'
    shutil.copytree(PROJECT/'compiler/include', sources/'include')
    shutil.copytree(PROJECT/'compiler/lib', sources/'lib')
    shutil.copytree(PROJECT/'compiler/tools', sources/'tools')
    shutil.copytree(PROJECT/'compiler/test', sources/'test', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(PROJECT/'compiler/scripts',sources/'scripts',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(__file__, sources/'validate_pointwise.py')
    shutil.copy2(Path(__file__).with_name('official_backend.py'),sources/'official_backend.py')
    shutil.copy2(PROJECT/'compiler/CMakeLists.txt', sources/'CMakeLists.txt')
    shutil.copy2(PROJECT/'compiler/build/CMakeCache.txt', sources/'CMakeCache.txt')
    for name in ('pyproject.toml','uv.lock'):
        shutil.copy2(PROJECT/'01-environment-validation/environments/cmodel'/name, sources/name)
    backend = OfficialBackend()
    env = os.environ.copy()
    report = {'status':'running', 'compiler':str(compiler),
              'compiler_sha256':hashlib.sha256(compiler.read_bytes()).hexdigest(),
              'compiler_version':subprocess.check_output([str(compiler),'--version'],text=True),
              'versions':{name:importlib.metadata.version(name) for name in ('tpu-mlir','numpy')},
              'upstream_commit':'ecc9dd6c32e79517807610c51a9bbfdd66c41029',
              'chip':'cv181x', 'mode':'BF16',
              'conversion':'C++ MLIR Pass/RewritePattern; no Python TTIR analysis or Top builder',
              'numeric_scope':'finite small integers exactly representable in BF16; no NaN/signed-zero bit-level equivalence claimed',
              'cases':[]}

    def save():
        (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')

    for operation, n in [(op,n) for op in args.ops for n in (256,1025)]:
        directory = output/f'{operation}-{n}'
        directory.mkdir()
        source = PROJECT/f'03-ttir-to-cmodel/results/verified/{operation}-n{n}'
        for name in ('kernel.ttir', 'contract.json', 'inputs.npz'):
            shutil.copy2(source/name, directory/name)
        np.savez(directory/'weights.npz')
        contract = json.loads((directory/'contract.json').read_text())
        item = {'operation':operation, 'n':n, 'status':'running', 'steps':[],
                'ttir_sha256':hashlib.sha256((directory/'kernel.ttir').read_bytes()).hexdigest()}
        report['cases'].append(item)

        def run(name, command):
            with (directory/(name+'.log')).open('w') as log:
                p = subprocess.run(command, cwd=directory, env=env, stdout=log, stderr=subprocess.STDOUT)
            item['steps'].append({'name':name, 'argv':command, 'exit_code':p.returncode})
            if p.returncode:
                item.update(status='failed', failed_step=name)
                report['status'] = 'failed'
            save()
            p.check_returncode()

        run('native-pass', [str(compiler), 'kernel.ttir', '--convert-ttir-to-top='+
            f"num-elements={n} grid={contract['grid'][0]} block={contract['block']} disjoint-io={str(contract['aliasing']=='disjoint').lower()} finite-values={str(contract['numeric_scope'].startswith('finite')).lower()}",
            '--mlir-print-debuginfo', '-o', 'model.top_origin.mlir'])
        backend.compile(run)
        x = np.load(directory/'inputs.npz')
        expected = OPS[operation](x['X'],x['Y'])
        item['comparisons'] = {}
        for stage in ('top','tpu','cmodel'):
            run(stage,backend.inference_command(stage))
            values = np.load(directory/(stage+'.npz'))
            actual = values['result']
            np.testing.assert_array_equal(actual, expected)
            item['comparisons'][stage] = {'exact_equal':True, 'shape':list(actual.shape),
                                         'max_abs_error':float(np.max(np.abs(actual-expected)))}
        # Retained real Triton GPU output is an independent upstream baseline.
        old = np.load(source/'gpu-output.npy')
        np.testing.assert_array_equal(old.reshape(expected.shape), expected)
        item.update(status='passed', gpu_exact=True,
                    gpu_output_sha256=hashlib.sha256((source/'gpu-output.npy').read_bytes()).hexdigest(),
                    model_sha256=hashlib.sha256((directory/'model.cvimodel').read_bytes()).hexdigest())
        save()
        print(f'{operation} N={n}: native TTIR->Top, official Top/Tpu/CModel exact', flush=True)
    report['status'] = 'passed'
    save()


if __name__ == '__main__':
    main()
