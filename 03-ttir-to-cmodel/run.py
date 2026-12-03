"""真实 Triton → TTIR → Top → CV181X CModel 最小闭环。"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import torch
import triton

from adapter import analyze
from kernels import pointwise

PROJECT = Path(__file__).resolve().parents[1]
OPS = {'add': 0, 'sub': 1, 'mul': 2, 'relu': 3, 'add_relu': 4}
REFERENCES = {'add': np.add, 'sub': np.subtract, 'mul': np.multiply,
              'relu': lambda x, y: np.maximum(x, 0),
              'add_relu': lambda x, y: np.maximum(x+y, 0)}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def contract(n, grid):
    return {'n': n, 'block': 256, 'grid': list(grid), 'dtype': 'float32', 'aliasing': 'disjoint',
            'layout': 'contiguous', 'logical_shape': [1, 1, 1, n],
            'arguments': [{'name': name, 'role': role, 'signature': '*fp32'} for name, role in
                          [('X', 'input'), ('Y', 'input'), ('Z', 'output')]],
            'numeric_scope': 'finite small integers; inputs and results exactly representable in BF16',
            'comparison': 'exact shape and element equality'}


def evaluate(graph, inputs):
    values = {}
    for node in graph['nodes']:
        if node['op'] == 'input':
            values[node['name']] = inputs[node['name']]
        else:
            operands = [values[name] for name in node['inputs']]
            function = {'Add': np.add, 'Sub': np.subtract, 'Mul': np.multiply,
                        'Relu': lambda x: np.maximum(x, 0)}[node['op']]
            values[node['name']] = function(*operands)
    return values[graph['result']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ops', nargs='+', choices=OPS, default=list(OPS))
    parser.add_argument('--sizes', nargs='+', type=int, default=[256, 1025])
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = output / 'sources'
    sources.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copy2(path, sources / path.name)
    for name, path in [('gpu', PROJECT), ('cmodel', PROJECT / '01-environment-validation/environments/cmodel')]:
        for file in ['pyproject.toml', 'uv.lock']:
            shutil.copy2(path / file, sources / f'{name}-{file}')
    report = {'command': [sys.executable, *sys.argv], 'python': sys.version,
              'platform': platform.platform(), 'torch': torch.__version__,
              'torch_git': torch.version.git_version, 'triton': triton.__version__,
              'gpu': torch.cuda.get_device_name(0), 'cuda': torch.version.cuda,
              'cases': [], 'status': 'running'}
    write_json(output / 'report.json', report)
    for operation in args.ops:
        for n in args.sizes:
            case = output / f'{operation}-n{n}'
            case.mkdir()
            item = {'case': case.name, 'status': 'running'}
            report['cases'].append(item)
            try:
                indices = np.arange(n)
                x_host = ((indices % 17)-8).astype(np.float32)
                y_host = ((indices % 11)-5).astype(np.float32)
                x, y = torch.from_numpy(x_host).cuda(), torch.from_numpy(y_host).cuda()
                z = torch.empty_like(x)
                grid = (triton.cdiv(n, 256),)
                compiled = pointwise[grid](x, y, z, n, 256, OPS[operation])
                torch.cuda.synchronize()
                (case / 'kernel.ttir').write_text(compiled.asm['ttir'])
                interface = contract(n, grid)
                interface['specialization'] = {'N': n, 'BLOCK': 256, 'OP': OPS[operation]}
                write_json(case / 'contract.json', interface)
                shape = (1, 1, 1, n)
                inputs = {'X': x_host.reshape(shape), 'Y': y_host.reshape(shape)}
                reference = REFERENCES[operation](x_host, y_host).reshape(shape)
                np.savez(case / 'inputs.npz', **inputs)
                np.save(case / 'reference.npy', reference)
                actual = z.cpu().numpy().reshape(shape)
                np.save(case / 'gpu-output.npy', actual)
                np.testing.assert_array_equal(actual, reference)
                graph = analyze(case / 'kernel.ttir', interface)
                write_json(case / 'graph.json', graph)
                np.savez(case / 'weights.npz')
                np.savez(case / 'reference.npz', **{graph['result']: reference})
                graph_actual = evaluate(graph, inputs)
                np.save(case / 'graph-output.npy', graph_actual)
                np.testing.assert_array_equal(graph_actual, reference)
                command = ['bash', str(PROJECT / '01-environment-validation/scripts/cmodel.sh'),
                           'python', str(Path(__file__).parent / 'tpu_backend.py'), '--case', str(case)]
                with (case / 'target.log').open('w') as log:
                    result = subprocess.run(command, cwd=PROJECT, stdout=log, stderr=subprocess.STDOUT)
                item.update({'target_command': command, 'target_exit_code': result.returncode})
                result.check_returncode()
                np.testing.assert_array_equal(np.load(case / 'actual.npy'), actual)
                item.update({'status': 'passed', 'gpu_exact_equal': True, 'graph_exact_equal': True,
                             'cmodel_matches_gpu': True, 'max_abs_error': 0.0,
                             'ttir_sha256': hashlib.sha256((case / 'kernel.ttir').read_bytes()).hexdigest()})
                print(f'{case.name}: GPU → TTIR → Top → CModel passed', flush=True)
            except Exception as error:
                item.update({'status': 'failed', 'error': str(error)})
                report['status'] = 'failed'
                raise
            finally:
                write_json(output / 'report.json', report)
    report['status'] = 'passed'
    write_json(output / 'report.json', report)
    index = ['# TTIR → CModel 产物索引', '', '| 案例 | TTIR | 输入契约 | SSA Tensor 图与证明 | 原始 Top | 最终 IR | 模型 | 目标报告 |', '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for item in report['cases']:
        name = item['case']
        files = [('TTIR', 'kernel.ttir'), ('contract', 'contract.json'), ('graph', 'graph.json'),
                 ('Top', 'kernel.top_origin.mlir'), ('final', 'kernel.final.mlir'),
                 ('cvimodel', 'kernel.cvimodel'), ('report', 'target-report.json')]
        index.append('| '+name+' | '+' | '.join(f'[{label}]({name}/{file})' for label, file in files)+' |')
    (output / 'INDEX.md').write_text('\n'.join(index)+'\n')


if __name__ == '__main__':
    main()
