"""只用真实 warmup TTIR 验证转换拒绝条件，不执行非法访存 Kernel。"""
import argparse
import json
from pathlib import Path

import torch

from adapter import analyze, Unsupported
from kernels import pointwise, strided, incomplete_store, sine, reduction
from run import contract


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    x = torch.arange(1025, device='cuda', dtype=torch.float32)
    y, z = torch.empty_like(x), torch.empty_like(x)
    tests = [
        ('strided_load', strided, (5,), {}, '有序、完整且无冲突覆盖'),
        ('incomplete_store', incomplete_store, (5,), {}, '有序、完整且无冲突覆盖'),
        ('incomplete_grid', pointwise, (4,), {'OP': 0}, '有序、完整且无冲突覆盖'),
        ('unsupported_sine', sine, (5,), {}, '尚未支持的 TTIR 操作'),
        ('unsupported_reduction', reduction, (5,), {}, '带 region 的归约'),
    ]
    report = {'export': 'real Triton warmup, no GPU launch for rejected kernels', 'cases': []}
    for name, kernel, grid, constexpr, diagnosis in tests:
        case = output / name
        case.mkdir()
        compiled = kernel.warmup(x, y, z, 1025, 256, grid=grid, **constexpr)
        ttir = case / 'kernel.ttir'
        ttir.write_text(compiled.asm['ttir'])
        interface = contract(1025, grid)
        (case / 'contract.json').write_text(json.dumps(interface, indent=2))
        try:
            analyze(ttir, interface)
        except Unsupported as error:
            assert diagnosis in str(error), str(error)
            (case / 'diagnosis.txt').write_text(str(error)+'\n')
            report['cases'].append({'case': name, 'rejected': True, 'diagnosis': str(error)})
        else:
            raise AssertionError(f'{name} 应当被拒绝')
    # 即使契约标签写成 Add，真正的 Sub SSA 仍恢复为 Sub，不能按名字替换操作。
    compiled = pointwise.warmup(x, y, z, 1025, 256, OP=1, grid=(5,))
    path = output / 'renamed_sub.ttir'
    path.write_text(compiled.asm['ttir'])
    interface = contract(1025, (5,))
    interface['case'] = 'add'
    interface['specialization'] = {'OP': 0}
    graph = analyze(path, interface)
    assert graph['nodes'][-1]['op'] == 'Sub'
    (output / 'renamed_sub.graph.json').write_text(json.dumps(graph, indent=2))
    report['ssa_over_labels'] = True
    report['status'] = 'passed'
    (output / 'report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
