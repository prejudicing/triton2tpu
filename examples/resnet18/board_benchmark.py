"""Compare process-cold and resident ResNet18 execution on identical samples."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.board import BoardSession
from board_test import difference, sha, stats, write_json


def summary(out, report):
    lines = ['# ResNet18 冷启动 / 常驻对比', '',
             f'同一批 {report["count"]} 张图片，batch=1；冷启动逐张新建进程，常驻预热后逐张执行。', '',
             '| 路线 | 冷启动完整进程 平均 ms | 常驻 forward 平均 ms | 常驻请求含数据拷贝 平均 ms |',
             '| --- | --- | --- | --- |']
    for route in ('cpu', 'torch_gpu', 'triton_gpu', 'board'):
        a = report['routes'].get(route, {})
        if 'cold' in a and 'resident' in a:
            lines.append(f'| {route} | {a["cold"]["process_ms"]["mean"]:.3f} | '
                         f'{a["resident"]["forward_ms"]["mean"]:.3f} | '
                         f'{a["resident"]["request_ms"]["mean"]:.3f} |')
    lines += ['', '| 路线 / 模式 | Top-1 | Top-5 | 平均 relative L2 vs CPU | 最大 relative L2 |',
              '| --- | --- | --- | --- | --- |']
    for route, modes in report['routes'].items():
        for mode, a in modes.items():
            lines.append(f'| {route} / {mode} | {a["accuracy"]["top1"]:.2%} | '
                         f'{a["accuracy"]["top5"]:.2%} | {a["relative_l2"]["mean"]:.4%} | '
                         f'{a["relative_l2"]["max"]:.4%} |')
    lines += ['', report['timing_policy'], '',
              'CPU/GPU 冷启动包括 Python/框架导入及解释器退出；板端冷启动为官方 C++ runner 进程。',
              '这是各部署方案的进程冷启动成本，不是相同软件栈下的硬件速度对比。',
              '冷启动没有清理操作系统文件缓存或 Triton 磁盘编译缓存；首次 JIT 不计入此缓存已准备的场景。',
              'CPU 为 FP32，CUDA 为 FP32 且关闭 TF32，TPU 内部 BF16；SSH、上传下载及图片预处理不在表中。']
    if 'cold_vs_resident' in report:
        lines += ['', '## 同一路线冷启动 / 常驻输出核对', '',
                  '| 路线 | 验收通过 | 逐位相同 | 最大绝对误差 |', '| --- | --- | --- | --- |']
        for route, a in report['cold_vs_resident'].items():
            lines.append(f'| {route} | {a["passed"]} | {a["bitwise_equal"]} | {a["max_abs_error"]:.9g} |')
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')


def compare_modes(out, report):
    comparisons = {}
    for route in ('cpu', 'torch_gpu', 'triton_gpu', 'board'):
        cold = np.load(out/f'{route}-cold-logits.npy')
        resident = np.load(out/f'{route}-resident-logits.npy')
        metrics = [difference(a, b) for a, b in zip(cold, resident)]
        equal = bool(np.array_equal(cold, resident))
        passed = equal if route == 'board' else bool(np.allclose(cold, resident, atol=5e-4, rtol=5e-4))
        comparisons[route] = dict(bitwise_equal=equal, passed=passed,
                                  max_abs_error=max(m['max_abs_error'] for m in metrics),
                                  max_relative_l2=max(m['relative_l2'] for m in metrics))
        report['numerical_policy_passed'] &= passed
    report['cold_vs_resident'] = comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', type=Path, default=ROOT/'output/resnet18-board-100')
    parser.add_argument('--output', type=Path, default=ROOT/'output/resnet18-cold-resident-100')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--cpu-python', type=Path, default=ROOT/'.venv-cmodel/bin/python')
    parser.add_argument('--host', default='192.168.42.1')
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    reference = args.reference.resolve()
    old = json.loads((reference/'request.json').read_text())
    samples = json.loads((reference/'selection.json').read_text())[:args.limit]
    count = len(samples)
    inputs = np.load(reference/'inputs.npy', mmap_mode='r')[:count]
    expected = np.load(reference/'cpu-logits.npy')[:count]
    request = dict(checkpoint=old['checkpoint'], weights=old['weights'],
                   inputs=str(reference/'inputs.npy'), count=count, warmup=args.warmup,
                   cpu_threads=old['cpu_threads'], cpu_python=str(args.cpu_python.absolute()),
                   gpu_python=sys.executable)
    write_json(out/'request.json', request)
    write_json(out/'selection.json', samples)
    report = dict(status='running', count=count, routes={},
                  source_reference=str(reference), model_sha256=sha(old['model']),
                  checkpoint_sha256=sha(old['checkpoint']), weights_sha256=sha(old['weights']),
                  timing_policy='Cold: parent-side process spawn through exit; no warmup. '
                                'Resident: synchronous forward, and separately input-copy + forward + '
                                f'output-copy, after {args.warmup} warmups. Board timing is local to board; no SSH subtraction.',
                  numerical_policy_passed=True, completed_cold={})
    worker = Path(__file__).with_name('benchmark_worker.py')

    def save():
        write_json(out/'report.json', report)
        summary(out, report)

    def record(route, mode, logits, timing):
        np.testing.assert_equal(logits.shape, expected.shape)
        measures = [difference(a, b) for a, b in zip(logits, expected)]
        top5 = np.argsort(-logits, axis=1, kind='stable')[:, :5]
        labels = np.array([s['label'] for s in samples])
        a = dict(accuracy=dict(top1=float(np.mean(top5[:,0] == labels)),
                               top5=float(np.mean(np.any(top5 == labels[:,None], axis=1)))),
                 relative_l2=stats([m['relative_l2'] for m in measures]),
                 max_abs_error=stats([m['max_abs_error'] for m in measures]),
                 cosine=stats([m['cosine'] for m in measures]), timings=timing)
        a['numerical_policy_passed'] = (all(m['cosine'] >= .99 and m['relative_l2'] <= .05 for m in measures)
                                        if route == 'board' else
                                        bool(np.allclose(logits, expected, atol=5e-4, rtol=5e-4)))
        if mode == 'cold':
            a['process_ms'] = stats(np.array(timing['process_seconds'])*1000)
        else:
            a['forward_ms'] = stats(np.array(timing['forward_seconds'])*1000)
            a['request_ms'] = stats(np.array(timing['request_seconds'])*1000)
        np.save(out/f'{route}-{mode}-logits.npy', logits)
        write_json(out/f'{route}-{mode}-errors.json', measures)
        report['routes'].setdefault(route, {})[mode] = a
        report['numerical_policy_passed'] &= a['numerical_policy_passed']
        save()

    def run_host(route, mode, index=None):
        python = str(args.cpu_python.absolute()) if route == 'cpu' else sys.executable
        command = [str(python), str(worker), '--directory', str(out), '--route', route, '--mode', mode]
        stem = f'{route}-{mode}'
        if index is not None:
            command += ['--index', str(index)]
            stem += f'-{index:03d}'
        with (out/(stem+'.log')).open('w') as stream:
            start = time.perf_counter()
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
            seconds = time.perf_counter()-start
        return (np.load(out/(stem+'-logits.npy')),
                json.loads((out/(stem+'-timing.json')).read_text()), seconds)

    save()
    try:
        # Run devices sequentially; do not compete for CPU/GPU/TPU during timing.
        for route in ('cpu', 'torch_gpu', 'triton_gpu'):
            print(f'{route}: resident {count} samples', flush=True)
            logits, timing, _ = run_host(route, 'resident')
            record(route, 'resident', logits, timing)
        board = BoardSession(args.host, sdk=old['sdk'], output=out/'board')
        with board.load(old['model']) as model:
            print(f'board: resident {count} samples', flush=True)
            logits, timing = model.run_batch(inputs, warmup=args.warmup)
            record('board', 'resident', logits, timing)
        for route in ('cpu', 'torch_gpu', 'triton_gpu'):
            times, logits, details = [], [], []
            for i in range(count):
                value, timing, seconds = run_host(route, 'cold', i)
                logits.append(value)
                times.append(seconds)
                details.append(timing)
                report['completed_cold'][route] = i+1
                write_json(out/'report.json', report)
                if (i+1) % 5 == 0 or i+1 == count:
                    print(f'{route}: cold {i+1}/{count}, process={seconds*1000:.1f}ms', flush=True)
            record(route, 'cold', np.concatenate(logits), dict(process_seconds=times, details=details))
        with board.load(old['model']) as model:
            times, logits, details = [], [], []
            for i in range(count):
                value = model.run({'X': inputs[i:i+1]}, profile=True)['logits_f32']
                logits.append(value.reshape(1, 1000))
                timing = json.loads((model.last_run/'report.json').read_text())
                times.append(timing['board']['runner_wall_seconds'])
                details.append(timing)
                report['completed_cold']['board'] = i+1
                write_json(out/'report.json', report)
                if (i+1) % 5 == 0 or i+1 == count:
                    print(f'board: cold {i+1}/{count}, process={times[-1]*1000:.1f}ms', flush=True)
            record('board', 'cold', np.concatenate(logits), dict(process_seconds=times, details=details))
        compare_modes(out, report)
        report['status'] = 'completed'
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
