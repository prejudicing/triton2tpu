"""Official ONNX -> CVIMODEL plus cold/resident board tests on fixed inputs."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from board_test import difference, sha, stats, write_json


def compile_onnx(out, request):
    import torch
    import onnx
    import onnxruntime as ort
    from triton2tpu._resnet.model import ResNet18

    torch.set_num_threads(4)
    inputs = np.load(request['inputs'], mmap_mode='r')[:request['count']]
    model = ResNet18().eval()
    model.load_state_dict(torch.load(request['checkpoint'], map_location='cpu', weights_only=True))
    with torch.inference_mode():
        torch.onnx.export(model, torch.from_numpy(inputs[:1].copy()), str(out/'model.onnx'),
                          dynamo=False, opset_version=13, input_names=['X'],
                          output_names=['logits'], do_constant_folding=True)
    onnx.checker.check_model(onnx.load(out/'model.onnx'))
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 4, 1
    session = ort.InferenceSession(str(out/'model.onnx'), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    logits = np.concatenate([session.run(['logits'], {'X': x[None]})[0] for x in inputs])
    cpu = np.load(request['cpu_logits'])[:request['count']]
    np.testing.assert_allclose(logits, cpu, atol=5e-4, rtol=5e-4)
    np.save(out/'onnx-logits.npy', logits)

    from triton2tpu.runtime_env import configure_backend
    from triton2tpu.official_backend import OfficialBackend
    toolkit = configure_backend()
    safe = os.environ['LD_LIBRARY_PATH']
    import tpu_mlir
    os.environ['LD_LIBRARY_PATH'] = safe
    from transform.OnnxConverter import OnnxConverter

    report = dict(status='running', checkpoint_sha256=sha(request['checkpoint']),
                  onnx_sha256=sha(out/'model.onnx'), chip='cv181x', mode='BF16',
                  input_shape=[1,3,224,224], opset=13, steps=[],
                  versions={name: importlib.metadata.version(name) for name in
                            ['torch', 'onnx', 'onnxruntime', 'tpu-mlir']},
                  ort_vs_cpu=[difference(a, b) for a, b in zip(logits, cpu)],
                  tpuc_opt_sha256=sha(toolkit/'bin/tpuc-opt'))

    def run(name, command):
        with (out/(name+'.log')).open('w') as log:
            result = subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT)
        report['steps'].append(dict(name=name, command=command, exit_code=result.returncode))
        write_json(out/'compile-report.json', report)
        result.check_returncode()

    try:
        os.chdir(out)
        converter = OnnxConverter('resnet18', str(out/'model.onnx'), [[1,3,224,224]],
                                  ['logits'], test_input=[])
        converter.generate_mlir('model.top_origin.mlir')
        # Same BF16/layer-group backend settings as the existing compiler route.
        OfficialBackend().compile(run)
        report.update(status='passed', model_sha256=sha(out/'model.cvimodel'),
                      model_bytes=(out/'model.cvimodel').stat().st_size)
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        write_json(out/'compile-report.json', report)


def summarize(out, report):
    lines = ['# 官方 ONNX 路线：实板冷启动与常驻', '',
             f'同一批 {report["count"]} 张图片，batch=1；状态：{report["status"]}。', '',
             '| 路线 | 冷启动进程平均 ms | 常驻 forward 平均 ms | 常驻请求含拷贝平均 ms |',
             '| --- | --- | --- | --- |']
    for name, modes in report['routes'].items():
        if 'cold' in modes and 'resident' in modes:
            lines.append(f'| {name} | {modes["cold"]["time_ms"]["mean"]:.3f} | '
                         f'{modes["resident"]["time_ms"]["mean"]:.3f} | '
                         f'{modes["resident"]["request_ms"]["mean"]:.3f} |')
    lines += ['', '| 路线 / 模式 | Top-1 | Top-5 | 平均 relative L2 vs CPU | 最大 relative L2 |',
              '| --- | --- | --- | --- | --- |']
    for name, modes in report['routes'].items():
        for mode, a in modes.items():
            lines.append(f'| {name}/{mode} | {a["top1"]:.2%} | {a["top5"]:.2%} | '
                         f'{a["vs_cpu"]["relative_l2"]["mean"]:.4%} | '
                         f'{a["vs_cpu"]["relative_l2"]["max"]:.4%} |')
    lines += ['', '| ONNX vs 编译器实板输出 | 平均 relative L2 | 最大 relative L2 | Top-1 一致率 |',
              '| --- | --- | --- | --- |']
    for mode, a in report['comparisons'].items():
        lines.append(f'| {mode} | {a["vs_compiler"]["relative_l2"]["mean"]:.4%} | '
                     f'{a["vs_compiler"]["relative_l2"]["max"]:.4%} | {a["top1_agreement"]:.2%} |')
    lines += ['', f'数值规则通过：{report["numerical_policy_passed"]}。']
    if 'cold_vs_resident_bitwise_equal' in report:
        lines += [f'ONNX 冷启动/常驻输出逐位一致：{report["cold_vs_resident_bitwise_equal"]}。']
    lines += ['', '两条板端路线的耗时来自各自独立轮次，未锁定频率，不把微小差别解释为性能提升。',
              '冷启动为官方 runner 新进程，含加载/文件IO/退出；常驻预热后计量阻塞Forward。',
              '全部在板端本地计时，不包含SSH/上传下载；保留文件缓存，内部BF16。', '',
              '误差、逐张记录、冷/常驻一致性和跨路线比较详见 report.json、samples.jsonl。']
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--reference', type=Path, default=ROOT/'output/resnet18-board-100')
    parser.add_argument('--baseline', type=Path, default=ROOT/'output/resnet18-cold-resident-100')
    parser.add_argument('--cpu-python', type=Path, default=ROOT/'.venv-cmodel/bin/python')
    parser.add_argument('--output', type=Path, default=ROOT/'output/resnet18-onnx-board-100')
    parser.add_argument('--host', default='192.168.42.1')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--warmup', type=int, default=3)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        compile_onnx(out, json.loads((out/'request.json').read_text()))
        return
    out.mkdir(parents=True, exist_ok=False)
    reference, baseline = args.reference.resolve(), args.baseline.resolve()
    original = json.loads((reference/'request.json').read_text())
    samples = json.loads((reference/'selection.json').read_text())[:args.limit]
    count = len(samples)
    request = dict(reference=str(reference), baseline=str(baseline),
                   inputs=str(reference/'inputs.npy'), cpu_logits=str(reference/'cpu-logits.npy'),
                   checkpoint=original['checkpoint'], count=count, warmup=args.warmup,
                   cpu_python=str(args.cpu_python.absolute()), host=args.host)
    write_json(out/'request.json', request)
    write_json(out/'selection.json', samples)
    inputs = np.load(request['inputs'], mmap_mode='r')[:count]
    expected = np.load(request['cpu_logits'])[:count]
    baseline_report = json.loads((baseline/'report.json').read_text())
    assert baseline_report['checkpoint_sha256'] == sha(request['checkpoint'])
    assert json.loads((baseline/'selection.json').read_text())[:count] == samples
    report = dict(status='running', count=count, completed_cold=0,
                  checkpoint_sha256=sha(request['checkpoint']), routes={}, comparisons={},
                  numerical_policy_passed=True, baseline=str(baseline),
                  baseline_model_sha256=baseline_report['model_sha256'],
                  policy=dict(min_cosine=.99, max_relative_l2=.05,
                              cross_route_min_cosine=.999, cross_route_max_relative_l2=.02))

    def save():
        write_json(out/'report.json', report)
        summarize(out, report)

    def aggregate(metrics):
        return {key: stats([m[key] for m in metrics]) for key in metrics[0]}

    def record(mode, logits, timing):
        np.testing.assert_equal(logits.shape, expected.shape)
        metrics = [difference(a, b) for a, b in zip(logits, expected)]
        top5 = np.argsort(-logits, axis=1, kind='stable')[:,:5]
        labels = np.array([s['label'] for s in samples])
        a = dict(top1=float(np.mean(top5[:,0] == labels)),
                 top5=float(np.mean(np.any(top5 == labels[:,None], axis=1))),
                 vs_cpu=aggregate(metrics),
                 time_ms=stats(np.array(timing['process_seconds' if mode == 'cold' else 'forward_seconds'])*1000),
                 timing=timing)
        if mode == 'resident':
            a['request_ms'] = stats(np.array(timing['request_seconds'])*1000)
        passed = all(m['relative_l2'] <= .05 and m['cosine'] >= .99 for m in metrics)
        a['numerical_policy_passed'] = passed
        report['numerical_policy_passed'] &= passed
        report['routes'].setdefault('onnx', {})[mode] = a
        np.save(out/f'onnx-{mode}-logits.npy', logits)
        base = np.load(baseline/f'board-{mode}-logits.npy')[:count]
        cross = [difference(a, b) for a, b in zip(logits, base)]
        rule = all(m['relative_l2'] <= .02 and m['cosine'] >= .999 for m in cross)
        report['comparisons'][mode] = dict(vs_compiler=aggregate(cross),
                    numerical_policy_passed=rule,
                    top1_agreement=float(np.mean(logits.argmax(1) == base.argmax(1))))
        report['numerical_policy_passed'] &= rule
        for i, row in enumerate(rows):
            row[mode] = dict(vs_cpu=metrics[i], vs_compiler=cross[i], top5=top5[i].tolist())
        save()

    rows = [dict(index=i, id=s['id'], label=s['label']) for i, s in enumerate(samples)]
    save()
    try:
        with (out/'export-compile.log').open('w') as log:
            subprocess.run([str(args.cpu_python.absolute()), str(Path(__file__).resolve()),
                            '--worker', '--output', str(out)], stdout=log, stderr=subprocess.STDOUT, check=True)
        compiled = json.loads((out/'compile-report.json').read_text())
        report['compile'] = compiled
        from tools.board import BoardSession
        board = BoardSession(args.host, sdk=original['sdk'], output=out/'board')
        with board.load(out/'model.cvimodel') as model:
            print(f'ONNX board resident: {count} images', flush=True)
            logits, timing = model.run_batch(inputs, warmup=args.warmup)
            record('resident', logits, timing)
            logits, times, details = [], [], []
            for i in range(count):
                values = model.run({'X': inputs[i:i+1]}, profile=True)
                raw, = values.values()
                np.testing.assert_equal(raw.shape, (1,1000,1,1))
                np.testing.assert_equal(raw.dtype, np.dtype('float32'))
                logits.append(raw.reshape(1,1000))
                detail = json.loads((model.last_run/'report.json').read_text())
                details.append(detail)
                times.append(detail['board']['runner_wall_seconds'])
                report['completed_cold'] = i+1
                save()
                if (i+1) % 5 == 0 or i+1 == count:
                    print(f'ONNX cold {i+1}/{count}: {times[-1]*1000:.1f}ms', flush=True)
            cold = np.concatenate(logits)
            record('cold', cold, dict(process_seconds=times, details=details))
        resident = np.load(out/'onnx-resident-logits.npy')
        report['cold_vs_resident_bitwise_equal'] = bool(np.array_equal(cold, resident))
        report['numerical_policy_passed'] &= report['cold_vs_resident_bitwise_equal']
        # Existing compiler figures are retained as an explicitly historical baseline.
        previous = report['routes']['compiler_previous_run'] = {}
        labels = np.array([sample['label'] for sample in samples])
        for mode in ('cold', 'resident'):
            logits = np.load(baseline/f'board-{mode}-logits.npy')[:count]
            top5 = np.argsort(-logits, axis=1, kind='stable')[:,:5]
            timing = baseline_report['routes']['board'][mode]['timings']
            key = 'process_seconds' if mode == 'cold' else 'forward_seconds'
            previous[mode] = dict(time_ms=stats(np.array(timing[key][:count])*1000),
                                  top1=float(np.mean(top5[:,0] == labels)),
                                  top5=float(np.mean(np.any(top5 == labels[:,None], axis=1))),
                                  vs_cpu=aggregate([difference(a, b) for a, b in zip(logits, expected)]))
            if mode == 'resident':
                previous[mode]['request_ms'] = stats(np.array(timing['request_seconds'][:count])*1000)
        (out/'samples.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        report['status'] = 'completed'
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
