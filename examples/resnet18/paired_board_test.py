"""Fresh ONNX and TTIR compilations, identical ImageNetV2 inputs, two board modes."""
import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from board_test import difference, reference_worker, sha, stats, write_json
from onnx_board_test import compile_onnx
from tools.board import BoardSession


def compressed_inputs(inputs, path):
    data = memoryview(inputs).cast('B')
    with gzip.open(path, 'wb', compresslevel=1) as stream:
        stream.write(data)
    return hashlib.sha256(data).hexdigest()


def run_mode(model, shared, mode, count, out, warmup, save):
    board = model.board
    remote = model.remote
    local = model.directory
    timing_name, output_name = mode + '.json', mode + '.bin'
    if mode == 'resident':
        args = ['python3', remote + '/resident_runner.py', '--model', remote + '/model.cvimodel',
                '--input', remote + '/inputs.bin.gz', '--output', remote + '/' + output_name,
                '--timing', remote + '/' + timing_name, '--count', str(count),
                '--warmup', str(warmup), '--library', board.sdk + '/lib/libcviruntime.so']
    else:
        args = ['python3', remote + '/cold_runner.py', '--runner', board.sdk + '/bin/model_runner',
                '--model', remote + '/model.cvimodel', '--input', remote + '/inputs.bin.gz',
                '--output', remote + '/' + output_name, '--timing', remote + '/' + timing_name,
                '--count', str(count), '--shape', '1', '3', '224', '224']
    command = f'cd {shlex.quote(board.sdk)} && . ./envs_tpu_sdk.sh && ' + shlex.join(args)
    save(mode, str(local / (mode + '.log')))
    board._ssh(command, local / (mode + '.log'))
    for name in (output_name, timing_name):
        board._download(remote + '/' + name, local / name, local / (name + '.download.log'))
    if mode == 'cold':
        board._download(remote + '/cold-processes.log', local / 'cold-processes.log',
                        local / 'cold-processes.download.log')
    outputs = np.fromfile(local / output_name, dtype=np.float32).reshape(count, 1000)
    timing = json.loads((local / timing_name).read_text())
    if mode == 'cold':
        assert timing['input_sha256'] == shared['raw_sha256']
    return outputs, timing


def upload_inputs(model, path):
    model.board._upload(path, model.remote + '/inputs.bin.gz', model.directory / 'upload-input.log')
    model.board._ssh('sha256sum ' + shlex.quote(model.remote + '/inputs.bin.gz'),
                     model.directory / 'input-sha256.log')
    expected = sha(path) + '  ' + model.remote + '/inputs.bin.gz'
    assert expected in (model.directory / 'input-sha256.log').read_text().splitlines()
    for worker in ('resident_runner.py', 'cold_runner.py'):
        model.board._upload(ROOT / 'tools/board' / worker, model.remote + '/' + worker,
                            model.directory / ('upload-' + worker + '.log'))


def summary(out, report):
    lines = [f'# ResNet18：{report["count"]}张配对实板实验', '',
             f'状态：{report["status"]}；样本数：{report["count"]}；batch=1；CV181X BF16。', '',
             '| 路线 | Top-1 | Top-5 | 冷启动进程平均ms | 常驻forward平均ms | 常驻请求含拷贝平均ms |',
             '| --- | --- | --- | --- | --- | --- |']
    for route, modes in report['routes'].items():
        if 'cold' in modes and 'resident' in modes:
            c, r = modes['cold'], modes['resident']
            lines.append(f'| {route} | {r["top1"]:.2%} | {r["top5"]:.2%} | '
                         f'{c["time_ms"]["mean"]:.3f} | {r["time_ms"]["mean"]:.3f} | '
                         f'{r["request_ms"]["mean"]:.3f} |')
    lines += ['', '同一checkpoint及ImageNetV2 balanced子集，每类一张；同一预处理输入。',
              '两条路线均本轮重新编译和运行，官方ONNX不经过TTIR Pass，不统一替换其BN折叠参数。',
              '冷启动逐张新建官方runner进程，含模型加载/文件IO/退出，保留OS文件缓存；',
              '常驻每模型注册一次，预热3次后逐张计量阻塞Forward及含拷贝请求。',
              '网络上传、无损解压和NPZ准备不在计时内。分路线依次运行，未锁频，不据微差宣称性能提升。']
    if report.get('comparisons'):
        lines += ['', '| 模式 | 两路线Top-1一致率 | 平均relativeL2 | 最大relativeL2 | 最低cosine |',
                  '| --- | --- | --- | --- | --- |']
        for mode, a in report['comparisons'].items():
            lines.append(f'| {mode} | {a["top1_agreement"]:.2%} | {a["relative_l2"]["mean"]:.4%} | '
                         f'{a["relative_l2"]["max"]:.4%} | {a["cosine"]["min"]:.9f} |')
    lines += ['', f'数值规则通过：{report["numerical_policy_passed"]}。',
              '完整误差/计时/原始输出、输入指纹和冷常一致性见report.json、samples.jsonl及board/。']
    (out / 'SUMMARY.md').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=ROOT / 'assets/weights/resnet18-f37072fd.pth')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/resnet18-paired-board-1000')
    parser.add_argument('--backend-python', type=Path, default=ROOT / '.venv-cmodel/bin/python')
    parser.add_argument('--native-dir', type=Path, default=ROOT / 'compiler/build/generic')
    parser.add_argument('--host', default='192.168.42.1')
    parser.add_argument('--sdk', default='/mnt/tpu/tpu-sdk-sg200x')
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--prepared', type=Path, help='Explicitly reuse completed model compilations and host references from an earlier attempt')
    parser.add_argument('--worker', choices=('cpu', 'gpu', 'onnx'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = args.output.resolve()
    if args.worker:
        if args.worker == 'onnx':
            compile_onnx(out / 'onnx', json.loads((out / 'request.json').read_text()))
        else:
            reference_worker(args.worker, out)
        return
    if args.dataset is None:
        parser.error('--dataset is required')
    out.mkdir(parents=True, exist_ok=False)
    records = [json.loads(s) for s in (args.dataset / 'subsets/balanced-1000.jsonl').read_text().splitlines()]
    samples = random.Random(args.seed).sample(records, args.count)
    assert len({s['id'] for s in samples}) == args.count
    assert len({s['label'] for s in samples}) == args.count
    write_json(out / 'selection.json', samples)
    request = dict(checkpoint=str(args.checkpoint.resolve()), dataset=str(args.dataset.resolve()),
                   inputs=str(out / 'inputs.npy'), cpu_logits=str(out / 'cpu-logits.npy'),
                   weights=str(out / 'compiler/weights.npz'), count=args.count,
                   warmup=3, cpu_threads=4, cpu_python=str(args.backend_python.absolute()),
                   host=args.host, sdk=args.sdk)
    write_json(out / 'request.json', request)
    report = dict(status='running', count=args.count, classes=len({s['label'] for s in samples}),
                  checkpoint_sha256=sha(args.checkpoint), routes={}, comparisons={},
                  numerical_policy_passed=True,
                  policy=dict(min_cosine=.99, max_relative_l2=.05,
                              cross_route_min_cosine=.999, cross_route_max_relative_l2=.02),
                  protocol='lossless compressed shared input, one model registration per resident run; '
                           'fresh official runner process per cold sample, preparation outside timing',
                  versions={k: importlib.metadata.version(k) for k in ('torch', 'triton', 'numpy')})

    def save(phase=None, log=None):
        if phase:
            report['phase'] = phase
        if log:
            report['active_log'] = log
        write_json(out / 'report.json', report)
        summary(out, report)

    def worker(kind, python):
        save('reference-' + kind)
        with (out / (kind + '-reference.log')).open('w') as log:
            subprocess.run([str(python), str(Path(__file__).resolve()), '--worker', kind,
                            '--output', str(out)], stdout=log, stderr=subprocess.STDOUT, check=True)

    rows = [dict(index=i, id=s['id'], label=s['label']) for i, s in enumerate(samples)]
    save()
    try:
        if args.prepared:
            prepared = args.prepared.resolve()
            assert json.loads((prepared / 'selection.json').read_text()) == samples
            old = json.loads((prepared / 'report.json').read_text())
            assert old['checkpoint_sha256'] == report['checkpoint_sha256']
            for route, proof in [('compiler', 'report.json'), ('onnx', 'compile-report.json')]:
                assert json.loads((prepared / route / proof).read_text())['status'] == 'passed'
                shutil.copytree(prepared / route, out / route)
            files = ('inputs.npy', 'cpu-logits.npy', 'torch_gpu-logits.npy', 'triton_gpu-logits.npy',
                     'cpu-reference.json', 'gpu-reference.json')
            report['prepared_source'] = str(prepared)
            report['prepared_files'] = {}
            for name in files:
                shutil.copyfile(prepared / name, out / name)
                report['prepared_files'][name] = sha(out / name)
                assert report['prepared_files'][name] == sha(prepared / name)
        else:
            import triton2tpu as t
            save('compile-ttir')
            t.compile_resnet18(args.checkpoint, out / 'compiler',
                              backend_python=args.backend_python, native_dir=args.native_dir)
            for kind, python in [('cpu', args.backend_python), ('gpu', Path(sys.executable))]:
                worker(kind, python)
        for name in ('torch_gpu', 'triton_gpu'):
            np.testing.assert_allclose(np.load(out / (name + '-logits.npy')),
                                       np.load(out / 'cpu-logits.npy'), atol=5e-4, rtol=5e-4)
        if not args.prepared:
            (out / 'onnx').mkdir()
            worker('onnx', args.backend_python)
        inputs = np.load(out / 'inputs.npy', mmap_mode='r')
        expected = np.load(out / 'cpu-logits.npy')
        labels = np.array([s['label'] for s in samples])
        top5 = np.argsort(-expected, axis=1, kind='stable')[:, :5]
        report['cpu_reference'] = dict(top1=float(np.mean(top5[:, 0] == labels)),
                                      top5=float(np.mean(np.any(top5 == labels[:, None], axis=1))))
        for r in ('compiler', 'onnx'):
            report.setdefault('models', {})[r] = dict(sha256=sha(out / r / 'model.cvimodel'),
                bytes=(out / r / 'model.cvimodel').stat().st_size)
        data = out / 'inputs.bin.gz'
        raw_sha = compressed_inputs(inputs, data)
        report['script_sha256'] = {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(), ROOT/'tools/board/cold_runner.py', ROOT/'tools/board/resident_runner.py')}
        report['inputs'] = dict(raw_sha256=raw_sha, gzip_sha256=sha(data),
                               raw_bytes=inputs.nbytes, gzip_bytes=data.stat().st_size)
        # Check the new gzip / batched cold protocol against the old single-run
        # official runner on two real images before the full experiment.
        smoke_data = out / 'smoke-inputs.bin.gz'
        smoke_sha = compressed_inputs(inputs[:2], smoke_data)
        board = BoardSession(args.host, sdk=args.sdk, output=out / 'smoke-board')
        board._ssh('uname -a; sha256sum ' + shlex.quote(args.sdk+'/bin/model_runner') + ' ' + shlex.quote(args.sdk+'/lib/libcviruntime.so'), out/'board-environment.log')
        for route in ('compiler', 'onnx'):
            save('smoke-' + route)
            with board.load(out / route / 'model.cvimodel') as model:
                upload_inputs(model, smoke_data)
                result = {}
                for mode in ('resident', 'cold'):
                    result[mode], _ = run_mode(model, {'raw_sha256': smoke_sha}, mode, 2, out, 3, save)
                legacy = []
                for x in inputs[:2]:
                    value, = model.run({'X': x[None]}).values()
                    legacy.append(value.reshape(1, 1000))
                np.testing.assert_array_equal(result['resident'], np.concatenate(legacy))
                np.testing.assert_array_equal(result['cold'], result['resident'])
            report.setdefault('protocol_smoke', {})[route] = 'bitwise-equal-to-single-runner'
            save()

        board = BoardSession(args.host, sdk=args.sdk, output=out / 'board')
        for route in ('compiler', 'onnx'):
            save('upload-' + route)
            with board.load(out / route / 'model.cvimodel') as model:
                upload_inputs(model, data)
                for mode in ('resident', 'cold'):
                    print(route, mode, args.count, 'images', flush=True)
                    def progress(phase, log):
                        save(route + '-' + phase, log)
                    logits, timing = run_mode(model, report['inputs'], mode, args.count, out, 3, progress)
                    np.save(out / f'{route}-{mode}-logits.npy', logits)
                    metrics = [difference(a, b) for a, b in zip(logits, expected)]
                    top5 = np.argsort(-logits, axis=1, kind='stable')[:, :5]
                    passed = all(m['relative_l2'] <= .05 and m['cosine'] >= .99 for m in metrics)
                    a = dict(top1=float(np.mean(top5[:, 0] == labels)),
                             top5=float(np.mean(np.any(top5 == labels[:, None], axis=1))),
                             vs_cpu={k: stats([m[k] for m in metrics]) for k in metrics[0]},
                             time_ms=stats(np.array(timing['forward_seconds' if mode == 'resident' else 'process_seconds']) * 1000),
                             timing=timing, numerical_policy_passed=passed)
                    if mode == 'resident':
                        a['request_ms'] = stats(np.array(timing['request_seconds']) * 1000)
                    report['routes'].setdefault(route, {})[mode] = a
                    report['numerical_policy_passed'] &= passed
                    for i, row in enumerate(rows):
                        row[route + '_' + mode] = dict(top5=top5[i].tolist(), vs_cpu=metrics[i])
                    save()
            c = np.load(out / f'{route}-cold-logits.npy')
            r = np.load(out / f'{route}-resident-logits.npy')
            report.setdefault('cold_vs_resident_bitwise_equal', {})[route] = bool(np.array_equal(c, r))
            report['numerical_policy_passed'] &= bool(np.array_equal(c, r))
            save()
        for mode in ('resident', 'cold'):
            a = np.load(out / f'onnx-{mode}-logits.npy')
            b = np.load(out / f'compiler-{mode}-logits.npy')
            metrics = [difference(x, y) for x, y in zip(a, b)]
            passed = all(m['relative_l2'] <= .02 and m['cosine'] >= .999 for m in metrics)
            report['comparisons'][mode] = dict(
                **{k: stats([m[k] for m in metrics]) for k in metrics[0]},
                top1_agreement=float(np.mean(a.argmax(1) == b.argmax(1))), numerical_policy_passed=passed)
            report['numerical_policy_passed'] &= passed
            for i, row in enumerate(rows):
                row['onnx_vs_compiler_' + mode] = metrics[i]
        (out / 'samples.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        report.update(status='completed', phase='completed')
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
