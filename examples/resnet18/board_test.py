"""ImageNetV2 batch=1 board acceptance with independent CPU and GPU references."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(mean=float(a.mean()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), min=float(a.min()), max=float(a.max()))


def difference(actual, reference):
    a, b = actual.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    relative = float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-30))
    cosine = float(np.dot(a, b) / max(np.linalg.norm(a)*np.linalg.norm(b), 1e-30))
    return dict(max_abs_error=float(np.abs(a-b).max()), mean_abs_error=float(np.abs(a-b).mean()),
                relative_l2=relative, cosine=cosine)


def reference_worker(kind, out):
    import torch
    from triton2tpu._resnet.model import ResNet18

    request = json.loads((out/'request.json').read_text())
    samples = json.loads((out/'selection.json').read_text())
    torch.set_num_threads(request['cpu_threads'])
    network = ResNet18().eval()
    network.load_state_dict(torch.load(request['checkpoint'], map_location='cpu', weights_only=True))
    if kind == 'cpu':
        from PIL import Image
        from torchvision.models import ResNet18_Weights

        transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        inputs = np.lib.format.open_memmap(out/'inputs.npy', mode='w+', dtype=np.float32,
                                          shape=(len(samples), 3, 224, 224))
        for i, sample in enumerate(samples):
            with Image.open(Path(request['dataset'])/sample['image']) as image:
                inputs[i] = transform(image.convert('RGB')).numpy()
        inputs.flush()
        functions = {'cpu': network}
        device = 'cpu'
    else:
        from triton2tpu._resnet.triton_model import TritonResNet18

        inputs = np.load(out/'inputs.npy', mmap_mode='r')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        network.cuda()
        with np.load(request['weights']) as arrays:
            triton_network = TritonResNet18(dict(arrays))
        functions = {'torch_gpu': network, 'triton_gpu': lambda x: triton_network(x)['logits']}
        device = 'cuda'

    metadata = dict(torch=torch.__version__, platform=platform.platform(),
                    cpu_threads=torch.get_num_threads(), warmup=request['warmup'], timings={})
    if kind == 'gpu':
        metadata.update(gpu=torch.cuda.get_device_name(), tf32=False)
    with torch.inference_mode():
        for name, function in functions.items():
            logits, wall, event_ms = [], [], []
            x = torch.from_numpy(inputs[:1].copy()).to(device)
            for _ in range(request['warmup']):
                function(x)
            if kind == 'gpu':
                torch.cuda.synchronize()
            for i in range(len(samples)):
                # Image preprocessing and host/device transfer are outside inference timing.
                x = torch.from_numpy(inputs[i:i+1].copy()).to(device)
                if kind == 'gpu':
                    torch.cuda.synchronize()
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start = time.perf_counter()
                if kind == 'gpu':
                    begin.record()
                value = function(x)
                if kind == 'gpu':
                    end.record()
                    end.synchronize()
                    event_ms.append(begin.elapsed_time(end))
                wall.append(time.perf_counter()-start)
                logits.append(value.cpu().numpy().copy())
            np.save(out/(name+'-logits.npy'), np.concatenate(logits))
            metadata['timings'][name] = dict(wall_seconds=wall, cuda_event_ms=event_ms)
            print(f'{name}: {len(samples)} images, mean wall {np.mean(wall)*1000:.3f} ms', flush=True)
    write_json(out/(kind+'-reference.json'), metadata)


def summarize(rows, cpu_meta, gpu_meta, ssh):
    timings = {'cpu_forward_ms': stats(np.array(cpu_meta['timings']['cpu']['wall_seconds'])*1000),
               'ssh_empty_command_ms': stats(np.array(ssh)*1000)}
    for name in ('torch_gpu', 'triton_gpu'):
        entry = gpu_meta['timings'][name]
        timings[name+'_forward_ms'] = stats(np.array(entry['wall_seconds'])*1000)
        timings[name+'_cuda_event_ms'] = stats(entry['cuda_event_ms'])
    for key in ('wall_seconds', 'runner_wall_seconds', 'ssh_runner_seconds',
                'upload_seconds', 'download_seconds', 'mkdir_seconds', 'download_profile_seconds'):
        timings['board_'+key.removesuffix('_seconds')+'_ms'] = stats(
            [r['timings'][key]*1000 for r in rows])
    accuracy = {}
    for name in ('cpu', 'torch_gpu', 'triton_gpu', 'board'):
        accuracy[name] = dict(top1=float(np.mean([r['top5'][name][0] == r['label'] for r in rows])),
                              top5=float(np.mean([r['label'] in r['top5'][name] for r in rows])))
    comparisons = {}
    for name in rows[0]['comparisons']:
        comparisons[name] = {key: stats([r['comparisons'][name][key] for r in rows])
                             for key in ('max_abs_error', 'mean_abs_error', 'relative_l2', 'cosine')}
        comparisons[name]['top1_agreement'] = float(np.mean([r['agreement'][name] for r in rows]))
    return dict(accuracy=accuracy, comparisons=comparisons, timings=timings,
                numerical_policy_passed=all(r['numeric_policy_passed'] for r in rows),
                violations=[r['index'] for r in rows if not r['numeric_policy_passed']])


def write_summary(out, report):
    lines = ['# ResNet18 板端验收', '', f'完成 {report["completed"]} 张 ImageNetV2，batch=1。', '',
             f'数值规则通过：{report["numerical_policy_passed"]}；超限样本：{report["violations"]}', '',
             '| 路线 | Top-1 | Top-5 |', '| --- | --- | --- |']
    for name, a in report['accuracy'].items():
        lines.append(f'| {name} | {a["top1"]:.2%} | {a["top5"]:.2%} |')
    lines += ['', '| 比较 | 平均 relative L2 | 最大 relative L2 | 最低 cosine | Top-1 一致率 |',
              '| --- | --- | --- | --- | --- |']
    for name, a in report['comparisons'].items():
        lines.append(f'| {name} | {a["relative_l2"]["mean"]:.4%} | '
                     f'{a["relative_l2"]["max"]:.4%} | {a["cosine"]["min"]:.9f} | '
                     f'{a["top1_agreement"]:.2%} |')
    lines += ['', '| 计时项目 | 平均 ms | P95 ms |', '| --- | --- | --- |']
    for name, a in report['timings'].items():
        lines.append(f'| {name} | {a["mean"]:.3f} | {a["p95"]:.3f} |')
    lines += ['', report['timing_note'], '',
              'Top-1 差异属于这个样本集的结果，不据此推断某条路线分类精度更高。', '',
              '完整误差、逐样本记录和环境见 report.json / samples.jsonl。']
    if 'measurement_note' in report:
        lines += ['', report['measurement_note']]
    (out/'SUMMARY.md').write_text('\n'.join(lines)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', choices=['cpu', 'gpu'], help=argparse.SUPPRESS)
    parser.add_argument('--directory', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--dataset', type=Path)
    parser.add_argument('--model', type=Path, default=ROOT/'output/resnet18-pretrained/model.cvimodel')
    parser.add_argument('--checkpoint', type=Path, default=ROOT/'assets/weights/resnet18-f37072fd.pth')
    parser.add_argument('--weights', type=Path, help='Folded weights.npz; defaults to model directory')
    parser.add_argument('--cpu-python', type=Path, default=ROOT/'.venv-cmodel/bin/python')
    parser.add_argument('--host', default='192.168.42.1')
    parser.add_argument('--sdk', default='/mnt/tpu/tpu-sdk-sg200x')
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--ssh-probes', type=int, default=10)
    parser.add_argument('--output', type=Path, default=ROOT/'output/resnet18-board-100')
    args = parser.parse_args()
    if args.worker:
        reference_worker(args.worker, args.directory)
        return
    if args.dataset is None:
        parser.error('--dataset is required')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    request = {key: str(value.resolve()) if isinstance(value, Path) else value
               for key, value in vars(args).items() if key not in ('worker', 'directory')}
    request['weights'] = str((args.weights or args.model.parent/'weights.npz').resolve())
    request['cpu_python'] = str(args.cpu_python.absolute())
    write_json(out/'request.json', request)
    records = [json.loads(line) for line in
               (args.dataset/'subsets/balanced-1000.jsonl').read_text().splitlines()]
    samples = random.Random(args.seed).sample(records, args.limit)
    write_json(out/'selection.json', samples)
    report = dict(status='running', completed=0, total=len(samples),
                  model_sha256=sha(args.model), checkpoint_sha256=sha(args.checkpoint),
                  weights_sha256=sha(request['weights']),
                  policy={'board_min_cosine': .99, 'board_max_relative_l2': .05,
                          'gpu_vs_cpu_atol': 5e-4, 'gpu_vs_cpu_rtol': 5e-4},
                  timing_note='Board runner includes process startup, model loading, NPZ IO and inference; '
                              'CPU/GPU measure warmed resident model forward only. SSH probe is full '
                              'connection + empty command, not pure RTT; no subtraction or speedup claim.')
    write_json(out/'report.json', report)
    try:
        for kind, python in [('cpu', args.cpu_python), ('gpu', Path(sys.executable))]:
            print(f'Preparing {kind} references...', flush=True)
            with (out/(kind+'-reference.log')).open('w') as log:
                subprocess.run([str(python), str(Path(__file__).resolve()), '--worker', kind,
                                '--directory', str(out)], stdout=log, stderr=subprocess.STDOUT, check=True)
        cpu_meta = json.loads((out/'cpu-reference.json').read_text())
        gpu_meta = json.loads((out/'gpu-reference.json').read_text())
        references = {name: np.load(out/(name+'-logits.npy'))
                      for name in ('cpu', 'torch_gpu', 'triton_gpu')}
        inputs = np.load(out/'inputs.npy', mmap_mode='r')
        from tools.board import BoardSession

        board = BoardSession(args.host, sdk=args.sdk, output=out/'board')
        ssh = board.measure_ssh_latency(args.ssh_probes)
        write_json(out/'ssh-latency.json', dict(seconds=ssh, description='SSH connection + true command'))
        rows, board_logits = [], []
        started = time.monotonic()
        with board.load(args.model) as model, (out/'samples.jsonl').open('w') as stream:
            for i, sample in enumerate(samples):
                raw = model.run({'X': inputs[i:i+1]}, profile=True)['logits_f32']
                # CV18xx exposes rank-2 logits as [N,C,1,1]. Keep the raw file for ABI audit.
                np.testing.assert_equal(raw.shape, (1, 1000, 1, 1))
                np.testing.assert_equal(raw.dtype, np.dtype('float32'))
                logits = raw.reshape(1, 1000)
                board_logits.append(logits)
                values = {name: a[i:i+1] for name, a in references.items()}
                values['board'] = logits
                top5 = {name: np.argsort(-a.ravel(), kind='stable')[:5].tolist() for name, a in values.items()}
                pairs = [('board_vs_cpu', 'board', 'cpu'), ('board_vs_torch_gpu', 'board', 'torch_gpu'),
                         ('board_vs_triton_gpu', 'board', 'triton_gpu'),
                         ('torch_gpu_vs_cpu', 'torch_gpu', 'cpu'), ('triton_gpu_vs_cpu', 'triton_gpu', 'cpu')]
                checks = {name: difference(values[a], values[b]) for name, a, b in pairs}
                passed = all(checks[name]['cosine'] >= .99 and checks[name]['relative_l2'] <= .05
                             for name, _, _ in pairs if name.startswith('board'))
                passed &= all(np.allclose(values[name], values['cpu'], atol=5e-4, rtol=5e-4)
                              for name in ('torch_gpu', 'triton_gpu'))
                run = json.loads((model.last_run/'report.json').read_text())
                row = dict(index=i, id=sample['id'], label=sample['label'], top5=top5,
                           comparisons=checks, numeric_policy_passed=bool(passed),
                           agreement={name: top5[a][0] == top5[b][0] for name, a, b in pairs},
                           timings={**run['timings'], 'wall_seconds': run['wall_seconds'],
                                    'runner_wall_seconds': run['board']['runner_wall_seconds']},
                           board_run=str(model.last_run))
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False)+'\n')
                stream.flush()
                np.save(out/'board-logits.npy', np.concatenate(board_logits))
                report.update(completed=i+1, **summarize(rows, cpu_meta, gpu_meta, ssh))
                write_json(out/'report.json', report)
                print(f'{i+1}/{len(samples)} board Top1={top5["board"][0]} label={sample["label"]} '
                      f'relL2={checks["board_vs_cpu"]["relative_l2"]:.6f} '
                      f'runner={run["board"]["runner_wall_seconds"]*1000:.1f}ms', flush=True)
        report.update(status='completed', wall_seconds=time.monotonic()-started,
                      cpu_reference=cpu_meta, gpu_reference=gpu_meta)
        write_summary(out, report)
    except Exception as error:
        report.update(status='failed', error=str(error))
        raise
    finally:
        write_json(out/'report.json', report)


if __name__ == '__main__':
    main()
