"""One isolated cold process, or one resident process, for host benchmarking."""

import argparse
import json
from pathlib import Path
import time


def main():
    script_start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--route', choices=['cpu', 'torch_gpu', 'triton_gpu'], required=True)
    parser.add_argument('--mode', choices=['cold', 'resident'], required=True)
    parser.add_argument('--index', type=int, default=0)
    args = parser.parse_args()
    out = args.directory
    request = json.loads((out/'request.json').read_text())
    import numpy as np
    import torch

    torch.set_num_threads(request['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.route == 'triton_gpu':
        from triton2tpu._resnet.triton_model import TritonResNet18
        with np.load(request['weights']) as arrays:
            model = TritonResNet18(dict(arrays))
        function = lambda x: model(x)['logits']
    else:
        from triton2tpu._resnet.model import ResNet18
        model = ResNet18().eval()
        model.load_state_dict(torch.load(request['checkpoint'], map_location='cpu', weights_only=True))
        if args.route == 'torch_gpu':
            model.cuda()
        function = model
    setup_seconds = time.perf_counter()-script_start
    inputs = np.load(request['inputs'], mmap_mode='r')
    gpu = args.route != 'cpu'
    device = 'cuda' if gpu else 'cpu'
    indices = [args.index] if args.mode == 'cold' else range(request['count'])
    forward, service, events, logits = [], [], [], []
    with torch.inference_mode():
        if args.mode == 'resident':
            x = torch.from_numpy(inputs[:1].copy()).to(device)
            for _ in range(request['warmup']):
                function(x)
            if gpu:
                torch.cuda.synchronize()
        for i in indices:
            array = inputs[i:i+1].copy()
            if gpu:
                torch.cuda.synchronize()
            start = time.perf_counter()
            x = torch.from_numpy(array).to(device)
            if gpu:
                torch.cuda.synchronize()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before = time.perf_counter()
            if gpu:
                begin.record()
            value = function(x)
            if gpu:
                end.record()
                end.synchronize()
                events.append(begin.elapsed_time(end))
            forward.append(time.perf_counter()-before)
            result = value.cpu().numpy().copy()
            service.append(time.perf_counter()-start)
            logits.append(result)
    stem = f'{args.route}-{args.mode}' + (f'-{args.index:03d}' if args.mode == 'cold' else '')
    np.save(out/(stem+'-logits.npy'), np.concatenate(logits))
    report = dict(torch=torch.__version__, setup_seconds=setup_seconds,
                  forward_seconds=forward, request_seconds=service, cuda_event_ms=events,
                  script_seconds=time.perf_counter()-script_start)
    if gpu:
        report['device'] = torch.cuda.get_device_name()
    (out/(stem+'-timing.json')).write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
