"""Run Triton GPU reference inference as a separate example validation step."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from triton2tpu._resnet.triton_model import TritonResNet18


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    out = args.directory.resolve()
    network = TritonResNet18(dict(np.load(out/'weights.npz')))
    preparation = json.loads((out/'preparation.json').read_text())
    policy = json.loads((out/'policy.json').read_text())
    for sample in preparation['samples']:
        case = out/'samples'/sample['name']
        x = torch.from_numpy(np.load(case/'inputs.npz')['X']).cuda()
        values = network(x)
        actual = {name: value.cpu().numpy() for name, value in values.items()}
        np.savez_compressed(case/'gpu.npz', **actual)
        reference = np.load(case/'cpu.npz')
        for name in reference.files:
            np.testing.assert_allclose(actual[name], reference[name], **policy['gpu_vs_cpu'])
    (out/'gpu-report.json').write_text(json.dumps(dict(status='passed', samples=len(preparation['samples'])), indent=2)+'\n')


if __name__ == '__main__':
    main()
