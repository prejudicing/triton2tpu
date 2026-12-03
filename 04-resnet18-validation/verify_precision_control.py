"""在额外的不一致样本上复核已经编译的同参数控制模型。"""
import argparse
import json
import os
from pathlib import Path
import shutil

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    root = args.experiment.resolve()
    full = root.parent/'imagenetv2-full'
    old = json.loads((root/'flips.json').read_text())
    new = json.loads((root/'reranked-full/prediction-disagreements.json').read_text())
    old_indices = {v['index'] for v in old}
    extra = [v for v in new if v['index'] not in old_indices]
    output = root/'additional-control'
    output.mkdir(exist_ok=False)
    shutil.copy2(__file__, output/'verify_precision_control.py')
    safe = os.environ['LD_LIBRARY_PATH']
    import tpu_mlir
    os.environ['LD_LIBRARY_PATH'] = safe
    import pyruntime_cvi
    net = pyruntime_cvi.Model(str(root/'model.cvimodel'), output_all_tensors=False)
    inputs = np.load(full/'inputs.npy', mmap_mode='r')
    expected = np.load(full/'ttir-logits.npy', mmap_mode='r')
    results, values = [], []
    for row in extra:
        i = row['index']
        net.inputs[0].data.reshape(-1)[:] = inputs[i].reshape(-1)
        net.forward()
        actual = net.outputs[0].data.reshape(1000).copy()
        values.append(actual)
        results.append({'index':i, 'exact_equal':bool(np.array_equal(actual, expected[i])),
                        'max_abs_error':float(np.max(np.abs(actual-expected[i])))})
        (output/'report.json').write_text(json.dumps({'status':'running', 'samples':results}, indent=2)+'\n')
        print(f'{len(results)}/{len(extra)}: {results[-1]}', flush=True)
    np.save(output/'logits.npy', np.stack(values))
    (output/'report.json').write_text(json.dumps({'status':'completed', 'samples':results}, indent=2)+'\n')


if __name__ == '__main__':
    main()
