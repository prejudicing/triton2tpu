"""Independently execute the model.py Add->ReLU example and compare with NumPy."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--backend-python', default=os.environ.get('TRITON2TPU_BACKEND_PYTHON'))
    args = parser.parse_args()
    folder = args.model_dir.resolve()
    graph = json.loads((folder / 'graph.json').read_text())
    specs = {n['name']: n for n in graph['nodes'] if n['op'] == 'input'}
    shape = specs['x']['shape']
    size = int(np.prod(shape))
    x = ((np.arange(size) % 17) - 8).astype(np.float32).reshape(shape)
    y = ((np.arange(size) % 7) - 3).astype(np.float32).reshape(shape)
    data = folder / 'example-input.npz'
    np.savez(data, x=x, y=y)
    subprocess.run([args.backend_python, '-I',
                    str(Path(__file__).resolve().parents[1] / 'verify.py'),
                    '--model-dir', str(folder), '--input', str(data)], check=True)
    output = json.loads((folder / 'request.json').read_text())['outputs'][0]
    expected = np.maximum(x + y, 0)
    np.save(folder / 'example-expected.npy', expected)
    for stage in ('top', 'tpu', 'cmodel'):
        with np.load(folder / 'validation' / (stage + '.logical.npz')) as result:
            np.testing.assert_array_equal(result[output], expected)
    print('Add -> ReLU: Top/TPU/CModel match the independent NumPy reference')


if __name__ == '__main__':
    main()
