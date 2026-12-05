"""Create controlled weights for the small classifier; not pretrained weights."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
weights = dict(conv_W=np.zeros((2, 2, 3, 3), dtype=np.float32),
               conv_B=np.array([1, 2], dtype=np.float32),
               fc_W=np.array([[1, 0], [0, 1], [1, -1]], dtype=np.float32),
               fc_B=np.array([0, 1, -2], dtype=np.float32))
weights['conv_W'][0, 0, 1, 1] = weights['conv_W'][1, 1, 1, 1] = 1
args.output.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.output, **weights)
print(args.output)
