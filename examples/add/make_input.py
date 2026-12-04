"""Optional standalone data generator; prefer examples/run.py for a complete test."""
from pathlib import Path
import argparse
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=Path('output/input.npz'))
args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
x=((np.arange(1025)%17)-8).astype(np.float32).reshape(1,1,1,1025)
y=((np.arange(1025)%7)-3).astype(np.float32).reshape(x.shape)
np.savez(args.output,left=x,right=y)
print(args.output)
