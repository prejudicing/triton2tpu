"""Optional standalone data generator; prefer examples/run.py for a complete test."""
from pathlib import Path
import argparse
import json
import numpy as np
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,default=Path('output/input.npz'))
parser.add_argument('--model-dir',type=Path,help='Use native-report.json to map source arguments to deployment input names')
parser.add_argument('--expected',type=Path,help='Optional independent NumPy reference as NPY')
args=parser.parse_args();args.output.parent.mkdir(parents=True,exist_ok=True)
x=((np.arange(1025)%17)-8).astype(np.float32).reshape(1,1,1,1025)
y=((np.arange(1025)%7)-3).astype(np.float32).reshape(x.shape)
data=dict(left=x,right=y)
if args.model_dir:
    native=json.loads((args.model_dir/'native-report.json').read_text())
    data={item['tensor']:data[item['argument']] for item in native['inputs']}
np.savez(args.output,**data)
if args.expected:
    args.expected.parent.mkdir(parents=True,exist_ok=True)
    np.save(args.expected,np.maximum(x+y,0))
print(args.output)
