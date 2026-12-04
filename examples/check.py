"""Compare actual CModel outputs against an independent NumPy reference."""
import argparse
import json
from pathlib import Path
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--expected',type=Path,required=True)
parser.add_argument('--actual',type=Path,required=True)
parser.add_argument('--key',required=True)
args=parser.parse_args()
a=np.load(args.actual)[args.key];b=np.load(args.expected)
assert a.shape==b.shape,(a.shape,b.shape)
np.testing.assert_array_equal(a,b)
result=dict(status='passed',shape=list(a.shape),comparison='exact equality',max_abs_error=float(np.max(np.abs(a-b))))
(args.actual.parent/'example-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
