"""Regenerate equivalent-source fixtures using the real Triton frontend."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import tempfile
import triton2tpu as t
from triton2tpu.api import load_source


def main():
    root=Path(__file__).resolve().parents[2];sys.path.insert(0,str(root/'compiler/test'))
    from check_equivalence_e2e import cases
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=root/'compiler/test/EquivalenceInputs');args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    source=root/'examples/generic_model/equivalent_forms.py';module=load_source(source);records=[]
    with tempfile.TemporaryDirectory() as tmp:
        for c in cases():
            package=Path(tmp)/c['name'];low=any(s.dtype!='float32' for s in c['specs'].values())
            t.export_model(getattr(module,c['entry']),c['specs'],package,weights=c['weights'],finite_values=True,precision_policy='bf16' if low else 'strict')
            layer=next((package/'layers').iterdir());dest=out/c['name'];dest.mkdir()
            for f in ('kernel.ttir','invocation.json'):shutil.copyfile(layer/f,dest/f)
            records.append(dict(name=c['name'],entry=c['entry'],family=c['family'],group=c['group'],source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in dest.iterdir()}))
    (out/'provenance.json').write_text(json.dumps(dict(versions={n:importlib.metadata.version(n) for n in ('torch','triton')},kernels=records),indent=2)+'\n')

if __name__=='__main__':main()
