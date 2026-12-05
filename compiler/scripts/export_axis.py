"""Export reproducible real TTIR for static-axis and strided reductions."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import tempfile
from triton2tpu.api import load_source
from triton2tpu.frontend import export_model


def main():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / 'compiler/test'))
    from check_axis_e2e import cases
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=root / 'compiler/test/AxisInputs')
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    source = root / 'examples/generic_model/axis_reductions.py'
    module = load_source(source)
    records = []
    with tempfile.TemporaryDirectory() as temp:
        for case in cases():
            package = Path(temp) / case['name']
            low = any(s.dtype != 'float32' for s in case['specs'].values())
            export_model(getattr(module, case['entry']), case['specs'], package,
                         finite_values=True,
                         precision_policy='bf16' if low or case['mode'] == 'where_sum' else 'strict')
            layer = next((package / 'layers').iterdir())
            dest = out / case['name']
            dest.mkdir()
            files = ('kernel.ttir', 'invocation.json')
            for file in files:
                shutil.copyfile(layer / file, dest / file)
            records.append(dict(name=case['name'], entry=case['entry'], axis=case['axis'],
                                mode=case['mode'], source=str(source.relative_to(root)),
                                source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                sha256={f: hashlib.sha256((dest / f).read_bytes()).hexdigest() for f in files}))
    (out / 'provenance.json').write_text(json.dumps(dict(
        versions={k: importlib.metadata.version(k) for k in ('torch', 'triton')},
        kernels=records), indent=2) + '\n')


if __name__ == '__main__':
    main()
