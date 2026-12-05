"""Recompile saved successful cases and require identical Top and native proof.

This does not rerun target code or replace saved numerical acceptance reports.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native-dir', type=Path, required=True)
    parser.add_argument('--suite', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(status='running', compiler_sha256={
        name: sha(args.native_dir / name) for name in ('triton2tpu-compile', 'triton2tpu-kernel')}, cases=[])
    try:
        with tempfile.TemporaryDirectory() as temp:
            top, proof = Path(temp) / 'top.mlir', Path(temp) / 'proof.json'
            for suite in args.suite:
                saved = json.loads((suite / 'report.json').read_text())
                assert saved['status'] == 'passed', suite
                for item in saved.get('cases', saved.get('samples', [])):
                    folder = (suite / item['name']).resolve()
                    request = json.loads((folder / 'request.json').read_text())
                    kind = request['kind']
                    if kind == 'model':
                        command = [str((args.native_dir / 'triton2tpu-compile').resolve()),
                                   '--source', str(folder), '--outputs=' + ','.join(request['outputs'])]
                        if request.get('finite_values', True):
                            command.append('--finite-values')
                        old_proof = folder / 'frontend.json'
                    else:
                        assert kind == 'kernel', kind
                        command = [str((args.native_dir / 'triton2tpu-kernel').resolve()),
                                   str(folder / 'kernel.ttir'), '--invocation', str(folder / 'invocation.json')]
                        old_proof = folder / 'native-report.json'
                    p = subprocess.run(command + ['-o', str(top), '--report', str(proof)], capture_output=True, text=True)
                    assert p.returncode == 0, (folder, p.stderr)
                    assert top.read_bytes() == (folder / 'model.top_origin.mlir').read_bytes(), folder
                    assert json.loads(proof.read_text()) == json.loads(old_proof.read_text()), folder
                    report['cases'].append(dict(path=str(folder), status='passed', top_sha256=sha(top)))
        report['status'] = 'passed'
    finally:
        (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(f"{len(report['cases'])} saved cases: identical Top and native proofs")


if __name__ == '__main__':
    main()
