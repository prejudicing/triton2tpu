"""Native P2 regression: scalar attributes, variadic ABI, logical ranks and rejection."""
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

tool, opt, fixtures = sys.argv[1], sys.argv[2], Path(sys.argv[3])
provenance = json.loads((fixtures/'provenance.json').read_text())
root = Path(__file__).resolve().parents[2]
assert hashlib.sha256((root/provenance['source']).read_bytes()).hexdigest() == provenance['source_sha256']
records = {r['file']: r for r in provenance['kernels']}
count = 0

with tempfile.TemporaryDirectory(prefix='triton2tpu-p2-native-') as temporary:
    work = Path(temporary)
    def run(record, shape, *, text=None, mutate=None, diagnostic=None,tensor_layout=False):
        global count
        invocation = copy.deepcopy(record['invocation'])
        for argument in invocation['arguments']:
            argument['shape'] = list(shape)
        if mutate:
            mutate(invocation)
        text = text if text is not None else (fixtures/record['file']).read_text()
        (work/'kernel.ttir').write_text(text)
        (work/'invocation.json').write_text(json.dumps(invocation))
        output, report = work/'result.mlir', work/'report.json'
        output.unlink(missing_ok=True); report.unlink(missing_ok=True)
        process = subprocess.run([tool, str(work/'kernel.ttir'), '--invocation', str(work/'invocation.json'),
                                  '-o', str(output), '--report', str(report)], capture_output=True, text=True)
        if diagnostic:
            assert process.returncode != 0 and diagnostic in process.stderr, process.stderr
            assert not output.exists() and not report.exists()
        else:
            assert process.returncode == 0, (record['file'], shape, process.stderr)
            proof = json.loads(report.read_text())
            if tensor_layout:
                assert proof['pipeline']=='convert-ttir-tensor-to-top' and 'top.Reshape' in proof['operations'],proof
                assert all('top.'+op in proof['operations'] for op in record['operations']),proof
            else:
                assert [op[4:] for op in proof['operations'] if op != 'top.Input'] == record['operations'], proof
            expected = [a['name'] for a in invocation['arguments'] if a['role']=='input']
            assert [a['argument'] for a in proof['inputs']] == expected
            assert [a['tensor'] for a in proof['inputs']] == ['X' if i==0 else 'Y' if i==1 else 'X'+str(i) for i in range(len(expected))]
            assert proof['constants'] == []  # scalar literals are attributes, not runtime inputs or parameter files
            text = output.read_text()
            values = [float(v) for v in re.findall(r'const_val = (\S+) : f64', text)]
            assert values == record['scalar_values'], (record['file'], values)
            if 'SubConst' in record['operations']:
                assert ('is_reverse = true' in text) == (record['entry']=='reverse_sub'), text
            assert 'tensor<'+'x'.join(map(str, shape))+'xf32>' in text
            again = subprocess.run([opt], input=text, capture_output=True, text=True)
            assert again.returncode == 0, again.stderr
        count += 1

    for record in records.values():
        assert hashlib.sha256((fixtures/record['file']).read_bytes()).hexdigest() == record['sha256']
        shapes = [(256,), (16, 16), (1, 1, 16, 16)] if record['n']==256 else [(1025,), (5, 205), (1, 1, 5, 205)]
        for shape in shapes:
            run(record, shape)
    scalar = records['scale_bias-1025.ttir']
    run(scalar, (1, 5, 205))  # rank3 is now a supported logical interface
    run(scalar, (1025,), mutate=lambda c: c.update(grid=[4]), diagnostic='grid=ceil')
    text = (fixtures/scalar['file']).read_text()
    altered = text.replace('dense<2.000000e+00>', 'dense<0x7F800000>', 1)
    assert altered != text
    run(scalar, (1025,), text=altered, diagnostic='finite FP32 constant')
    altered, changed = re.subn(r'(arith.mulf %\w+, %\w+)(?= :)', r'\1 fastmath<reassoc>', text, count=1)
    assert changed == 1
    run(scalar, (1025,), text=altered, diagnostic='no fast-math')
    four = records['four_inputs-1025.ttir']
    run(four, (5, 205), mutate=lambda c: c['arguments'][-1].update(shape=[205, 5]),tensor_layout=True)
    run(four, (5,205),mutate=lambda c:c['arguments'][-1].update(shape=[205,4]),diagnostic='unsupported Triton kernel')
    text = (fixtures/four['file']).read_text()
    pointer = re.search(r'(%\w+) = tt.splat %D :', text)[1]
    lane = re.search(r'(%\w+) = tt.make_range', text)[1]
    altered, changed = re.subn(r'(tt.addptr '+re.escape(pointer)+r', )%\w+', lambda m: m[1]+lane, text, count=1)
    assert changed == 1 and altered != text
    run(four, (1025,), text=altered, diagnostic='load must read')
    altered = text.replace('tt.splat %out :', 'tt.splat %A :')
    assert altered != text
    run(four, (1025,), text=altered, diagnostic='store must write')

print(f'{count} extended pointwise native checks passed')
