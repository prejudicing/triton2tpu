"""Native static-axis proofs, source provenance, and semantic rejection checks."""
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

tool, fixtures = sys.argv[1], Path(sys.argv[2])
count = 0
records = json.loads((fixtures / 'provenance.json').read_text())['kernels']

with tempfile.TemporaryDirectory() as tmp:
    folder = Path(tmp)

    def run(name, text, invocation, ok=True):
        global count
        source, manifest = folder / 'kernel.ttir', folder / 'invocation.json'
        output, report = folder / 'out.mlir', folder / 'report.json'
        source.write_text(text)
        manifest.write_text(json.dumps(invocation))
        output.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
        p = subprocess.run([tool, str(source), '--invocation', str(manifest),
                            '-o', str(output), '--report', str(report)], capture_output=True, text=True)
        assert (p.returncode == 0) == ok, (name, p.returncode, p.stderr)
        if ok:
            result = json.loads(report.read_text())
            assert result['status'] == 'passed'
            assert result['ttir_sha256'] == hashlib.sha256(text.encode()).hexdigest()
            top = output.read_text()
            assert 'tt.' not in top and 'GenericCpu' not in top and 'top.Gather' not in top
            assert 'top.Reduce' in top or name.startswith('singleton'), name
        else:
            assert not output.exists() and not report.exists(), name
            top = ''
        count += 1
        return top

    def fixture(name):
        path = fixtures / name
        return (path / 'kernel.ttir').read_text(), json.loads((path / 'invocation.json').read_text())

    for record in records:
        for file, digest in record['sha256'].items():
            assert hashlib.sha256((fixtures / record['name'] / file).read_bytes()).hexdigest() == digest
        text, inv = fixture(record['name'])
        run(record['name'], text, inv)
        bad = copy.deepcopy(inv)
        bad['arguments'][0]['dtype'] = 'bool'
        run(record['name'] + '-wrong-dtype', text, bad, False)

    text, inv = fixture('rank3-sum1')
    for key, value in [('finite_values', False), ('aliasing', 'may_alias'), ('grid', [2])]:
        bad = copy.deepcopy(inv)
        bad[key] = value
        run(key, text, bad, False)
    for name, old, new in [
        ('invalid-axis', '<{axis = 1 : i32}>', '<{axis = 3 : i32}>'),
        ('non-associative-combine', 'arith.addf', 'arith.subf'),
        ('wrong-combine-arguments', 'arith.addf %y_33, %y_34', 'arith.addf %y_33, %y_33'),
        ('i1-arithmetic-is-not-i32', 'arith.andi', 'arith.addi'),
        ('nonidentity-tail', 'dense<0.000000e+00>', 'dense<1.000000e+00>'),
    ]:
        assert old in text, name
        run(name, text.replace(old, new), inv, False)
    # Loads execute even when their results would later be selected away.
    unmasked, n = re.subn(r'(tt.load %\w+), %\w+, %\w+( : tensor)', r'\1\2', text)
    assert n == 1
    run('unmasked-out-of-bounds-tail', unmasked, inv, False)
    undefined, n = re.subn(r'(tt.load %\w+, %\w+), %\w+( : tensor)', r'\1\2', text)
    assert n == 1
    run('undefined-other', undefined, inv, False)
    run('load-modifier', text.replace(' : tensor<2x4x16x!tt.ptr<f32>>',
                                    ' {isVolatile = true} : tensor<2x4x16x!tt.ptr<f32>>'), inv, False)
    # Source cast rounding is part of the padding proof. Tiny half padding
    # rounds to zero; overflowing half padding multiplied by zero is NaN.
    match = re.search(r'    (%\w+) = "tt.reduce"\((%\w+)\)', text)
    assert match
    lead, operand = match.group(0), match.group(2)
    casts = (f'    %pad_half = arith.truncf {operand} : tensor<2x4x16xf32> to tensor<2x4x16xf16>\n'
             '    %pad_back = arith.extf %pad_half : tensor<2x4x16xf16> to tensor<2x4x16xf32>\n')
    policy = copy.deepcopy(inv)
    policy['precision_policy'] = 'bf16'
    tiny = text.replace('dense<0.000000e+00>', 'dense<1.000000e-10>')
    tiny = tiny.replace(lead, casts + lead.replace(operand + ')', '%pad_back)'))
    run('rounded-padding-is-zero', tiny, policy)
    overflow = text.replace('dense<0.000000e+00>', 'dense<1.000000e+10>')
    multiply = ('    %pad_zero = arith.constant dense<0.000000e+00> : tensor<2x4x16xf32>\n'
                '    %pad_product = arith.mulf %pad_back, %pad_zero : tensor<2x4x16xf32>\n')
    overflow = overflow.replace(lead, casts + multiply + lead.replace(operand + ')', '%pad_product)'))
    run('overflowing-padding-is-not-zero', overflow, policy, False)
    # Rounding must also occur at each source half arithmetic operation:
    # ((half(1000) + half(.1)) - half(1000)) - half(.1) != 0.
    half_arithmetic = (
        '    %pad_large = arith.constant dense<1.000000e+03> : tensor<2x4x16xf16>\n'
        '    %pad_small = arith.constant dense<0.1> : tensor<2x4x16xf16>\n'
        '    %pad_add = arith.addf %pad_half, %pad_small : tensor<2x4x16xf16>\n'
        '    %pad_sub = arith.subf %pad_add, %pad_large : tensor<2x4x16xf16>\n'
        '    %pad_tail = arith.subf %pad_sub, %pad_small : tensor<2x4x16xf16>\n'
        '    %pad_back = arith.extf %pad_tail : tensor<2x4x16xf16> to tensor<2x4x16xf32>\n')
    half = text.replace('dense<0.000000e+00>', 'dense<1.000000e+03>')
    half_cast = casts.split('    %pad_back')[0]
    half = half.replace(lead, half_cast + half_arithmetic + lead.replace(operand + ')', '%pad_back)'))
    run('half-arithmetic-padding-is-not-zero', half, policy, False)
    bad = copy.deepcopy(inv)
    bad['arguments'][-1]['offset'] = 1
    run('output-hole', text, bad, False)
    text, inv = fixture('view3-sum1')
    bad = copy.deepcopy(inv)
    bad['arguments'][0]['shape'] = [13]
    run('physical-storage-too-short', text, bad, False)
    text, inv = fixture('grouped-contiguous-sum')
    bad = copy.deepcopy(inv)
    bad['grid'] = [2, 1]
    run('missing-program-output', text, bad, False)
    # A redundant program whose every store is masked off is valid.
    bad = copy.deepcopy(inv)
    bad['grid'] = [2, 3]
    assert run('extra-inactive-program', text, bad) == run('grouped-original', text, inv)
    text, inv = fixture('rank3-mean1')
    assert 'dense<3.000000e+00>' in text
    top = run('different-divisor', text.replace('dense<3.000000e+00>', 'dense<4.000000e+00>'), inv)
    assert 'ReduceMean' not in top and 'ReduceSum' in top

print(f'{count} static-axis native checks passed')
