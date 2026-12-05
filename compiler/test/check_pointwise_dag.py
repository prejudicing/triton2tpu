"""Verify real P1 TTIR exports, SSA DAG edges, operand order and semantic rejection."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

tool, fixtures = sys.argv[1], Path(sys.argv[2])
provenance = json.loads((fixtures/'provenance.json').read_text())
root = Path(__file__).resolve().parents[2]
assert hashlib.sha256((root/provenance['source']).read_bytes()).hexdigest() == provenance['source_sha256']
count = 0


def run(text, record, finite=True):
    options = (f"num-elements={record['n']} grid={record['grid'][0]} block={record['block']} "
               f"disjoint-io=true finite-values={str(finite).lower()}")
    return subprocess.run([tool, '--convert-ttir-to-top='+options, '--mlir-print-debuginfo'],
                          input=text, capture_output=True, text=True)


def reject(text, record, diagnostic, **kwargs):
    global count
    process = run(text, record, **kwargs)
    assert process.returncode != 0 and diagnostic in process.stderr, process.stderr
    assert '"top.' not in process.stdout
    count += 1


records = {}
for record in provenance['kernels']:
    text = (fixtures/record['file']).read_text()
    assert hashlib.sha256(text.encode()).hexdigest() == record['sha256']
    records[record['file']] = (text, record)
    # This genuine P1 rejection fixture becomes legal after P2 scalar support.
    # Preserve its original provenance; explicitly check the expanded behavior.
    if record['entry'] == 'reject-scalar':
        record = dict(record, expected='accept', dag=[['Add', ['X', 'Y']], ['AddConst', [0]]])
    if record['expected'] == 'reject':
        reject(text, record, record['diagnostic'])
        continue
    process = run(text, record)
    assert process.returncode == 0, (record['file'], process.stderr)
    values, actual, result = {}, [], None
    for line in process.stdout.splitlines():
        match = re.match(r'\s*(%\w+) = "top\.(\w+)"\(([^)]*)\)', line)
        if not match:
            returned = re.match(r'\s*return (%\w+)', line)
            if returned:
                result = values[returned[1]]
            continue
        value, operation, operands = match.groups()
        operands = [v.strip() for v in operands.split(',') if v.strip()]
        if operation == 'Input':
            values[value] = 'X' if operands == ['%arg0'] else 'Y'
        else:
            actual.append([operation, [values[v] for v in operands]])
            values[value] = len(actual)-1
    assert actual == record['dag'], (record['file'], actual, record['dag'], process.stdout)
    assert result == len(actual)-1
    locations = re.findall(r'loc\("(expr_\d+|result)"\)', process.stdout)
    assert len(locations) == len(actual) and len(set(locations)) == len(locations), locations
    again = subprocess.run([tool], input=process.stdout, capture_output=True, text=True)
    assert again.returncode == 0, again.stderr
    count += 1

text, record = records['fork_join-1025.ttir']
reject(text, record, 'finite-values contract', finite=False)
fastmath, changed = re.subn(r'(arith.mulf %\w+, %\w+)(?= :)', r'\1 fastmath<reassoc>', text, count=1)
assert changed == 1
reject(fastmath, record, 'no fast-math')
# Mutation negatives are explicitly derived from genuine TTIR, not positive evidence.
# Existing basic regression covers maximumf/zero-on-left independently of SSA spelling.
for name in ('parallel_relu-1025.ttir', 'relu_mul-1025.ttir'):
    text, record = records[name]
    reject(text, record, 'finite-values contract', finite=False)
print(f'{count} pointwise DAG native checks passed')
