"""Semantic regression tests for the native pass, using unchanged real TTIR exports."""
from pathlib import Path
import hashlib
import json
import re
import subprocess
import sys

tool, fixtures = sys.argv[1], Path(sys.argv[2])
count = 0


def run(text, n=1025, grid=5, block=256, disjoint=True, finite=True,logical_shape=None):
    flag = f'--convert-ttir-to-top=num-elements={n} grid={grid} block={block} disjoint-io={str(disjoint).lower()} finite-values={str(finite).lower()}'
    if logical_shape is not None:flag+=' logical-shape='+','.join(map(str,logical_shape))
    return subprocess.run([tool, flag, '--mlir-print-debuginfo'], input=text, text=True, capture_output=True)


def accept(name, text, expected=('Add',), uses_y=True, **kwargs):
    global count
    p = run(text, **kwargs)
    assert p.returncode == 0, (name, p.stderr)
    assert re.findall(r'"top\.(Add|Sub|Mul|Relu)"', p.stdout) == list(expected), (name, p.stdout)
    assert 'tt.' not in p.stdout
    assert 'loc("X")' in p.stdout
    if uses_y and expected != ('Relu',):
        assert 'loc("Y")' in p.stdout
    # Output is registered Top IR, and must round-trip through the tool.
    again = subprocess.run([tool], input=p.stdout, text=True, capture_output=True)
    assert again.returncode == 0, (name, again.stderr)
    count += 1
    return p.stdout


def reject(name, text, diagnostic, **kwargs):
    global count
    p = run(text, **kwargs)
    assert p.returncode != 0 and diagnostic in p.stderr, (name, p.stdout, p.stderr)
    assert '"top.' not in p.stdout
    count += 1


for record in json.loads((fixtures/'provenance.json').read_text()):
    assert hashlib.sha256((fixtures/record['file']).read_bytes()).hexdigest() == record['sha256']
tail = (fixtures/'add-1025.ttir').read_text()
accept('tail mask', tail)
accept('full block', (fixtures/'add-256.ttir').read_text(), n=256, grid=1)
accept('SSA and symbol renaming', tail.replace('%X', '%left').replace('@pointwise', '@renamed'))
accept('commuted inputs', tail.replace('arith.addf %x_7, %y_9', 'arith.addf %y_9, %x_7'))
reject('wrong input address', tail.replace('tt.addptr %x, %idx_4', 'tt.addptr %x, %idx_2'), 'load must read')
reject('wrong output address', tail.replace('tt.addptr %0, %idx_4', 'tt.addptr %0, %idx_2'), 'store must write')
reject('wrong bound', tail.replace('dense<1025>', 'dense<1024>'), 'requires exact mask')
reject('wrong predicate', tail.replace('arith.cmpi slt', 'arith.cmpi sle'), 'requires exact mask')
reject('output alias', tail.replace('tt.splat %Z', 'tt.splat %X'), 'store must write')
repeated = accept('same input used twice', tail.replace('arith.addf %x_7, %y_9', 'arith.addf %x_7, %x_7'), uses_y=False)
assert '"top.Add"(%0, %0)' in repeated, repeated
reject('unsupported division', tail.replace('arith.addf', 'arith.divf'), 'unsupported operation')
reject('wrong axis', tail.replace('tt.get_program_id x', 'tt.get_program_id y'), 'program_id(0)')
reject('launch misses tail', tail, 'grid=ceil', grid=4)
reject('missing alias contract', tail, 'disjoint-io contract', disjoint=False)
reject('overflow launch', tail, 'non-overflowing i32', n=2147483647, grid=8388608)
# Do not silently accept source ops missing from the registered input schema.
reject('unknown TTIR op', tail.replace('tt.make_range', 'tt.made_up'), 'custom op')
roundtrip = subprocess.run([tool], input=tail, text=True, capture_output=True)
assert roundtrip.returncode == 0, roundtrip.stderr
accept('custom assembly roundtrip', roundtrip.stdout)
logical=accept('NCHW logical shape',tail,logical_shape=[1,5,5,41])
assert 'tensor<1x5x5x41xf32>' in logical
reject('logical shape count',tail,'logical-shape element count',logical_shape=[1,1,1,1024])
accept('rank1 logical shape',tail,logical_shape=[1025])
accept('rank2 logical shape',tail,logical_shape=[1,1025])
reject('unsupported logical shape rank',tail,'logical-shape must be rank1, rank2 or rank4',logical_shape=[1,5,205])

for operation, expected in [('sub',('Sub',)), ('mul',('Mul',)), ('relu',('Relu',)), ('add_relu',('Add','Relu'))]:
    for n, grid in [(256,1), (1025,5)]:
        accept(f'{operation}-{n}', (fixtures/f'{operation}-{n}.ttir').read_text(), expected=expected, n=n, grid=grid)

sub = (fixtures/'sub-1025.ttir').read_text()
swapped = accept('ordered Sub operands', sub.replace('arith.subf %x_7, %y_9', 'arith.subf %y_9, %x_7'), expected=('Sub',))
assert '"top.Sub"(%1, %0)' in swapped, swapped
relu = (fixtures/'relu-1025.ttir').read_text()
accept('maximumf ReLU', relu.replace('arith.maxnumf','arith.maximumf'), expected=('Relu',))
accept('zero on lhs of max', relu.replace('arith.maxnumf %x_7, %cst','arith.maxnumf %cst, %x_7'), expected=('Relu',))
reject('nonzero threshold', relu.replace('dense<0.000000e+00>', 'dense<1.000000e+00>'), 'ReLU requires maximum')
reject('missing finite contract', relu, 'finite-values contract', finite=False)
reject('fast-math Sub', sub.replace('arith.subf %x_7, %y_9', 'arith.subf %x_7, %y_9 fastmath<nnan>'), 'no fast-math')
chain = (fixtures/'add_relu-1025.ttir').read_text()
accept('Sub-ReLU composition', chain.replace('arith.addf','arith.subf'), expected=('Sub','Relu'))
reject('bypass final ReLU', chain.replace('tt.store %1, %value_10','tt.store %1, %value'), 'requires one pointwise result')
reject('disconnected ReLU', chain.replace('arith.maxnumf %value,','arith.maxnumf %x_7,'), 'disconnected computation')
for name, diagnostic in [('strided_load','load must read'), ('incomplete_store','requires exact mask'),
                          ('incomplete_grid','grid=ceil'), ('unsupported_sine','math.sin'),
                          ('unsupported_reduction','tt.reduce')]:
    contract = json.loads((fixtures/f'reject-{name}.contract.json').read_text())
    reject(f'original negative: {name}', (fixtures/f'reject-{name}.ttir').read_text(), diagnostic,
           n=contract['n'], grid=contract['grid'][0], block=contract['block'])
print(f'{count} native compiler checks passed')
