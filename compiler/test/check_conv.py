"""Native Conv proof tests: unchanged real TTIR, and explicit semantic negatives."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from conv_options import conv_options

tool, root=sys.argv[1],Path(sys.argv[2])
count=0


def run(text,contract,constants=True):
    return subprocess.run([tool,conv_options(contract,constants=constants),'--mlir-print-debuginfo'],
                          input=text,text=True,capture_output=True)


def accept(name,text,contract):
    global count
    p=run(text,contract)
    assert p.returncode==0,(name,p.stderr)
    assert '"top.Conv"' in p.stdout and 'scf.' not in p.stdout and 'tt.' not in p.stdout,(name,p.stdout)
    assert '"top.Weight"' in p.stdout and 'loc("W")' in p.stdout
    assert ('"top.None"' in p.stdout)==(not contract['bias'])
    assert '<{' not in p.stdout, 'Target interchange uses attribute dictionaries, not ODS properties'
    proof=json.loads(next(s.split('triton2tpu-conv-proof: ',1)[1] for s in p.stderr.splitlines() if s.startswith('triton2tpu-conv-proof: ')))
    assert proof['checked_lanes']==contract['grid'][0]*contract['block']
    assert proof['total_products_per_valid_output']==contract['weight_shape'][1]*contract['weight_shape'][2]*contract['weight_shape'][3]
    again=subprocess.run([tool],input=p.stdout,text=True,capture_output=True)
    assert again.returncode==0,(name,again.stderr)
    count+=1
    return proof


def reject(name,text,contract,constants=True):
    global count
    p=run(text,contract,constants)
    assert p.returncode!=0 and 'error:' in p.stderr,(name,p.stdout,p.stderr)
    assert '"top.Conv"' not in p.stdout
    count+=1


for record in json.loads((root/'provenance.json').read_text()):
    source=root/record['name']
    for file,digest in record['sha256'].items():
        assert hashlib.sha256((source/file).read_bytes()).hexdigest()==digest
    text=(source/'kernel.ttir').read_text()
    contract=json.loads((source/'contract.json').read_text())
    if record['expected']=='accept':
        proof=accept(record['name'],text,contract)
        expected='scf.for' if record['suite'] in ('reduction','resnet18') else 'static-unroll'
        assert proof['reduction']==expected
    else:
        reject(record['name'],text,contract)

source=root/'reduction-ci512-k3-loop'
text=(source/'kernel.ttir').read_text()
contract=json.loads((source/'contract.json').read_text())
proof=accept('renamed SSA and symbol',text.replace('%X','%source').replace('@conv2d_loop','@renamed'),contract)
assert proof['products_per_lane']==9 and proof['channel_iterations']==512
prefix,body=text.split('    %acc = scf.for',1)
true_mask=prefix+'    %truth = arith.constant dense<true> : tensor<64xi1>\n'+\
          '    %valid_and = arith.andi %valid_12, %truth : tensor<64xi1>\n'+\
          '    %acc = scf.for'+body.replace('%valid_12','%valid_and')
accept('true i1 mask AND',true_mask,contract)
for name,operation in [('i1 signed compare','arith.cmpi slt,'),('i1 address arithmetic','arith.addi')]:
    modified=prefix+f'    %bad = {operation} %valid_12, %valid_12 : tensor<64xi1>\n    %acc = scf.for'+body
    p=run(modified,contract)
    assert p.returncode!=0 and 'require i32' in p.stderr,(name,p.stderr)
    count+=1
reject('undeclared frozen weights',text,contract,constants=False)
reject('store writes X',text.replace('tt.splat %Z','tt.splat %X'),contract)
reject('arbitrary floating arithmetic',text.replace('arith.mulf','arith.divf'),contract)
reject('nonzero masked padding',text.replace('dense<0.000000e+00>','dense<1.000000e+00>'),contract)
assert 'iter_args(%acc_16 = %cst_4)' in text
nonzero=text.replace('    %acc = scf.for',
    '    %initial = arith.constant dense<1.000000e+00> : tensor<64xf32>\n    %acc = scf.for')
nonzero=nonzero.replace('iter_args(%acc_16 = %cst_4)','iter_args(%acc_16 = %initial)')
reject('nonzero loop init',nonzero,contract)
# Contract mismatches must be rejected by C++, rather than Python preprocessing.
for key,value in [('group',2),('dilations',[2,2]),('layout','NHWC'),('weight_layout','HWIO'),
                  ('aliasing','may_alias'),('strides',[3,3])]:
    bad=copy.deepcopy(contract);bad[key]=value
    reject('unsupported '+key,text,bad)
print(f'{count} native Conv checks passed')
