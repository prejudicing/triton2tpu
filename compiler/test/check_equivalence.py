"""Native equivalence and semantic counterexamples; no GPU execution of mutations."""
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

tool,opt,fixtures=sys.argv[1],sys.argv[2],Path(sys.argv[3]);count=0
records=json.loads((fixtures/'provenance.json').read_text())['kernels'];canonical={}
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    def run(name,text,inv,ok=True):
        global count
        source=d/'kernel.ttir';manifest=d/'invocation.json';out=d/'out.mlir';report=d/'report.json'
        source.write_text(text);manifest.write_text(json.dumps(inv));out.unlink(missing_ok=True);report.unlink(missing_ok=True)
        p=subprocess.run([tool,str(source),'--invocation',str(manifest),'-o',str(out),'--report',str(report)],text=True,capture_output=True)
        if ok:
            assert p.returncode==0,(name,p.stderr)
            r=json.loads(report.read_text());assert r['status']=='passed' and r['ttir_sha256']==hashlib.sha256(text.encode()).hexdigest()
            text=subprocess.run([opt,str(out)],text=True,capture_output=True,check=True).stdout
            assert 'tt.' not in text and 'GenericCpu' not in text
        else:
            assert p.returncode!=0 and not out.exists() and not report.exists(),(name,p.stderr)
            text=None;r=None
        count+=1;return text,r
    for c in records:
        f=fixtures/c['name']
        for file,digest in c['sha256'].items():assert hashlib.sha256((f/file).read_bytes()).hexdigest()==digest
        text=(f/'kernel.ttir').read_text();inv=json.loads((f/'invocation.json').read_text());top,proof=run(c['name'],text,inv)
        if c['family']!='matmul':assert proof['geometry_source']=='ttir-address-mask-proof'
        if c['group'] in canonical:assert canonical[c['group']]==top,c['name']
        else:canonical[c['group']]=top
        # The compiled TTIR already contains specialization. JSON names and
        # deliberately stale values must neither select nor override geometry.
        opaque=copy.deepcopy(inv);opaque['specialization']={'unrelated':123,'SH':99,'SW':97,'KH':17,'DW':11}
        same,_=run(c['name']+'-stale-metadata',text,opaque);assert same==top
        empty=copy.deepcopy(inv);empty.pop('specialization');same,_=run(c['name']+'-no-metadata',text,empty);assert same==top
    def fixture(name):
        f=fixtures/name;return (f/'kernel.ttir').read_text(),json.loads((f/'invocation.json').read_text())
    # Explicitly rewritten IR counterexamples below are not real-source positive fixtures.
    text,inv=fixture('conv_shift_mask-float32');mut=text.replace('arith.ori','arith.andi',1);assert mut!=text;run('wrong-conv-mask',mut,inv,False)
    text,inv=fixture('conv_renamed-float32')
    mut=re.sub(r'(arith\.divsi [^,]+, )%c2_i32( : i32)',r'\1%c3_i32\2',text,count=1)
    assert mut!=text;run('repeated-channel-not-equivalent',mut,inv,False)
    bad=copy.deepcopy(inv);bad['arguments'][1]['shape'][1]=1;run('wrong-channel-contract',text,bad,False)
    text,inv=fixture('max_pool_renamed-float32');mut=text.replace('arith.ori','arith.andi',1);assert mut!=text;run('wrong-pool-mask',mut,inv,False)
    text,inv=fixture('matmul_transpose-aligned');mut=text.replace('array<i32: 1, 0>','array<i32: 0, 1>',1);assert mut!=text;changed,_=run('different-legal-transpose',mut,inv);assert changed!=canonical['matmul-aligned']
    store=next(line for line in text.splitlines() if 'tt.store ' in line)
    parts=store.split(',');mask=parts[2].split(':')[0].strip();acc=parts[1].strip()
    new='    %bad_true = arith.constant dense<true> : tensor<16x16xi1>\n    %bad_mask = arith.xori '+mask+', %bad_true : tensor<16x16xi1>\n'+store.replace(', '+mask+' :',', %bad_mask :')
    assert new!=store;run('inverted-full-tile-output-mask',text.replace(store,new),inv,False)
    new='    %bad_acc = tt.trans '+acc+' {order = array<i32: 1, 0>} : tensor<16x16xf32> -> tensor<16x16xf32>\n'+store.replace(', '+acc+',',', %bad_acc,')
    run('unproven-accumulator-transpose',text.replace(store,new),inv,False)
    text,inv=fixture('matmul_inverse_mask-aligned');mut=text.replace('dense<true>','dense<false>');assert mut!=text;run('missing-inversion',mut,inv,False)
print(f'{count} equivalent-form native checks passed')
