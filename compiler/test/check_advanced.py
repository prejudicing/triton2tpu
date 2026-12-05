"""Native proofs for actual exported row/batch/spatial programs and model linking."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

tool,modeltool,fixtures=sys.argv[1],sys.argv[2],Path(sys.argv[3]);checks=0
records=json.loads((fixtures/'provenance.json').read_text())['kernels']
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    def run(name,text,inv,ok=True):
        global checks
        source=folder/'kernel.ttir';source.write_text(text);manifest=folder/'invocation.json';manifest.write_text(json.dumps(inv))
        out=folder/'out.mlir';report=folder/'report.json';out.unlink(missing_ok=True);report.unlink(missing_ok=True)
        p=subprocess.run([tool,str(source),'--invocation',str(manifest),'-o',str(out),'--report',str(report)],text=True,capture_output=True)
        if ok:
            assert p.returncode==0,(name,p.stderr)
            r=json.loads(report.read_text());assert r['status']=='passed' and r['ttir_sha256']==hashlib.sha256(text.encode()).hexdigest()
            assert 'tt.' not in out.read_text() and 'GenericCpu' not in out.read_text()
            assert r['transport_dtype']=='float32'
            if name.startswith('batch'):assert r['fp32_accumulator']
        else:assert p.returncode!=0 and not out.exists() and not report.exists(),(name,p.stderr)
        checks+=1
    for record in records:
        path=fixtures/record['name']
        for file,digest in record['sha256'].items():assert hashlib.sha256((path/file).read_bytes()).hexdigest()==digest
        for layer in (path/'layers').iterdir():
            text=(layer/'kernel.ttir').read_text();inv=json.loads((layer/'invocation.json').read_text())
            run(record['name']+'-'+layer.name,text,inv)
            bad=copy.deepcopy(inv);bad['grid'][0]+=1
            # Rows and dot require exact grid; spatial grids use exact ceil.
            # Flat kernels can legally launch fully-masked extra programs.
            if record['name']!='attention' and not (record['name']=='transpose-norm' and layer.name.startswith('tile2d')):run(record['name']+'-coverage',text,bad,False)
            if inv['precision_policy']=='bf16':
                bad=copy.deepcopy(inv);bad['precision_policy']='strict';run(record['name']+'-precision',text,bad,False)
    def fixture(name):
        layer=next((fixtures/name/'layers').iterdir());return (layer/'kernel.ttir').read_text(),json.loads((layer/'invocation.json').read_text())
    text,inv=fixture('reduce_sum');run('wrong-combine',text.replace('arith.addf','arith.mulf'),inv,False)
    run('wrong-axis',text.replace('axis = 0 : i32','axis = 1 : i32'),inv,False)
    bad=copy.deepcopy(inv);bad['finite_values']=False;run('finite-row-contract',text,bad,False)
    text,inv=fixture('norm');bad=copy.deepcopy(inv);bad['arguments'][1]['shape']=[12];run('affine-shape',text,bad,False)
    text,inv=fixture('batch');run('wrong-batch-address',text.replace('tt.get_program_id z','tt.get_program_id x'),inv,False)
    bad=copy.deepcopy(inv);bad['grid'][2]=1;run('incomplete-batches',text,bad,False)
    text,inv=fixture('batch-rt');bad=copy.deepcopy(inv);bad['arguments'][1]['shape']=[1,23,7];run('false-transpose',text,bad,False)
    text,inv=fixture('asymmetric_conv');bad=copy.deepcopy(inv);bad['specialization']['DH']=1;run('metadata-cannot-override-dilation',text,bad)
    text,inv=fixture('grouped_conv');bad=copy.deepcopy(inv);bad['arguments'][1]['shape'][1]=1;run('false-groups',text,bad,False)
    text,inv=fixture('avg_pool');bad=copy.deepcopy(inv);bad['specialization']['SH']=1;run('metadata-cannot-override-pool-stride',text,bad)
    # A real four-kernel model contains two source None sentinels. They must
    # become one, or the pinned official saveWeight asserts on "NoneOp".
    out=folder/'attention.mlir';report=folder/'model-report.json'
    p=subprocess.run([modeltool,'--source',str(fixtures/'attention'),'--finite-values','-o',str(out),'--report',str(report)],text=True,capture_output=True)
    assert p.returncode==0,p.stderr
    assert out.read_text().count('"top.None"')==1
    r=json.loads(report.read_text());assert r['real_ttir_kernels']==4 and len(r['outputs'])==2
    checks+=1
print(f'{checks} advanced native checks passed')
