"""Dependency-free native proof regressions on exported, hashed Triton TTIR."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

tool,fixtures=sys.argv[1],Path(sys.argv[2]);count=0
records=json.loads((fixtures/'provenance.json').read_text())['kernels']
with tempfile.TemporaryDirectory() as tmp:
    folder=Path(tmp)
    def run(name,text,inv,ok=True):
        global count
        source=folder/'kernel.ttir';source.write_text(text)
        manifest=folder/'invocation.json';manifest.write_text(json.dumps(inv))
        out=folder/'out.mlir';report=folder/'report.json'
        out.unlink(missing_ok=True);report.unlink(missing_ok=True)
        p=subprocess.run([tool,str(source),'--invocation',str(manifest),'-o',str(out),'--report',str(report)],text=True,capture_output=True)
        if ok:
            assert p.returncode==0,(name,p.stderr)
            r=json.loads(report.read_text());assert r['status']=='passed'
            assert r['transport_dtype']=='float32'
            assert 'tt.' not in out.read_text() and 'GenericCpu' not in out.read_text()
            assert r['ttir_sha256']==hashlib.sha256(text.encode()).hexdigest()
            if name=='where':assert r['global_codegen']
            if name=='half-matmul':assert r['fp32_accumulator']
        else:assert p.returncode!=0 and not out.exists() and not report.exists(),(name,p.stderr)
        count+=1
    for record in records:
        path=fixtures/record['name']
        for file,digest in record['sha256'].items():assert hashlib.sha256((path/file).read_bytes()).hexdigest()==digest
        text=(path/'kernel.ttir').read_text();inv=json.loads((path/'invocation.json').read_text())
        run(record['name'],text,inv)
        bad=copy.deepcopy(inv);bad['arguments'][0]['dtype']='bool' if bad['arguments'][0]['dtype']!='bool' else 'float32'
        run(record['name']+'-wrong-pointer-dtype',text,bad,False)
        if inv['precision_policy']=='bf16':
            bad=copy.deepcopy(inv);bad['precision_policy']='strict';run(record['name']+'-strict',text,bad,False)
    def fixture(name):
        p=fixtures/name;return (p/'kernel.ttir').read_text(),json.loads((p/'invocation.json').read_text())
    text,inv=fixture('where')
    for key,value in [('finite_values',False),('grid',[1]),('aliasing','may_alias')]:
        bad=copy.deepcopy(inv);bad[key]=value;run('where-'+key,text,bad,False)
    run('unordered-nan-sensitive-compare',text.replace('cmpf ogt','cmpf ugt'),inv,False)
    text,inv=fixture('stride');bad=copy.deepcopy(inv);bad['arguments'][0]['shape']=[49]
    run('short-strided-storage',text,bad,False)
    bad=copy.deepcopy(inv);bad['arguments'][-1]['offset']=1
    run('output-hole',text,bad,False)
    text,inv=fixture('transpose3')
    run('duplicate-permutation-axis',text.replace('array<i32: 2, 0, 1>','array<i32: 2, 0, 0>'),inv,False)
print(f'{count} tensor upgrade native checks passed')
