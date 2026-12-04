"""Native acceptance and semantic rejection for real conditional TTIR."""
import copy
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def main():
    tool,opt,fixtures=map(lambda s:Path(s).resolve(),sys.argv[1:4])
    provenance=json.loads((fixtures/'provenance.json').read_text());root=fixtures.parents[2]
    assert hashlib.sha256((root/provenance['source']).read_bytes()).hexdigest()==provenance['source_sha256']
    cases=provenance['kernels'];checks=0
    with tempfile.TemporaryDirectory(prefix='t2t-select-native-') as temp:
        folder=Path(temp)
        def run(text,abi,accepted=True,reason=None):
            nonlocal checks
            (folder/'kernel.ttir').write_text(text);(folder/'abi.json').write_text(json.dumps(abi))
            p=subprocess.run([str(tool),str(folder/'kernel.ttir'),'--invocation',str(folder/'abi.json'),'-o',str(folder/'top.mlir'),'--report',str(folder/'proof.json')],capture_output=True,text=True)
            assert (p.returncode==0)==accepted,p.stderr
            if reason:assert reason in p.stderr,p.stderr
            checks+=1
            return ((folder/'top.mlir').read_text(),json.loads((folder/'proof.json').read_text())) if accepted else p.stderr
        for case in cases:
            text=(fixtures/case['file']).read_text();assert hashlib.sha256(text.encode()).hexdigest()==case['sha256']
            if not case['accepted']:
                run(text,case['invocation'],False,'select semantics:');continue
            top,proof=run(text,case['invocation'])
            assert '"top.'+case['operation']+'"' in top,(case['name'],top)
            assert 'arith.cmpf' not in top and 'arith.select' not in top and 'tt.func' not in top
            if case['mode'] not in (5,6,10,11,12,13,18):assert len(proof['inputs'])==1,(case['name'],proof)
            # Every accepted result also roundtrips through registered Top schemas.
            p=subprocess.run([str(opt),str(folder/'top.mlir'),'-o',str(folder/'roundtrip.mlir')],capture_output=True,text=True)
            assert p.returncode==0,p.stderr;checks+=1
        def get(name):
            c=next(c for c in cases if c['name']==name)
            return (fixtures/c['file']).read_text(),copy.deepcopy(c['invocation'])
        for name in ('maximum-flat','maximum-rows','leaky-flat','leaky-rows'):
            text,abi=get(name);abi['finite_values']=False;run(text,abi,False,'finite')
        text,abi=get('maximum-flat');bad=copy.deepcopy(abi);bad['grid']=[1];run(text,bad,False,'grid')
        text,abi=get('maximum-rows');bad=copy.deepcopy(abi);bad['arguments'][1]['shape']=[1,39];run(text,bad,False,'no candidate')
        for name in ('maximum-flat','maximum-rows'):
            text,abi=get(name);bad=text.replace('arith.cmpf ogt','arith.cmpf ugt');assert bad!=text;run(bad,abi,False,'ordered')
        text,abi=get('clip-reduce')
        # Mutate the reduction tail repair from zero to an existing 1.5 splat.
        cst=re.search(r'(%[\w]+) = arith.constant dense<1\.500000e\+00>',text)
        select=list(re.finditer(r'arith.select (%[\w]+), (%[\w]+), (%[\w]+)',text))[-1]
        assert cst and select
        bad=text[:select.start(3)]+cst.group(1)+text[select.end(3):]
        run(bad,abi,False,'reduction identity')
        # Wrong output coverage is still checked after successful select recovery.
        text,abi=get('leaky-flat');bad=text.replace('arith.cmpi slt','arith.cmpi sle');run(bad,abi,False,'mask')
        # Compare fastmath must not bypass source semantics.
        text,abi=get('maximum-flat')
        bad=re.sub(r'(arith.cmpf ogt, %\w+, %\w+)( : tensor)',r'\1 fastmath<nnan>\2',text)
        assert bad!=text;run(bad,abi,False,'fastmath')
        for name in ('maximum-flat','maximum-rows'):
            text,abi=get(name);top,proof=run(text,abi)
            p=subprocess.run([str(opt),str(folder/'kernel.ttir'),'--pass-pipeline=builtin.module('+proof['pipeline']+')','-o',str(folder/'direct.mlir')],capture_output=True,text=True)
            assert p.returncode==0,p.stderr;checks+=1
    print(f'{checks} select native checks passed; {sum(c["accepted"] for c in cases)} genuine positives and {sum(not c["accepted"] for c in cases)} genuine source rejections')

if __name__=='__main__':main()
