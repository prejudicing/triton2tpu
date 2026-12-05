"""Automatic native dispatch uses only pointer ABI, shapes and launch contracts."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

tool,root=sys.argv[1],Path(sys.argv[2]);count=0

def argument(name,role,shape):return dict(name=name,role=role,shape=shape,dtype='float32')
def pointwise(n=1025,grid=5):
    return dict(arguments=[argument('left','input',[1,1,1,n]),argument('right','input',[1,1,1,n]),
                           argument('destination','output',[1,1,1,n])],grid=[grid],block=256,
                layout='contiguous',aliasing='disjoint',finite_values=True)
def from_contract(c):
    roles={'constant_weight':'weight','constant_bias':'bias'}
    return dict(arguments=[argument(a['name'],roles.get(a['role'],a['role']),a['shape']) for a in c['arguments']],
                grid=c['grid'],block=c['block'],layout='contiguous',aliasing=c['aliasing'],finite_values=True)

with tempfile.TemporaryDirectory() as temp:
    directory=Path(temp)
    def check(name,text,manifest,ok=True,op=None):
        global count
        source=directory/'kernel.ttir';invocation=directory/'invocation.json';output=directory/'model.mlir';report=directory/'report.json'
        output.unlink(missing_ok=True);report.unlink(missing_ok=True)
        source.write_text(text);invocation.write_text(json.dumps(manifest))
        p=subprocess.run([tool,str(source),'--invocation',str(invocation),'-o',str(output),'--report',str(report)],text=True,capture_output=True)
        if ok:
            assert p.returncode==0,(name,p.stderr)
            r=json.loads(report.read_text());assert r['status']=='passed' and 'tt.' not in output.read_text()
            if op:assert 'top.'+op in r['operations'],(name,r)
            assert r['ttir_sha256']==hashlib.sha256(text.encode()).hexdigest()
        else:
            assert p.returncode!=0 and 'error:' in p.stderr,(name,p.stderr)
            assert not output.exists() and not report.exists(),name
        count+=1
    for record in json.loads((root/'Inputs/provenance.json').read_text()):
        path=root/'Inputs'/record['file'];text=path.read_text();assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
        if record.get('expected')=='reject':
            c=json.loads(path.with_suffix('.contract.json').read_text());manifest=pointwise(c['n'],c['grid'][0]);manifest['block']=c['block']
        else:
            n=256 if '-256.' in record['file'] else 1025;manifest=pointwise(n,1 if n==256 else 5)
        check(record['file'],text,manifest,record.get('expected')!='reject')
    for family in ('ConvInputs','HeadInputs'):
        for record in json.loads((root/family/'provenance.json').read_text()):
            if record.get('kind')=='view':continue
            path=root/family/record['name'];text=(path/'kernel.ttir').read_text()
            assert hashlib.sha256(text.encode()).hexdigest()==record['sha256']['kernel.ttir']
            c=json.loads((path/'contract.json').read_text())
            check(record['name'],text,from_contract(c),record['expected']=='accept',record.get('op'))
    text=(root/'Inputs/add-1025.ttir').read_text();m=pointwise()
    for name,mutate in [('alias',lambda c:c.update(aliasing='may_alias')),
                        ('layout',lambda c:c.update(layout='strided')),
                        ('dtype',lambda c:c['arguments'][0].update(dtype='float16')),
                        ('role',lambda c:c['arguments'][0].update(role='bias')),
                        ('grid',lambda c:c.update(grid=[4]))]:
        bad=copy.deepcopy(m);mutate(bad);check(name,text,bad,False)
    compatible=copy.deepcopy(m);compatible['arguments'][0]['shape']=[1,1,5,205]
    check('proved flat reshape',text,compatible,True,'Add')
    short=copy.deepcopy(m);short['arguments'][0]['shape']=[1,1,1,1024]
    check('insufficient storage',text,short,False)
    relu=(root/'Inputs/relu-1025.ttir').read_text();bad=copy.deepcopy(m);bad['finite_values']=False
    check('finite relu',relu,bad,False)
print(f'{count} automatic kernel compiler checks passed')
