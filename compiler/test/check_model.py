"""Native model assembly: SSA bindings, shapes, constants, outputs, and labels."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

tool,root=sys.argv[1],Path(sys.argv[2]);count=0
for record in json.loads((root/'provenance.json').read_text())['kernels']:
    assert hashlib.sha256((root/record['file']).read_bytes()).hexdigest()==record['sha256']

def run(source,output,*,finite=True,outputs=None):
    args=[tool,'--source',str(source),'-o',str(output),'--report',str(output.with_suffix('.json'))]
    if finite:args.append('--finite-values')
    if outputs:args+=['--outputs='+','.join(outputs)]
    return subprocess.run(args,capture_output=True,text=True)

def check(name,source,ok=True,diagnostic='',**kwargs):
    global count
    output=source/'result.mlir';p=run(source,output,**kwargs)
    if ok:
        assert p.returncode==0,(name,p.stderr)
        text=output.read_text();report=json.loads(output.with_suffix('.json').read_text())
        assert report['status']=='passed' and 'tt.' not in text
    else:
        assert p.returncode!=0 and diagnostic in p.stderr,(name,p.stderr)
        assert not output.exists(),name
    count+=1
    return output

with tempfile.TemporaryDirectory() as temporary:
    tmp=Path(temporary)
    def package(name,source='pointwise'):
        dst=tmp/name;shutil.copytree(root/source,dst);return dst
    p=package('positive');o=check('two kernels',p);report=json.loads(o.with_suffix('.json').read_text())
    assert report['real_ttir_kernels']==2 and report['explicit_views']==0
    assert 'tensor<1x1x1x1025xf32>' in o.read_text()
    p=package('head','head');o=check('parallel FC and view',p);text=o.read_text();report=json.loads(o.with_suffix('.json').read_text())
    assert report['weights']==4 and report['real_ttir_kernels']==3 and report['explicit_views']==1
    for name in ['WA','BA','WB','BB','fcA','fcB']:assert f'loc("{name}")' in text
    assert 'loc("W")' not in text and 'loc("B")' not in text and text.count('"top.Permute"')==2
    p=package('selected');o=check('output order',p,outputs=['activation','sum']);assert json.loads(o.with_suffix('.json').read_text())['outputs']==['activation','sum']
    for name,mutation,diagnostic in [
        ('wrong-label',lambda g:g['nodes'][2].update(op='Mul'),'native result op/shape'),
        ('wrong-output-shape',lambda g:g['nodes'][2].update(shape=[1,1,5,205]),'native result op/shape'),
        ('wrong-input-shape',lambda g:g['nodes'][0].update(shape=[1,1,5,205]),'logical input shape'),
        ('binding-disagreement',lambda g:g['nodes'][2].update(inputs=['Y','X']),'binding mismatch'),
        ('forward-reference',lambda g:g['nodes'][2].update(inputs=['activation','Y']),'forward/missing'),
        ('duplicate-name',lambda g:g['nodes'].append(copy.deepcopy(g['nodes'][0])),'duplicate node'),
    ]:
        p=package(name);g=json.loads((p/'graph.json').read_text());mutation(g);(p/'graph.json').write_text(json.dumps(g));check(name,p,False,diagnostic)
    for name,outputs in [('unknown-output',['unknown']),('duplicate-output',['sum','sum'])]:
        p=package(name);check(name,p,False,'unknown or duplicate',outputs=outputs)
    p=package('finite');check('finite contract',p,False,'finite-values contract',finite=False)
    p=package('bad-kernel');f=p/'layers/sum/kernel.ttir';f.write_text(f.read_text().replace('dense<1025>','dense<1024>'));check('actual TTIR mask',p,False,'requires exact mask')
    p=package('dynamic-weight','head');g=json.loads((p/'graph.json').read_text());next(n for n in g['nodes'] if n['name']=='WA')['op']='input';(p/'graph.json').write_text(json.dumps(g));check('frozen binding',p,False,'frozen graph weights')
    p=package('bad-weight-shape','head');g=json.loads((p/'graph.json').read_text());next(n for n in g['nodes'] if n['name']=='WA')['shape']=[512,1000];(p/'graph.json').write_text(json.dumps(g));check('weight shape',p,False,'constant shape/name')
    p=package('bad-view','head');f=p/'layers/flat/contract.json';c=json.loads(f.read_text());c['layout']='strided';f.write_text(json.dumps(c));check('contiguous view',p,False,'NCHW-contiguous')
print(f'{count} native model checks passed')
