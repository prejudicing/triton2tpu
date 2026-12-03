import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from head_options import head_options
tool,root=sys.argv[1],Path(sys.argv[2]);count=0

def run(text,kind,c,**flags):
    return subprocess.run([tool,head_options(kind,c,**flags),'--mlir-print-debuginfo'],input=text,text=True,capture_output=True)

def check(name,text,kind,c,op=None,**flags):
    global count
    p=run(text,kind,c,**flags)
    if op:
        assert p.returncode==0,(name,p.stderr)
        assert f'"top.{op}"' in p.stdout and 'tt.' not in p.stdout and 'tensor.collapse_shape' not in p.stdout,(name,p.stdout)
        if kind=='linear': assert '"top.Permute"' in p.stdout and 'right_transpose = false' in p.stdout
        q=subprocess.run([tool],input=p.stdout,text=True,capture_output=True);assert q.returncode==0,(name,q.stderr)
    else:
        assert p.returncode!=0 and 'error:' in p.stderr,(name,p.stdout,p.stderr)
        assert '"top.' not in p.stdout
    count+=1

for record in json.loads((root/'provenance.json').read_text()):
    p=root/record['name']
    for f,digest in record['sha256'].items(): assert hashlib.sha256((p/f).read_bytes()).hexdigest()==digest
    check(record['name'],(p/record['file']).read_text(),record['kind'],json.loads((p/'contract.json').read_text()),
          record['op'] if record['expected']=='accept' else None)

p=root/'max-small';text=(p/'kernel.ttir').read_text();c=json.loads((p/'contract.json').read_text())
check('finite contract',text,'pool',c,finite=False)
check('SSA rename',text.replace('%X','%source').replace('@maxpool','@renamed'),'pool',c,'MaxPool')
for key,value in [('grid',[0]),('layout','NHWC'),('aliasing','may_alias')]:
    bad=copy.deepcopy(c);bad[key]=value;check('bad '+key,text,'pool',bad)
p=root/'fc-small';text=(p/'kernel.ttir').read_text();c=json.loads((p/'contract.json').read_text())
check('frozen weights',text,'linear',c,constants=False)
check('FC rename',text.replace('%W','%weights').replace('@linear','@renamed'),'linear',c,'MatMul')
p=root/'flatten-small';text=(p/'view.mlir').read_text();c=json.loads((p/'contract.json').read_text())
check('contiguity contract',text,'view',c,contiguous=False)
check('wrong reassociation',text.replace('[[0], [1, 2, 3]]','[[0, 1], [2, 3]]').replace('tensor<1x30xf32>','tensor<3x10xf32>'),'view',c)
check('non-FP32 view',text.replace('f32','f64'),'view',c)
check('renamed view',text.replace('@main','@renamed'),'view',c,'Reshape')
print(f'{count} native head checks passed')
