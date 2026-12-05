"""Native P3/P4 acceptance, provenance and explicitly mutated semantic rejections."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    tool, fixtures=Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve()
    records=json.loads((fixtures/'provenance.json').read_text())['kernels']
    root=fixtures.parents[2];checks=0
    opt=Path(sys.argv[3]).resolve() if len(sys.argv)>3 else tool.parent/'triton2tpu-opt'
    with tempfile.TemporaryDirectory(prefix='t2t-structured-native-') as tmp:
        folder=Path(tmp)
        def run(text,abi,expected=True,reason=None):
            nonlocal checks
            (folder/'source.ttir').write_text(text);(folder/'invocation.json').write_text(json.dumps(abi))
            p=subprocess.run([str(tool),str(folder/'source.ttir'),'--invocation',str(folder/'invocation.json'),'-o',str(folder/'top.mlir'),'--report',str(folder/'proof.json')],text=True,capture_output=True)
            assert (p.returncode==0)==expected,p.stderr
            if reason:assert reason in p.stderr,p.stderr
            checks+=1
            return (folder/'top.mlir').read_text() if expected else p.stderr
        for case in records:
            text=(fixtures/case['file']).read_text()
            assert hashlib.sha256(text.encode()).hexdigest()==case['sha256']
            assert hashlib.sha256((root/'examples/generic_model'/case['source']).read_bytes()).hexdigest()==case['source_sha256']
            top=run(text,case['invocation'])
            expected='top.MatMul' if case['source']=='matmul.py' else 'top.Reduce' if case['entry'] in ('sum_rows','max_rows','softmax','layer_norm','rms_norm') else 'top.Abs' if case['entry'] in ('abs','select') else 'top.Pow' if case['entry']=='rsqrt' else 'top.'+case['entry'].capitalize()
            assert expected in top,(case['name'],top)
            assert 'tt.func' not in top and 'tt.dot' not in top
            if case['entry']=='softmax':assert top.count('"top.Reduce"')==2 and 'top.Exp' in top and 'top.Div' in top
            if case['entry'] in ('layer_norm','rms_norm'):assert 'ReduceMean' in top and 't2t.scalar_value' in top and 'ConstantFill' not in top
            if 'bias_relu' in case['entry']:assert 'top.Relu' in top
        def get(name):
            c=next(c for c in records if c['name']==name)
            return (fixtures/c['file']).read_text(),copy.deepcopy(c['invocation'])
        text,abi=get('sum_rows-3x13')
        for mutation,reason in [
            (text.replace('arith.addf %y_', 'arith.mulf %y_'),'combine region'),
            (text.replace('axis = 0 : i32','axis = 1 : i32'),'row lane axis'),
            (text.replace('dense<0.000000e+00>','dense<1.000000e+00>'),'reduction identity'),
            (text.replace('arith.cmpi slt','arith.cmpi sle'),'mask must be'),
]:
            assert mutation!=text
            run(mutation,abi,False,reason)
        # This was previously outside the contiguous-row subset. It is now
        # a valid read-only overlapping view, NOT the original stride13 sum.
        view=run(text.replace('%c13_i32 = arith.constant 13','%c13_i32 = arith.constant 12'),abi)
        assert 'input_stride = [12, 1]' in view and 'top.Reduce' in view
        # Invalid region argument types must not bypass tt.reduce semantics.
        start=text.index('    ^bb0(');end=text.index('    })',start)
        mutation=text[:start]+text[start:end].replace('f32','f16')+text[end:]
        run(mutation,abi,False,'combine arguments')
        bad=copy.deepcopy(abi);bad['grid']=[2];run(text,bad,False,'grid=rows')
        bad=copy.deepcopy(abi);bad['finite_values']=False;run(text,bad,False,'finite FP32 rows')
        bad=copy.deepcopy(abi);bad['aliasing']='overlap';run(text,bad,False,'aliasing')
        text,abi=get('softmax-3x13')
        # Remove the -infinity max identity from padded lanes (explicit mutation).
        bad=text.replace('dense<0xFF800000>','dense<0.000000e+00>');assert bad!=text;run(bad,abi,False,'reduction identity')
        text,abi=get('matmul-19x23x21')
        for before,after,reason in [
            ('%c1_i32 = arith.constant 1','%c1_i32 = arith.constant 2','complete dot'),
            ('%c2_i32 = arith.constant 2','%c2_i32 = arith.constant 1','complete dot'),
            ('dense<0.000000e+00>','dense<1.000000e+00>','zero FP32'),
            ('arith.andi','arith.addi','boolean mask logic'),
            ('%c16_i32 = arith.constant 16','%c16_i32 = arith.constant 15','indexing/mask'),
            ('tt.get_program_id y','tt.get_program_id x','B indexing/mask')]:
            mutated=text.replace(before,after);assert mutated!=text
            run(mutated,abi,False,reason)
        bad=copy.deepcopy(abi);bad['grid']=[1,2];run(text,bad,False,'launch grid')
        bad=copy.deepcopy(abi);bad['block']=32;run(text,bad,False,'declared block')
        bad=copy.deepcopy(abi);bad['finite_values']=False;run(text,bad,False,'finite disjoint')
        bad=copy.deepcopy(abi);bad['arguments'][1]['shape']=[21,23];run(text,bad,False,'no candidate')
        bad=copy.deepcopy(abi);bad['arguments'][0]['dtype']='float16';run(text,bad,False,'float32')
        text,abi=get('bias_relu-19x23x21')
        bad=copy.deepcopy(abi);bad['arguments'][2]['shape']=[20];run(text,bad,False,'bias must be')
        # Crosswire the dot accumulator to its original zero: loses the K loop carry.
        text,abi=get('matmul-19x23x21')
        import re
        m=re.search(r'(tt\.dot [^\n]*, )(%acc_\d+)( : tensor)',text);assert m
        mutated=text[:m.start(2)]+ '%cst_4'+text[m.end(2):]
        run(mutated,abi,False,'indexing/mask')
        # Public direct-pass interface must load output dialect dependencies;
        # this exercises mlir-opt's lazy loading, unlike compileKernel's context.
        for name in ('softmax-3x13','matmul-19x23x21'):
            text,abi=get(name);run(text,abi)
            pipeline=json.loads((folder/'proof.json').read_text())['pipeline']
            command=[str(opt),str(folder/'source.ttir'),'--pass-pipeline=builtin.module('+pipeline+')','-o',str(folder/'direct.mlir')]
            p=subprocess.run(command,text=True,capture_output=True);assert p.returncode==0,p.stderr;checks+=1
            p=subprocess.run([str(opt),str(folder/'direct.mlir'),'-o',str(folder/'roundtrip.mlir')],text=True,capture_output=True)
            assert p.returncode==0,p.stderr;checks+=1
    print(f'{checks} structured native checks passed ({len(records)} genuine source positives; 23 mutated negatives plus 6 direct-interface/recheck checks)')

if __name__=='__main__':main()
