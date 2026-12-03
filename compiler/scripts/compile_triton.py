"""Export a user's Triton JIT function and compile its proven subset to CV181X BF16."""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
import triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget

PROJECT=Path(__file__).resolve().parents[2]


def load_kernel(path, function):
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('triton2tpu_user_kernel',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return getattr(module,function)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('--function',required=True)
    parser.add_argument('--invocation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--data',type=Path,help='NPZ keyed by argument name: frozen parameters and optional runtime inputs')
    parser.add_argument('--run',action='store_true',help='Run Top, Tpu and CModel on --data')
    parser.add_argument('--compiler',type=Path,default=PROJECT/'compiler/build/triton2tpu-kernel')
    parser.add_argument('--cuda-arch',type=int,default=86,help='Triton export target; not the TPU deployment target')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    source=args.source.resolve();invocation=json.loads(args.invocation.read_text());fn=load_kernel(source,args.function)
    parameters={entry['name']:entry for entry in invocation['arguments']}
    constants=dict(invocation['specialization'])
    for parameter in fn.params:
        if parameter.is_constexpr and parameter.default is not inspect.Parameter.empty:
            constants.setdefault(parameter.name,parameter.default)
    invocation['specialization']=constants
    pointer_names=[name for name in fn.arg_names if name not in constants]
    if set(pointer_names)!=set(parameters) or set(constants)&set(parameters):
        raise ValueError('Invocation must bind every function parameter exactly once as a pointer or specialization')
    invocation['arguments']=[parameters[name] for name in pointer_names]
    shutil.copy2(source,out/'source.py');(out/'invocation.json').write_text(json.dumps(invocation,indent=2)+'\n')
    compiled=triton.compile(ASTSource(fn,{name:'*fp32' for name in pointer_names},constexprs=constants),
        target=GPUTarget('cuda',args.cuda_arch,32),options={'enable_fp_fusion':False})
    (out/'kernel.ttir').write_text(compiled.asm['ttir'])
    def run(name,command):
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT)
        steps.append({'name':name,'argv':command,'exit_code':result.returncode})
        (out/'commands.json').write_text(json.dumps(steps,indent=2)+'\n')
        if result.returncode:
            print((out/(name+'.log')).read_text(),file=sys.stderr)
            result.check_returncode()
    steps=[]
    run('native',[str(args.compiler.resolve()),str(out/'kernel.ttir'),'--invocation',str(out/'invocation.json'),
                  '-o',str(out/'model.top_origin.mlir'),'--report',str(out/'native-report.json')])
    provenance={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                'function':args.function,'versions':{name:importlib.metadata.version(name) for name in ('triton','torch')},
                'export_target':f'cuda:sm{args.cuda_arch}','deployment_target':'cv181x BF16',
                'compiler_sha256':hashlib.sha256(args.compiler.read_bytes()).hexdigest(),
                'gpu_execution':False,'conversion':'native C++ semantic proof; no user-supplied operator tag'}
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    command=['bash',str(PROJECT/'01-environment-validation/scripts/cmodel.sh'),'python',
             str(PROJECT/'compiler/scripts/kernel_backend.py'),'--directory',str(out)]
    if args.data:command+=['--data',str(args.data.resolve())]
    if args.run:command.append('--run')
    run('official-backend',command)
    print(out/'model.cvimodel')

if __name__=='__main__':main()
