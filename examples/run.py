"""Run installed compiler examples, using generated data and new output directories."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

EXAMPLES=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case',choices=['all','add','model','resnet18'],default='all')
    parser.add_argument('--output',type=Path,default=Path('output')/('examples-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')))
    parser.add_argument('--backend-python',default=os.environ.get('TRITON2TPU_BACKEND_PYTHON'))
    parser.add_argument('--native-dir',default=os.environ.get('TRITON2TPU_NATIVE_DIR'))
    parser.add_argument('--checkpoint',type=Path,help='Use your own compatible/pretrained ResNet18 checkpoint instead of generated parameters')
    parser.add_argument('--image',type=Path,nargs='+',help='Use your own images instead of a generated RGB image')
    args=parser.parse_args()
    if not args.backend_python or not args.native_dir:parser.error('source the installation env.sh, or provide --backend-python and --native-dir')
    if bool(args.checkpoint)!=bool(args.image):parser.error('--checkpoint and --image must be provided together')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',case=args.case,steps=[],resnet_weights='provided by user' if args.checkpoint else 'synthetic; not pretrained')
    def save():(out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    def run(name,command):
        print(name,flush=True)
        with (out/(name+'.log')).open('w') as log:
            p=subprocess.run(list(map(str,command)),stdout=log,stderr=subprocess.STDOUT)
        report['steps'].append(dict(name=name,argv=list(map(str,command)),exit_code=p.returncode));save()
        if p.returncode:print((out/(name+'.log')).read_text()[-5000:])
        p.check_returncode()
    def compile(kind,arguments,target):
        run(kind,[sys.executable,'-I','-m','triton2tpu',kind,*arguments,'--output',target,
                  '--backend-python',args.backend_python,'--native-dir',args.native_dir])
    try:
        if args.case in ('all','add','model'):
            run('prepare-add',[args.backend_python,'-I',EXAMPLES/'prepare.py','add','--output',out/'inputs'])
        if args.case in ('all','add'):
            compile('compile-kernel',[EXAMPLES/'add/kernel.py','--function','add_relu','--invocation',EXAMPLES/'add/invocation.json'],out/'add')
            run('run-add',[args.backend_python,'-I',EXAMPLES/'verify.py','--model-dir',out/'add',
                           '--input',out/'inputs/kernel-input.npz'])
            run('check-add',[args.backend_python,'-I',EXAMPLES/'check.py','--expected',out/'inputs/expected.npy',
                           '--actual',out/'add/validation/cmodel.logical.npz','--key','destination'])
        if args.case in ('all','model'):
            run('export-model',[sys.executable,'-I',EXAMPLES/'model/export.py','--output',out/'model-package'])
            compile('compile-model',[out/'model-package'],out/'model')
            run('run-model',[args.backend_python,'-I',EXAMPLES/'verify.py','--model-dir',out/'model',
                             '--input',out/'inputs/model-input.npz'])
            run('check-model',[args.backend_python,'-I',EXAMPLES/'check.py','--expected',out/'inputs/expected.npy',
                             '--actual',out/'model/validation/cmodel.logical.npz','--key','activation'])
        if args.case in ('all','resnet18'):
            if args.checkpoint:
                checkpoint=args.checkpoint.resolve();images=[p.resolve() for p in args.image]
            else:
                run('prepare-resnet18',[args.backend_python,'-I',EXAMPLES/'prepare.py','resnet18','--output',out/'resnet-inputs'])
                checkpoint=out/'resnet-inputs/synthetic-resnet18.pth';images=[out/'resnet-inputs/synthetic.png']
            compile('compile-resnet18',['--checkpoint',checkpoint],out/'resnet18')
            validation=out/'resnet18-validation'
            run('prepare-reference',[args.backend_python,'-I',EXAMPLES/'resnet18/verify.py','prepare',
                                    '--model-dir',out/'resnet18','--directory',validation,
                                    '--checkpoint',checkpoint,'--image',*images])
            run('gpu-reference',[sys.executable,'-I',EXAMPLES/'resnet18/gpu_reference.py','--directory',validation])
            run('verify-resnet18',[args.backend_python,'-I',EXAMPLES/'resnet18/verify.py','verify',
                                  '--model-dir',out/'resnet18','--directory',validation])
        report['status']='passed'
    except Exception as error:
        report.update(status='failed',error=str(error));raise
    finally:save()
    print('Passed: '+str(out/'report.json'),flush=True)


if __name__=='__main__':main()
