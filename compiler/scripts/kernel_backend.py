"""Process boundary into the pinned official TPU-MLIR Python/tool environment."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import numpy as np
from official_backend import OfficialBackend


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory',type=Path,required=True)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args();directory=args.directory.resolve()
    invocation=json.loads((directory/'invocation.json').read_text())
    native=json.loads((directory/'native-report.json').read_text())
    arguments={a['name']:a for a in invocation['arguments']}
    data=dict(np.load(args.data)) if args.data else {}
    def value(name):
        array=data[name];a=arguments[name]
        if array.dtype!=np.float32 or list(array.shape)!=a['shape']:
            raise ValueError(f'{name}: data dtype/shape must match the invocation')
        return array
    # Stored NPZ avoids the fixed cnpy reader's compressed-container failure.
    np.savez(directory/'weights.npz',**{c['tensor']:value(c['argument']) for c in native['constants']})
    backend=OfficialBackend()
    report={'status':'running','chip':'cv181x','mode':'BF16','cmodel_executed':False,
            'versions':{name:importlib.metadata.version(name) for name in ('tpu-mlir','numpy')},'steps':[]}
    def run(name,command):
        with (directory/(name+'.log')).open('w') as log:
            result=subprocess.run(command,cwd=directory,stdout=log,stderr=subprocess.STDOUT)
        report['steps'].append({'name':name,'argv':command,'exit_code':result.returncode})
        if result.returncode:report['status']='failed'
        (directory/'backend-report.json').write_text(json.dumps(report,indent=2)+'\n')
        result.check_returncode()
    backend.compile(run)
    if args.run:
        np.savez(directory/'inputs.npz',**{a['tensor']:value(a['argument']) for a in native['inputs']})
        for stage in ('top','tpu','cmodel'):run(stage,backend.inference_command(stage))
        raw=np.load(directory/'cmodel.npz')['result'];shape=tuple(arguments[native['output']]['shape'])
        runtime_shape=shape+(1,1) if len(shape)==2 else shape
        if raw.shape!=runtime_shape:raise ValueError(f'CVI output ABI: expected {runtime_shape}, got {raw.shape}')
        np.savez(directory/'cmodel.logical.npz',**{native['output']:raw.reshape(shape)})
        report['cmodel_executed']=True
    report['status']='passed';(directory/'backend-report.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
