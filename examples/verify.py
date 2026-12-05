"""Execute compiled add/model examples independently of the compiler."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from triton2tpu.runtime_env import configure_backend
from triton2tpu.dtypes import source_values

# -I excludes the script directory; explicitly load the example-only helper.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import Inference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True)
    args = parser.parse_args()
    configure_backend()
    out = args.model_dir.resolve()
    result = out/'validation'
    result.mkdir()
    request = json.loads((out/'request.json').read_text())
    if request['kind'] == 'kernel':
        native = json.loads((out/'native-report.json').read_text())
        invocation = json.loads((out/'invocation.json').read_text())
        arguments = {a['name']: a for a in invocation['arguments']}
        data = np.load(args.input)
        np.savez(result/'inputs.npz', **{a['tensor']: source_values(data[a['argument']],arguments[a['argument']]['dtype']) for a in native['inputs']})
        inputs = result/'inputs.npz'
    else:
        graph = json.loads((out/'graph.json').read_text())
        kinds = {n['name']:n.get('dtype','float32') for n in graph['nodes'] if n['op']=='input'}
        data = dict(np.load(args.input))
        if any(t!='float32' for t in kinds.values()):
            inputs = result/'inputs.npz'
            np.savez(inputs,**{n:source_values(a,kinds.get(n,'float32')) for n,a in data.items()})
        else:
            inputs = args.input.resolve()
    backend = Inference()
    for stage in ('top', 'tpu', 'cmodel'):
        command = backend.inference_command(stage)
        command[command.index('--input')+1] = str(inputs)
        command[command.index('--output')+1] = str(result/(stage+'.npz'))
        with (result/(stage+'.log')).open('w') as log:
            subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    import os
    safe = os.environ["LD_LIBRARY_PATH"]
    import tpu_mlir
    os.environ["LD_LIBRARY_PATH"] = safe
    from utils.mlir_parser import MlirParser, Operation as ParsedOperation
    if request["kind"] == "kernel":
        outputs = [native["output"]]
        shapes = {name: tuple(arguments[name]["shape"]) for name in outputs}
    else:
        outputs = request["outputs"]
        shapes = {n["name"]: tuple(n["shape"]) for n in json.loads((out/"graph.json").read_text())["nodes"]}
    for stage in ('top', 'tpu', 'cmodel'):
        parsed = MlirParser(str(out/('model.top.mlir' if stage == 'top' else 'model.tpu.mlir')))
        physical = [ParsedOperation.outputs(v.owner)[list(v.owner.results).index(v)] for v in parsed.return_op.operands]
        assert len(physical) == len(outputs)
        raw, logical = np.load(result/(stage+'.npz')), {}
        for name, runtime in zip(outputs, physical):
            array, shape = raw[runtime], shapes[name]
            abi = shape+(1,)*(4-len(shape)) if stage == 'cmodel' and len(shape)<4 else shape
            if array.shape != abi:
                raise ValueError(f"{stage} output ABI mismatch for {name}: {array.shape} != {abi}")
            logical[name] = array.reshape(shape)
        np.savez(result/(stage+'.logical.npz'), **logical)


if __name__ == '__main__':
    main()
