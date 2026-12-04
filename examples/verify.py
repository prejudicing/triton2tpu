"""Execute compiled add/model examples independently of the compiler."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from triton2tpu.runtime_env import configure_backend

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
        np.savez(result/'inputs.npz', **{a['tensor']: data[a['argument']] for a in native['inputs']})
        inputs = result/'inputs.npz'
    else:
        inputs = args.input.resolve()
    backend = Inference()
    for stage in ('top', 'tpu', 'cmodel'):
        command = backend.inference_command(stage)
        command[command.index('--input')+1] = str(inputs)
        command[command.index('--output')+1] = str(result/(stage+'.npz'))
        with (result/(stage+'.log')).open('w') as log:
            subprocess.run(command, cwd=out, stdout=log, stderr=subprocess.STDOUT, check=True)
    if request["kind"] == "kernel":
        raw = np.load(result/"cmodel.npz")["result"]
        shape = tuple(arguments[native["output"]]["shape"])
        runtime_shape = shape+(1, 1) if len(shape) == 2 else shape
        if raw.shape != runtime_shape:
            raise ValueError(f"CVI output ABI: expected {runtime_shape}, got {raw.shape}")
        np.savez(result/"cmodel.logical.npz", **{native["output"]: raw.reshape(shape)})
    if request["kind"] == "model":
        import os
        safe = os.environ["LD_LIBRARY_PATH"]
        import tpu_mlir
        os.environ["LD_LIBRARY_PATH"] = safe
        from utils.mlir_parser import MlirParser, Operation as ParsedOperation
        shapes = {n["name"]: tuple(n["shape"]) for n in json.loads((out/"graph.json").read_text())["nodes"]}
        for stage in ('top', 'tpu', 'cmodel'):
            parsed = MlirParser(str(out/('model.top.mlir' if stage == 'top' else 'model.tpu.mlir')))
            physical = [ParsedOperation.outputs(v.owner)[list(v.owner.results).index(v)] for v in parsed.return_op.operands]
            assert len(physical) == len(request["outputs"])
            raw, logical = np.load(result/(stage+'.npz')), {}
            for name, runtime in zip(request["outputs"], physical):
                array, shape = raw[runtime], shapes[name]
                abi = shape+(1, 1) if stage == 'cmodel' and len(shape) == 2 else shape
                if array.shape != abi:
                    raise ValueError(f"{stage} output ABI mismatch for {name}: {array.shape} != {abi}")
                logical[name] = array.reshape(shape)
            np.savez(result/(stage+'.logical.npz'), **logical)


if __name__ == '__main__':
    main()
