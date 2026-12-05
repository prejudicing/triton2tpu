"""Installed command-line entry points."""
import argparse
import os
from pathlib import Path
from . import __version__
from .api import compile_kernel, compile_model, compile_resnet18, compile_source
from .frontend import TensorSpec


def main():
    parser = argparse.ArgumentParser(prog="triton2tpu")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for kind in ("compile", "compile-kernel", "compile-model", "compile-resnet18"):
        p = commands.add_parser(kind)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--backend-python", type=Path, default=os.environ.get("TRITON2TPU_BACKEND_PYTHON"))
        p.add_argument("--native-dir", type=Path, default=os.environ.get("TRITON2TPU_NATIVE_DIR"))
        if kind == "compile":
            p.add_argument("source", type=Path)
            p.add_argument("--entry", required=True)
            p.add_argument("--input", action="append", required=True, metavar="NAME=D0,D1,...")
            p.add_argument("--weights", type=Path, help="NPZ passed to the model entry as weights=")
            p.add_argument("--precision-policy",choices=("strict","bf16"),default="strict",help="Explicitly allow quantized predicates and source FP16/BF16 casts in CV181X BF16 deployment")
            p.add_argument("--input-dtype",action="append",default=[],metavar="NAME=DTYPE")
            p.add_argument("--finite-values", action="store_true", help="Assume finite valid operands/intermediates for ReLU and structured kernels; no data scan is performed")
            p.add_argument("--cuda-arch", type=int, default=86)
        elif kind == "compile-kernel":
            p.add_argument("source", type=Path)
            p.add_argument("--function", required=True)
            p.add_argument("--invocation", type=Path, required=True)
            p.add_argument("--weights", type=Path, help="Frozen constant parameters as NPZ; runtime inputs are not required")
            p.add_argument("--cuda-arch", type=int, default=86)
        elif kind == "compile-model":
            p.add_argument("source", type=Path)
            p.add_argument("--outputs", nargs="+")
        else:
            p.add_argument("--checkpoint", type=Path, required=True)
            p.add_argument("--input-shape", type=int, nargs=4, default=[1, 3, 224, 224], metavar=("N", "C", "H", "W"))
            p.add_argument("--cuda-arch", type=int, default=86)
            p.add_argument("--source", type=Path)
            p.add_argument("--class-name", default="TritonResNet18")
    args = parser.parse_args()
    if args.backend_python is None:
        parser.error("set --backend-python or TRITON2TPU_BACKEND_PYTHON to the isolated backend interpreter")
    common = dict(backend_python=args.backend_python, native_dir=args.native_dir)
    if args.command == "compile":
        inputs = {}
        dtypes = dict(item.split("=",1) for item in args.input_dtype)
        for item in args.input:
            name, shape = item.split("=", 1)
            if name in inputs:
                parser.error(f"Duplicate input name: {name}")
            inputs[name] = TensorSpec(tuple(map(int, shape.split(","))), dtypes.get(name,"float32"))
        result = compile_source(args.source, args.entry, inputs, args.output, weights=args.weights,
                                finite_values=args.finite_values, cuda_arch=args.cuda_arch, precision_policy=args.precision_policy, **common)
    elif args.command == "compile-kernel":
        result = compile_kernel(args.source, args.function, args.invocation, args.output,
                                weights=args.weights, cuda_arch=args.cuda_arch, **common)
    elif args.command == "compile-model":
        result = compile_model(args.source, args.output, outputs=args.outputs, **common)
    else:
        result = compile_resnet18(args.checkpoint, args.output, input_shape=args.input_shape, cuda_arch=args.cuda_arch,
                                  source=args.source, class_name=args.class_name, **common)
    print(result)
