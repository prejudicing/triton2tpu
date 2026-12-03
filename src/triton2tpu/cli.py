"""Installed command-line entry points."""
import argparse
import os
from pathlib import Path
from . import __version__
from .api import compile_kernel, compile_model, compile_resnet18


def main():
    parser = argparse.ArgumentParser(prog="triton2tpu")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    for kind in ("compile-kernel", "compile-model", "compile-resnet18"):
        p = commands.add_parser(kind)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--backend-python", type=Path, default=os.environ.get("TRITON2TPU_BACKEND_PYTHON"))
        p.add_argument("--native-dir", type=Path, default=os.environ.get("TRITON2TPU_NATIVE_DIR"))
        p.add_argument("--run", action="store_true")
        if kind == "compile-kernel":
            p.add_argument("source", type=Path)
            p.add_argument("--function", required=True)
            p.add_argument("--invocation", type=Path, required=True)
            p.add_argument("--data", type=Path)
            p.add_argument("--cuda-arch", type=int, default=86)
        elif kind == "compile-model":
            p.add_argument("source", type=Path)
            p.add_argument("--outputs", nargs="+")
            p.add_argument("--data", type=Path)
        else:
            p.add_argument("--checkpoint", type=Path, required=True)
            p.add_argument("--image", nargs="+", type=Path, required=True)
            p.add_argument("--source", type=Path)
            p.add_argument("--class-name", default="TritonResNet18")
    args = parser.parse_args()
    if args.backend_python is None:
        parser.error("set --backend-python or TRITON2TPU_BACKEND_PYTHON to the isolated backend interpreter")
    common = dict(backend_python=args.backend_python, native_dir=args.native_dir, run_model=args.run)
    if args.command == "compile-kernel":
        result = compile_kernel(args.source, args.function, args.invocation, args.output,
                                data=args.data, cuda_arch=args.cuda_arch, **common)
    elif args.command == "compile-model":
        result = compile_model(args.source, args.output, outputs=args.outputs, data=args.data, **common)
    else:
        result = compile_resnet18(args.checkpoint, args.image, args.output, source=args.source, class_name=args.class_name, **common)
    print(result)
