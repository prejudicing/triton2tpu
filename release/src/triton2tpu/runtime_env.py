"""Configure the installed TPU-MLIR wheel, without any development-tree paths."""
import importlib.util
import os
from pathlib import Path
import sys


def configure_backend():
    toolkit = Path(importlib.util.find_spec("tpu_mlir").origin).parent
    os.environ["TPUC_ROOT"] = str(toolkit)
    os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "4")
    os.environ["PATH"] = os.pathsep.join([str(toolkit/"bin"), str(toolkit/"python/tools"), os.environ["PATH"]])
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join([
        "/lib/x86_64-linux-gnu", "/usr/lib/x86_64-linux-gnu",
        str(toolkit/"lib"), str(toolkit/"lib/third_party")])
    os.environ["PYTHONPATH"] = os.pathsep.join([str(toolkit), str(toolkit/"python"), str(toolkit/"lib")])
    sys.path.extend([str(toolkit), str(toolkit/"python"), str(toolkit/"lib")])
    return toolkit
