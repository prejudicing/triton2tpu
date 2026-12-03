"""Inference commands used only by the example validation scripts."""
import importlib.util
from pathlib import Path
import sys


class Inference:
    def __init__(self):
        self.toolkit = Path(importlib.util.find_spec('tpu_mlir').origin).parent

    def inference_command(self,stage):
        models={'top':'model.top.mlir','tpu':'model.tpu.mlir','cmodel':'model.cvimodel'}
        bootstrap=("import os,runpy,sys; safe=os.environ['LD_LIBRARY_PATH']; import tpu_mlir; "
                   "os.environ['LD_LIBRARY_PATH']=safe; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
        return [sys.executable,'-c',bootstrap,str(self.toolkit/'python/tools/model_runner.py'),
                '--input','inputs.npz','--model',models[stage],'--output',stage+'.npz']
