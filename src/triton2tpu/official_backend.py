"""Shared official tool invocations; no TTIR analysis or Top construction."""
import importlib.util
from pathlib import Path
import sys


class OfficialBackend:
    def __init__(self):
        self.toolkit=Path(importlib.util.find_spec('tpu_mlir').origin).parent
        self.opt=str(self.toolkit/'bin/tpuc-opt')

    def compile(self,run):
        run('top-opt',[self.opt,'model.top_origin.mlir','--struct-optimize','--shape-infer','--canonicalize',
                       '--extra-optimize','-o','model.top.mlir'])
        run('lowering',[self.opt,'model.top.mlir','--processor-assign=chip=cv181x mode=BF16','--processor-top-optimize',
             '--convert-top-to-tpu=weightFileName=model.bf16.weights.npz asymmetric=false','--canonicalize','--weight-fold','-o','model.tpu.mlir'])
        run('backend',[self.opt,'model.tpu.mlir','--mlir-disable-threading','--strip-io-quant','--processor-tpu-optimize',
             '--dev-parallel','--weight-reorder','--subnet-divide=dynamic=false','--op-reorder','--topo-sort',
             '--layer-group=opt=2','--core-parallel','--after-layergroup-weight-reorder','--address-assign','-o','model.final.mlir'])
        run('codegen',[self.opt,'model.final.mlir','--codegen=model_file=model.cvimodel model_version=latest','-o','/dev/null'])

    def inference_command(self,stage):
        models={'top':'model.top.mlir','tpu':'model.tpu.mlir','cmodel':'model.cvimodel'}
        bootstrap=("import os,runpy,sys; safe=os.environ['LD_LIBRARY_PATH']; import tpu_mlir; "
                   "os.environ['LD_LIBRARY_PATH']=safe; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
        return [sys.executable,'-c',bootstrap,str(self.toolkit/'python/tools/model_runner.py'),
                '--input','inputs.npz','--model',models[stage],'--output',stage+'.npz']
