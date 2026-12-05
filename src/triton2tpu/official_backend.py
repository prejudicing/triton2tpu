"""Shared official tool invocations; no TTIR analysis or Top construction."""
import importlib.util
from pathlib import Path


class OfficialBackend:
    def __init__(self):
        self.toolkit=Path(importlib.util.find_spec('tpu_mlir').origin).parent
        self.opt=str(self.toolkit/'bin/tpuc-opt')

    def compile(self,run,*,global_codegen=False):
        run('top-opt',[self.opt,'model.top_origin.mlir','--struct-optimize','--shape-infer','--canonicalize',
                       '--extra-optimize','-o','model.top.mlir'])
        run('lowering',[self.opt,'model.top.mlir','--processor-assign=chip=cv181x mode=BF16','--processor-top-optimize',
             '--convert-top-to-tpu=weightFileName=model.bf16.weights.npz asymmetric=false','--canonicalize','--weight-fold','-o','model.tpu.mlir'])
        run('backend',[self.opt,'model.tpu.mlir','--mlir-disable-threading','--strip-io-quant','--processor-tpu-optimize',
             '--dev-parallel','--weight-reorder','--subnet-divide=dynamic=false','--op-reorder','--topo-sort',
             * ([] if global_codegen else ['--layer-group=opt=2']),'--core-parallel','--after-layergroup-weight-reorder','--address-assign','-o','model.final.mlir'])
        run('codegen',[self.opt,'model.final.mlir','--codegen=model_file=model.cvimodel model_version=latest','-o','/dev/null'])
