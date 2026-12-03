"""一个 CModel 实例反复运行一个数据分片；各进程写互不重叠的输出行。"""
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--logits',type=Path,required=True)
    parser.add_argument('--progress',type=Path,required=True)
    parser.add_argument('--rank',type=int,required=True)
    parser.add_argument('--shards',type=int,required=True)
    args = parser.parse_args()
    safe = os.environ['LD_LIBRARY_PATH']
    import tpu_mlir
    os.environ['LD_LIBRARY_PATH'] = safe
    import pyruntime_cvi
    inputs = np.load(args.inputs,mmap_mode='r')
    logits = np.load(args.logits,mmap_mode='r+')
    net = pyruntime_cvi.Model(str(args.model.resolve()),output_all_tensors=False)
    assert len(net.inputs)==len(net.outputs)==1
    assert net.inputs[0].dtype=='f32' and net.outputs[0].dtype=='f32'
    assert tuple(net.inputs[0].data.shape)==(1,3,224,224)
    assert tuple(net.outputs[0].data.shape)==(1,1000,1,1)
    indices = list(range(args.rank,len(inputs),args.shards))
    progress = {'pid':os.getpid(),'rank':args.rank,'total':len(indices),'completed':0,'status':'running',
                'input_name':net.inputs[0].name,'output_name':net.outputs[0].name}
    started = time.monotonic()
    def save():
        progress['elapsed_seconds'] = time.monotonic()-started
        temporary = args.progress.with_suffix('.tmp')
        temporary.write_text(json.dumps(progress,indent=2)+'\n')
        temporary.replace(args.progress)
    save()
    try:
        for index in indices:
            net.inputs[0].data.reshape(-1)[:] = inputs[index].reshape(-1)
            net.forward()
            logits[index] = net.outputs[0].data.reshape(1000)
            progress['completed'] += 1
            if progress['completed']%5==0:
                logits.flush()
                save()
                print(f"rank{args.rank}: {progress['completed']}/{len(indices)}",flush=True)
        logits.flush()
        progress['status'] = 'completed'
    except Exception as error:
        progress.update(status='failed',error=str(error))
        raise
    finally:
        save()


if __name__=='__main__':
    main()
