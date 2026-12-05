"""Generate local test inputs; synthetic ResNet is for correctness, not accuracy."""
import argparse
import json
from pathlib import Path
import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case',choices=['add','resnet18'])
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    if args.case=='add':
        x=((np.arange(1025)%17)-8).astype(np.float32).reshape(1,1,1,1025)
        y=((np.arange(1025)%7)-3).astype(np.float32).reshape(x.shape)
        np.savez(out/'kernel-input.npz',left=x,right=y)
        np.savez(out/'model-input.npz',X=x,Y=y)
        np.save(out/'expected.npy',np.maximum(x+y,0))
    else:
        import torch
        from torch import nn
        from PIL import Image
        from triton2tpu._resnet.model import ResNet18
        torch.set_num_threads(4);torch.manual_seed(42)
        model=ResNet18().eval()
        # Sparse, deterministic, nonzero weights keep the demonstration small in value.
        with torch.no_grad():
            for module in model.modules():
                if isinstance(module,nn.Conv2d):
                    module.weight.zero_()
                    co,ci,kh,kw=module.weight.shape
                    index=torch.arange(co)
                    module.weight[index,index%ci,kh//2,kw//2]=1/64 if ci==3 else 1
                elif isinstance(module,nn.BatchNorm2d):
                    module.weight.fill_(1);module.bias.zero_()
                    module.running_mean.zero_();module.running_var.fill_(1-module.eps)
            model.fc.weight.zero_();model.fc.bias.zero_()
            index=torch.arange(1000)
            model.fc.weight[index,index%512]=torch.where(index%2==0,1.,-1.)/256
            model.fc.bias[999]=32  # Unambiguous Top-1, rather than BF16 ties.
        torch.save(model.state_dict(),out/'synthetic-resnet18.pth')
        h,w=np.indices((256,256))
        rgb=np.stack([(h+w)%256,(2*h+w)%256,(h+3*w)%256],axis=-1).astype(np.uint8)
        Image.fromarray(rgb,'RGB').save(out/'synthetic.png')
        (out/'metadata.json').write_text(json.dumps(dict(seed=42,weights='synthetic controlled parameters; NOT pretrained',
                     image='generated RGB pattern',purpose='compiler numerical correctness; NOT classification accuracy'),indent=2)+'\n')


if __name__=='__main__':main()
