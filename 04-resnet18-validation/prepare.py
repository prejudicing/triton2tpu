"""下载真实预训练权重和三张官方示例图片，固定源码及输入 Tensor。"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import shutil
from urllib.request import urlopen

import numpy as np
from PIL import Image
import torch
import torchvision
import torchvision.models.resnet as resnet_source
import torchvision.transforms._presets as presets_source
from torchvision.models import ResNet18_Weights
from torchvision.version import git_version as vision_commit

from model import load_model

STAGE = Path(__file__).resolve().parent
HUB_COMMIT = 'c3beaae7d32fca2a23fec30aa7938ef5c9b6e5d5'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(url,path):
    with urlopen(url) as source,path.open('wb') as target:
        shutil.copyfileobj(source,target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets',type=Path,default=STAGE/'assets')
    parser.add_argument('--checkpoint',type=Path,help='复用已下载的官方权重文件，仍检查官方哈希前缀')
    args = parser.parse_args()
    assets = args.assets.resolve()
    assets.mkdir(parents=True,exist_ok=False)
    for name in ('weights','images','inputs','source'):
        (assets/name).mkdir()
    weights = ResNet18_Weights.IMAGENET1K_V1
    checkpoint = assets/'weights/resnet18-f37072fd.pth'
    if args.checkpoint is None:
        torch.hub.download_url_to_file(weights.url,str(checkpoint),hash_prefix='f37072fd')
    else:
        shutil.copy2(args.checkpoint,checkpoint)
        assert sha256(checkpoint).startswith('f37072fd'),'checkpoint is not the pinned official weight'
    print('pretrained checkpoint ready; official hash prefix verified',flush=True)
    model = load_model(checkpoint)
    np.savez_compressed(assets/'weights/state_dict.npz',
                        **{name:value.numpy() for name,value in model.state_dict().items()})
    (assets/'categories.json').write_text(json.dumps(weights.meta['categories'],indent=2))
    (assets/'source/model.txt').write_text(str(model)+'\n')
    source_records = []
    for module,relative in [(resnet_source,'torchvision/models/resnet.py'),
                            (presets_source,'torchvision/transforms/_presets.py')]:
        installed = Path(inspect.getfile(module))
        destination = assets/'source'/installed.name
        shutil.copy2(installed,destination)
        source_records.append({'path':str(destination.relative_to(assets)),
                               'url':f'https://github.com/pytorch/vision/blob/{vision_commit}/{relative}',
                               'sha256':sha256(destination),'origin':'exact installed TorchVision source'})
    license_url = f'https://raw.githubusercontent.com/pytorch/vision/{vision_commit}/LICENSE'
    download(license_url,assets/'source/LICENSE.torchvision')
    source_records.append({'path':'source/LICENSE.torchvision','url':license_url,
                           'sha256':sha256(assets/'source/LICENSE.torchvision')})
    # 固定仓库 revision；准备过程不依赖 GitHub API 或可变的 master。
    hub_commit = HUB_COMMIT
    images = [('hub-dog',f'https://raw.githubusercontent.com/pytorch/hub/{hub_commit}/images/dog.jpg'),
              ('vision-dog1',f'https://raw.githubusercontent.com/pytorch/vision/{vision_commit}/gallery/assets/dog1.jpg'),
              ('vision-dog2',f'https://raw.githubusercontent.com/pytorch/vision/{vision_commit}/gallery/assets/dog2.jpg')]
    transform = weights.transforms()
    samples = []
    for name,url in images:
        raw = assets/'images'/(name+'.jpg')
        download(url,raw)
        with Image.open(raw) as original:
            image = original.convert('RGB')
            original_size = list(image.size)
            tensor = transform(image).unsqueeze(0).contiguous()
        prepared = assets/'inputs'/(name+'.npz')
        np.savez(prepared,input=tensor.numpy())
        samples.append({'name':name,'url':url,'image':str(raw.relative_to(assets)),
                        'image_sha256':sha256(raw),'original_size_wh':original_size,
                        'input':str(prepared.relative_to(assets)), 'input_sha256':sha256(prepared),
                        'tensor_sha256':hashlib.sha256(tensor.numpy().tobytes()).hexdigest(),
                        'shape':list(tensor.shape),'dtype':str(tensor.numpy().dtype),
                        'ground_truth':None})
        print(name+': RGB -> normalized FP32 [1,3,224,224]',flush=True)
    manifest = {'model':'torchvision.models.resnet18','weights':'ResNet18_Weights.IMAGENET1K_V1',
                'checkpoint':{'path':str(checkpoint.relative_to(assets)),'url':weights.url,
                              'sha256':sha256(checkpoint)},
                'state_dict':{'path':'weights/state_dict.npz','sha256':sha256(assets/'weights/state_dict.npz'),
                              'entries':len(model.state_dict()),'layout':'original PyTorch parameter names; Conv OIHW; FC OI; includes BN statistics'},
                'torch':torch.__version__,'torchvision':torchvision.__version__,
                'torchvision_commit':vision_commit,'pytorch_hub_commit':hub_commit,
                'parameter_count':sum(p.numel() for p in model.parameters()),
                'preprocessing':{'implementation':'ResNet18_Weights.IMAGENET1K_V1.transforms()',
                                 'repr':repr(transform),'color':'RGB','resize_shorter':transform.resize_size,
                                 'center_crop':transform.crop_size,'interpolation':str(transform.interpolation),
                                 'antialias':transform.antialias,'rescale':'uint8 / 255',
                                 'mean':transform.mean,'std':transform.std,'layout':'NCHW',
                                 'batch':1,'dtype':'float32','input_name':'input','output_name':'logits'},
                'sources':source_records,'samples':samples,
                'dataset_scope':'three official repository example images, no ground-truth labels; correctness smoke data, not an accuracy benchmark'}
    (assets/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('assets ready: '+str(assets),flush=True)


if __name__ == '__main__':
    main()
