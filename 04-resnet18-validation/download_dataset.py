"""下载固定 ImageNetV2 MatchedFrequency，校验完整文件并准备带标签的评测清单。"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,wait
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import tarfile
import time
from urllib.request import Request,urlopen

from PIL import Image

STAGE = Path(__file__).resolve().parent
REVISION = 'd626240be2538720e83103a0e1178d24aca8b12c'
FILENAME = 'imagenetv2-matched-frequency.tar.gz'
URL = f'https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/{REVISION}/{FILENAME}?download=true'
EXPECTED_SHA256 = 'f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c'
EXPECTED_BYTES = 1264079360


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda:source.read(8*1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def download(path):
    parts = path.parent/'download-parts'
    parts.mkdir(exist_ok=True)
    count = 16
    size = (EXPECTED_BYTES+count-1)//count
    files = [parts/f'{index:02d}.part' for index in range(count)]
    previous = path.with_suffix(path.suffix+'.part')
    if previous.exists():
        assert previous.stat().st_size<=size and not files[0].exists()
        previous.rename(files[0])

    def fetch(index):
        file = files[index]
        begin,end = index*size,min((index+1)*size,EXPECTED_BYTES)-1
        have = file.stat().st_size if file.exists() else 0
        if have==end-begin+1:
            return
        start = begin+have
        with urlopen(Request(URL,headers={'Range':f'bytes={start}-{end}'}),timeout=60) as response:
            assert response.status==206 and response.headers['Content-Range']==f'bytes {start}-{end}/{EXPECTED_BYTES}'
            with file.open('ab' if have else 'wb') as target:
                while chunk:=response.read(1024*1024):
                    target.write(chunk)
        assert file.stat().st_size==end-begin+1

    initial = sum(file.stat().st_size for file in files if file.exists())
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=8) as workers:
        pending = {workers.submit(fetch,index) for index in range(count)}
        while pending:
            done,pending = wait(pending,timeout=20)
            for task in done:
                task.result()
            received = sum(file.stat().st_size for file in files if file.exists())
            print(f'download {received/EXPECTED_BYTES:.1%}: {received/1e6:.1f}/{EXPECTED_BYTES/1e6:.1f} MB; '
                  f'{(received-initial)/(time.monotonic()-started)/1e6:.2f} MB/s',flush=True)
    with path.open('xb') as target:
        for file in files:
            with file.open('rb') as source:
                shutil.copyfileobj(source,target,8*1024*1024)


def write_jsonl(path,records):
    with path.open('w') as target:
        for record in records:
            target.write(json.dumps(record,ensure_ascii=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=STAGE/'datasets/imagenetv2-matched-frequency')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    shutil.copy2(__file__,output/'download_dataset.py')
    archive = output/FILENAME
    if not archive.exists():
        download(archive)
    actual_hash = sha256(archive)
    assert actual_hash==EXPECTED_SHA256,(actual_hash,EXPECTED_SHA256)
    print('archive complete; full SHA256 matches upstream Hugging Face LFS object',flush=True)
    # 校验后的完整归档已保留，删除本脚本的续传分块以避免重复占用空间。
    parts = output/'download-parts'
    if parts.exists():
        for file in parts.glob('*.part'):
            file.unlink()
        parts.rmdir()
    # 上游文件虽以 .tar.gz 命名，实际为普通 tar；r:* 自动识别格式。
    with tarfile.open(archive,'r:*') as source:
        source.extractall(output,filter='data')
    root = output/'imagenetv2-matched-frequency-format-val'
    files = sorted(root.glob('*/*.jpeg'),key=lambda path:(int(path.parent.name),path.name))
    counts = Counter(int(file.parent.name) for file in files)
    assert len(files)==10000 and set(counts)==set(range(1000)) and set(counts.values())=={10}
    categories_file = STAGE/'assets/categories.json'
    categories = json.loads(categories_file.read_text())
    shutil.copy2(categories_file,output/'categories.json')
    records = []
    for index,file in enumerate(files):
        label = int(file.parent.name)
        with Image.open(file) as image:
            size,mode = list(image.size),image.mode
        records.append({'id':str(file.relative_to(root)),'image':str(file.relative_to(output)),
                        'label':label,'category':categories[label], 'size_wh':size,'mode':mode,
                        'bytes':file.stat().st_size,'sha256':sha256(file)})
        if (index+1)%2000==0:
            print(f'indexed {index+1}/10000 labeled images',flush=True)
    write_jsonl(output/'samples.jsonl',records)
    (output/'subsets').mkdir(exist_ok=True)
    rng = random.Random(42)
    balanced = [rng.choice([record for record in records if record['label']==label]) for label in range(1000)]
    write_jsonl(output/'subsets/balanced-1000.jsonl',balanced)
    classes = [{'label':label,'category':categories[label],'count':counts[label]} for label in range(1000)]
    (output/'classes.json').write_text(json.dumps(classes,indent=2,ensure_ascii=False)+'\n')
    metadata = json.loads((STAGE/'assets/manifest.json').read_text())['preprocessing']
    manifest = {'dataset':'ImageNetV2','variant':'MatchedFrequency','split':'test',
                'homepage':'https://github.com/modestyachts/ImageNetV2',
                'source_repository':'https://huggingface.co/datasets/vaishaal/ImageNetV2',
                'source_revision':REVISION,'download_url':URL,
                'archive':{'path':archive.name,'bytes':archive.stat().st_size,'sha256':actual_hash,
                           'sha256_source':'upstream Hugging Face LFS oid','format':'uncompressed tar despite .tar.gz suffix'},
                'images':10000,'classes':1000,'images_per_class':10,
                'image_root':str(root.relative_to(output)), 'samples':'samples.jsonl',
                'labels':'integer parent directory name, original ImageNet-1K zero-based output index; not ImageFolder lexicographic class index',
                'label_source':'https://github.com/modestyachts/ImageNetV2_pytorch/blob/master/imagenetv2_pytorch/ImageNetV2_dataset.py',
                'category_file_sha256':sha256(output/'categories.json'),
                'sample_manifest_sha256':sha256(output/'samples.jsonl'),
                'subsets':{'balanced-1000':{'path':'subsets/balanced-1000.jsonl','size':1000,'seed':42,
                                           'selection':'one random image per each of 1000 classes'}},
                'preprocessing':metadata,
                'scope':'new labeled ImageNetV2 test set; not original ILSVRC2012 validation accuracy',
                'image_licensing':'original ImageNetV2 project distinguishes repository MIT code from Flickr image licenses; see homepage',
                'command':[sys.executable,*sys.argv],'status':'ready; downloaded and indexed; inference not run'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
    print('dataset ready: 10000 images / 1000 classes; balanced 1000-image subset indexed; no inference run',flush=True)


if __name__=='__main__':
    main()
