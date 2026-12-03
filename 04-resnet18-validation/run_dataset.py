"""带真实标签的 ImageNetV2：PyTorch FP32 与两条已编译 CModel 路线批量测试。"""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image
import torch
from torchvision.models import ResNet18_Weights

from model import load_model

STAGE = Path(__file__).resolve().parent
PROJECT = STAGE.parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda:source.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path,value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
    temporary.replace(path)


def difference(actual,reference):
    a,b = actual.astype(np.float64),reference.astype(np.float64)
    norm_a,norm_b = np.linalg.norm(a),np.linalg.norm(b)
    return {'max_abs_error':float(np.max(np.abs(a-b))),
            'relative_l2_error':float(np.linalg.norm(a-b)/max(norm_b,1e-30)),
            'cosine':float(np.dot(a,b)/max(norm_a*norm_b,1e-30))}


def summarize(output,records,models):
    arrays = {name:np.load(output/(name+'-logits.npy'),mmap_mode='r') for name in ('pytorch','onnx','ttir')}
    labels = np.array([record['label'] for record in records])
    # 分数降序；同分按类别编号升序，与 np.argmax 的 Top-1 一致。
    top5 = {name:np.argsort(-values,axis=1,kind='stable')[:,:5] for name,values in arrays.items()}
    correct = {name:values[:,0]==labels for name,values in top5.items()}
    accuracy = {name:{'top1_correct':int(correct[name].sum()),'top1':float(correct[name].mean()),
                      'top5_correct':int(np.any(predictions==labels[:,None],axis=1).sum()),
                      'top5':float(np.any(predictions==labels[:,None],axis=1).mean())}
                for name,predictions in top5.items()}
    names = [('onnx_vs_pytorch','onnx','pytorch',0.99,0.05),
             ('ttir_vs_pytorch','ttir','pytorch',0.99,0.05),
             ('ttir_vs_onnx','ttir','onnx',0.999,0.02)]
    measures = {name:[] for name,_,_,_,_ in names}
    flips,violations = [],{name:[] for name in measures}
    with (output/'samples.jsonl').open('w') as stream:
        for index,record in enumerate(records):
            checks = {}
            for name,actual,reference,min_cos,max_rel in names:
                stats = difference(arrays[actual][index],arrays[reference][index])
                stats['within_numeric_policy'] = stats['cosine']>=min_cos and stats['relative_l2_error']<=max_rel
                checks[name] = stats
                measures[name].append(stats)
                if not stats['within_numeric_policy']:
                    violations[name].append(index)
            row = {'index':index,'id':record['id'],'label':record['label'],'category':record['category'],
                   'image':record['image'],'top5':{name:prediction[index].tolist() for name,prediction in top5.items()},
                   'correct':{name:bool(values[index]) for name,values in correct.items()},'comparisons':checks}
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            if top5['onnx'][index,0]!=top5['ttir'][index,0]:
                flips.append(row)
    aggregates = {}
    for name,values in measures.items():
        aggregates[name] = {}
        for metric in ('max_abs_error','relative_l2_error','cosine'):
            data = np.array([value[metric] for value in values])
            aggregates[name][metric] = {'mean':float(data.mean()),'median':float(np.median(data)),
                                       'p95':float(np.percentile(data,95)),'p99':float(np.percentile(data,99)),
                                       'min':float(data.min()),'max':float(data.max())}
        aggregates[name]['numeric_policy_violations'] = len(violations[name])
    same = top5['onnx'][:,0]==top5['ttir'][:,0]
    paired = {'both_correct':int((correct['onnx']&correct['ttir']).sum()),
              'onnx_only_correct':int((correct['onnx']&~correct['ttir']).sum()),
              'ttir_only_correct':int((~correct['onnx']&correct['ttir']).sum()),
              'both_wrong':int((~correct['onnx']&~correct['ttir']).sum())}
    write_json(output/'prediction-disagreements.json',flips)
    write_json(output/'numeric-policy-violations.json',violations)
    result = {'samples':len(records),'accuracy':accuracy,'comparisons':aggregates,
              'ranking_policy':'score descending, class index ascending on ties; stable sort',
              'route_top1_agreement_count':int(same.sum()),'route_top1_agreement':float(same.mean()),
              'route_top5_set_agreement':float(np.mean([set(a)==set(b) for a,b in zip(top5['onnx'],top5['ttir'])])),
              'paired_correctness':paired,'numerical_policy_passed':not any(violations.values()),
              'interpretation':'accuracy on ImageNetV2; sample-level prediction flips recorded, not treated as runtime failures'}
    lines = ['# ImageNetV2 批量对照结果','',f"已完成 {len(records)} 张带真实标签输入。",'',
             '| 路线 | Top-1 | Top-5 |','| --- | ---: | ---: |']
    for name,stats in accuracy.items():
        lines.append(f"| {name} | {stats['top1']:.2%} ({stats['top1_correct']}/{len(records)}) | {stats['top5']:.2%} |")
    lines += ['',f"两条 CModel 路线 Top-1 一致率：{same.mean():.2%}；不一致 {len(flips)} 张。",
              f"仅 ONNX 正确 {paired['onnx_only_correct']} 张，仅 TTIR 正确 {paired['ttir_only_correct']} 张。",'',
              '| 比较 | 平均相对 L2 | P95 相对 L2 | 最大相对 L2 | 最低余弦 | 规则超限样本数 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for name,stats in aggregates.items():
        rel,cos=stats['relative_l2_error'],stats['cosine']
        lines.append(f"| {name} | {rel['mean']:.4%} | {rel['p95']:.4%} | {rel['max']:.4%} | {cos['min']:.9f} | {stats['numeric_policy_violations']} |")
    lines += ['', '排名规则：分数降序，同分按类别编号升序；Top-1 与 np.argmax 一致。',
              '所有样本均运行并保留输出；遇到数值规则超限也纳入统计，不筛掉困难样本。',
              '这是 ImageNetV2 样本结果，不是原始 ImageNet 验证集准确率；统计差异不直接等同于编译器缺陷。', '',
              '- [完整报告](report.json)','- [逐样本预测与数值差异](samples.jsonl)',
              '- [两条路线预测不一致的样本](prediction-disagreements.json)',
              '- [数值规则超限索引](numeric-policy-violations.json)']
    (output/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=STAGE/'datasets/imagenetv2-matched-frequency')
    parser.add_argument('--subset',choices=['balanced-1000','full'],default='balanced-1000')
    parser.add_argument('--assets',type=Path,default=STAGE/'assets')
    parser.add_argument('--models',type=Path,default=STAGE/'results/cmodel-verified')
    parser.add_argument('--workers-per-route',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    dataset,assets,models,output = [p.resolve() for p in (args.dataset,args.assets,args.models,args.output)]
    output.mkdir(parents=True,exist_ok=False)
    subset = dataset/('subsets/balanced-1000.jsonl' if args.subset=='balanced-1000' else 'samples.jsonl')
    records = [json.loads(line) for line in subset.read_text().splitlines()]
    n = len(records)
    shutil.copy2(subset,output/'input-samples.jsonl')
    shutil.copy2(dataset/'manifest.json',output/'dataset-manifest.json')
    sources = output/'sources'
    sources.mkdir()
    for file in STAGE.glob('*.py'):
        shutil.copy2(file,sources/file.name)
    for file in ('pyproject.toml','uv.lock'):
        shutil.copy2(PROJECT/'01-environment-validation/environments/cmodel'/file,sources/file)
    assets_manifest = json.loads((assets/'manifest.json').read_text())
    compiled_report = json.loads((models/'report.json').read_text())
    assert compiled_report['status']=='passed' and compiled_report['checkpoint_sha256']==assets_manifest['checkpoint']['sha256']
    policy = {'target_vs_fp32':{'min_cosine':0.99,'max_relative_l2':0.05},
              'route_vs_route':{'min_cosine':0.999,'max_relative_l2':0.02},
              'classification':'record all Top-1/Top-5 accuracies and disagreements; do not require every Top-1 to match'}
    write_json(output/'policy.json',policy)
    torch.set_num_threads(4)
    report = {'command':[sys.executable,*sys.argv],'python':sys.version,'platform':platform.platform(),
              'versions':{name:importlib.metadata.version(name) for name in ['torch','torchvision','tpu-mlir','numpy']},
              'dataset':'ImageNetV2 MatchedFrequency','subset':args.subset,'total':n,
              'class_count':len({record['label'] for record in records}),
              'sample_manifest_sha256':sha256(subset),'checkpoint_sha256':assets_manifest['checkpoint']['sha256'],
              'chip':'cv181x','precision':{'pytorch':'FP32','onnx':'BF16','ttir':'BF16'},
              'workers_per_route':args.workers_per_route,'policy':policy,'models':{},'status':'preparing','prepared':0}
    workers,logs = [],[]
    def save():
        write_json(output/'report.json',report)
    started = time.monotonic()
    try:
        inputs = np.lib.format.open_memmap(output/'inputs.npy',mode='w+',dtype=np.float32,shape=(n,3,224,224))
        fp32 = np.lib.format.open_memmap(output/'pytorch-logits.npy',mode='w+',dtype=np.float32,shape=(n,1000))
        np.save(output/'labels.npy',np.array([record['label'] for record in records],dtype=np.int64))
        model = load_model(assets/assets_manifest['checkpoint']['path'])
        transform = ResNet18_Weights.IMAGENET1K_V1.transforms()
        save()
        with torch.inference_mode():
            for begin in range(0,n,args.batch_size):
                end = min(begin+args.batch_size,n)
                images = []
                for record in records[begin:end]:
                    with Image.open(dataset/record['image']) as image:
                        images.append(transform(image.convert('RGB')))
                batch = torch.stack(images)
                inputs[begin:end] = batch.numpy()
                fp32[begin:end] = model(batch).numpy()
                inputs.flush()
                fp32.flush()
                report['prepared'] = end
                save()
                if end%64==0 or end==n:
                    print(f'PyTorch/input preparation {end}/{n}',flush=True)
        report.update(status='running_cmodel',inputs_sha256=sha256(output/'inputs.npy'))
        del model
        env = os.environ.copy()
        env['OMP_NUM_THREADS']='1'
        env['OPENBLAS_NUM_THREADS']='1'
        for route in ('onnx','ttir'):
            file = models/(route+'-deploy/model.cvimodel')
            expected = next(item for item in compiled_report['models'] if item['name']==route+'-deploy')['model_sha256']
            assert sha256(file)==expected
            np.lib.format.open_memmap(output/(route+'-logits.npy'),mode='w+',dtype=np.float32,shape=(n,1000)).flush()
            directory = output/route
            directory.mkdir()
            report['models'][route] = {'path':str(file),'sha256':expected,'workers':[]}
            for rank in range(args.workers_per_route):
                command = [sys.executable,str(STAGE/'dataset_cmodel_worker.py'),'--model',str(file),
                           '--inputs',str(output/'inputs.npy'),'--logits',str(output/(route+'-logits.npy')),
                           '--progress',str(directory/f'worker-{rank}.json'),'--rank',str(rank),
                           '--shards',str(args.workers_per_route)]
                log = (directory/f'worker-{rank}.log').open('w')
                process = subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                workers.append(process)
                logs.append(log)
                report['models'][route]['workers'].append({'pid':process.pid,'command':command})
        save()
        while any(worker.poll() is None for worker in workers):
            for worker in workers:
                assert worker.poll() in (None,0),f'worker {worker.pid} exited {worker.returncode}; see worker logs'
            progress = {}
            for route in ('onnx','ttir'):
                states = [json.loads(path.read_text()) for path in (output/route).glob('worker-*.json')]
                progress[route] = sum(state['completed'] for state in states)
            report.update(progress=progress,elapsed_seconds=time.monotonic()-started)
            save()
            print('CModel progress: '+', '.join(f'{route} {count}/{n}' for route,count in progress.items()),flush=True)
            time.sleep(20)
        for worker in workers:
            assert worker.returncode==0,(worker.pid,worker.returncode)
        for route in ('onnx','ttir'):
            states = [json.loads(path.read_text()) for path in (output/route).glob('worker-*.json')]
            assert sum(state['completed'] for state in states)==n and all(state['status']=='completed' for state in states)
        report.update(summarize(output,records,models))
        report.update(status='completed',progress={'onnx':n,'ttir':n},elapsed_seconds=time.monotonic()-started)
        save()
        print('dataset experiment completed; see SUMMARY.md',flush=True)
    except Exception as error:
        report.update(status='failed',error=str(error))
        for worker in workers:
            if worker.poll() is None:
                worker.terminate()
        raise
    finally:
        for log in logs:
            log.close()
        save()


if __name__=='__main__':
    main()
