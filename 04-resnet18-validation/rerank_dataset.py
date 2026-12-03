"""复用已有 logits，以固定的同分规则重新统计；不覆盖旧报告或重新推理。"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from run_dataset import summarize, sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = output/'sources'
    sources.mkdir()
    for name in ('rerank_dataset.py', 'run_dataset.py'):
        shutil.copy2(Path(__file__).with_name(name), sources/name)
    records = [json.loads(line) for line in (source/'input-samples.jsonl').read_text().splitlines()]
    shutil.copy2(source/'input-samples.jsonl', output/'input-samples.jsonl')
    hashes, ties = {}, {}
    for route in ('pytorch', 'onnx', 'ttir'):
        name = route+'-logits.npy'
        (output/name).symlink_to(source/name)
        hashes[name] = sha256(source/name)
        values = np.load(source/name, mmap_mode='r')
        tied = np.sum(values == values.max(axis=1, keepdims=True), axis=1)>1
        ties[route] = {'top1_tied_count':int(tied.sum()), 'indices':np.flatnonzero(tied).tolist()}
    report = summarize(output, records, None)
    report.update(status='completed', source=str(source), inference_reused=True, logits_sha256=hashes, ties=ties)
    write_json(output/'report.json', report)
    print(json.dumps({'accuracy':report['accuracy'], 'paired_correctness':report['paired_correctness'],
                      'agreement':report['route_top1_agreement_count']}, indent=2))


if __name__ == '__main__':
    main()
