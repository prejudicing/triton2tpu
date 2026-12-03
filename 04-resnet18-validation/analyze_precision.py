"""分类翻转审计，并以相同折叠参数控制 ONNX/TTIR 路线的差异。"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import onnx
from onnx import numpy_helper

STAGE = Path(__file__).resolve().parent


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, output/'analyze_precision.py')
    source = STAGE/'results/cmodel-verified'
    full = STAGE/'results/imagenetv2-full'
    triton = STAGE/'results/triton-first'
    rows = json.loads((full/'prediction-disagreements.json').read_text())
    logits = {r: np.load(full/(r+'-logits.npy'), mmap_mode='r') for r in ('pytorch', 'onnx', 'ttir')}
    cases = []
    for row in rows:
        index = row['index']
        a, b = row['top5']['onnx'][0], row['top5']['ttir'][0]
        item = {k: row[k] for k in ('index', 'id', 'label', 'category', 'correct', 'top5')}
        item['scores'] = {r: {'onnx_winner': float(v[index, a]), 'ttir_winner': float(v[index, b]),
                              'ground_truth': float(v[index, row['label']]),
                              'winner_pair_gap': float(v[index, a]-v[index, b])}
                          for r, v in logits.items()}
        item['onnx_top1_tied'] = bool(np.count_nonzero(logits['onnx'][index] == np.max(logits['onnx'][index])) > 1)
        item['ttir_top1_tied'] = bool(np.count_nonzero(logits['ttir'][index] == np.max(logits['ttir'][index])) > 1)
        cases.append(item)
    write(output/'flips.json', cases)
    only_onnx = sum(x['correct']['onnx'] and not x['correct']['ttir'] for x in cases)
    only_ttir = sum(x['correct']['ttir'] and not x['correct']['onnx'] for x in cases)
    n = only_onnx+only_ttir
    report = {'status': 'running', 'source': str(full), 'flips': len(cases),
              'only_onnx_correct': only_onnx, 'only_ttir_correct': only_ttir,
              'mcnemar_exact_two_sided_p': min(1., 2*sum(math.comb(n,k) for k in range(min(only_onnx, only_ttir)+1))/2**n),
              'onnx_top1_ties': sum(x['onnx_top1_tied'] for x in cases),
              'ttir_top1_ties': sum(x['ttir_top1_tied'] for x in cases),
              'controls': [], 'steps': []}
    write(output/'report.json', report)
    # 保持 ONNX 图不变，只替换已折叠的 20 对 Conv W/B；FC 参数原本相同。
    model = onnx.load(str(source/'onnx-export/deploy.onnx'))
    graph = json.loads((triton/'graph.json').read_text())
    weights = np.load(triton/'weights.npz')
    inits = {v.name:v for v in model.graph.initializer}
    convs = [v for v in model.graph.node if v.op_type == 'Conv']
    recovered = [v for v in graph['nodes'] if v['op'] == 'Conv']
    assert len(convs) == len(recovered) == 20
    for conv, node in zip(convs, recovered):
        for name, key in zip(conv.input[1:], node['inputs'][1:]):
            assert numpy_helper.to_array(inits[name]).shape == weights[key].shape
            inits[name].CopyFrom(numpy_helper.from_array(weights[key], name))
    onnx.checker.check_model(model)
    onnx.save(model, str(output/'same-weights.onnx'))
    report['control_onnx_sha256'] = hashlib.sha256((output/'same-weights.onnx').read_bytes()).hexdigest()
    toolkit = Path(importlib.util.find_spec('tpu_mlir').origin).parent
    env = os.environ.copy()
    bootstrap = ("import os,runpy,sys; safe=os.environ['LD_LIBRARY_PATH']; import tpu_mlir; "
                 "os.environ['LD_LIBRARY_PATH']=safe; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
    opt = str(toolkit/'bin/tpuc-opt')

    def run(name, command):
        print(name, flush=True)
        with (output/(name+'.log')).open('w') as log:
            result = subprocess.run(command, cwd=output, env=env, stdout=log, stderr=subprocess.STDOUT)
        report['steps'].append({'name':name, 'argv':command, 'exit_code':result.returncode})
        write(output/'report.json', report)
        result.check_returncode()

    run('import-onnx', [sys.executable, '-c', bootstrap, str(toolkit/'python/tools/model_transform.py'),
        '--model_name', 'resnet18', '--model_def', 'same-weights.onnx', '--input_shapes', '[[1,3,224,224]]',
        '--mlir', 'model.top.mlir', '--debug'])
    run('lowering', [opt, 'model.top.mlir', '--processor-assign=chip=cv181x mode=BF16', '--processor-top-optimize',
        '--convert-top-to-tpu=weightFileName=model.bf16.weights.npz asymmetric=false', '--canonicalize', '--weight-fold', '-o', 'model.tpu.mlir'])
    run('backend', [opt, 'model.tpu.mlir', '--mlir-disable-threading', '--strip-io-quant', '--processor-tpu-optimize',
        '--dev-parallel', '--weight-reorder', '--subnet-divide=dynamic=false', '--op-reorder', '--topo-sort', '--layer-group=opt=2',
        '--core-parallel', '--after-layergroup-weight-reorder', '--address-assign', '-o', 'model.final.mlir'])
    run('codegen', [opt, 'model.final.mlir', '--codegen=model_file=model.cvimodel model_version=latest', '-o', '/dev/null'])
    safe = os.environ['LD_LIBRARY_PATH']
    import tpu_mlir
    os.environ['LD_LIBRARY_PATH'] = safe
    import pyruntime_cvi
    net = pyruntime_cvi.Model(str(output/'model.cvimodel'), output_all_tensors=False)
    inputs = np.load(full/'inputs.npy', mmap_mode='r')
    actual = []
    # 覆盖全部 88 张分类翻转样本；直接与之前保存的真实 CModel 输出比较。
    for row in rows:
        i = row['index']
        net.inputs[0].data.reshape(-1)[:] = inputs[i].reshape(-1)
        net.forward()
        value = net.outputs[0].data.reshape(1000).copy()
        actual.append(value)
        checks = {r: {'exact_equal':bool(np.array_equal(value, logits[r][i])),
                       'max_abs_error':float(np.max(np.abs(value-logits[r][i])))} for r in ('onnx', 'ttir')}
        report['controls'].append({'index':i, 'top1':int(value.argmax()), 'comparisons':checks})
        write(output/'report.json', report)
        print(f"control {len(actual)}/{len(rows)}: {checks}", flush=True)
    np.save(output/'control-logits.npy', np.stack(actual))
    report['status'] = 'completed'
    write(output/'report.json', report)


if __name__ == '__main__':
    main()
