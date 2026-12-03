"""审计本次固定模型的 BN 计算次序、实际 BF16 权重与同参数控制。"""
import argparse
import io
import json
from pathlib import Path
import shutil
import struct

import numpy as np
import onnx
import torch
from onnx import numpy_helper

STAGE = Path(__file__).resolve().parent


def read_cnpy(path):
    # 固定工具链的 cnpy ZIP64 尾部不兼容 Python zipfile。
    # 直接读其未压缩的本地条目，不改写原权重文件。
    data, offset, arrays = path.read_bytes(), 0, {}
    while data[offset:offset+4] == b'PK\x03\x04':
        header = struct.unpack_from('<4s5H3I2H', data, offset)
        _, version, flags, method, tm, dt, crc, compressed, size, n, extra = header
        assert method == flags == 0 and compressed == size
        name = data[offset+30:offset+30+n].decode()
        start = offset+30+n+extra
        arrays[name[:-4]] = np.load(io.BytesIO(data[start:start+size]))
        offset = start+size
    assert data[offset:offset+4] == b'PK\x01\x02'
    return arrays


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment', type=Path, required=True)
    args = parser.parse_args()
    output = args.experiment.resolve()
    shutil.copy2(__file__, output/'audit_precision_weights.py')
    source = STAGE/'results/cmodel-verified'
    triton = STAGE/'results/triton-first'
    models = {r:read_cnpy(source/(r+'-deploy/model.bf16.weights.npz')) for r in ('onnx', 'ttir')}
    models['control'] = read_cnpy(output/'model.bf16.weights.npz')
    model = onnx.load(str(source/'onnx-export/deploy.onnx'))
    initializers = {v.name:numpy_helper.to_array(v) for v in model.graph.initializer}
    graph = json.loads((triton/'graph.json').read_text())
    folds = json.loads((triton/'folded/folds.json').read_text())
    weights = np.load(triton/'weights.npz')
    raw = np.load(STAGE/'assets/weights/state_dict.npz')
    layers = []
    formula_differences = {'W*(gamma/sqrt)_vs_onnx':0, 'beta-mean*(gamma/sqrt)_vs_onnx':0,
                           'W*(gamma*rsqrt)_vs_ttir':0, '(-mean)*rsqrt*gamma+beta_vs_ttir':0}
    convs = [v for v in model.graph.node if v.op_type == 'Conv']
    recovered = [v for v in graph['nodes'] if v['op'] == 'Conv']
    for conv, node, fold in zip(convs, recovered, folds):
        w = torch.from_numpy(raw[fold['conv']+'.weight'])
        gamma, beta, mean, variance = [torch.from_numpy(raw[fold['bn']+'.'+k])
                                      for k in ('weight', 'bias', 'running_mean', 'running_var')]
        var = variance+fold['eps']
        scale = gamma/torch.sqrt(var)
        inverse = torch.rsqrt(var)
        candidates = {'W*(gamma/sqrt)_vs_onnx':(w*scale[:,None,None,None], initializers[conv.input[1]]),
            'beta-mean*(gamma/sqrt)_vs_onnx':(beta-mean*scale, initializers[conv.input[2]]),
            'W*(gamma*rsqrt)_vs_ttir':(w*(gamma*inverse)[:,None,None,None], weights[node['inputs'][1]]),
            '(-mean)*rsqrt*gamma+beta_vs_ttir':((-mean)*inverse*gamma+beta, weights[node['inputs'][2]])}
        for key, (actual, reference) in candidates.items():
            formula_differences[key] += int(np.count_nonzero(actual.numpy()!=reference))
        row = {'name':node['name'], 'parameters':{}}
        for kind, an, bn in zip(('weight', 'bias'), conv.input[1:], node['inputs'][1:]):
            suffix = '_bf16' if kind == 'weight' else ''
            a, b, c = models['onnx'][an+suffix], models['ttir'][bn+suffix], models['control'][an+suffix]
            diff = a!=b
            item = {'dtype':str(a.dtype), 'elements':a.size, 'different':int(diff.sum()),
                    'control_vs_ttir_exact':bool(np.array_equal(c,b))}
            if kind == 'weight' and diff.any():
                index = tuple(np.argwhere(diff)[0])
                item['example'] = {'index':list(map(int,index)),
                    'onnx_fp32':float(initializers[an][index]), 'ttir_fp32':float(weights[bn][index]),
                    'onnx_bf16_bits':int(a[index]), 'ttir_bf16_bits':int(b[index]),
                    'onnx_bf16_value':float((a.astype(np.uint32)<<16).view(np.float32)[index]),
                    'ttir_bf16_value':float((b.astype(np.uint32)<<16).view(np.float32)[index])}
            row['parameters'][kind] = item
        layers.append(row)
    report = {'reader':'uncompressed cnpy local ZIP entries; original files unchanged', 'layers':layers,
              'formula_different_elements':formula_differences,
              'different_bf16_weights':sum(v['parameters']['weight']['different'] for v in layers),
              'different_fp32_biases':sum(v['parameters']['bias']['different'] for v in layers),
              'fc_weight_equal':bool(np.array_equal(models['onnx']['fc.weight_fix_bf16'],models['ttir']['logits_weight_kn_bf16'])),
              'fc_bias_equal':bool(np.array_equal(models['onnx']['fc.bias'],models['ttir']['logits_B']))}
    (output/'target-weight-audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'layers'}, indent=2))


if __name__ == '__main__':
    main()
