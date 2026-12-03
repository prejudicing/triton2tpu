"""卷积映射及残差连接的最小语义验证。负例 Kernel 只 warmup，不执行。"""
import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import torch

from adapter import Unsupported
from conv_adapter import analyze_conv
from residual_kernels import conv3x3
from run_residual import conv_contract, evaluate_graph, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    x = torch.empty((1,2,7,7),device='cuda',dtype=torch.float32)
    weight = torch.empty((2,2,3,3),device='cuda',dtype=torch.float32)
    z = torch.empty_like(x)
    tests = [('transposed_weight_index',(2,),True,'不符合 NCHW/OIHW'),
             ('incomplete_grid',(1,),False,'输出未按 NCHW 完整覆盖'),
             ('multidimensional_grid',(2,2),False,'卷积只支持一维 grid')]
    report = {'command':[sys.executable,*sys.argv],
              'export':'real Triton warmup, rejected kernels are not launched','cases':[]}
    for name,grid,bad_weight,message in tests:
        case = output/name
        case.mkdir()
        compiled = conv3x3.warmup(x,weight,z,2,7,7,64,BAD_WEIGHT=bad_weight,
                                 grid=grid,enable_fp_fusion=False)
        ttir = case/'kernel.ttir'
        ttir.write_text(compiled.asm['ttir'])
        interface = conv_contract([1,2,7,7],grid,64)
        interface['specialization']['BAD_WEIGHT'] = bad_weight
        (case/'contract.json').write_text(json.dumps(interface,indent=2))
        try:
            analyze_conv(ttir,interface)
        except Unsupported as error:
            assert message in str(error),str(error)
            (case/'diagnosis.txt').write_text(str(error)+'\n')
            report['cases'].append({'name':name,'rejected':True,'diagnosis':str(error)})
        else:
            raise AssertionError(name+' should be rejected')
    model = args.model.resolve()
    graph = json.loads((model/'graph.json').read_text())
    inputs = np.load(model/'inputs.npz')['X']
    weights = dict(np.load(model/'weights.npz'))
    expected = references(inputs,weights)
    actual = evaluate_graph(graph,inputs,weights)
    for name in expected:
        np.testing.assert_array_equal(actual[name],expected[name])
    wrong = copy.deepcopy(graph)
    next(node for node in wrong['nodes'] if node['name']=='add')['inputs'] = ['conv2','relu1']
    changed = evaluate_graph(wrong,inputs,weights)
    assert not np.array_equal(changed['output'],expected['output'])
    report['wrong_skip_connection_changes_output'] = True
    report['status'] = 'passed'
    (output/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False))


if __name__ == '__main__':
    main()
