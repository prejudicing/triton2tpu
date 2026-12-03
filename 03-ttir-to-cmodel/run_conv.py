"""卷积基础、可扩展 CI 循环和 ResNet18 全部卷积规格的端到端验证。"""
import argparse
import hashlib
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import triton

from adapter import Unsupported
from conv_adapter import analyze_conv
from conv_kernels import conv2d, conv2d_loop
from run import write_json

PROJECT = Path(__file__).resolve().parents[1]
# name, Cin, Cout, Hin, Win, K, stride, padding
CASES = [
    ('projection-k1-s2', 2, 3, 7, 9, 1, 2, 0),
    ('channels-k1-s1', 3, 2, 7, 8, 1, 1, 0),
    ('spatial-k3-s1', 2, 3, 7, 9, 3, 1, 1),
    ('downsample-k3-s2', 3, 2, 8, 7, 3, 2, 1),
    ('stem-k7-s2', 3, 4, 13, 15, 7, 2, 3),
    ('valid-k7-s1', 2, 3, 9, 10, 7, 1, 0),
]
REDUCTION_CASES = [(f'ci{ci}-k3-loop',ci,3,5,7,3,1,1) for ci in (3,64,128,256,512)]
RESNET18_CASES = [
    ('stem',3,64,224,224,7,2,3),
    ('layer1',64,64,56,56,3,1,1),
    ('layer2-downsample',64,128,56,56,3,2,1),
    ('layer2-conv',128,128,28,28,3,1,1),
    ('layer2-projection',64,128,56,56,1,2,0),
    ('layer3-downsample',128,256,28,28,3,2,1),
    ('layer3-conv',256,256,14,14,3,1,1),
    ('layer3-projection',128,256,28,28,1,2,0),
    ('layer4-downsample',256,512,14,14,3,2,1),
    ('layer4-conv',512,512,7,7,3,1,1),
    ('layer4-projection',256,512,14,14,1,2,0),
]


def conv_contract(ci, co, hi, wi, k, stride, pad, block=64):
    ho, wo = (hi + 2*pad - k)//stride + 1, (wi + 2*pad - k)//stride + 1
    shapes = [[1,ci,hi,wi], [co,ci,k,k], [co], [1,co,ho,wo]]
    spec = dict(CI=ci, CO=co, HI=hi, WI=wi, HO=ho, WO=wo, KH=k, KW=k,
                SH=stride, SW=stride, PH=pad, PW=pad, BLOCK=block,
                BAD_BIAS=False, BAD_STRIDE=False)
    return {'input_shape': shapes[0], 'weight_shape': shapes[1], 'output_shape': shapes[3],
            'bias': True, 'layout': 'NCHW', 'weight_layout': 'OIHW',
            'strides': [stride,stride], 'pads': [pad]*4, 'dilations': [1,1], 'group': 1,
            'grid': [triton.cdiv(co*ho*wo, block)], 'block': block,
            'aliasing': 'disjoint', 'signature': ['*fp32']*4,
            'arguments': [{'name':name, 'role':role, 'shape':shape} for name,role,shape in
                          zip(['X','W','B','Z'], ['input','constant_weight','constant_bias','output'], shapes)],
            'specialization': spec, 'enable_fp_fusion': False,
            'numeric_scope': 'small integer input/bias and sparse +/-1 weights; exact FP32/BF16 results'}


def numpy_conv(x, weight, bias, strides, pads):
    co, ci, kh, kw = weight.shape
    sh, sw = strides
    pt, pl, pb, pr = pads
    ho = (x.shape[2] + pt + pb - kh)//sh + 1
    wo = (x.shape[3] + pl + pr - kw)//sw + 1
    padded = np.pad(x, ((0,0),(0,0),(pt,pb),(pl,pr)))
    out = np.zeros((1,co,ho,wo), dtype=np.float32)
    for oc in range(co):
        for ic in range(ci):
            for h in range(kh):
                for w in range(kw):
                    out[:,oc] += padded[:,ic,h:h+ho*sh:sh,w:w+wo*sw:sw]*weight[oc,ic,h,w]
        out[:,oc] += bias[oc]
    return out


def data(interface):
    shape, wshape = interface['input_shape'], interface['weight_shape']
    # 非常量空间图样，覆盖正负、通道差异和非对称权重窗口。
    indices = np.arange(np.prod(shape))
    x = ((indices*5 + indices//shape[-1]) % 7-3).astype(np.float32).reshape(shape)
    co, ci, k, _ = wshape
    weight = np.zeros(wshape, dtype=np.float32)
    for oc in range(co):
        for j in range(min(ci*k*k, 5)):
            index = (oc*3 + j*7) % (ci*k*k)
            weight[oc].flat[index] = 1 if (oc+j)%2 == 0 else -1
    bias = ((np.arange(co)%4)*2-3).astype(np.float32)
    return x, weight, bias


def launch_args(interface, device='cuda'):
    x, w, b = data(interface)
    return [torch.from_numpy(a).to(device) for a in (x,w,b)] + [
        torch.empty(interface['output_shape'], device=device, dtype=torch.float32)]


def semantic_checks(output, rolled):
    output.mkdir()
    interface = conv_contract(64 if rolled else 2,3,9,11,3,2,1)
    kernel_function = conv2d_loop if rolled else conv2d
    args = launch_args(interface)
    tests = [('wrong-bias', {'BAD_BIAS':True}, None, 'bias 未按 Cout'),
             ('wrong-stride', {'BAD_STRIDE':True}, None, '不符合 NCHW/OIHW'),
             ('incomplete-grid', {}, [1], '输出未按 NCHW 完整覆盖')]
    if rolled:
        tests += [('wrong-loop-step', {'CI_STEP':2}, None, 'step1'),
                  ('lost-loop-carry', {'RESET_ACC':True}, None, '保留累加 SSA'),
                  ('wrong-channel-coefficient', {'BAD_CHANNEL':True}, None, '不符合 NCHW/OIHW')]
    report = []
    for name,changes,grid,diagnosis in tests:
        case = output/name
        case.mkdir()
        current = {**interface, 'specialization': {**interface['specialization'], **changes},
                   'grid': grid if grid is not None else interface['grid']}
        kernel = kernel_function.warmup(*args, **current['specialization'], grid=tuple(current['grid']),
                                       enable_fp_fusion=False)
        ttir = case/'kernel.ttir'
        ttir.write_text(kernel.asm['ttir'])
        write_json(case/'contract.json', current)
        try:
            analyze_conv(ttir, current)
        except Unsupported as error:
            assert diagnosis in str(error), str(error)
            (case/'diagnosis.txt').write_text(str(error)+'\n')
            report.append({'name':name, 'rejected':True, 'diagnosis':str(error)})
        else:
            raise AssertionError(name+' should be rejected')
    write_json(output/'report.json', {'cases':report, 'status':'passed',
                                     'export':'real TTIR via warmup; invalid kernels not launched'})
    return report


def run_case(case, config, item, rolled=False):
    started = time.perf_counter()
    interface = conv_contract(*config[1:])
    x, weight, bias = data(interface)
    reference = numpy_conv(x,weight,bias,interface['strides'],interface['pads'])
    torch_reference = F.conv2d(torch.from_numpy(x),torch.from_numpy(weight),torch.from_numpy(bias),
                               stride=interface['strides'], padding=interface['pads'][:2]).numpy()
    np.testing.assert_array_equal(torch_reference,reference)
    args = launch_args(interface)
    kernel_function = conv2d_loop if rolled else conv2d
    compiled = kernel_function[tuple(interface['grid'])](*args, **interface['specialization'], enable_fp_fusion=False)
    torch.cuda.synchronize()
    actual = args[-1].cpu().numpy()
    np.testing.assert_array_equal(actual,reference)
    ttir = case/'kernel.ttir'
    ttir.write_text(compiled.asm['ttir'])
    write_json(case/'contract.json',interface)
    analysis_start = time.perf_counter()
    analysis = analyze_conv(ttir,interface)
    item['analysis_seconds'] = time.perf_counter()-analysis_start
    item['ttir_bytes'] = ttir.stat().st_size
    write_json(case/'analysis.json',analysis)
    graph = {'nodes':[{'name':name,'op':op,'shape':list(value.shape)}
                     for name,op,value in [('X','input',x),('W','weight',weight),('B','weight',bias)]] +
                    [{**analysis, 'name':'output','inputs':['X','W','B']}],
             'shape':analysis['shape'], 'outputs':['output'], 'result':'output',
             'numeric_scope':interface['numeric_scope']}
    node = graph['nodes'][-1]
    restored = numpy_conv(x,weight,bias,node['strides'],node['pads'])
    np.testing.assert_array_equal(restored,reference)
    write_json(case/'graph.json',graph)
    np.savez(case/'inputs.npz',X=x)
    np.savez(case/'weights.npz',W=weight,B=bias)
    for name,value in [('reference',reference),('torch-reference',torch_reference),
                       ('triton-output',actual),('restored-output',restored)]:
        np.savez(case/(name+'.npz'),output=value)
    command = ['bash',str(PROJECT/'01-environment-validation/scripts/cmodel.sh'),
               'python',str(PROJECT/'03-ttir-to-cmodel/tpu_backend.py'),'--case',str(case)]
    with (case/'target.log').open('w') as log:
        result = subprocess.run(command,cwd=PROJECT,stdout=log,stderr=subprocess.STDOUT)
    item.update({'input_shape':list(x.shape), 'output_shape':list(reference.shape),
                 'target_command':command, 'target_exit_code':result.returncode,
                 'ttir_sha256':hashlib.sha256(ttir.read_bytes()).hexdigest()})
    result.check_returncode()
    np.testing.assert_array_equal(np.load(case/'actual.npy'),actual)
    item.update({'status':'passed','gpu_restored_top_tpu_cmodel_exact_equal':True,
                 'max_abs_error':0.0,'elapsed_seconds':time.perf_counter()-started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--suite',choices=['foundation','reduction','resnet18-convs'],default='foundation')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    sources = output/'sources'
    sources.mkdir()
    for path in Path(__file__).parent.glob('*.py'):
        shutil.copy2(path,sources/path.name)
    for prefix,path in [('gpu',PROJECT),('cmodel',PROJECT/'01-environment-validation/environments/cmodel')]:
        shutil.copy2(path/'uv.lock',sources/(prefix+'-uv.lock'))
    report = {'command':[sys.executable,*sys.argv], 'python':sys.version, 'platform':platform.platform(),
              'torch':torch.__version__, 'torch_git':torch.version.git_version, 'triton':triton.__version__,
              'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(0),
              'status':'running', 'cases':[]}
    try:
        rolled = args.suite != 'foundation'
        report['suite'] = args.suite
        report['semantic_checks'] = semantic_checks(output/'semantics',rolled)
        for config in {'foundation':CASES,'reduction':REDUCTION_CASES,'resnet18-convs':RESNET18_CASES}[args.suite]:
            case = output/config[0]
            case.mkdir()
            item = {'name':case.name,'status':'running'}
            report['cases'].append(item)
            run_case(case,config,item,rolled)
            write_json(case/'report.json',item)
            write_json(output/'report.json',report)
            print(case.name+': GPU / restored graph / Top / Tpu / CModel exact',flush=True)
        report['status'] = 'passed'
        lines = ['# 卷积验证：'+args.suite, '', '| 案例 | TTIR | 分析 | Top | Tpu | 模型 | 目标报告 |',
                 '| --- | --- | --- | --- | --- | --- | --- |']
        for item in report['cases']:
            name = item['name']
            files = [('TTIR','kernel.ttir'),('SSA','analysis.json'),('Top','kernel.top_origin.mlir'),
                     ('Tpu','kernel.tpu.mlir'),('CVI','kernel.cvimodel'),('report','target-report.json')]
            lines.append('| '+name+' | '+' | '.join(f'[{label}]({name}/{file})' for label,file in files)+' |')
        (output/'INDEX.md').write_text('\n'.join(lines)+'\n')
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        write_json(output/'report.json',report)


if __name__ == '__main__':
    main()
