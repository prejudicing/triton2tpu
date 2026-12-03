"""在独立 TPU-MLIR 环境中从已分析的 Tensor 图构造 Top，并编译、执行。"""
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def build_top(graph, weights, report):
    """复用同一 Top 构造器；验证策略与目标执行由调用方决定。"""
    from transform.MLIRImporter import MLIRImporter, Platform
    from mlir.ir import Operation, Location, BoolAttr, IntegerAttr
    inputs = [node for node in graph['nodes'] if node['op'] == 'input']
    shapes = {node['name']:node['shape'] for node in graph['nodes']}
    with MLIRImporter([node['shape'] for node in inputs], [shapes[name] for name in graph['outputs']], 'kernel',
                      platform=Platform.TPULANG) as importer:
        tensors = {node['name']: importer.create_input_op(Location.name(node['name']), i)
                   for i, node in enumerate(inputs)}
        for node in graph['nodes']:
            if node['op'] == 'input':
                continue
            if node['op'] == 'weight':
                tensors[node['name']] = importer.create_weight_op(node['name'], node['shape'])
                continue
            operands = [tensors[name] for name in node['inputs']]
            attrs = {} if node['op'] in ('Relu','Reshape') else {'do_relu': BoolAttr.get(False)}
            if node['op'] == 'Conv':
                if len(operands) == 2:
                    operands.append(importer.none_op)
                attrs.update({name: importer.ArrayAttr(node[name]) for name in
                              ['kernel_shape', 'strides', 'pads', 'dilations']})
                attrs['group'] = IntegerAttr.get(importer.mlir_type['INT64'], node['group'])
            elif node['op'] in ('MaxPool','AvgPool'):
                attrs.update({name:importer.ArrayAttr(node[name]) for name in ['kernel_shape','strides','pads']})
                attrs.update(ceil_mode=BoolAttr.get(False),count_include_pad=BoolAttr.get(True))
            elif node['op'] == 'MatMul':
                # 固定 CV18xx 路径先把 OI 常量明确转成 KN，避免依赖
                # right_transpose=true 在该版本 Tpu 参考/Codegen 中的处理。
                right_transpose = node['right_transpose']
                if right_transpose:
                    original = node['inputs'][1]
                    packed = node['name']+'_weight_kn'
                    weights[packed] = np.ascontiguousarray(weights[original].T)
                    operands[1] = importer.create_weight_op(packed,list(weights[packed].shape))
                    right_transpose = False
                    report['legalizations'].append({'op':node['name'],'kind':'constant OI -> KN transpose',
                                                    'source':original,'target':packed,
                                                    'source_shape':shapes[original],
                                                    'target_shape':list(weights[packed].shape)})
                attrs.update(right_transpose=BoolAttr.get(right_transpose),
                             left_transpose=BoolAttr.get(False),output_transpose=BoolAttr.get(False),
                             keep_dims=BoolAttr.get(True))
            elif node['op'] == 'Reshape':
                attrs['shape'] = importer.ArrayAttr(node['shape'])
            op = Operation.create('top.' + node['op'],
                operands=operands,
                results=[importer.get_tensor_type(node['shape'])], attributes=attrs,
                loc=Location.name(node['name']))
            importer.insert_point.insert(op)
            tensors[node['name']] = op.results[0]
        importer.create_return_op([tensors[name] for name in graph['outputs']])
        importer.mlir_module.operation.verify()
        text = importer.mlir_module.operation.get_asm(enable_debug_info=True)
        weight_file = importer.weight_file
    return text, weight_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', type=Path, required=True)
    args = parser.parse_args()
    directory = args.case.resolve()
    os.chdir(directory)
    graph = json.loads(Path('graph.json').read_text())
    toolkit = Path(importlib.util.find_spec('tpu_mlir').origin).parent
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = f'/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu:{toolkit}/lib:{toolkit}/lib/third_party'
    env['PATH'] = f'{toolkit}/bin:' + env['PATH']
    # 先导入一次并恢复库路径，避免 wheel 初始化覆盖宿主 glibc 的优先级。
    import tpu_mlir
    os.environ['LD_LIBRARY_PATH'] = env['LD_LIBRARY_PATH']

    inputs = [node for node in graph['nodes'] if node['op'] == 'input']
    shapes = {node['name']: node['shape'] for node in graph['nodes']}
    weights = dict(np.load('weights.npz'))
    report = {'python': sys.version, 'executable': sys.executable,
              'tpu_mlir': importlib.metadata.version('tpu-mlir'),
              'upstream_commit': 'ecc9dd6c32e79517807610c51a9bbfdd66c41029',
              'library_sha256': {name: hashlib.sha256((toolkit / 'lib' / name).read_bytes()).hexdigest()
                                for name in ['libcviruntime.so', 'libcvicmodel.so', 'libcvikernel.so']},
              'chip': 'cv181x', 'mode': 'BF16', 'steps': [], 'legalizations':[], 'status': 'running'}

    def save():
        Path('target-report.json').write_text(json.dumps(report, indent=2))

    opt = str(toolkit / 'bin/tpuc-opt')
    bootstrap = ("import os,runpy,sys; safe=os.environ['LD_LIBRARY_PATH']; import tpu_mlir; "
                 "os.environ['LD_LIBRARY_PATH']=safe; sys.argv=sys.argv[1:]; "
                 "runpy.run_path(sys.argv[0],run_name='__main__')")

    def infer(model, output):
        return [sys.executable, '-c', bootstrap, str(toolkit / 'python/tools/model_runner.py'),
                '--input', 'inputs.npz', '--model', model, '--output', output]

    def run(name, command):
        with Path(name + '.log').open('w') as log:
            result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
        report['steps'].append({'name': name, 'argv': command, 'exit_code': result.returncode})
        save()
        result.check_returncode()

    try:
        # 用官方 MLIR Python API 构造操作，而非替换 TTIR 文本。
        text, weight_file = build_top(graph,weights,report)
        Path('kernel.top_origin.mlir').write_text(text)
        np.savez(weight_file, **weights)
        run('top-opt', [opt, 'kernel.top_origin.mlir', '--struct-optimize', '--shape-infer', '--canonicalize', '--extra-optimize', '-o', 'kernel.top.mlir'])
        run('top-reference', infer('kernel.top.mlir', 'top-output.npz'))
        run('lowering', [opt, 'kernel.top.mlir', '--processor-assign=chip=cv181x mode=BF16', '--processor-top-optimize', '--convert-top-to-tpu=weightFileName=kernel.bf16.weights.npz asymmetric=false', '--canonicalize', '--weight-fold', '-o', 'kernel.tpu.mlir'])
        run('tpu-reference', infer('kernel.tpu.mlir', 'tpu-output.npz'))
        run('backend', [opt, 'kernel.tpu.mlir', '--mlir-disable-threading', '--strip-io-quant', '--processor-tpu-optimize', '--dev-parallel', '--weight-reorder', '--subnet-divide=dynamic=false', '--op-reorder', '--topo-sort', '--layer-group=opt=2', '--core-parallel', '--after-layergroup-weight-reorder', '--address-assign', '-o', 'kernel.final.mlir'])
        run('codegen', [opt, 'kernel.final.mlir', '--codegen=model_file=kernel.cvimodel model_version=latest', '-o', '/dev/null'])
        run('cmodel', infer('kernel.cvimodel', 'cmodel-output.npz'))
        from utils.mlir_parser import MlirParser, Operation as ParsedOperation
        reference = np.load('reference.npz')
        comparisons = {}
        for stage, ir_file in [('top', 'kernel.top.mlir'), ('tpu', 'kernel.tpu.mlir'), ('cmodel', 'kernel.tpu.mlir')]:
            parser = MlirParser(ir_file)
            runtime_names = [ParsedOperation.outputs(value.owner)[list(value.owner.results).index(value)]
                             for value in parser.return_op.operands]
            outputs = {}
            runtime_shapes = {}
            with np.load(stage + '-output.npz') as results:
                for logical_name, runtime_name in zip(graph['outputs'], runtime_names):
                    actual = results[runtime_name]
                    runtime_shapes[logical_name] = list(actual.shape)
                    # CVI Runtime 将矩阵 Tensor 暴露为 [N,C,1,1]；按明确 ABI
                    # 还原模型的二维形状，原始 runtime 输出另存，不改变元素次序。
                    if stage == 'cmodel' and len(shapes[logical_name]) == 2:
                        assert list(actual.shape) == shapes[logical_name]+[1,1], actual.shape
                        actual = actual.reshape(shapes[logical_name])
                    np.testing.assert_array_equal(actual, reference[logical_name])
                    outputs[logical_name] = actual.copy()
                comparisons[stage] = {'bindings': dict(zip(graph['outputs'], runtime_names)),
                                      'runtime_shapes':runtime_shapes,
                                      'logical_shapes':{name:shapes[name] for name in graph['outputs']},
                                      'exact_equal': True, 'max_abs_error': 0.0,
                                      'outputs': {name: {'exact_equal': True, 'max_abs_error': float(np.max(np.abs(value-reference[name])))}
                                                  for name, value in outputs.items()}}
            if stage == 'cmodel':
                np.savez('actual-outputs.npz', **outputs)
                np.save('actual.npy', outputs[graph['result']])
        report['comparisons'] = comparisons
        report['model_sha256'] = hashlib.sha256(Path('kernel.cvimodel').read_bytes()).hexdigest()
        report['status'] = 'passed'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = str(error)
        raise
    finally:
        save()


if __name__ == '__main__':
    main()
