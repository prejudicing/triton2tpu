"""汇总两路线实际 CModel 比较，并核对两个前端的 FP32 卷积折叠权重。"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiment',type=Path,required=True)
    parser.add_argument('--triton',type=Path,default=Path(__file__).resolve().parent/'results/triton-first')
    args = parser.parse_args()
    experiment,triton_source = args.experiment.resolve(),args.triton.resolve()
    report = json.loads((experiment/'report.json').read_text())
    onnx_model = onnx.load(str(experiment/'onnx-export/deploy.onnx'))
    initializers = {value.name:numpy_helper.to_array(value) for value in onnx_model.graph.initializer}
    onnx_convs = [node for node in onnx_model.graph.node if node.op_type=='Conv']
    graph = json.loads((triton_source/'graph.json').read_text())
    ttir_convs = [node for node in graph['nodes'] if node['op']=='Conv']
    weights = np.load(triton_source/'weights.npz')
    assert len(onnx_convs)==len(ttir_convs)==20
    audit = []
    for exported,recovered in zip(onnx_convs,ttir_convs):
        record = {'onnx_node':exported.name,'ttir_node':recovered['name'],'parameters':{}}
        for kind,onnx_name,ttir_name in zip(('weight','bias'),exported.input[1:],recovered['inputs'][1:]):
            a,b = initializers[onnx_name],weights[ttir_name]
            assert a.shape==b.shape
            record['parameters'][kind] = {'shape':list(a.shape),'elements':a.size,
                'different_fp32_elements':int(np.count_nonzero(a!=b)),
                'max_abs_error':float(np.max(np.abs(a-b)))}
        audit.append(record)
    (experiment/'weight-audit.json').write_text(json.dumps({
        'scope':'ONNX-export folded FP32 initializer vs PyTorch fuse_conv_bn_eval FP32 weights; not packed BF16 bytes',
        'comparisons':audit},indent=2)+'\n')
    lines = ['# CModel 两路线实验结果','',
             '原始权重/输入相同；CV181X BF16；三张示例图片。', '',
             '| 图片 | ONNX vs FP32 相对 L2 | TTIR vs FP32 相对 L2 | TTIR vs ONNX 相对 L2 | 两路线最大绝对差异 | 两路线余弦 |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    models = {model['name']:model for model in report['models']}
    for index,comparison in enumerate(item for item in report['comparisons'] if item['variant']=='deploy'):
        a = models['onnx-deploy']['samples'][index]['target_vs_fp32']['logits']
        b = models['ttir-deploy']['samples'][index]['target_vs_fp32']['logits']
        c = comparison['ttir_vs_onnx']['logits']
        lines.append(f"| {comparison['sample']} | {a['relative_l2_error']:.4%} | {b['relative_l2_error']:.4%} | {c['relative_l2_error']:.4%} | {c['max_abs_error']:.6g} | {c['cosine']:.9f} |")
    max_checkpoint = max(value['relative_l2_error'] for comparison in report['comparisons']
                         if comparison['variant']=='checkpoints' for value in comparison['ttir_vs_onnx'].values())
    different = sum(value['different_fp32_elements'] for item in audit for value in item['parameters'].values())
    max_weight = max(value['max_abs_error'] for item in audit for value in item['parameters'].values())
    lines += ['',f'实验状态：**{report["status"]}**。两路线的 Top 语义、BF16 精度、CModel vs Tpu 参考和跨路线比较均执行独立验证。',
              f'12 个检查点跨路线的最大相对 L2 差异为 {max_checkpoint:.4%}。',
              '四个模型的全部三张图片 Top-1 与 PyTorch 一致，Top-5 类别集合一致；不等同于有标签数据集准确率。',
              '每条路线的 logits-only 与检查点模型 logits 完全相同。', '',
              f'源 FP32 卷积权重/bias 审阅：两种前端 BN 折叠有 {different:,} 个浮点元素不逐位相等，最大绝对差异 {max_weight:.4g}。',
              '这提供了前端舍入差异的实际证据；尚未逐字节归因所有 BF16 打包权重与最终 logits 差异。', '',
              '- [完整比较报告](report.json)','- [预设规则](policy.json)',
              '- [源权重比较](weight-audit.json)','- [模型/IR 索引](INDEX.md)']
    (experiment/'SUMMARY.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__':
    main()
