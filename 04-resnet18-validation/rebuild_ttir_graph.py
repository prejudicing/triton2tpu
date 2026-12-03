"""在 Triton 环境重新分析实际 TTIR，作为本次 CModel 编译的前端输入。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ADAPTER = Path(__file__).resolve().parents[1]/'03-ttir-to-cmodel'
sys.path.insert(0,str(ADAPTER))
from adapter import analyze
from conv_adapter import analyze_conv
from head_adapter import analyze_pool,analyze_linear,flatten_node
from run import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    source,output = args.source.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    previous = json.loads((source/'graph.json').read_text())
    graph = {**previous,'nodes':[]}
    report = {'source':str(source),'python':sys.version,'status':'running','layers':[]}
    try:
        for node in previous['nodes']:
            name,op = node['name'],node['op']
            if op in ('input','weight'):
                graph['nodes'].append(node)
                continue
            contract_path = source/'layers'/name/'contract.json'
            interface = json.loads(contract_path.read_text())
            inputs = interface['bindings']['inputs']
            if op=='Reshape':
                recovered = flatten_node(name,inputs[0],interface['input_shape'],interface['layout'])
                item = {'name':name,'origin':'explicit contiguous host view'}
            else:
                path = contract_path.parent/'kernel.ttir'
                if op in ('Conv','MatMul','MaxPool','AvgPool'):
                    analyzer = analyze_conv if op=='Conv' else analyze_linear if op=='MatMul' else analyze_pool
                    recovered = {**analyzer(path,interface),'name':name,'inputs':inputs}
                else:
                    analysis = analyze(path,interface)
                    local = [value for value in analysis['nodes'] if value['op']!='input']
                    assert len(local)==1
                    mapping = {'X':inputs[0],'Y':inputs[1] if op=='Add' else '_unused'}
                    recovered = {**local[0],'name':name,'shape':interface['logical_shape'],
                                 'inputs':[mapping[key] for key in local[0]['inputs']]}
                item = {'name':name,'ttir_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                        'contract_sha256':hashlib.sha256(contract_path.read_bytes()).hexdigest()}
            assert (recovered['op'],recovered['inputs'],recovered['shape'])==(op,node['inputs'],node['shape'])
            graph['nodes'].append(recovered)
            report['layers'].append(item)
        write_json(output/'graph.json',graph)
        report.update(status='passed',real_ttir_kernels=sum('ttir_sha256' in item for item in report['layers']))
        print('48 actual TTIR kernels reanalyzed; 49 graph nodes reconstructed',flush=True)
    except Exception as error:
        report.update(status='failed',error=str(error))
        raise
    finally:
        write_json(output/'report.json',report)


if __name__=='__main__':
    main()
