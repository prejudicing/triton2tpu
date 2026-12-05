"""Independently audit saved paired-board outputs and classification counts."""
import argparse
import json
from pathlib import Path
import numpy as np
from board_test import difference, sha, stats, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    args = parser.parse_args()
    out = args.directory.resolve()
    report = json.loads((out / 'report.json').read_text())
    assert report['status'] == 'completed' and report['numerical_policy_passed']
    samples = json.loads((out / 'selection.json').read_text())
    labels = np.array([s['label'] for s in samples])
    assert len(samples) == report['count'] and len(set(labels)) == report['count']
    cpu = np.load(out / 'cpu-logits.npy')
    assert cpu.shape == (report['count'], 1000)
    result = dict(status='passed', count=report['count'], modes={},
                  source_report_sha256=sha(out / 'report.json'),
                  analysis_script_sha256=sha(Path(__file__)), bitwise_comparison='uint32 view of FP32 outputs')
    for route in ('compiler', 'onnx'):
        cold = np.load(out / f'{route}-cold-logits.npy')
        resident = np.load(out / f'{route}-resident-logits.npy')
        np.testing.assert_array_equal(cold.view(np.uint32), resident.view(np.uint32))
        for mode, values in [('cold', cold), ('resident', resident)]:
            a = report['routes'][route][mode]
            times = a['timing']['process_seconds' if mode == 'cold' else 'forward_seconds']
            assert len(times) == report['count']
            top5 = np.argsort(-values, axis=1, kind='stable')[:, :5]
            assert float(np.mean(top5[:, 0] == labels)) == a['top1']
            assert float(np.mean(np.any(top5 == labels[:, None], axis=1))) == a['top5']
            metrics = [difference(x, y) for x, y in zip(values, cpu)]
            assert all(m['relative_l2'] <= .05 and m['cosine'] >= .99 for m in metrics)
    for mode in ('cold', 'resident'):
        official = np.load(out / f'onnx-{mode}-logits.npy')
        compiler = np.load(out / f'compiler-{mode}-logits.npy')
        a = np.argsort(-official, axis=1, kind='stable')[:, :5]
        b = np.argsort(-compiler, axis=1, kind='stable')[:, :5]
        ac, bc = a[:, 0] == labels, b[:, 0] == labels
        same = a[:, 0] == b[:, 0]
        metrics = [difference(x, y) for x, y in zip(official, compiler)]
        assert all(m['relative_l2'] <= .02 and m['cosine'] >= .999 for m in metrics)
        result['modes'][mode] = dict(
            onnx_correct=int(ac.sum()), compiler_correct=int(bc.sum()),
            both_correct=int((ac & bc).sum()), only_onnx_correct=int((ac & ~bc).sum()),
            only_compiler_correct=int((~ac & bc).sum()), both_wrong=int((~ac & ~bc).sum()),
            top1_same=int(same.sum()), top1_agreement=float(same.mean()),
            top5_set_agreement=float(np.mean(np.all(np.sort(a, axis=1) == np.sort(b, axis=1), axis=1))),
            comparisons={k: stats([m[k] for m in metrics]) for k in metrics[0]},
            disagreements=[dict(id=samples[i]['id'], label=int(labels[i]),
                                onnx=int(a[i, 0]), compiler=int(b[i, 0])) for i in np.flatnonzero(~same)])
        assert float(same.mean()) == report['comparisons'][mode]['top1_agreement']
    result['files'] = {p.name: sha(p) for p in out.glob('*-logits.npy')}
    write_json(out / 'analysis.json', result)
    print(json.dumps(result['modes']['resident'], indent=2))


if __name__ == '__main__':
    main()
