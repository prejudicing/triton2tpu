"""Reuse compiled P3 models to test zero variance, epsilon and amplitude changes."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from check_structured_e2e import metrics, reference


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-dir',type=Path,required=True)
    parser.add_argument('--backend-python',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2];out=args.output.resolve();out.mkdir(parents=True,exist_ok=False)
    report=dict(status='running',samples=[],source_models=str(args.models_dir.resolve()),
                policy=dict(top_atol=5.e-6,top_rtol=5.e-6,target_relative_l2=.02,target_cosine=.999))
    def save(): (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    for entry in ('softmax','layer_norm','rms_norm'):
        for profile in ('zero','constant','large'):
            folder=out/(entry+'-'+profile);folder.mkdir()
            model=args.models_dir.resolve()/(entry+'-3x13')
            # Keep compiled bytes unchanged, including all generated weight files.
            for p in model.iterdir():
                if p.is_file() and (p.name.startswith('model.') or 'weight' in p.name or p.name in ('graph.json','request.json')):
                    (folder/p.name).symlink_to(p)
            x=np.zeros((3,13),np.float32) if profile=='zero' else np.full((3,13),2,np.float32) if profile=='constant' else ((np.arange(39).reshape(3,13)%23-11)*2).astype(np.float32)
            expected=reference(entry,{'x':x},{})
            np.savez(folder/'input.npz',x=x);np.save(folder/'expected.npy',expected)
            sample=dict(name=folder.name,status='running',compiled_model=str(model));report['samples'].append(sample);save()
            try:
                cmd=[str(args.backend_python),'-I',str(root/'examples/verify.py'),'--model-dir',str(folder),'--input',str(folder/'input.npz')]
                with (folder/'independent-validation.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
                key=json.loads((model/'graph.json').read_text())['outputs'][0]
                stages={s:np.load(folder/'validation'/(s+'.logical.npz'))[key] for s in ('top','tpu','cmodel')}
                np.testing.assert_allclose(stages['top'],expected,atol=5.e-6,rtol=5.e-6)
                comparisons={s:metrics(a,expected) for s,a in stages.items()};comparisons['cmodel_vs_tpu']=metrics(stages['cmodel'],stages['tpu'])
                for s,m in comparisons.items():
                    if s!='top':assert m['relative_l2']<=.02 and m['cosine']>=.999,(s,m)
                sample.update(status='passed',metrics=comparisons)
            except Exception as e:sample.update(status='failed',error=str(e))
            save();print(sample['name'],sample['status'],flush=True)
    report.update(status='passed' if all(s['status']=='passed' for s in report['samples']) else 'failed',total=len(report['samples']))
    save()
    if report['status']!='passed':raise SystemExit('Structured data profiles failed')

if __name__=='__main__':main()
