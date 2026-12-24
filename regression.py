"""Compare retrieval releases using stored measurements. No model files required."""
import argparse
import hashlib
import json
from pathlib import Path


def read_profiles():
    raw=Path('recovery.json').read_text()
    data=json.loads(raw)
    for key,path in [('holdout','holdout.tsv'),('calibration','calibration.json')]:
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=data[key]:
            raise ValueError(f'Artifact mismatch: {path}')
    calibration=json.loads(Path('calibration.json').read_text())
    cases=[s.split('\t') for s in Path('holdout.tsv').read_text().splitlines()]
    profiles={}
    reference=data['models']['fp32']['scores']
    for name,model in data['models'].items():
        for kind,t in [('default',.60),('adjusted',calibration['thresholds'][name])]:
            key=f'{name}-{kind}'
            rows=[]
            for (label,text),scores,ref in zip(cases,model['scores'],reference,strict=True):
                truth=int(label)
                best=max(scores)
                prediction=scores.index(best) if best>=t else -1
                status=('correct' if truth==prediction else 'false_accept' if truth==-1
                        else 'false_reject' if prediction==-1 else 'wrong_topic')
                rows.append(dict(question=text,label=truth,prediction=prediction,
                                 status=status,score=best,
                                 mse=sum((x-y)**2 for x,y in zip(scores,ref,strict=True))/len(ref)))
            counts={s:sum(r['status']==s for r in rows)
                    for s in ('correct','false_accept','false_reject','wrong_topic')}
            if counts!=model[kind]:
                raise ValueError('Stored decisions and scores disagree')
            profiles[key]=dict(**counts,threshold=t,rows=rows,
                               mse=sum(r['mse'] for r in rows)/len(rows),
                               changes=sum(trial['changes'][str(t)] for trial in model['trials']),
                               delta=max(trial['max_delta'] for trial in model['trials']))
    return profiles


def compare(base,candidate):
    changes={k:candidate[k]-base[k] for k in ['false_accept','false_reject','wrong_topic','changes']}
    failures=[k for k,v in changes.items() if v>0]
    pairs=list(zip(base['rows'],candidate['rows'],strict=True))
    if any(x['question']!=y['question'] or x['label']!=y['label'] for x,y in pairs):
        raise ValueError('Unpaired prompts')
    return dict(passed=not failures,regressions=failures,delta=changes,
                gained=[i for i,(x,y) in enumerate(pairs) if x['status']!='correct' and y['status']=='correct'],
                lost=[i for i,(x,y) in enumerate(pairs) if x['status']=='correct' and y['status']!='correct'])


if __name__=='__main__':
    data=read_profiles()
    parser=argparse.ArgumentParser()
    parser.add_argument('candidate',choices=data)
    parser.add_argument('--base',choices=data,default='fixed-default')
    args=parser.parse_args()
    result=compare(data[args.base],data[args.candidate])
    print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)
