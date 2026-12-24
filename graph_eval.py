"""Evaluate uninstrumented graphs with independent processes and matched batches."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from batching import BatchEncoder
from experiment import peak
from routing import classify, dataset

VARIANTS=['int8','layer0','layer1','layer2','layer3','fixed','embedding_only','fp32']


def groups(n):
    yield list(range(n))
    for seed in range(5):
        yield np.random.default_rng(seed).permutation(n).tolist()


def evaluate(root):
    model=BatchEncoder(root)
    questions,labels=zip(*dataset('test'))
    for size in (1,8):
        model.scores([q for q,_ in dataset('cal')[:size]])
    single=[classify(model.scores([q])[0]) for q in questions]
    trials=[]
    for order in groups(len(questions)):
        predictions=[None]*len(questions)
        scores=[None]*len(questions)
        durations=[]
        for start in range(0,len(order),8):
            ids=order[start:start+8]
            inputs=[questions[i] for i in ids]
            t=perf_counter()
            vectors=model.scores(inputs)
            durations.append((perf_counter()-t)*1000)
            for i,v in zip(ids,vectors,strict=True):
                predictions[i]=classify(v)
                scores[i]=float(v.max())
        trials.append(dict(predictions=predictions,scores=scores,ms=durations,
                           changed=sum(x!=y for x,y in zip(predictions,single)),
                           correct=sum(x==y for x,y in zip(predictions,labels))))
    return dict(single=single,trials=trials,peak=peak(),version=model.retriever.engine.version)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    p.add_argument('--variants',type=Path,default=Path('graph_models'))
    p.add_argument('--worker',type=Path)
    p.add_argument('--rounds',type=int,default=4)
    p.add_argument('--out',type=Path,default=Path('graph.json'))
    args=p.parse_args()
    if args.worker:
        print(json.dumps(evaluate(args.worker),allow_nan=False))
        return
    if args.rounds<1:
        p.error('positive rounds required')
    data=dict(machine=platform.machine(),system=platform.system(),models={},runs=[],hashes={})
    for path in [Path('retrieval.tsv'),Path('capture.json'),args.models/'tokenizer.json']:
        data['hashes'][path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/'tokenizer.json').symlink_to((args.models/'tokenizer.json').resolve())
        for i in range(args.rounds):
            k=2*i%len(VARIANTS)
            for variant in VARIANTS[k:]+VARIANTS[:k]:
                source=args.models if variant in ('fp32','int8') else args.variants
                path=source/(variant+'.onnx')
                if i==0:
                    with path.open('rb') as f:
                        data['models'][variant]=dict(sha256=hashlib.file_digest(f,'sha256').hexdigest(),
                                                   bytes=path.stat().st_size)
                # Reuse the same tokenizer, document indexing and scoring path for every graph.
                link=root/'int8.onnx'
                link.unlink(missing_ok=True)
                link.symlink_to(path.resolve())
                result=json.loads(subprocess.check_output([sys.executable,__file__,'--worker',str(root)],
                                                          text=True,timeout=120))
                result.update(variant=variant,round=i+1)
                data['runs'].append(result)
                print(i+1,variant,[t['changed'] for t in result['trials']],flush=True)
    args.out.write_text(json.dumps(data,allow_nan=False))


if __name__=='__main__':
    main()
