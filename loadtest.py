"""Open-loop arrivals; fresh process per policy, rotated across repetitions."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from batching import BatchEncoder, BatchQueue
from experiment import peak
from routing import dataset

POLICIES = {'single':(1,0,None), 'ready':(8,0,None),
            'wait':(8,2,None), 'check':(8,0,.02)}


def worker(args):
    limit, delay, radius = POLICIES[args.worker]
    model = BatchEncoder(args.models,args.backend,args.precision,radius)
    queries = dataset('test')
    for size in (1,8):
        model.scores([q for q,_ in dataset('cal')[:size]])
    queue = BatchQueue(model,limit,delay,budget_mib=args.budget)
    submitted = []
    try:
        start = time.perf_counter()
        for i,(q,_) in enumerate(queries):
            due = start+i*args.interval/1000
            remaining = due-time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            submitted.append(queue.submit(q))
        rows = [f.result(timeout=60) for f in submitted]
        duration = time.perf_counter()-start
    finally:
        queue.close()
    return dict(policy=args.worker,interval=args.interval,version=model.retriever.engine.version,
                peak=peak(), rows=rows, qps=len(rows)/duration,
                p95=float(np.percentile([r['latency_ms'] for r in rows],95)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    p.add_argument('--worker',choices=POLICIES)
    p.add_argument('--backend',choices=['ort','ov'],default='ort')
    p.add_argument('--precision',choices=['int8','fp32'],default='int8')
    p.add_argument('--interval',type=float,default=0)
    p.add_argument('--budget',type=float)
    p.add_argument('--out',type=Path,default=Path('batch.json'))
    p.add_argument('--rounds',type=int,default=4)
    args=p.parse_args()
    if args.worker:
        print(json.dumps(worker(args),allow_nan=False))
        return
    if args.rounds < 1:
        p.error('rounds must be positive')
    data=dict(backend=args.backend, precision=args.precision, budget=args.budget,
              machine=platform.machine(),system=platform.system(),runs=[],hashes={})
    for path in [Path('retrieval.tsv'),Path('capture.json'),args.models/'tokenizer.json',
                 args.models/(args.precision+'.onnx')]:
        with path.open('rb') as f:
            data['hashes'][path.name]=hashlib.file_digest(f,'sha256').hexdigest()
    for interval in (0,3):
        for i in range(args.rounds):
            modes=list(POLICIES)
            k=i%len(modes)
            for mode in modes[k:]+modes[:k]:
                cmd=[sys.executable,__file__,'--models',str(args.models),'--worker',mode,
                     '--backend',args.backend,'--precision',args.precision,'--interval',str(interval)]
                if args.budget is not None:
                    cmd.extend(['--budget',str(args.budget)])
                run=json.loads(subprocess.check_output(cmd,text=True,timeout=120))
                run['round']=i+1
                data['runs'].append(run)
            print(interval,i+1,flush=True)
    args.out.write_text(json.dumps(data,allow_nan=False))


if __name__=='__main__':
    main()
