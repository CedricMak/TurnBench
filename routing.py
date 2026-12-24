"""Selective FP32 verification for a six-document retrieval index."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from compare import normalize
from engines import Engine
from experiment import peak

MODES = ['fp32', 'int8', 'mixed', 'verify']
THRESHOLD = .60


def classify(scores):
    return int(scores.argmax()) if scores.max() >= THRESHOLD else -1


def uncertain(scores, radius):
    second, best = np.sort(scores)[-2:]
    if best < THRESHOLD:
        return best + radius >= THRESHOLD
    return best - radius < THRESHOLD or best - second <= 2*radius


def inputs(tokenizer, question):
    row = tokenizer.encode(question)
    return dict(feed=dict(input_ids=[row.ids], attention_mask=[row.attention_mask],
                          token_type_ids=[row.type_ids]), outputs=['last_hidden_state'])


class Retriever:
    def __init__(self, root, backend, mode, radius):
        self.engine = Engine(root, backend)
        self.tok = Tokenizer.from_file(str(root/'tokenizer.json'))
        self.tok.enable_truncation(max_length=512)
        self.mode, self.radius = mode, radius
        self.primary = 'fp32' if mode == 'fp32' else 'int8'
        self.docs = {}
        capture = json.loads(Path('capture.json').read_text())
        batch, = [c for t in capture['cold'] for c in t['calls'] if len(c['feed']['input_ids'])>1]
        # Mixed represents an index built offline with a high precision encoder.
        if mode == 'mixed':
            self.docs['int8'] = np.asarray(radius['index'],dtype=np.float32)
        for name in (['int8','fp32'] if mode=='verify' else [self.primary]):
            self.engine.load(name,2)
            if mode != 'mixed':
                self.docs[name] = normalize(self.engine.infer(dict(batch, model=name)))

    def score(self, query, name):
        vector = normalize(self.engine.infer(dict(query, model=name)))[0]
        return self.docs[name] @ vector

    def search(self, question, trace=None):
        query = inputs(self.tok, question)
        scores = self.score(query, self.primary)
        fallback = self.mode == 'verify' and uncertain(scores, self.radius)
        if trace is not None:
            trace.append(scores)
        if fallback:
            scores = self.score(query,'fp32')
        return scores, bool(fallback)


def dataset(split):
    rows = [line.split('\t') for line in Path('retrieval.tsv').read_text().splitlines()]
    return [(q,int(y)) for s,y,q in rows if s==split]


def run(args):
    params = json.load(sys.stdin)
    start = perf_counter()
    obj = Retriever(args.models,args.backend,args.worker,params)
    init = (perf_counter()-start)*1000
    results = []
    for question, label in dataset(args.split):
        start = perf_counter()
        scores, fallback = obj.search(question)
        prediction = classify(scores)
        ms = (perf_counter()-start)*1000
        results.append(dict(ms=ms, fallback=fallback, prediction=prediction,
                            scores=scores.tolist()))
    result = dict(mode=args.worker, init=init, peak=peak(), rows=results,
                  version=obj.engine.version, p95=float(np.percentile([r['ms'] for r in results],95)))
    if args.split=='cal' and args.worker=='fp32':
        result['index'] = obj.docs['fp32'].tolist()
    return result


def invoke(args, mode, split, params=None):
    cmd = [sys.executable,__file__,'--models',str(args.models),'--backend',args.backend,
           '--worker',mode,'--split',split]
    return json.loads(subprocess.check_output(cmd,input=json.dumps(params),text=True,timeout=150))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    p.add_argument('--backend',choices=['ort','ov'],default='ort')
    p.add_argument('--worker',choices=MODES)
    p.add_argument('--split',choices=['cal','test'])
    p.add_argument('--rounds',type=int,default=4)
    args=p.parse_args()
    if args.worker:
        print(json.dumps(run(args),allow_nan=False))
        return
    if args.rounds < 1:
        p.error('positive rounds required')
    fp=invoke(args,'fp32','cal')
    quant=invoke(args,'int8','cal')
    errors=[max(abs(x-y) for x,y in zip(a['scores'],b['scores']))
            for a,b in zip(fp['rows'],quant['rows'])]
    radius=float(np.quantile(errors,.90,method='higher'))
    report=dict(backend=args.backend, machine=platform.machine(), threshold=THRESHOLD,
                radius=radius, calibration_errors=errors, runs=[], hashes={})
    for path in [Path('retrieval.tsv'),Path('capture.json'),args.models/'tokenizer.json',
                 args.models/'int8.onnx',args.models/'fp32.onnx']:
        with path.open('rb') as f:
            report['hashes'][path.name]=hashlib.file_digest(f,'sha256').hexdigest()
    for i in range(args.rounds):
        k=i%len(MODES)
        for mode in MODES[k:]+MODES[:k]:
            params={'index':fp['index']} if mode=='mixed' else radius
            result=invoke(args,mode,'test',params)
            result['round']=i+1
            report['runs'].append(result)
            print(args.backend,i+1,mode,round(result['p95'],2),flush=True)
    Path(f'routing-{args.backend}.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    main()
