"""Fresh process per configuration. Measure serial service time, without queuing."""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from engines import Engine
from experiment import peak

CONFIGS = ['ort-fp32', 'ort-int8', 'ov-fp32', 'ov-int8']


def normalize(matrix):
    v = matrix[:, 0, :]
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.isfinite(v).all() or np.any(norms == 0):
        raise ValueError('bad embedding')
    return v/norms


def worker(root, config, turns):
    runtime, weights = config.split('-')
    start = perf_counter()
    engine = Engine(root, runtime)
    engine.load('intent', 2)
    engine.load(weights, 2)
    load_ms = (perf_counter()-start)*1000
    docs = None
    for index, batch in enumerate(turns):
        elapsed, decisions = [], []
        for turn in batch:
            tick = perf_counter()
            decision = {}
            for call in turn['calls']:
                name = call['model']
                output = engine.infer(dict(call, model='intent' if name=='intent' else weights))
                if name == 'intent':
                    logits = output[0]
                    if not np.isfinite(logits).all():
                        raise ValueError('bad logits')
                    probs = np.exp(logits-logits.max())
                    decision['intent'] = int(logits.argmax())
                    decision['confident'] = bool(probs.max()/probs.sum() >= .75)
                elif len(output) > 1:
                    docs = normalize(output)
                else:
                    scores = docs @ normalize(output)[0]
                    decision.update(top=int(scores.argmax()), score=float(scores.max()),
                                    accept=bool(scores.max() >= .60))
            elapsed.append((perf_counter()-tick)*1000)
            decisions.append(decision)
        if index == 0:
            first = sum(elapsed)
    return dict(config=config, version=engine.version, load_ms=load_ms, cold_batch_ms=first,
                peak=peak(), timings=elapsed, p95=float(np.percentile(elapsed,95)),
                decisions=decisions)


def drift(reference, decisions):
    if len(reference) != len(decisions):
        raise ValueError('different turn counts')
    counts = dict(intent=0, confident=0, top=0, accept=0)
    for a,b in zip(reference, decisions):
        if a.keys() != b.keys():
            raise ValueError('different call types')
        for key in counts:
            counts[key] += a.get(key) != b.get(key)
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', choices=CONFIGS)
    parser.add_argument('--models', type=Path, default=Path('../TraceFAQ/edge_models'))
    parser.add_argument('--out', type=Path, default=Path('comparison.json'))
    parser.add_argument('--rounds', type=int, default=8)
    args = parser.parse_args()
    raw = Path('capture.json').read_bytes()
    data = json.loads(raw)
    if args.worker:
        print(json.dumps(worker(args.models, args.worker, [data['cold'], data['warm']])))
        return
    if args.rounds < 1:
        parser.error('rounds must be positive')
    report = dict(machine=platform.machine(), system=platform.system(), runs=[],
                  capture=hashlib.sha256(raw).hexdigest(), hashes={})
    for name in ['intent','int8','fp32']:
        with (args.models/(name+'.onnx')).open('rb') as f:
            report['hashes'][name] = hashlib.file_digest(f,'sha256').hexdigest()
    for i in range(args.rounds):
        k = i % len(CONFIGS)
        for cfg in CONFIGS[k:]+CONFIGS[:k]:
            command = [sys.executable, __file__, '--worker', cfg, '--models', str(args.models)]
            run = json.loads(subprocess.check_output(command, timeout=120, text=True))
            if not report['runs']:
                reference = run['decisions']
            run.update(round=i+1, drift=drift(reference,run['decisions']))
            report['runs'].append(run)
            print(i+1,cfg,round(run['p95'],2),run['peak'],run['drift'],flush=True)
    args.out.write_text(json.dumps(report,allow_nan=False))


if __name__ == '__main__':
    main()
