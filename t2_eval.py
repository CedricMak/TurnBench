"""Frozen, paired T2 subset evaluation. See T2_PROTOCOL.md."""
import argparse
import json
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

import numpy as np
from onnxruntime.quantization import quantize_dynamic, QuantType
from tokenizers import Tokenizer

from compare import normalize
from cpu_search import eligible
from engines import Engine
from optimize import drift
from public_bench import fetch
from recovery import encode
from t2_prepare import digest

PLAN = 'mix-1-13-0'
METRICS = ['mrr10', 'recall10', 'hit1']


def top10(vectors, index):
    return np.argsort(-(vectors @ index.T), axis=1, kind='stable')[:, :10]


def metrics(ranking, labels):
    values = []
    for ids, gold in zip(ranking, labels, strict=True):
        relevant = set(gold)
        if not relevant:
            raise ValueError('Missing in-pool positive')
        hits = [i for i, pid in enumerate(ids[:10], 1) if pid in relevant]
        values.append([1/hits[0] if hits else 0, len(hits)/len(relevant), float(1 in hits)])
    return np.asarray(values)


def paired(a, b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or not len(a):
        raise ValueError('Expected aligned per-query scores')
    delta = b-a
    rng = np.random.default_rng(2026)
    means = np.concatenate([delta[rng.integers(len(a), size=(100, len(a)))].mean(axis=1)
                            for _ in range(20)])
    lo, hi = np.percentile(means, [2.5, 97.5], axis=0)
    return {k: dict(original=float(a[:, i].mean()), mixed=float(b[:, i].mean()),
                    change=float(delta[:, i].mean()), ci95=[float(lo[i]), float(hi[i])],
                    lost=int((delta[:, i] < 0).sum()), gained=int((delta[:, i] > 0).sum()))
            for i, k in enumerate(METRICS)}


def output(session, feed):
    values = session.run(['last_hidden_state'], feed)[0]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite model output')
    return values


def batches(tok, rows):
    for i in range(0, len(rows), 32):
        yield encode(tok, [row[1] for row in rows[i:i+32]])


def timing(sessions, feeds, index):
    def run(name, feed):
        return top10(normalize(output(sessions[name], feed)), index)
    keys = ('original', 'mixed')
    for feed in feeds:
        for key in keys:
            run(key, feed)
    trials = []
    for block in range(5):
        ms = {k: [] for k in keys}
        for i, feed in enumerate(feeds):
            for key in (keys if (i+block) % 2 == 0 else keys[::-1]):
                start = perf_counter()
                run(key, feed)
                ms[key].append((perf_counter()-start)*1000)
        row = {k: dict(p50=float(np.median(v)), p95=float(np.percentile(v, 95)), ms=v)
               for k, v in ms.items()}
        row['pass'] = eligible(row['original'], dict(row['mixed'], ok=True))
        trials.append(row)
    return trials


def score_split(sessions, tok, rows, index):
    ranked = {k: [] for k in sessions}
    errors = []
    for feed in batches(tok, rows):
        tensors = {k: output(s, feed) for k, s in sessions.items()}
        errors.append(drift(tensors['original'], tensors['mixed'], .02)['relative_l2'])
        for k, tensor in tensors.items():
            ranked[k].append(top10(normalize(tensor), index))
    labels = [r[2] for r in rows]
    a, b = [np.concatenate(ranked[k]) for k in ('original', 'mixed')]
    scores = paired(metrics(a, labels), metrics(b, labels))
    ok = (max(errors) <= .02 and scores['hit1']['lost'] == 0 and
          all(scores[k]['change'] >= 0 for k in ['mrr10', 'recall10']))
    return dict(n=len(rows), changed_top1=int((a[:, 0] != b[:, 0]).sum()),
                metrics=scores, relative_l2=errors, violations=sum(x > .02 for x in errors),
                max_l2=max(errors), passed=ok)


def evaluate(root, cache, scratch):
    reference = json.loads(Path('evidence/bge-channel.json').read_text())
    source = fetch(cache, 'fp32.onnx')
    tok = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    candidate = scratch/'mixed.onnx'
    quantize_dynamic(str(source), str(candidate), op_types_to_quantize=['MatMul'],
                     nodes_to_quantize=reference['choices'][PLAN], per_channel=True,
                     weight_type=QuantType.QInt8, extra_options={'MatMulConstBOnly': True})
    expected, = [r['candidate'] for r in reference['backends']['ort']['audits'] if r['plan'] == PLAN]
    if digest(candidate) != expected or digest(source) != reference['model']:
        raise ValueError('Model hash mismatch')
    engine = Engine(cache, 'ort')
    sessions = {k: engine.compile(str(p)) for k, p in [('original', source), ('mixed', candidate)]}
    result = dict(plan=PLAN, source=digest(source), candidate=expected, runtime=engine.version,
                  system=platform.platform(), fixtures={})

    def read(key, count):
        path = root/(key+'.json')
        rows = json.loads(path.read_text())
        if len(rows) != count:
            raise ValueError('Unexpected split size')
        result['fixtures'][key] = digest(path)
        return rows

    docs = read('documents', 8192)
    parts = []
    for i, feed in enumerate(batches(tok, docs)):
        parts.append(normalize(output(sessions['original'], feed)))
        if (i+1) % 32 == 0:
            print('Indexed', (i+1)*32, file=sys.stderr, flush=True)
    index = np.concatenate(parts)
    result['timing'] = timing(sessions, list(batches(tok, read('calibration', 512))), index)
    for key, count in [('validation', 512), ('test', 2048)]:
        result[key] = score_split(sessions, tok, read(key, count), index)
    passed = all(r['pass'] for r in result['timing']) and all(result[k]['passed'] for k in ('validation', 'test'))
    result['selection'] = PLAN if passed else 'original'
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--cache', type=Path, default=Path('.models'))
    args = p.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(evaluate(args.root, args.cache, Path(folder)), indent=2, allow_nan=False))
