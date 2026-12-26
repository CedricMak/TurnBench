"""Calibrate BGE CPU threads, then audit normalized vectors on a separate split."""
import json
import os
from time import perf_counter_ns

import numpy as np

from batch_bench import stats
from cls_model import checked
from engines import Engine
from ordered_replay import baseline
from replay_core import encode, normalize, rank
from t2_mixed import fixture
from t2_prepare import digest

THREADS = (1, 2, 4, 6, 8)


def available():
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


def choose(records):
    pairs = {}
    for row in records:
        pairs.setdefault(row['threads'], {})[row['graph']] = row
    options = []
    for count, pair in pairs.items():
        if count == 2 or set(pair) != {'ort', 'ort-cls'} or not all(r['passed'] for r in pair.values()):
            continue
        r = pair['ort-cls']
        options.append((r['p50'], r['p95'], count))
    if not options:
        raise ValueError('No alternate thread count passed calibration')
    return min(options)[-1]


def reference(path, feeds, index):
    session = Engine(path.parent, 'ort').compile(str(path))
    refs = []
    for feed in feeds:
        tensor, ids, _ = baseline(session, feed, index, True)
        refs.append((normalize(tensor), ids))
    return refs


def run(path, key, count, feeds, index, refs):
    engine = Engine(path.parent, 'ort', threads=count, spin=key != 'ort-passive')
    session = engine.compile(str(path))
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('Unexpected ORT provider')
    rank(session, feeds[0], index)
    times, errors = [], []
    ranks = np.zeros(10, dtype=int)
    changed = 0
    for feed, (vectors, expected) in zip(feeds, refs, strict=True):
        start = perf_counter_ns()
        tensor, ids, _ = rank(session, feed, index)
        times.append((perf_counter_ns()-start)/1e6)
        width = 1 if key != 'ort' else feed['input_ids'].shape[1]
        if tensor.shape != (len(expected), width, 512) or tensor.dtype != np.float32:
            raise ValueError('Unexpected graph output')
        a = vectors.astype(np.float64)
        errors.extend(np.linalg.norm(a-normalize(tensor), axis=1)/np.linalg.norm(a, axis=1))
        ranks += (expected != ids).sum(axis=0)
        changed += int((expected != ids).any(axis=1).sum())
    worst = float(max(errors))
    return dict(graph=key, threads=count, n=len(errors), max_l2=worst,
                changed=changed, changed_by_rank=ranks.tolist(), ms=times,
                passed=changed == 0 and worst <= .02)


def calibrate(root, bundle):
    engine = Engine(bundle, 'ort')
    tok, index, files, splits = fixture(root, bundle, engine.version)
    paths = {'ort': bundle/'fp32.onnx', 'ort-cls': checked(bundle)}
    files[paths['ort-cls'].name] = digest(paths['ort-cls'])

    def inputs(key, n):
        path = root/(key+'.json')
        if digest(path) != splits[key]:
            raise ValueError('Unexpected query split')
        files[path.name] = splits[key]
        rows = json.loads(path.read_text())[:n]
        if len(rows) != n:
            raise ValueError('Wrong split length')
        feeds = [encode(tok, [q for _, q, _ in rows[i:i+16]]) for i in range(0, n, 16)]
        return feeds, reference(paths['ort'], feeds, index)

    cores = available()
    if cores < 2:
        raise ValueError('This comparison requires at least two available CPUs')
    feeds, refs = inputs('calibration', 128)
    schedule = [(key, t) for t in THREADS if t <= cores for key in paths]
    samples, aggregated = [], []
    for block in range(3):
        for key, count in schedule[::(-1 if block == 1 else 1)]:
            samples.append(dict(block=block, **run(paths[key], key, count, feeds, index, refs)))
    for key, count in schedule:
        rows = [r for r in samples if (r['graph'], r['threads']) == (key, count)]
        times = stats([ms for r in rows for ms in r['ms']])
        aggregated.append(dict(graph=key, threads=count, passed=all(r['passed'] for r in rows),
                               p50=times['p50'], p95=times['p95']))
        print(key, count, 'P50/P95', round(times['p50'], 2), round(times['p95'], 2), flush=True)
    chosen = choose(aggregated)
    feeds, refs = inputs('fresh-validation', 512)
    audits = [run(paths[key], key, t, feeds, index, refs) for t in (2, chosen) for key in paths]
    return dict(available=cores, version=engine.version, inputs=files, selected=chosen, samples=samples,
                candidates=aggregated, audits=audits, passed=all(r['passed'] for r in audits))
