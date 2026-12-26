"""One quality-only audit on previously unseen T2 examples. See ONLINE_PROTOCOL.md."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import geometric_mean, median

import numpy as np

from cls_model import checked
from engines import Engine
from ordered_replay import HOLDOUT, baseline, cpu_name
from replay_core import encode, normalize, rank
from t2_eval import METRICS, metrics
from t2_holdout import SPLITS
from t2_mixed import fixture
from t2_prepare import digest, obtain, partition

LEVELS = (1, 8, 32, 64)


def select(report):
    """Freeze the worker choice using only the scaling experiment."""
    keys = ('ort', 'passive4', 'passive6', 'passive8')
    if (not report['passed'] or report['queries'] != 512 or len(report['workers']) != 16
            or report['cpu'] != cpu_name()):
        raise ValueError('Require complete, passing scaling run on this CPU')
    table = {}
    for key in keys:
        workers = sorted((w for w in report['workers'] if w['key'] == key), key=lambda w: w['block'])
        if [w['block'] for w in workers] != list(range(4)):
            raise ValueError('Missing block')
        for w in workers:
            h = w['health']
            if (h['backend'] != ('ort' if key == 'ort' else 'ort-passive')
                    or h['runtime']['threads'] != (2 if key == 'ort' else int(key[-1]))
                    or h['runtime']['spin'] != (key == 'ort') or h['dispatch'] != 'fifo'
                    or sorted(r['concurrency'] for r in w['runs']) != list(LEVELS)):
                raise ValueError('Worker mismatch')
        table[key] = []
        for c in LEVELS:
            runs = [r for w in workers for r in w['runs'] if r['concurrency'] == c]
            if any(r['failures'] or not r['passed'] or r['n'] != 128 or any(r['changed_by_prefix'])
                   or not math.isclose(r['qps']*r['seconds'], 128) for r in runs):
                raise ValueError('Fidelity or timing check failed')
            table[key].append(dict(c=c, qps=median(r['qps'] for r in runs),
                                   p95=median(r['p95'] for r in runs),
                                   blocks=[r['qps'] for r in runs]))
    scores = {k: geometric_mean(row['qps'] for row in rows) for k, rows in table.items()}
    best = max(keys[1:], key=lambda k: (scores[k], -int(k[-1])))
    beats = [sum(b > a for a, b in zip(base['blocks'], trial['blocks'], strict=True))
             for base, trial in zip(table['ort'], table[best], strict=True)]
    improved = all(b['qps'] > a['qps'] and b['p95'] <= a['p95']
                   for a, b in zip(table['ort'], table[best], strict=True))
    return dict(key=best, threads=int(best[-1]), geometric_qps=scores, wins=beats,
                across_loads=improved, levels=list(LEVELS))


def unique_suffix(tok, previous, candidates):
    seen = {tuple(tok.encode(q).ids) for _, q, _ in previous}
    kept = []
    for row in candidates:
        key = tuple(tok.encode(row[1]).ids)
        if key not in seen:
            kept.append(row)
            seen.add(key)
    return kept


def remainder(root, tok):
    import pyarrow.parquet as pq
    docs = [k for k, _ in json.loads((root/'documents.json').read_text())]
    positions = {k: i for i, k in enumerate(docs)}
    positives = defaultdict(set)
    for row in pq.read_table(obtain(root, 'labels')).to_pylist():
        if row['score'] > 0 and row['pid'] in positions:
            positives[row['qid']].add(positions[row['pid']])
    queries = {r['id']: r['text'] for r in pq.read_table(obtain(root, 'queries')).to_pylist()}
    parts = partition(queries, positives, (5632, 896, 109))
    old = [r for key in SPLITS for r in json.loads((root/(key+'.json')).read_text())]
    prior = [[[docs[i] for i in labels], q] for _, q, labels in parts['validation']]
    if (parts['calibration'] != old or digest(root/'holdout.json') != HOLDOUT
            or prior != json.loads((root/'holdout.json').read_text())):
        raise ValueError('Previous queries changed')
    return unique_suffix(tok, old+parts['validation'], parts['test'])


def audit(root, bundle, scale):
    report = json.loads(scale.read_text())
    chosen = select(report)
    print('Frozen before remainder:', chosen, flush=True)
    original = Engine(bundle, 'ort')
    tok, index, files, _ = fixture(root, bundle, original.version)
    path = checked(bundle, True)
    files[path.name] = digest(path)
    if (any(report['inputs'][k] != v for k, v in files.items())
            or any(w['health']['runtime']['version'] != original.version for w in report['workers'])):
        raise ValueError('Mismatch between scaling and audit inputs')
    rows = remainder(root, tok)
    if not rows:
        raise ValueError('No independent examples left')
    fp = original.compile(str(bundle/'fp32.onnx'))
    candidate = Engine(bundle, 'ort', threads=chosen['threads'], spin=False).compile(str(path))
    refs, outputs, errors = [], [], []
    for i in range(0, len(rows), 16):
        feed = encode(tok, [q for _, q, _ in rows[i:i+16]])
        a, ids, _ = baseline(fp, feed, index, True)
        b, selected, _ = rank(candidate, feed, index)
        refs.append(ids)
        outputs.append(selected)
        v = normalize(a).astype(np.float64)
        errors.extend(np.linalg.norm(v-normalize(b), axis=1)/np.linalg.norm(v, axis=1))
    ref, trial = np.concatenate(refs), np.concatenate(outputs)
    diff = ref != trial
    labels = [r[2] for r in rows]

    def score(ids):
        return dict(zip(METRICS, metrics(ids, labels).mean(axis=0).tolist(), strict=True))

    return dict(cpu=cpu_name(), version=original.version, inputs=files, scale_sha256=digest(scale),
                selection=chosen, prior=6528, n=len(rows), token_collisions=109-len(rows),
                sample_sha256=hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest(),
                changed_by_rank=diff.sum(axis=0).tolist(),
                changed_by_prefix=np.logical_or.accumulate(diff, axis=1).sum(axis=0).tolist(),
                max_l2=float(max(errors)), reference=score(ref), candidate=score(trial),
                passed=not diff.any() and float(max(errors)) <= .02)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--bundle', type=Path, default=Path('local-results/api'))
    p.add_argument('--scale', type=Path, default=Path('local-results/scale.json'))
    p.add_argument('--out', type=Path, default=Path('local-results/remainder.json'))
    args = p.parse_args()
    if os.getenv('OPENBLAS_NUM_THREADS') != '1' or args.out.exists() or args.out.suffix != '.json':
        p.error('Set OPENBLAS_NUM_THREADS=1 and use a new JSON output path')
    result = audit(args.root, args.bundle, args.scale)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open('x') as f:
        f.write(json.dumps(result, allow_nan=False, indent=2)+'\n')
    raise SystemExit(int(not result['passed']))
