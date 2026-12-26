"""Calibrate ordered top-k replay for a custom FP32 index, in the target container."""
import json
from time import perf_counter
import unicodedata

import numpy as np

from engines import Engine
from replay_core import encode, rank

# Locked to the BGE mix-1-13-0 candidate. Only replay thresholds use local data.
NODES = ['/encoder/layer.0/attention/output/dense/MatMul',
         '/encoder/layer.3/attention/output/dense/MatMul'] + [
    f'/encoder/layer.0/attention/self/{key}/MatMul' for key in ('query', 'key', 'value')]
SIZES = (1, 4, 8, 16, 32)


def validate_queries(data, tok):
    if not isinstance(data, dict) or set(data) != {'calibration', 'validation', 'k'}:
        raise ValueError('Expected k, calibration and validation')
    if type(data['k']) is not int or not 1 <= data['k'] <= 10:
        raise ValueError('Expected k in 1..10')
    seen, encoded = set(), set()
    for name, minimum in [('calibration', 32), ('validation', 64)]:
        rows = data[name]
        if not isinstance(rows, list) or not minimum <= len(rows) <= 4096:
            raise ValueError(f'{name} needs {minimum}–4096 distinct queries')
        for i, text in enumerate(rows):
            if not isinstance(text, str) or not text.strip() or len(text) > 1024:
                raise ValueError(f'Invalid query at {name}[{i}]')
            key = ''.join(unicodedata.normalize('NFKC', text).casefold().split())
            tokens = tuple(tok.encode(text).ids)
            if key in seen or tokens in encoded:
                raise ValueError(f'Duplicate normalized or tokenized query at {name}[{i}]')
            seen.add(key)
            encoded.add(tokens)


def boundary(scores, k):
    # Changes inside the prefix and at the cutoff both affect an ordered top-k.
    count = min(k+1, scores.shape[1])
    best = np.partition(scores, -count, axis=1)[:, -count:]
    return np.diff(np.sort(best, axis=1), axis=1).min(axis=1)


def selective(fp, mixed, feed, index, k, threshold):
    values, order, scores = rank(mixed, feed, index)
    mask = boundary(scores, k) <= threshold
    if mask.any():
        fixed, reranked, _ = rank(fp, {name: x[mask] for name, x in feed.items()}, index)
        values[mask], order[mask] = fixed, reranked
    return values, order, mask


def blocks(rows, size):
    for i in range(0, len(rows), size):
        group = rows[i:i+size]
        # Fill only the last batch. Exclude filler positions from row counts.
        yield group + rows[:size-len(group)], len(group)


def fit(fp, mixed, index, tok, rows, size, k):
    gaps, changes = [], []
    for group, n in blocks(rows, size):
        feed = encode(tok, group)
        _, ref, _ = rank(fp, feed, index)
        _, candidate, scores = rank(mixed, feed, index)
        gaps.extend(boundary(scores, k)[:n].tolist())
        changes.extend(np.any(ref[:n, :k] != candidate[:n, :k], axis=1).tolist())
    worst = max((gap for gap, flip in zip(gaps, changes) if flip), default=0.)
    return min(worst, float(np.percentile(gaps, 20))), sum(changes)


def qualifies(row):
    if not row['trials'] or len(row['trials']) != 2:
        return False
    return (row['changed'] == 0 and 0 <= row['max_l2'] <= .02 and
            all(0 < t['adaptive']['p50'] < t['fp']['p50'] and
                0 < t['adaptive']['p95'] <= .95*t['fp']['p95'] for t in row['trials']))


def evaluate(fp, mixed, index, tok, data, size):
    k = data['k']
    threshold, flips = fit(fp, mixed, index, tok, data['calibration'], size, k)
    row = dict(threshold=threshold, calibration_changed=flips, changed=0, replayed=0,
               max_l2=0., trials=[])
    validation = list(blocks(data['validation'], size))
    for group, n in validation:
        feed = encode(tok, group)
        values, ref, _ = rank(fp, feed, index)
        output, candidate, mask = selective(fp, mixed, feed, index, k, threshold)
        a, b = values[:n].astype('float64'), output[:n].astype('float64')
        delta = float(np.linalg.norm(a-b)/max(np.linalg.norm(a), 1e-12))
        if not np.isfinite(delta):
            raise ValueError('Non-finite drift')
        row['max_l2'] = max(row['max_l2'], delta)
        row['replayed'] += int(mask[:n].sum())
        row['changed'] += int(np.any(ref[:n, :k] != candidate[:n, :k], axis=1).sum())
    if row['changed'] or row['max_l2'] > .02:
        row.update(approved=False, reason='quality')
        return row
    for reverse in (0, 1):
        times = {'fp': [], 'adaptive': []}
        for i in range(20):
            group, _ = validation[i % len(validation)]
            for mode in (('fp', 'adaptive') if (i+reverse) % 2 == 0 else ('adaptive', 'fp')):
                start = perf_counter()
                feed = encode(tok, group)
                if mode == 'fp':
                    rank(fp, feed, index)
                else:
                    selective(fp, mixed, feed, index, k, threshold)
                times[mode].append((perf_counter()-start)*1000)
        row['trials'].append({key: dict(p50=float(np.median(v)), p95=float(np.percentile(v, 95)), ms=v)
                              for key, v in times.items()})
    row['approved'] = qualifies(row)
    row['reason'] = 'passed' if row['approved'] else 'latency'
    return row


def profile(stage, tok, fp, data):
    import onnx
    from onnxruntime.quantization import quantize_dynamic, QuantType
    validate_queries(data, tok)
    candidate = stage/'int8.onnx'
    quantize_dynamic(str(stage/'fp32.onnx'), str(candidate), op_types_to_quantize=['MatMul'],
                     nodes_to_quantize=NODES, per_channel=True, weight_type=QuantType.QInt8,
                     extra_options={'MatMulConstBOnly': True})
    if sum(n.op_type == 'MatMulInteger' for n in onnx.load(candidate).graph.node) != len(NODES):
        raise ValueError('Unexpected quantization coverage')
    engine = Engine(stage, 'ort')
    mixed = engine.compile(str(candidate))
    index = np.load(stage/'index.npy', allow_pickle=False)
    result = dict(version=1, runtime=engine.version, k=data['k'], plan='mix-1-13-0',
                  calibration=len(data['calibration']), validation=len(data['validation']), batches={})
    for size in SIZES:
        row = evaluate(fp, mixed, index, tok, data, size)
        result['batches'][str(size)] = row
        print('Batch', size, row['reason'], 'changed', row['changed'], 'max L2', round(row['max_l2'], 5), flush=True)
    if not any(row['approved'] for row in result['batches'].values()):
        candidate.unlink()
    (stage/'profile.json').write_text(json.dumps(result, allow_nan=False, indent=2))
