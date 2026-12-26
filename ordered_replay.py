"""Offline T2 study. No serving switch or profile is written. See CPU_PROTOCOL.md."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from tokenizers import Tokenizer

from engines import Engine
from model_assets import FILES
from optimize import drift
from replay_core import encode, normalize, output, rank, replay, stable_topk
from t2_eval import metrics
from t2_prepare import digest
from t2_replay import summary

BATCH = 16
K = 10
HOLDOUT = '361f3c1c93795e15a4d53b00949d820e39d5b548a047589c1ee291ab91994c2a'


def margins(scores, order, k=K):
    if order.shape[1] != k+1:
        raise ValueError('Need a witness beyond the requested prefix')
    values = np.take_along_axis(scores, order, axis=1)
    return values[:, :-1] - values[:, 1:]


def fit_cutoffs(reference, candidate, gaps):
    # An ordered list is identical iff its prefix sets agree at every depth.
    # Do not count an internal swap as a new boundary crossing at later depths.
    crossed = np.column_stack([
        np.any(np.sort(reference[:, :j]) != np.sort(candidate[:, :j]), axis=1)
        for j in range(1, K+1)])
    if not np.isfinite(gaps).all() or (gaps < 0).any() or gaps.shape != crossed.shape:
        raise ValueError('Invalid calibration gaps')
    return np.where(crossed, gaps, 0).max(axis=0), crossed.sum(axis=0)


def ordered(fp, quant, feed, index, cutoffs):
    k = len(cutoffs)
    if not 1 <= k <= K:
        raise ValueError('Expected 1..10 cutoffs')
    tensor, order, scores = rank(quant, feed, index, k=k+1)
    mask = (margins(scores, order, k) <= cutoffs).any(axis=1)
    ids = order[:, :k]
    if mask.any():
        sub = {key: value[mask] for key, value in feed.items()}
        tensor[mask], ids[mask], _ = rank(fp, sub, index, k=k)
    return tensor, ids, mask


def full_sort(scores):
    return np.argsort(-scores, axis=1, kind='stable')[:, :K]


def baseline(fp, feed, index, full):
    if not full:
        return rank(fp, feed, index)
    tensor = output(fp, feed)
    scores = normalize(tensor) @ index.T
    return tensor, full_sort(scores), scores


def measure(paths, i):
    keys = list(paths)
    start = i % len(keys)
    results, times = {}, {}
    for key in keys[start:]+keys[:start]:
        t = perf_counter_ns()
        result = paths[key]()
        times[key] = (perf_counter_ns()-t)/1e6
        results[key] = result
    return results, times


def describe(ref, ids, labels):
    delta = ref != ids
    mrr, recall, hit = metrics(ids, labels).mean(axis=0)
    return dict(changed_by_prefix=np.logical_or.accumulate(delta, axis=1).sum(axis=0).tolist(),
                changed_by_rank=delta.sum(axis=0).tolist(), mrr10=float(mrr),
                recall10=float(recall), hit1=float(hit))


def evaluate(fp, quant, index, groups, labels, threshold, cutoffs, timed):
    keys = ('full', 'fp', 'legacy', 'ordered')
    names = keys if timed else keys[1:]
    orders = {k: [] for k in names}
    errors = {k: [] for k in names}
    counts = {'legacy': [], 'ordered': []}
    timings = {k: [] for k in names}
    kernel = {'full': [], 'partial': []}
    for i, feed in enumerate(groups):
        calls = dict(full=lambda: baseline(fp, feed, index, True),
                     fp=lambda: baseline(fp, feed, index, False),
                     legacy=lambda: replay(fp, quant, feed, index, threshold),
                     ordered=lambda: ordered(fp, quant, feed, index, cutoffs))
        if timed:
            results, times = measure(calls, i)
            for key in keys:
                timings[key].append(times[key])
            scores = results['full'][2]
            selected, ms = measure(dict(full=lambda: full_sort(scores),
                                        partial=lambda: stable_topk(scores)), i)
            if not np.array_equal(selected['full'], selected['partial']):
                raise ValueError('Selection mismatch')
            for key in kernel:
                kernel[key].append(ms[key])
        else:
            results = {k: calls[k]() for k in names}
        ref, expected, _ = results['full' if timed else 'fp']
        for key, (values, ids, aux) in results.items():
            if key == 'fp' and not np.array_equal(expected, ids):
                raise ValueError('FP32 ordering changed')
            orders[key].append(ids.copy())
            errors[key].append(drift(ref, values, .02)['relative_l2'])
            if key in counts:
                counts[key].append(int(aux.sum()))
    arrays = {k: np.concatenate(v) for k, v in orders.items()}
    report = dict(queries=len(labels), failed_batches=0, paths={})
    if timed:
        report['selection_ms'] = {k: summary(v) for k, v in kernel.items()}
    for key, ids in arrays.items():
        row = describe(arrays['fp'], ids, labels)
        row.update(max_l2=max(errors[key]), relative_l2=errors[key])
        if key in counts:
            row.update(replayed=sum(counts[key]), per_batch=counts[key],
                       replay_fraction=sum(counts[key])/len(labels))
        if timed:
            row['timing_ms'] = summary(timings[key])
        report['paths'][key] = row
    return report


def quality_ok(row):
    # Exact equality also implies equal MRR, recall and first hits for fixed labels.
    return row['changed_by_prefix'][-1] == 0 and 0 <= row['max_l2'] <= .02


def paired_difference(blocks):
    differences = np.asarray([np.subtract(b['full']['ms'], b['partial']['ms'])
                              for b in blocks]).mean(axis=0)
    rng = np.random.default_rng(2026)
    draws = rng.choice(differences, size=(2000, len(differences)))
    return dict(batch_groups=len(differences), median_ms=float(np.median(differences)),
                ci95_ms=np.percentile(np.median(draws, axis=1), [2.5, 97.5]).tolist())


def confirm(fp, index, feeds):
    def pair(feed, i):
        paths = dict(full=lambda: baseline(fp, feed, index, True),
                     partial=lambda: baseline(fp, feed, index, False))
        result, times = measure(paths, i)
        for field in (1, 2):
            if not np.array_equal(result['full'][field], result['partial'][field]):
                raise ValueError('FP32 scores or ordered IDs changed')
        return times

    pair(feeds[0], 0)
    blocks = []
    for cycle in range(4):
        rows = [pair(feed, i+cycle) for i, feed in enumerate(feeds)]
        block = {k: summary([row[k] for row in rows]) for k in ('full', 'partial')}
        blocks.append(block)
        print('Block', cycle+1, [(k, v['p50'], v['p95']) for k, v in block.items()], flush=True)
    return dict(blocks=blocks, difference=paired_difference(blocks), changed=0,
                queries=sum(len(feed['input_ids']) for feed in feeds))


def run(root, bundle, fp_only=False):
    prior = json.loads(Path('evidence/t2-replay.json').read_text())
    meta = json.loads((root/'index-meta.json').read_text())
    engine = Engine(bundle, 'ort')
    if (meta['runtime'] != engine.version or meta['source'] != prior['index']['source']
            or meta['documents'] != prior['index']['documents']):
        raise ValueError('Unexpected index provenance')
    files = {bundle/'fp32.onnx': meta['source'], bundle/'int8.onnx': prior['candidate'],
             bundle/'index.npy': meta['sha256'], bundle/'tokenizer.json': FILES['tokenizer.json'][1],
             root/'documents.json': meta['documents'], root/'holdout.json': HOLDOUT,
             root/'calibration.json': prior['fixtures']['calibration'],
             root/'fresh-validation.json': prior['fixtures']['fresh-validation']}
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f'Unexpected input: {path.name}')
    index = np.load(bundle/'index.npy', allow_pickle=False)
    if index.shape != (8192, 512) or index.dtype != np.float32 or not np.isfinite(index).all():
        raise ValueError('Invalid FP32 index')
    tok = Tokenizer.from_file(str(bundle/'tokenizer.json'))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    fp = engine.compile(str(bundle/'fp32.onnx'))
    threshold = prior['calibration']['threshold']
    report = dict(cpu=cpu_name(), system=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, ort=engine.version, batch=BATCH, threads=2, k=K,
                  inputs={p.name: value for p, value in files.items()}, legacy_threshold=threshold)

    def groups(rows):
        if len(rows) % BATCH:
            raise ValueError('Incomplete batch')
        return [encode(tok, [r[1] for r in rows[i:i+BATCH]]) for i in range(0, len(rows), BATCH)]

    if fp_only:
        rows = json.loads((root/'holdout.json').read_text())
        return dict(**report, confirmation=confirm(fp, index, groups(rows)))

    quant = engine.compile(str(bundle/'int8.onnx'))
    calibration = json.loads((root/'calibration.json').read_text())
    refs, candidates, gaps = [], [], []
    for feed in groups(calibration):
        refs.append(rank(fp, feed, index)[1])
        _, ids, scores = rank(quant, feed, index, k=K+1)
        candidates.append(ids[:, :K])
        gaps.append(margins(scores, ids))
    cutoffs, crossed = fit_cutoffs(*map(np.concatenate, (refs, candidates, gaps)))
    report['calibration'] = dict(n=len(calibration), cutoffs=cutoffs.tolist(), crossed=crossed.tolist())
    print('Calibration complete', flush=True)
    valid = json.loads((root/'fresh-validation.json').read_text())
    validation = evaluate(fp, quant, index, groups(valid), [r[2] for r in valid],
                          threshold, cutoffs, False)
    report['validation'] = validation
    print('Validation complete', flush=True)
    positions = {doc: i for i, (doc, _) in enumerate(json.loads((root/'documents.json').read_text()))}
    rows = json.loads((root/'holdout.json').read_text())
    labels = [[positions[x] for x in ids] for ids, _ in rows]
    report['regression'] = evaluate(fp, quant, index, groups(rows), labels, threshold, cutoffs, True)
    paths = report['regression']['paths']
    for key in ('legacy', 'ordered'):
        a, b = paths['fp']['timing_ms'], paths[key]['timing_ms']
        paths[key]['validation_pass'] = quality_ok(validation['paths'][key])
        paths[key]['latency_pass'] = b['p50'] < a['p50'] and b['p95'] <= .95*a['p95']
        paths[key]['screen_pass'] = (paths[key]['validation_pass'] and quality_ok(paths[key])
                                     and paths[key]['replay_fraction'] < 1
                                     and paths[key]['latency_pass'])
    return report


def cpu_name():
    if Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.partition(':')[2].strip()
    return platform.processor() or platform.machine()


if __name__ == '__main__':
    import os
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--bundle', type=Path, default=Path('local-results/api'))
    p.add_argument('--fp-only', action='store_true', help='Four paired FP32 confirmation blocks')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    if os.getenv('OPENBLAS_NUM_THREADS') != '1':
        p.error('Set OPENBLAS_NUM_THREADS=1 before starting Python')
    if args.out is None:
        args.out = Path('local-results')/('confirmation.json' if args.fp_only else 'ordered.json')
    report = run(args.root, args.bundle, args.fp_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    if args.fp_only:
        print(report['confirmation']['difference'])
        raise SystemExit(0)
    for key, row in report['regression']['paths'].items():
        print(key, row['changed_by_prefix'][-1], 'changed, P95 ms', row['timing_ms']['p95'])
