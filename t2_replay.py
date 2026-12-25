"""Calibrated selective FP32 replay. Protocol in T2_ADAPTIVE.md."""
import argparse
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import numpy as np
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

from compare import normalize
from engines import Engine
from optimize import drift
from public_bench import fetch
from t2_eval import batches, metrics, output, paired
from t2_prepare import digest


def rank(session, feed, index):
    tensor = output(session, feed)
    scores = normalize(tensor) @ index.T
    order = np.argsort(-scores, axis=1, kind='stable')[:, :10]
    return tensor, order, scores


def gaps(scores, order):
    best = np.take_along_axis(scores, order[:, :2], axis=1)
    return best[:, 0]-best[:, 1]


def fit(margins, disagreements):
    if not disagreements.any():
        return None
    return min(float(margins[disagreements].max()), float(np.percentile(margins, 20)))


def replay(fp, quant, feed, index, threshold):
    tensor, order, scores = rank(quant, feed, index)
    mask = np.zeros(len(order), dtype=bool) if threshold is None else gaps(scores, order) <= threshold
    if mask.any():
        sub = {key: values[mask] for key, values in feed.items()}
        revised, ranks, _ = rank(fp, sub, index)
        tensor[mask] = revised
        order[mask] = ranks
    return tensor, order, mask


def calibrate(fp, quant, feeds, index):
    margins, changed = [], []
    for feed in feeds:
        _, ref, _ = rank(fp, feed, index)
        _, order, scores = rank(quant, feed, index)
        margins.append(gaps(scores, order))
        changed.append(order[:, 0] != ref[:, 0])
    margins, changed = np.concatenate(margins), np.concatenate(changed)
    threshold = fit(margins, changed)
    return dict(threshold=threshold, disagreements=int(changed.sum()), n=len(changed),
                cap=float(np.percentile(margins, 20)),
                replayed=int((margins <= threshold).sum()) if threshold is not None else 0)


def summary(ms):
    return dict(ms=ms, p50=float(np.median(ms)), p95=float(np.percentile(ms, 95)))


def block(fp, quant, feeds, index, threshold, number):
    times = {'original': [], 'adaptive': []}
    names = list(times)
    for i, feed in enumerate(feeds):
        for key in (names if (number+i) % 2 == 0 else names[::-1]):
            start = perf_counter()
            if key == 'original':
                rank(fp, feed, index)
            else:
                replay(fp, quant, feed, index, threshold)
            times[key].append((perf_counter()-start)*1000)
    result = {k: summary(v) for k, v in times.items()}
    a, b = result['original'], result['adaptive']
    result['passed'] = b['p50'] < a['p50'] and b['p95'] <= .85*a['p95']
    return result


def assess(fp, quant, feeds, labels, index, threshold):
    ranks = {name: [] for name in ['original', 'int8', 'adaptive']}
    errors = {'int8': [], 'adaptive': []}
    counts = []
    ms = []
    for feed in feeds:
        original, a, _ = rank(fp, feed, index)
        start = perf_counter()
        raw, b, _ = rank(quant, feed, index)
        ms.append((perf_counter()-start)*1000)
        corrected, c, mask = replay(fp, quant, feed, index, threshold)
        counts.append(int(mask.sum()))
        for name, order in zip(ranks, (a, b, c), strict=True):
            ranks[name].append(order.copy())
        for name, tensor in [('int8', raw), ('adaptive', corrected)]:
            errors[name].append(drift(original, tensor, .02)['relative_l2'])
    orders = {k: np.concatenate(v) for k, v in ranks.items()}
    values = {k: metrics(v, labels) for k, v in orders.items()}
    base = values['original']
    result = dict(n=len(base), replayed=sum(counts), per_batch=counts, int8_timing=summary(ms))
    for key, l2 in errors.items():
        scores = paired(base, values[key])
        result[key] = dict(metrics=scores, max_l2=max(l2), relative_l2=l2,
                           changed_top1=int((orders[key][:, 0] != orders['original'][:, 0]).sum()),
                           passed=max(l2) <= .02 and scores['hit1']['lost'] == 0 and
                           all(scores[k]['change'] >= 0 for k in ('mrr10', 'recall10')))
    lost = (base[:, 2] == 1) & (values['int8'][:, 2] == 0)
    result['recovered'] = int((lost & (values['adaptive'][:, 2] == 1)).sum())
    return result


def run(root, cache, tmp):
    prior = json.loads(Path('evidence/t2-result.json').read_text())
    source = fetch(cache, 'fp32.onnx')
    tok = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    path = root/'fp32-index.npy'
    meta = json.loads((root/'index-meta.json').read_text())
    engine = Engine(cache, 'ort')
    if (meta['sha256'] != digest(path) or meta['runtime'] != engine.version
            or meta['source'] != digest(source) or meta['documents'] != prior['fixtures']['documents']):
        raise ValueError('Rebuild the FP32 index')
    index = np.load(path, allow_pickle=False)
    candidate = tmp/'int8.onnx'
    quantize_dynamic(str(source), str(candidate), op_types_to_quantize=['MatMul'],
                     per_channel=True, weight_type=QuantType.QInt8,
                     extra_options={'MatMulConstBOnly': True})
    fp, quant = [engine.compile(str(p)) for p in (source, candidate)]
    report = dict(index=meta, system=platform.platform(), candidate=digest(candidate), fixtures={})
    fixtures = dict(calibration=prior['fixtures']['calibration'],
                    **{'fresh-validation': 'efa23f7da860e18a5a3843ada46c6eb7a5e37ece190a41852ce8d6a7e85a3e79',
                       'fresh-test': '06019fe39f9bdb7ee1894f10aabdba670526168438734971069186e92bd2da37'})

    def read(key, n):
        path = root/(key+'.json')
        rows = json.loads(path.read_text())
        report['fixtures'][key] = digest(path)
        if len(rows) != n or report['fixtures'][key] != fixtures[key]:
            raise ValueError('Unexpected query split')
        return list(batches(tok, rows)), [r[2] for r in rows]
    warm, _ = read('calibration', 512)
    report['calibration'] = calibrate(fp, quant, warm, index)
    threshold = report['calibration']['threshold']
    for feed in warm:
        replay(fp, quant, feed, index, threshold)
    valid, labels = read('fresh-validation', 512)
    report['validation'] = assess(fp, quant, valid, labels, index, threshold)
    test, labels = read('fresh-test', 2048)
    report['timing'] = [block(fp, quant, test, index, threshold, i) for i in range(5)]
    report['test'] = assess(fp, quant, test, labels, index, threshold)
    passed = all(r['passed'] for r in report['timing']) and all(
        report[k]['adaptive']['passed'] for k in ('validation', 'test'))
    report['selection'] = 'adaptive' if passed else 'original'
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('local-results/t2'))
    parser.add_argument('--cache', type=Path, default=Path('.models'))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        print(json.dumps(run(args.root, args.cache, Path(folder)), indent=2, allow_nan=False))
