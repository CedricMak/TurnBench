"""Exploratory fixed-index replay. Never promotes candidates from reused queries."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import sys
from time import perf_counter

import numpy as np
from onnxruntime.quantization import quantize_dynamic, QuantType
from tokenizers import Tokenizer

from compare import normalize
from cpu_search import eligible
from engines import Engine
from optimize import drift
from public_bench import paired, fetch
from recovery import encode
from routing import classify, dataset


def replay(session, feeds, index, repeats):
    def run(feed):
        vectors = normalize(session.run(['last_hidden_state'], feed)[0])
        return [classify(v) for v in vectors @ index.T]
    for feed in feeds:
        run(feed)
    times = []
    for _ in range(repeats):
        for feed in feeds:
            start = perf_counter()
            run(feed)
            times.append((perf_counter()-start)*1000)
    return dict(p50=float(np.median(times)), p95=float(np.percentile(times, 95)), ms=times)


def confirm(sessions, feeds, index):
    # AB/BA within each pair so neither model always runs first.
    def run(key, feed):
        vectors = normalize(sessions[key].run(['last_hidden_state'], feed)[0])
        return [classify(v) for v in vectors @ index.T]

    keys = ('original', 'candidate')
    for feed in feeds:
        for key in keys:
            run(key, feed)
    rounds = []
    for block in range(5):
        times = {k: [] for k in keys}
        for i in range(30):
            for key in (keys if (block+i) % 2 == 0 else keys[::-1]):
                start = perf_counter()
                run(key, feeds[i % len(feeds)])
                times[key].append((perf_counter()-start)*1000)
        row = {k: dict(ms=v, p50=float(np.median(v)), p95=float(np.percentile(v, 95)))
               for k, v in times.items()}
        row['passed'] = eligible(row['original'], dict(row['candidate'], ok=True))
        rounds.append(row)
    return rounds


def study(cache, report, folder, confirm_plan=None):
    source = fetch(cache, 'fp32.onnx')
    if hashlib.sha256(source.read_bytes()).hexdigest() != report['model']:
        raise ValueError('Source mismatch')
    tok = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tok.enable_padding()
    questions, labels = zip(*dataset('test'))
    docs, = [c['feed'] for t in json.loads(Path('capture.json').read_text())['cold']
             for c in t['calls'] if len(c['feed']['input_ids']) > 1]
    engine = Engine(cache, 'ort')
    original = engine.compile(str(source))
    docfeed = {k: np.asarray(v, dtype=np.int64) for k, v in docs.items()}
    index = normalize(original.run(['last_hidden_state'], docfeed)[0])
    feeds = {size: [encode(tok, list(questions[i:i+size])) for i in range(0, len(labels), size)]
             for size in (24, 8, 1)}
    refs = {size: [original.run(['last_hidden_state'], f)[0] for f in batches]
            for size, batches in feeds.items()}
    summary = dict(runtime=engine.version, source=report['model'], tolerance=report['tolerance'],
                   index_sha256=hashlib.sha256(index.tobytes()).hexdigest(), plans={})
    for key, nodes in report['choices'].items():
        if not key.startswith('mix-') or (confirm_plan and key != confirm_plan):
            continue
        path = folder/'mixed.onnx'
        quantize_dynamic(str(source), str(path), op_types_to_quantize=['MatMul'],
                         nodes_to_quantize=nodes, per_channel=True, weight_type=QuantType.QInt8,
                         extra_options={'MatMulConstBOnly': True})
        mixed = engine.compile(str(path))
        row = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), batches={}, timings=[])
        summary['plans'][key] = row
        for size, batches in feeds.items():
            old, new, checks = [], [], []
            for ref, feed in zip(refs[size], batches, strict=True):
                values = mixed.run(['last_hidden_state'], feed)[0]
                checks.append(drift(ref, values, report['tolerance']))
                for dest, x in [(old, ref), (new, values)]:
                    dest.extend(classify(v) for v in normalize(x) @ index.T)
            scores = paired(np.asarray(labels), np.asarray(old), np.asarray(new))
            row['batches'][size] = dict(scores=scores, max_l2=max(c['relative_l2'] for c in checks),
                                       ok=all(c['ok'] for c in checks) and not scores['lost'])
        row['ok'] = all(b['ok'] for b in row['batches'].values())
        if confirm_plan:
            if row['ok']:
                row['timings'] = confirm(dict(original=original, candidate=mixed), feeds[24], index)
        elif row['ok']:
            for order in [('original', 'candidate'), ('candidate', 'original')]:
                sessions = dict(original=original, candidate=mixed)
                trial = {k: replay(sessions[k], feeds[24], index, 10) for k in order}
                trial['passed'] = eligible(trial['original'], dict(trial['candidate'], ok=True))
                row['timings'].append(trial)
        row['passed'] = row['ok'] and all(t['passed'] for t in row['timings'])
        print(key, row['ok'], row['passed'], file=sys.stderr, flush=True)
        del mixed
    if not summary['plans']:
        raise ValueError('No matching mix')
    summary['mode'] = 'paired' if confirm_plan else 'screen'
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('.models'))
    parser.add_argument('--report', type=Path, default=Path('evidence/bge-channel.json'))
    parser.add_argument('--confirm', help='Run five interleaved blocks on a single named mix')
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        result = study(args.cache, json.loads(args.report.read_text()), Path(folder), args.confirm)
    print(json.dumps(result, indent=2, allow_nan=False))
