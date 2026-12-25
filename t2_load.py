"""Open-loop CPU retrieval with a FIFO producer and one inference consumer."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import platform
from queue import Queue, Empty
import subprocess
import sys
import tempfile
from threading import Thread
from time import perf_counter, sleep

import numpy as np
import psutil
from tokenizers import Tokenizer

from engines import Engine
from experiment import peak
from public_bench import fetch, paired
from recovery import encode
from t2_prepare import digest
from t2_replay import rank, replay

MODES = ['fp-fixed', 'adaptive-fixed', 'fp-ready', 'adaptive-ready']
RATES = [100, 300, 0]
BATCH = 32
COUNT = 320


def take(queue, remaining, fixed):
    batch = [queue.get()]
    while len(batch) < min(remaining, BATCH):
        try:
            batch.append(queue.get(block=fixed))
        except Empty:
            break
    return batch


class ArrivalPolicy:
    """Use only observed arrivals up through the current batch."""
    def __init__(self):
        self.recent = deque(maxlen=9)

    def choose(self, times):
        self.recent.extend(times)
        if len(self.recent) < 2:
            return False
        return self.recent[-1]-self.recent[0] <= .005*(len(self.recent)-1)


def schedule(count, rate):
    if rate != -1:
        return [i/rate if rate else 0. for i in range(count)]
    if count % 4:
        raise ValueError('Four equal segments required')
    times, t = [], 0.
    for r in (100, 300, 100, 0):
        for _ in range(count//4):
            times.append(t)
            t += 1/r if r else 0
    return times


def process(rows, rate, fixed, infer, policy=None):
    queue = Queue()
    count = len(rows)
    sizes, waits, latencies, hits, ids = [], [], [], [], []
    rechecked = 0
    adaptive_rows = 0
    offsets = schedule(count, rate)
    start = perf_counter()

    def submit():
        for i in range(count):
            due = start + offsets[i]
            delay = due-perf_counter()
            if delay > 0:
                sleep(delay)
            queue.put((i, due, perf_counter()))

    producer = Thread(target=submit, daemon=True)
    producer.start()
    while len(ids) < count:
        items = take(queue, count-len(ids), fixed)
        begin = perf_counter()
        texts = [rows[i][1] for i, _, _ in items]
        if policy is None:
            order, checked = infer(texts)
        else:
            adaptive = policy.choose([arrival for _, _, arrival in items])
            adaptive_rows += len(items) if adaptive else 0
            order, checked = infer(texts, adaptive)
        done = perf_counter()
        if len(order) != len(items):
            raise ValueError('Missing retrieval result')
        sizes.append(len(items))
        rechecked += checked
        for (i, due, _), doc in zip(items, order, strict=True):
            ids.append(int(doc))
            hits.append(int(doc in rows[i][2]))
            waits.append((begin-due)*1000)
            latencies.append((done-due)*1000)
    producer.join()
    extra = {} if policy is None else dict(adaptive_rows=adaptive_rows)
    if rate == -1:
        extra['segments'] = [float(np.percentile(v, 95)) for v in np.split(np.asarray(latencies), 4)]
    return dict(**extra, qps=count/(done-start), batch_hist=dict(Counter(sizes)),
                replayed=rechecked, top=ids, hits=hits,
                p50_ms=float(np.median(latencies)), p95_ms=float(np.percentile(latencies, 95)),
                queue_p95_ms=float(np.percentile(waits, 95)), max_ms=max(latencies))


def fixtures(root):
    ref = json.loads(Path('evidence/t2-replay.json').read_text())
    for name in ('fresh-test', 'calibration'):
        if digest(root/(name+'.json')) != ref['fixtures'][name]:
            raise ValueError('Query split mismatch')
    meta = json.loads((root/'index-meta.json').read_text())
    if (meta['source'] != ref['index']['source'] or meta['documents'] != ref['index']['documents']
            or meta['sha256'] != digest(root/'fp32-index.npy')):
        raise ValueError('Index mismatch')
    return ref, meta


def sample(root, rep, followup=False):
    rows = json.loads((root/'fresh-test.json').read_text())
    order = np.random.default_rng(2026).permutation(len(rows))
    if followup:
        return [rows[i] for i in order[4*COUNT:]]
    return [rows[i] for i in order[rep*COUNT:(rep+1)*COUNT]]


def worker(args):
    ref = json.loads(Path('evidence/t2-replay.json').read_text())
    threshold = ref['calibration']['threshold']
    tok = Tokenizer.from_file(str(args.cache/'tokenizer.json'))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    engine = Engine(args.cache, 'ort')
    index = np.load(args.root/'fp32-index.npy', allow_pickle=False)
    fp = engine.compile(str(args.cache/'fp32.onnx'))
    quant = engine.compile(str(args.candidate)) if not args.worker.startswith('fp-') else None

    def infer(texts, adaptive=True):
        feed = encode(tok, texts)
        if quant is None or not adaptive:
            _, order, _ = rank(fp, feed, index)
            return order[:, 0], 0
        _, order, mask = replay(fp, quant, feed, index, threshold)
        return order[:, 0], int(mask.sum())

    warm = json.loads((args.root/'calibration.json').read_text())
    for size in [1, 8, 32, 32]:
        infer([r[1] for r in warm[:size]])
    rows = sample(args.root, args.rep, args.followup)
    policy = ArrivalPolicy() if args.worker == 'switch-ready' else None
    proc = psutil.Process()
    resident = proc.memory_info().rss/1024**2
    result = process(rows, args.rate, args.worker.endswith('fixed'), infer, policy)
    result.update(peak_mib=peak(), warm_mib=resident, version=engine.version)
    return result


def compare_runs(runs):
    reference = 'fp-fixed' if 'fp-fixed' in runs else 'fp-ready'
    ref_top = runs[reference]['top']
    ref_hits = np.asarray(runs[reference]['hits'])
    for row in runs.values():
        if len(row['top']) != len(ref_top):
            raise ValueError('Different query counts')
        row['changed'] = sum(a != b for a, b in zip(row.pop('top'), ref_top, strict=True))
        row['quality'] = paired(np.ones(len(ref_hits), dtype=int), ref_hits, np.asarray(row.pop('hits')))


def benchmark(args, tmp):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    ref, meta = fixtures(args.root)
    args.cache.mkdir(exist_ok=True, parents=True)
    fetch(args.cache, 'tokenizer.json')
    source = fetch(args.cache, 'fp32.onnx')
    candidate = tmp/'candidate.onnx'
    quantize_dynamic(str(source), str(candidate), op_types_to_quantize=['MatMul'], per_channel=True,
                     weight_type=QuantType.QInt8, extra_options={'MatMulConstBOnly': True})
    if digest(candidate) != ref['candidate']:
        raise ValueError('Rebuilt model mismatch')
    result = dict(system=platform.platform(), index=meta, candidate=digest(candidate),
                  threshold=ref['calibration']['threshold'], count=COUNT, seed=2026, runs=[])
    modes, rates = MODES, RATES
    if args.followup:
        modes, rates = ['fp-ready', 'adaptive-ready', 'switch-ready'], [150, 250, -1]
        result.update(count=2048-4*COUNT, followup=True)
    for rep in range(len(modes)):
        for rate in rates:
            runs = {}
            for mode in modes[rep:]+modes[:rep]:
                cmd = [sys.executable, __file__, '--root', str(args.root), '--cache', str(args.cache),
                       '--worker', mode, '--rep', str(rep), '--candidate', str(candidate), '--rate', str(rate)]
                if args.followup:
                    cmd.append('--followup')
                runs[mode] = json.loads(subprocess.check_output(cmd, timeout=180))
            compare_runs(runs)
            result['runs'].append(dict(rep=rep, rate=rate, modes=runs))
            print('Round', rep+1, 'rate', rate, file=sys.stderr, flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--cache', type=Path, default=Path('.models'))
    p.add_argument('--worker', choices=MODES+['switch-ready'])
    p.add_argument('--followup', action='store_true')
    p.add_argument('--candidate', type=Path)
    p.add_argument('--rep', type=int, default=0)
    p.add_argument('--rate', type=int, choices=RATES+[150, 250, -1])
    args = p.parse_args()
    if args.worker:
        report = worker(args)
    else:
        with tempfile.TemporaryDirectory() as folder:
            report = benchmark(args, Path(folder))
    print(json.dumps(report, indent=2, allow_nan=False))
