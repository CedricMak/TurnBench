"""Linux diagnostic for the index dot product. Requires two allowed logical CPUs."""

import argparse
import json
import os
import resource
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from threading import Barrier
from time import perf_counter, thread_time

import numpy as np

from cpu_trials import host
from t2_prepare import digest


def sample(tiles, vector, cpus, rotate, loops):
    # Both threads execute exactly the same number of 128 x 512 matrix-vector
    # products. All output buffers, slices and references are outside the timer.
    start = Barrier(2, timeout=10)
    results = [np.empty(128, dtype=np.float32) for _ in range(2)]
    reference = [np.dot(t, vector) for t in tiles]

    def run(index):
        os.sched_setaffinity(0, {cpus[index]})
        if os.sched_getaffinity(0) != {cpus[index]}:
            raise ValueError('Affinity not applied')
        output = results[index]
        order = list(range(len(tiles))) if rotate else [0] * len(tiles)
        if index:
            order.reverse()
        blocks = [tiles[j] for j in order]
        for tile in blocks:
            np.dot(tile, vector, out=output)
        tick = lambda: resource.getrusage(resource.RUSAGE_THREAD)
        start.wait()
        before = tick()
        cpu = thread_time()
        t0 = perf_counter()
        for _ in range(loops):
            for tile in blocks:
                np.dot(tile, vector, out=output)
        t1 = perf_counter()
        spent = thread_time() - cpu
        after = tick()
        if not np.array_equal(output, reference[order[-1]]):
            raise ValueError('Dot product mismatch')
        return {
            'start': t0,
            'end': t1,
            'cpu_s': spent,
            'voluntary': after.ru_nvcsw - before.ru_nvcsw,
            'preemptions': after.ru_nivcsw - before.ru_nivcsw,
        }

    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(run, range(2)))
    wall = max(r['end'] for r in records) - min(r['start'] for r in records)
    return {
        'cpus': cpus,
        'rotate': rotate,
        'wall_s': wall,
        'products': 2 * len(tiles) * loops,
        'cpu_s': sum(r['cpu_s'] for r in records),
        'preemptions': sum(r['preemptions'] for r in records),
        'voluntary': sum(r['voluntary'] for r in records),
    }


def measure(bundle):
    if os.getenv('OPENBLAS_NUM_THREADS') != '1' or not hasattr(os, 'sched_getaffinity'):
        raise ValueError('Use Linux with OPENBLAS_NUM_THREADS=1')
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        raise ValueError('Need two logical CPUs')
    src = bundle / 'index.npy'
    if json.loads((bundle / 'manifest.json').read_text())['files']['index.npy'] != digest(src):
        raise ValueError('Changed index')
    index = np.load(src, allow_pickle=False)
    if index.shape != (8192, 512) or index.dtype != np.float32 or not index.flags.c_contiguous:
        raise ValueError('Expected the T2 index')
    tiles = list(index.reshape(64, 128, 512))
    a, b = allowed[-2:]
    modes = [([a, a], False), ([a, b], False), ([a, a], True), ([a, b], True)]
    rows = []
    for i in range(8):
        order = modes[i % 4 :] + modes[: i % 4]
        for cpus, rotate in order if i < 4 else order[::-1]:
            rows.append(dict(block=i, **sample(tiles, index[0], cpus, rotate, 64)))
    return {
        'machine': host(),
        'numpy': np.__version__,
        'index': digest(src),
        'tile_bytes': tiles[0].nbytes,
        'index_bytes': index.nbytes,
        'samples': rows,
    }


def summary(data):
    rows = data['samples']
    result = []
    for layout in ('same', 'separate'):
        for rotate in (False, True):
            group = [
                r
                for r in rows
                if r['rotate'] == rotate and (len(set(r['cpus'])) == 1) == (layout == 'same')
            ]
            if [r['block'] for r in group] != list(range(8)) or any(
                r['products'] != 8192 or r['wall_s'] <= 0 or r['cpu_s'] <= 0 for r in group
            ):
                raise ValueError('Incomplete locality experiment')
            result.append(
                {
                    'placement': layout,
                    'rotate': rotate,
                    'wall_ms': round(1000 * median(r['wall_s'] for r in group), 2),
                    'cpu_parallelism': round(median(r['cpu_s'] / r['wall_s'] for r in group), 2),
                    'preemptions': median(r['preemptions'] for r in group),
                }
            )
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, default=Path('local-results/bursts/bundle'))
    p.add_argument('--out', type=Path, default=Path('local-results/locality.json'))
    args = p.parse_args()
    data = measure(args.bundle)
    print(summary(data))
    args.out.write_text(json.dumps(data, indent=2) + '\n')
