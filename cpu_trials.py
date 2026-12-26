"""Paired T2 trials and a bounded recovery soak. No live service is modified."""

import argparse
import asyncio
import json
import math
import os
import platform
from pathlib import Path
from statistics import median
from time import monotonic

import httpx
import psutil
import uvicorn

from batch_bench import stats
from burst_bench import reference
from cls_model import PACKED_SHA256
from fast_demo import thread_limit
from online_bench import LIMIT, persistent, worker
from ordered_replay import cpu_name


def host():
    cpu = cpu_name()
    if platform.system() == 'Darwin':
        import subprocess

        cpu = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
    return {
        'cpu': cpu,
        'platform': platform.platform(),
        'python': platform.python_version(),
        'httpx': httpx.__version__,
        'uvicorn': uvicorn.__version__,
        'psutil': psutil.__version__,
        'logical': os.cpu_count(),
        'thread_budget': thread_limit(),
    }


def snapshot(proc):
    """Linux status is per task, not process-wide. Match surviving TIDs."""
    rows = {}
    root = Path(f'/proc/{proc.pid}/task')
    if root.is_dir():
        for task in root.iterdir():
            try:
                fields = dict(
                    line.split(':', 1)
                    for line in (task / 'status').read_text().splitlines()
                    if ':' in line
                )
                rows[task.name] = [
                    int(fields[k]) for k in ('voluntary_ctxt_switches', 'nonvoluntary_ctxt_switches')
                ]
                if (task / 'schedstat').is_file():
                    rows[task.name].extend(map(int, (task / 'schedstat').read_text().split()[:2]))
            except (OSError, KeyError, ValueError):
                continue
    return rows


def switches(before, after):
    pairs = [(before[t], after[t]) for t in before.keys() & after.keys()]
    if not pairs:
        return None
    counts = [sum(b[i] - a[i] for a, b in pairs) for i in range(2)]
    result = {'matched': len(pairs), 'voluntary': counts[0], 'involuntary': counts[1]}
    if all(len(a) == len(b) == 4 for a, b in pairs):
        run, wait = [sum(b[i] - a[i] for a, b in pairs) for i in (2, 3)]
        if run > 0:
            result.update(run_ms=run / 1e6, runnable_wait_ms=wait / 1e6)
    return result


async def trial(http, proc, cases, clients, warm):
    first = snapshot(proc)
    row = await persistent(http, proc, cases, clients, warm)
    row['task_window'] = switches(first, snapshot(proc))
    return row


async def exercise(http, expected):
    """Send an invalid input and an intentionally infeasible deadline, then a canary."""
    invalid = await http.post('/search', json={'query': ' '})
    late = await http.post('/batch', json={'queries': [expected[0]] * 16, 'timeout_ms': 1})
    canary = await http.post('/search', json={'query': expected[0], 'k': 10})
    if (
        invalid.status_code != 422
        or late.status_code != 504
        or canary.status_code != 200
        or canary.json()['ids'] != expected[1]
    ):
        raise ValueError('Recovery check failed')
    return [invalid.status_code, late.status_code, canary.status_code]


async def soak(directory, seconds, warm, cases):
    rows = []
    async with worker(directory / 'bundle', 'ort-passive', 'hybrid', min(4, thread_limit()), False) as (
        http,
        proc,
        info,
    ):
        started = monotonic()
        while monotonic() - started < seconds:
            i = len(rows)
            clients = (8, 32, 64, 32)[i % 4]
            group = cases if i % 2 == 0 else [case for case in cases[:128] for _ in range(4)]
            if i % 10 == 0:
                check = await exercise(http, cases[i % len(cases)])
            else:
                check = None
            r = await trial(http, proc, group, clients, warm)
            if not r['passed'] or r['failures']:
                raise ValueError('Unexpected failure or ordered top-ten change')
            if proc.memory_info().rss > 1024**3:
                raise MemoryError('Worker exceeded the 1 GiB stop limit')
            rows.append(
                dict(
                    elapsed=monotonic() - started,
                    check=check,
                    threads=proc.num_threads(),
                    fds=proc.num_fds(),
                    **{
                        k: r[k]
                        for k in (
                            'concurrency',
                            'n',
                            'qps',
                            'p95',
                            'end_rss',
                            'sampled_peak_rss',
                            'changed_by_prefix',
                            'failures',
                            'task_window',
                        )
                    },
                )
            )
            if i % 10 == 0:
                print('soak', i + 1, round(rows[-1]['elapsed'], 2), r['end_rss'], flush=True)
    return {
        'worker': info,
        'requested_seconds': seconds,
        'elapsed': rows[-1]['elapsed'],
        'requests': sum(r['n'] for r in rows),
        'recoveries': sum(bool(r['check']) for r in rows),
        'windows': rows,
    }


# Keep the original model, a graph/thread control, and the adaptive queue separate.
PATTERNS = ((1, 1), (8, 1), (32, 1), (64, 1), (32, 4))


def _matrix_configs(threads):
    if type(threads) is not int or not 1 <= threads <= 8:
        raise ValueError('Unexpected matrix thread budget')
    return {
        'baseline': ('ort', 'fifo', 2),
        'packed': ('ort-passive', 'fifo', threads),
        'hybrid': ('ort-passive', 'hybrid', threads),
    }


async def matrix(directory, intel, warm, cases):
    configs = _matrix_configs(thread_limit())
    runs = []
    for block in range(2):
        pool = cases[block * 256 : block * 256 + 256]
        for key in list(configs) if block == 0 else list(configs)[::-1]:
            async with worker(directory / 'bundle', *configs[key], intel) as (http, proc, _info):
                for clients, copies in PATTERNS if block == 0 else PATTERNS[::-1]:
                    workload = [c for c in pool[: 256 // copies] for _ in range(copies)]
                    r = await trial(http, proc, workload, clients, warm)
                    print(
                        'trial',
                        key,
                        block,
                        clients,
                        copies,
                        round(r['qps'], 2),
                        round(r['p95'], 2),
                        r['passed'],
                        flush=True,
                    )
                    runs.append(dict(config=key, block=block, copies=copies, **r))
    return {'configs': configs, 'runs': runs}


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_trial(row, *, requests, clients, distinct, cls_only, hybrid):
    """Cross-check client timings against the single-consumer worker's counters."""
    elapsed, samples = row['seconds'], row['ms']
    if (
        not _positive(elapsed)
        or not _positive(row['cpu_seconds'])
        or len(samples) != requests
        or not all(_positive(v) for v in samples)
    ):
        raise ValueError('Invalid timing sample')
    # Each sender has at most one outstanding request. The reported QPS
    # cannot imply more simultaneous requests than the configured clients.
    total_ms = math.fsum(samples)
    if max(samples) > 1000 * elapsed or total_ms > 1000 * elapsed * clients + 1e-6:
        raise ValueError('Impossible timing for the recorded concurrency')

    m = row['metrics']
    for key in ('rows', 'coalesced', 'deferred', 'tokens', 'slots', 'batches', 'bytes'):
        value = m[key]
        if type(value) not in (int, float) or not float(value).is_integer() or value < 0:
            raise ValueError(f'Invalid worker counter: {key}')
    # Queue waits are summed over logical requests, while the service clock
    # counts each native batch only once. Both fit within client latency.
    if (
        not 0 <= m['wait_s']
        or not 0 <= m['inference_s'] <= elapsed + 1e-9
        or 1000 * (m['wait_s'] + m['inference_s']) > total_ms + 1e-6
    ):
        raise ValueError('Inconsistent server timing counters')
    physical, batches = m['rows'], m['batches']
    if (
        not distinct <= physical <= requests
        or physical + m['coalesced'] != requests
        or not 0 < batches <= physical
        or requests > min(clients, LIMIT) * batches
        or m['deferred'] > requests
        or (m['deferred'] and clients <= LIMIT)
        or (m['coalesced'] and clients == 1)
        or (not hybrid and (m['coalesced'] or m['deferred']))
    ):
        raise ValueError('Inconsistent dispatch counters')
    # FP32 BGE returns 512 floats per token, or one vector per physical
    # input row on a CLS-only path, even if several clients share it.
    if not physical <= m['tokens'] <= m['slots'] <= 64 * physical or m['bytes'] != 2048 * (
        physical if cls_only else m['slots']
    ):
        raise ValueError('Inconsistent input or output shape')
    return stats(samples)


def _summary(report):
    if report['inputs']['packed'] != PACKED_SHA256:
        raise ValueError('Unexpected graph')
    configs = _matrix_configs(report['thread_budget'])
    # JSON round-tripping converts the live configuration tuples to lists.
    if {k: tuple(v) for k, v in report['configs'].items()} != configs:
        raise ValueError('Unexpected matrix configuration')
    # Enforce the two counterbalanced blocks, including the workload order.
    forward = [(name, clients, copies) for name in configs for clients, copies in PATTERNS]
    expected = [(0, *trial) for trial in forward] + [(1, *trial) for trial in reversed(forward)]
    results, quality = {}, {}
    for row, key in zip(report['runs'], expected, strict=True):
        block, cfg, clients, copies = key
        if (row['block'], row['config'], row['concurrency'], row['copies']) != key:
            raise ValueError('Missing or out-of-order matrix trial')
        samples = validate_trial(
            row,
            requests=256,
            clients=clients,
            distinct=256 // copies,
            cls_only=cfg != 'baseline',
            hybrid=cfg == 'hybrid',
        )
        if (
            row['n'] != 256
            or not _positive(row['end_rss'])
            or not row['end_rss'] <= row['sampled_peak_rss']
            or row['passed'] is not True
            or row['failures'] != []
            or row['changed_by_prefix'] != [0] * 10
            or row['changed_by_rank'] != [0] * 10
            or row['qps'] != 256 / row['seconds']
            or samples['p95'] != row['p95']
            or samples['p50'] != row['p50']
        ):
            raise ValueError('Failed ordered comparison')
        counts = row['rows_per_batch_size']
        if sum(counts.values()) != 256 or any(
            not 1 <= int(size) <= min(clients, LIMIT) or type(count) is not int or count < 1
            for size, count in counts.items()
        ):
            raise ValueError('Invalid batch histogram')
        # A block reuses the exact same labeled queries across client counts
        # and configurations. Equal ordered rankings must have equal scores.
        scores = (row['mrr10'], row['recall10'])
        if (
            not all(0 <= score <= 1 for score in scores)
            or quality.setdefault((block, copies), scores) != scores
        ):
            raise ValueError('Inconsistent retrieval quality for the same queries')
        results[key] = row
    summary_rows = []
    for clients, copies in PATTERNS:
        for cfg in configs:
            pair = [results[block, cfg, clients, copies] for block in (0, 1)]
            summary_rows.append(
                [cfg, clients, copies, *[round(median(r[k] for r in pair), 2) for k in ('qps', 'p95')]]
            )
    return summary_rows


def summary(report):
    """Validate both blocks before exposing any aggregate to the UI."""
    try:
        return _summary(report)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Malformed matrix report: {exc}') from exc


async def main(args):
    if os.getenv('OPENBLAS_NUM_THREADS') != '1' or os.getenv('TOKENIZERS_PARALLELISM') != 'false':
        raise ValueError('Set OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false')
    report = host()
    print(report, flush=True)
    if args.intel and 'intel' not in report['cpu'].lower():
        raise ValueError('Expected an Intel CPU')
    meta, warm, cases = reference(args.directory)
    report['inputs'] = meta
    import onnxruntime as ort

    report['ort'] = ort.__version__
    if args.soak:
        report.update(await soak(args.directory, args.soak, warm, cases))
    else:
        report.update(await matrix(args.directory, args.intel, warm, cases))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, allow_nan=False, separators=(',', ':')) + '\n')
    if not args.soak:
        print('RESULT', json.dumps(summary(report)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=Path('local-results/bursts'))
    parser.add_argument('--soak', type=int, default=0)
    parser.add_argument('--intel', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.soak <= 3600:
        parser.error('Use 0..3600 seconds')
    asyncio.run(main(args))
