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
from online_bench import persistent, worker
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


async def matrix(directory, intel, warm, cases):
    configs = {
        'baseline': ('ort', 'fifo', 2),
        'packed': ('ort-passive', 'fifo', thread_limit()),
        'hybrid': ('ort-passive', 'hybrid', thread_limit()),
    }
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


def summary(report):
    if report['inputs']['packed'] != PACKED_SHA256:
        raise ValueError('Unexpected graph')
    rows = report['runs']
    result = []
    for clients, copies in PATTERNS:
        for cfg in ('baseline', 'packed', 'hybrid'):
            pair = [
                r for r in rows if (r['concurrency'], r['copies'], r['config']) == (clients, copies, cfg)
            ]
            if [r['block'] for r in pair] != [0, 1]:
                raise ValueError('Incomplete pair')
            for r in pair:
                m = r['metrics']
                if (
                    len(r['ms']) != 256
                    or not all(math.isfinite(t) and t > 0 for t in r['ms'])
                    or r['seconds'] <= 0
                    or not math.isclose(r['qps'] * r['seconds'], 256)
                    or stats(r['ms'])['p95'] != r['p95']
                    or stats(r['ms'])['p50'] != r['p50']
                    or not 0 < m['tokens'] <= m['slots'] <= 64 * m['rows']
                    or not 256 // copies <= m['rows'] <= 256
                    or (cfg != 'hybrid' and (m['coalesced'] or m['deferred']))
                    or r['n'] != 256
                    or not r['passed']
                    or r['failures']
                    or r['changed_by_prefix'] != [0] * 10
                    or r['metrics']['rows'] + r['metrics']['coalesced'] != r['n']
                ):
                    raise ValueError('Failed ordered comparison')
            result.append(
                [cfg, clients, copies, *[round(median(r[k] for r in pair), 2) for k in ('qps', 'p95')]]
            )
    if len(rows) != 2 * len(result):
        raise ValueError('Unexpected trial count')
    return result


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
