"""Measure concurrent repeats and all-distinct controls. See BURSTS.md."""
import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import platform
from statistics import median

import httpx
import uvicorn

from batch_bench import stats
from bulk_search import load_bundle
from burst_fixture import BLOCKS, DOCUMENTS, ROWS, WARM, fingerprint
from cls_model import PACKED_SHA256, checked
from engines import Engine
from online_bench import LIMIT, persistent, validate_health, worker
from ordered_replay import cpu_name, full_sort
from replay_core import encode, normalize, output
from t2_prepare import digest
from thread_study import available

PATTERNS = ((1,1), (32,1), (32,2), (32,8))
POLICIES = ('fifo', 'coalesce')
THREADS = 8


def reference(directory):
    bundle = directory/'bundle'
    data = json.loads((directory/'fixture.json').read_text(encoding='utf8'))
    meta, rows = data['meta'], data['rows']
    if (meta['queries'] != fingerprint(rows) or len(rows) != WARM+BLOCKS*ROWS
            or meta['manifest'] != digest(bundle/'manifest.json')):
        raise ValueError('Unexpected burst fixture')
    tok, index, ids = load_bundle(bundle)
    if len(ids) != DOCUMENTS or len({tuple(tok.encode(q).ids) for _,q,_ in rows}) != len(rows):
        raise ValueError('Invalid index size or query collision')
    meta['packed'] = digest(checked(bundle, True))
    tok.enable_padding()
    ref = Engine(bundle, 'ort').compile(str(bundle/'fp32.onnx'))
    cases = []
    for i in range(WARM, len(rows), LIMIT):
        group = rows[i:i+LIMIT]
        vectors = normalize(output(ref, encode(tok, [q for _,q,_ in group])))
        for (_, q, labels), order in zip(group, full_sort(vectors @ index.T), strict=True):
            if not labels or any(not 0 <= j < len(ids) for j in labels):
                raise ValueError('Invalid labels')
            cases.append((q, [ids[j] for j in order], {ids[j] for j in labels}))
    return meta, [q for _,q,_ in rows[:WARM]], cases


async def study(directory):
    if os.environ.get('OPENBLAS_NUM_THREADS') != '1' or available() < THREADS:
        raise ValueError('Use one OpenBLAS thread and at least eight available CPUs')
    meta, warm, cases = reference(directory)
    report = dict(inputs=meta, cpu=cpu_name(), available=available(), python=platform.python_version(),
                  httpx=httpx.__version__, uvicorn=uvicorn.__version__, workers=[])
    for block in range(BLOCKS):
        group = cases[block*ROWS:(block+1)*ROWS]
        for policy in (POLICIES if block % 2 == 0 else POLICIES[::-1]):
            async with worker(directory/'bundle', 'ort-passive', policy, THREADS, False) as (http, proc, info):
                info.update(block=block, policy=policy, runs=[])
                for concurrency, copies in PATTERNS[block:] + PATTERNS[:block]:
                    workload = [case for case in group for _ in range(copies)]
                    result = await persistent(http, proc, workload, concurrency, warm)
                    result['copies'] = copies
                    info['runs'].append(result)
                    print(block, policy, concurrency, copies, result['passed'], flush=True)
                report['workers'].append(info)
    return report


def summarize(report):
    """Recheck raw counters and quality before reporting paired results."""
    if report['inputs']['packed'] != PACKED_SHA256 or report['available'] < THREADS:
        raise ValueError('Unexpected graph or CPU budget')
    runs = {}
    quality = {}
    expected = [(i,p) for i in range(BLOCKS) for p in (POLICIES if i%2 == 0 else POLICIES[::-1])]
    if [(w['block'],w['policy']) for w in report['workers']] != expected:
        raise ValueError('Missing or misordered workers')
    for w in report['workers']:
        block, policy = w['block'], w['policy']
        validate_health(w['health'], 'ort-passive', policy, THREADS, False)
        for r, pattern in zip(w['runs'], PATTERNS[block:] + PATTERNS[:block], strict=True):
            concurrency, copies = pattern
            metrics, n = r['metrics'], ROWS*copies
            computed, shared = metrics['rows'], metrics['coalesced']
            samples = stats(r['ms'])
            scores = (r['mrr10'], r['recall10'])
            prior = quality.setdefault(block, scores)
            if (not all(0 <= x <= 1 and math.isclose(x,y,abs_tol=1e-12)
                        for x,y in zip(scores,prior,strict=True))
                    or r['concurrency'] != concurrency or r['copies'] != copies or r['n'] != n
                    or not r['passed'] or r['failures'] or r['changed_by_prefix'] != [0]*10
                    or r['changed_by_rank'] != [0]*10 or sum(r['rows_per_batch_size'].values()) != n
                    or not 0 < metrics['tokens'] <= metrics['slots'] <= 64*computed
                    or not 0 < metrics['batches'] <= computed <= LIMIT*metrics['batches']
                    or not float(computed).is_integer()
                    or not ROWS <= computed <= n or computed + shared != n
                    or (policy == 'fifo' and shared) or metrics['bytes'] != 2048*computed
                    or len(r['ms']) != n or not all(math.isfinite(ms) and ms > 0 for ms in r['ms'])
                    or not math.isclose(r['seconds']*r['qps'], n) or r['seconds'] <= 0
                    or r['p50'] != samples['p50'] or r['p95'] != samples['p95']):
                raise ValueError('Invalid burst trial')
            runs[policy,block,pattern] = r
    result = []
    for pattern in PATTERNS:
        pair = [[runs[p,b,pattern] for b in range(BLOCKS)] for p in POLICIES]
        result.append(dict(clients=pattern[0], copies=pattern[1],
                           qps=[median(r['qps'] for r in arm) for arm in pair],
                           p95=[median(r['p95'] for r in arm) for arm in pair],
                           wins=sum(b['qps'] > a['qps'] for a,b in zip(*pair, strict=True)),
                           avoided=int(sum(r['metrics']['coalesced'] for r in pair[1])),
                           requests_per_arm=BLOCKS*ROWS*pattern[1]))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, default=Path('local-results/bursts'))
    parser.add_argument('--out', type=Path, default=Path('local-results/bursts.json'))
    parser.add_argument('--read', type=Path, help='Verify a recorded run without loading models')
    args = parser.parse_args()
    if args.read:
        report = json.loads(args.read.read_text())
    else:
        report = asyncio.run(study(args.fixture))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, allow_nan=False, separators=(',', ':'))+'\n')
    print(json.dumps(summarize(report), indent=2))
