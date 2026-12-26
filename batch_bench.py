"""Paired localhost benchmark with one or more relevant documents per query. Standard library only."""
import argparse
from collections import Counter
from http.client import HTTPConnection, IncompleteRead
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import unicodedata


def query_key(text):
    return ''.join(unicodedata.normalize('NFKC', text).casefold().split())


def validate(rows, size):
    if not isinstance(rows, list) or not rows or len(rows) % size:
        raise ValueError('Provide a nonempty multiple of the batch size')
    seen = set()
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError('Expected [document ID or ID array, query] pairs')
        labels = row[0] if isinstance(row[0], list) else [row[0]]
        if (not labels or not all(isinstance(x, str) and x.strip() for x in [*labels, row[1]])
                or len(set(labels)) != len(labels) or len(row[1]) > 1024):
            raise ValueError('Invalid labels or query')
        key = query_key(row[1])
        if key in seen:
            raise ValueError('Duplicate query')
        seen.add(key)


class RequestFailure(Exception):
    pass


def request(conn, path, data=None):
    body = json.dumps(data, ensure_ascii=False).encode() if data is not None else None
    conn.request('POST' if body else 'GET', path, body, {'Content-Type': 'application/json'})
    response = conn.getresponse()
    payload = response.read()
    if response.status in (429, 503, 504):
        raise RequestFailure(str(response.status))
    if response.status != 200:
        raise ValueError(f'{path} returned HTTP {response.status}')
    return json.loads(payload)


def stats(samples):
    if not samples:
        return dict(p50=None, p95=None, ms=[])
    ordered = sorted(samples)
    pos = .95*(len(samples)-1)
    i = int(pos)
    return dict(p50=median(samples), p95=ordered[i]+(pos-i)*(ordered[min(i+1, len(samples)-1)]-ordered[i]),
                ms=samples)


def compare(conn, rows, size, k, rounds, experimental_t2=False):
    validate(rows, size)
    health = request(conn, '/health')
    if health['mode'] not in ('auto', 'adaptive') or size > health['batch_limit'] or k > health['documents']:
        raise ValueError('Need auto or adaptive mode, supported batch size and enough documents')
    if experimental_t2 and health['mode'] != 'adaptive':
        raise ValueError('Experimental T2 requires adaptive mode')
    before = request(conn, '/profile')
    times = {'fp': [], 'auto': []}
    paths, hits, recall = Counter(), Counter(), Counter()
    rr, fractions = Counter(), Counter()
    prefix_changes = [0]*k
    rank_changes = [0]*k
    failures = []
    changed = set()
    flips = paired = 0
    for cycle in range(rounds):
        for offset in range(0, len(rows), size):
            group = rows[offset:offset+size]
            results = {}
            for mode in (('auto', 'fp') if (cycle+offset//size) % 2 else ('fp', 'auto')):
                data = dict(queries=[q for _, q in group], k=k, force_fp32=mode == 'fp')
                if experimental_t2 and mode == 'auto':
                    data['experimental_t2'] = True
                start = perf_counter()
                try:
                    batch = request(conn, '/batch', data)['results']
                except (RequestFailure, TimeoutError, ConnectionError, IncompleteRead) as exc:
                    elapsed = 1000*(perf_counter()-start)
                    if isinstance(exc, RequestFailure):
                        status = str(exc)
                    else:
                        status = type(exc).__name__
                        conn.close()  # Reconnect for the next request, never retry a timed call.
                    failures.append(dict(mode=mode, cycle=cycle, offset=offset, status=status,
                                         ms=elapsed))
                    continue
                times[mode].append(1000*(perf_counter()-start))
                if len(batch) != size:
                    raise ValueError('Incomplete batch')
                results[mode] = []
                for (expected, _), item in zip(group, batch):
                    ids = item['ids']
                    if (item['batch'] != size or not isinstance(ids, list) or len(ids) != k
                            or not all(isinstance(doc, str) and doc.strip() for doc in ids)
                            or len(set(ids)) != k
                            or item['path'] not in ('fp', 'int8', 'replay', 'fallback')):
                        raise ValueError('Unexpected result shape')
                    if mode == 'fp' and item['path'] != 'fp':
                        raise ValueError('FP32 override unavailable')
                    if mode == 'auto':
                        paths[item['path']] += 1
                    results[mode].append(ids)
                    relevant = set(expected) if isinstance(expected, list) else {expected}
                    positions = [i for i, doc in enumerate(ids, 1) if doc in relevant]
                    hits[mode] += ids[0] in relevant
                    recall[mode] += bool(positions)
                    rr[mode] += 1/positions[0] if positions else 0
                    fractions[mode] += len(positions)/len(relevant)
            if len(results) < 2:
                continue
            paired += size
            for j, (a, b) in enumerate(zip(results['fp'], results['auto'])):
                if a != b:
                    for prefix in range(k):
                        rank_changes[prefix] += a[prefix] != b[prefix]
                        prefix_changes[prefix] += a[:prefix+1] != b[:prefix+1]
                    changed.add(offset+j)
                    flips += 1
    after = request(conn, '/profile')
    n = len(rows)*rounds
    metrics = {mode: dict(**stats(samples), top1=hits[mode]/n, hit_at_k=recall[mode]/n,
                          mrr_at_k=rr[mode]/n, recall_at_k=fractions[mode]/n)
               for mode, samples in times.items()}
    key = str(size)
    audits = after['audits'].get(key, 0)-before['audits'].get(key, 0)
    legacy = health['mode'] == 'adaptive' and (k == 1 or experimental_t2)
    routed = sum(paths.values())
    return dict(experimental_t2=experimental_t2, mode=health['mode'], changed_by_prefix=prefix_changes,
                changed_by_rank=rank_changes, batch=size, k=k, queries=len(rows), rounds=rounds,
                paired_rows=paired, failures=failures, paths=dict(paths),
                replay_fraction=paths['replay']/routed if routed else None,
                fallback_fraction=paths['fallback']/routed if routed else None,
                direct_fp_fraction=paths['fp']/routed if routed else None,
                changed_rows=flips, changed_indices=sorted(changed), audits=audits,
                active_before=legacy or size in before['active_batches'],
                active_after=legacy or size in after['active_batches'],
                **metrics)


def verdict(report):
    if report['failures']:
        return 'request_failure'
    if report['changed_rows'] or report['paths'].get('fallback'):
        return 'drift_or_fallback'
    if not report['active_after'] or not report['paths'].get('int8'):
        return 'no_acceleration'
    if len(report['auto']['ms']) < 40:
        return 'insufficient_samples'
    fp, auto = report['fp'], report['auto']
    return 'pass' if auto['p50'] < fp['p50'] and auto['p95'] <= .95*fp['p95'] else 'latency'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experimental-t2', action='store_true',
                   help='Allow the top-1 T2 heuristic beyond rank one for measurement only')
    p.add_argument('--port', type=int, default=18769)
    p.add_argument('--labels', type=Path, default=Path(__file__).with_name('demo')/'holdout.json')
    p.add_argument('--batch', type=int, choices=range(1, 33), default=8)
    p.add_argument('--k', type=int, choices=range(1, 11), default=3)
    p.add_argument('--rounds', type=int, default=12)
    p.add_argument('--out', type=Path, default=Path('local-results/batch.json'))
    args = p.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.rounds <= 1000:
        p.error('Invalid port or repetition count')
    if args.labels.resolve() == args.out.resolve():
        p.error('Output must differ from labels')
    conn = HTTPConnection('127.0.0.1', args.port, timeout=65)
    try:
        rows = json.loads(args.labels.read_text(encoding='utf-8'))
        report = compare(conn, rows, args.batch, args.k, args.rounds, args.experimental_t2)
    except (OSError, ValueError, KeyError, RequestFailure) as exc:
        p.error(str(exc))
    finally:
        conn.close()
    report['verdict'] = verdict(report)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for mode in ('fp', 'auto'):
        r = report[mode]
        if not r['ms']:
            print(mode, 'no successes')
            continue
        print(f"{mode}: P50 {r['p50']:.2f} ms, P95 {r['p95']:.2f} ms, top-1 {r['top1']:.1%}, hit@{args.k} {r['hit_at_k']:.1%}")
    print(len(report['failures']), 'failed requests')
    print(report['verdict'], report['changed_rows'], 'changed rows,', report['audits'], 'audits')
    return int(report['verdict'] != 'pass')


if __name__ == '__main__':
    raise SystemExit(main())
