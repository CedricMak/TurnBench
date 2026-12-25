"""Closed-loop local HTTP comparison. No query text is written to the report."""
import argparse
import asyncio
from collections import Counter
import json
import sys
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np

from t2_prepare import digest


def client(port):
    return httpx.AsyncClient(base_url=f'http://127.0.0.1:{port}', timeout=10, trust_env=False,
                             limits=httpx.Limits(max_connections=64, max_keepalive_connections=64))


async def run(http, rows, concurrency):
    iterator = iter(enumerate(rows))
    observations = [None]*len(rows)

    async def sender():
        for i, (_, query, _) in iterator:
            start = perf_counter()
            response = await http.post('/search', json={'query': query, 'k': 1})
            if response.status_code in (429, 503, 504):
                observations[i] = ((perf_counter()-start)*1000, None, str(response.status_code), 0)
                continue
            response.raise_for_status()
            item = response.json()
            observations[i] = ((perf_counter()-start)*1000, item['ids'][0], item['path'], item['batch'])

    start = perf_counter()
    await asyncio.gather(*(sender() for _ in range(concurrency)))
    elapsed = perf_counter()-start
    latency, docs, routes, sizes = zip(*observations)
    good = [t for t, doc in zip(latency, docs) if doc is not None]
    if not good:
        raise RuntimeError('No successful requests')
    return dict(qps=len(good)/elapsed, ms=latency, failures=len(rows)-len(good),
                failed_indices=[i for i, doc in enumerate(docs) if doc is None],
                p50=float(np.median(good)), p95=float(np.percentile(good, 95)), paths=dict(Counter(routes)),
                batch_max=max(sizes)), docs


async def failure_checks(port):
    async with client(port) as http:
        config = (await http.get('/health')).json()
        if config['queue'] != 1 or config['batch_limit'] != 1:
            raise ValueError('Use an isolated one-slot worker for overload checks')
        body = dict(query='如何找回文档')
        burst = await asyncio.gather(*(http.post('/search', json=body) for _ in range(48)))
        timeout = await http.post('/search', json=dict(body, timeout_ms=1))
        invalid = await http.post('/search', json=dict(body, k=100))
        large = await http.post('/search', json={'query': 'a'*20000})
        await asyncio.sleep(.2)
        recovery = await http.post('/search', json=body)
        metrics = (await http.get('/metrics')).text
        statuses = Counter(r.status_code for r in burst)
        if (not statuses[429] or not statuses[200] or set(statuses)-{200, 429}
                or timeout.status_code != 504 or invalid.status_code != 422
                or large.status_code != 413 or recovery.status_code != 200
                or 'turnbench_requests_total' not in metrics or body['query'] in metrics):
            raise RuntimeError((statuses, timeout.status_code, invalid.status_code,
                                large.status_code, recovery.status_code))
        return dict(burst=dict(statuses), deadline=504, invalid=422, oversized=413, recovery=200)


async def benchmark(args):
    path = args.root/'fresh-test.json'
    fixture = digest(path)
    if fixture != json.loads(Path('evidence/t2-replay.json').read_text())['fixtures']['fresh-test']:
        raise ValueError('Unexpected query fixture')
    documents = args.root/'documents.json'
    if digest(documents) != json.loads(Path('evidence/t2-result.json').read_text())['fixtures']['documents']:
        raise ValueError('Wrong document pool')
    ids = [k for k, _ in json.loads(documents.read_text())]
    rows = json.loads(path.read_text())
    report = dict(fixture=fixture, runs=[])
    async with client(args.fp) as fp, client(args.switch) as switch:
        clients = {'fp': fp, 'switch': switch}
        for mode, http in clients.items():
            health = (await http.get('/health')).json()
            if health['mode'] != mode:
                raise ValueError('Wrong endpoint')
            report[mode] = health
            await run(http, rows[-32:], 8)
        for rep in range(4):
            block = rows[rep*160:(rep+1)*160]
            for n in (1, 8, 32):
                results, docs = {}, {}
                for mode in (list(clients) if rep % 2 == 0 else list(clients)[::-1]):
                    results[mode], docs[mode] = await run(clients[mode], block, n)
                changed = lost = gained = compared = 0
                for a, b, (_, _, gold) in zip(docs['fp'], docs['switch'], block, strict=True):
                    if a is None or b is None:
                        continue
                    compared += 1
                    positives = {ids[i] for i in gold}
                    changed += a != b
                    lost += a in positives and b not in positives
                    gained += b in positives and a not in positives
                report['runs'].append(dict(rep=rep, concurrency=n, changed=changed,
                                           lost=lost, gained=gained, compared=compared, **results))
                print(rep, n, file=sys.stderr, flush=True)
    if args.overload:
        report['failure_checks'] = await failure_checks(args.overload)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fp', type=int, required=True)
    p.add_argument('--switch', type=int, required=True)
    p.add_argument('--overload', type=int)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    print(json.dumps(asyncio.run(benchmark(p.parse_args())), indent=2, allow_nan=False))
