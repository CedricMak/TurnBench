"""Isolated FP32 HTTP comparison. Protocol and limits in ONLINE_PROTOCOL.md."""
import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
import json
import os
from pathlib import Path
import platform
import socket
import subprocess
import sys
import tempfile
from time import perf_counter

import httpx
import numpy as np
import psutil
import uvicorn
from prometheus_client.parser import text_string_to_metric_families

from batch_bench import stats
from http_bench import client
from intel_retrieval import verify
from t2_prepare import digest

CONFIGS = {'ort': ('ort', 'fifo'), 'ov': ('ov', 'fifo'),
           'cls': ('ov-cls', 'fifo'), 'length': ('ov-cls', 'length')}
TUNED = {'ort': ('ort', 'fifo'), 'tail': ('ort-cls', 'fifo'),
         'threads': ('ort', 'fifo'), 'both': ('ort-cls', 'fifo')}
PACKED = {'ort': ('ort', 'fifo'), 'tail': ('ort-cls', 'fifo'),
          'packed': ('ort-packed', 'fifo'), 'passive': ('ort-passive', 'fifo')}
SCALE = {'ort': ('ort', 'fifo'), **{f'passive{n}': ('ort-passive', 'fifo') for n in (4, 6, 8)}}
LEVELS = (1, 8, 32, 64)
LIMIT = 16
CAPACITY = 128
DEADLINE = 5000
METRICS = {'wait_s':'wait_seconds_sum', 'inference_s':'inference_seconds_sum',
           'batches':'batch_rows_count', 'rows':'batch_rows_sum', 'deferred':'deferred_total', 'coalesced':'coalesced_total',
           'tokens':'fp_tokens_total', 'slots':'fp_slots_total', 'bytes':'fp_output_bytes_total'}


def inputs(root, bundle):
    from bulk_search import load_bundle
    from engines import Engine
    from ordered_replay import full_sort
    from replay_core import encode, normalize, output
    from t2_mixed import provenance
    engine = Engine(bundle, 'ort')
    files, splits = provenance(root, bundle, engine.version)
    tok, index, ids = load_bundle(bundle)
    tok.enable_padding()
    if ids != [k for k, _ in json.loads((root/'documents.json').read_text())]:
        raise ValueError('Document IDs do not match index')
    files['ids.json'] = digest(bundle/'ids.json')

    def read(key):
        path = root/(key+'.json')
        if digest(path) != splits[key]:
            raise ValueError('Unexpected split')
        files[path.name] = splits[key]
        return json.loads(path.read_text())

    warm = read('calibration')[:32]
    rows = read('fresh-validation')
    ref = engine.compile(str(bundle/'fp32.onnx'))
    expected = []
    for i in range(0, len(rows), LIMIT):
        feed = encode(tok, [q for _, q, _ in rows[i:i+LIMIT]])
        scores = normalize(output(ref, feed)) @ index.T
        expected.extend([[ids[j] for j in row] for row in full_sort(scores)])
    if len(rows) != 512 or len(warm) != 32:
        raise ValueError('Unexpected query count')
    cases = [(q, order, {ids[i] for i in labels})
             for (_, q, labels), order in zip(rows, expected, strict=True)]
    return files, [q for _, q, _ in warm], cases


async def counters(http):
    response = await http.get('/metrics')
    response.raise_for_status()
    values = {s.name: s.value for f in text_string_to_metric_families(response.text)
              for s in f.samples if not s.labels}
    return {key: values['turnbench_'+name] for key, name in METRICS.items()}


def validate_health(health, backend, dispatch, threads, require_intel, documents=8192):
    if (not health['ready'] or health['mode'] != 'fp' or health['backend'] != backend or
            health['dispatch'] != dispatch or health['documents'] != documents or
            health['batch_limit'] != LIMIT or health['queue'] != CAPACITY or
            health['timeout_ms'] != DEADLINE):
        raise ValueError('Unexpected worker configuration')
    runtime = health['runtime']
    if backend.startswith('ort'):
        if (runtime['providers'] != ['CPUExecutionProvider'] or runtime['threads'] != threads
                or runtime['cls_only'] != (backend != 'ort')
                or runtime['packed'] != (backend in ('ort-packed', 'ort-passive'))
                or runtime['spin'] != (backend != 'ort-passive')):
            raise ValueError('Expected ORT CPU')
    else:
        if runtime['devices'] != ['CPU'] or runtime['cls_only'] != (backend == 'ov-cls'):
            raise ValueError('Unexpected OpenVINO placement or output')
        if require_intel:
            verify(runtime['cpu'], runtime['devices'])


def serve(fd):
    # Uvicorn 0.58 CLI --fd wraps an AF_UNIX socket, bypassing asyncio's
    # automatic TCP_NODELAY for inherited IPv4 sockets.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, fileno=fd) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        config = uvicorn.Config('turn_api:app', access_log=False, log_level='warning', loop='asyncio')
        uvicorn.Server(config).run(sockets=[sock])


@asynccontextmanager
async def worker(bundle, backend, dispatch, threads, require_intel, documents=8192):
    env = dict(os.environ, TURN_BUNDLE=str(bundle.resolve()), TURN_BACKEND=backend,
               TURN_DISPATCH=dispatch, TURN_THREADS=str(threads), TURN_BATCH=str(LIMIT), TURN_QUEUE=str(CAPACITY),
               TURN_MODE='fp', TURN_TIMEOUT_MS=str(DEADLINE), OPENBLAS_NUM_THREADS='1',
               TOKENIZERS_PARALLELISM='false', OPENVINO_TELEMETRY_OPTOUT='1')
    with socket.socket() as sock, tempfile.TemporaryFile() as log:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        fd = sock.fileno()
        start = perf_counter()
        launch = 'import sys; from online_bench import serve; serve(int(sys.argv[1]))'
        proc = subprocess.Popen([sys.executable, '-c', launch, str(fd)],
                                env=env, pass_fds=(fd,), stdout=log, stderr=log)
        try:
            sock.close()
            process = psutil.Process(proc.pid)
            async with client(port) as http:
                while True:
                    if proc.poll() is not None or perf_counter()-start > 90:
                        log.seek(0)
                        raise RuntimeError('Worker startup failed: '+log.read().decode(errors='replace')[-800:])
                    try:
                        res = await http.get('/health')
                        res.raise_for_status()
                        health = res.json()
                        break
                    except httpx.ConnectError:
                        await asyncio.sleep(.05)
                validate_health(health, backend, dispatch, threads, require_intel, documents)
                meta = dict(health=health, ready_ms=(perf_counter()-start)*1000,
                            ready_rss=process.memory_info().rss)
                yield http, process, meta
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    await asyncio.to_thread(proc.wait, timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    await asyncio.to_thread(proc.wait)


async def send(http, query):
    response = await http.post('/search', json=dict(query=query, k=10))
    response.raise_for_status()
    row = response.json()
    ids = row['ids']
    if (row['path'] != 'fp' or not 1 <= row['batch'] <= LIMIT or not isinstance(ids, list)
            or len(ids) != 10 or len(set(ids)) != 10 or not all(isinstance(i, str) for i in ids)):
        raise ValueError('Malformed search result')
    return ids, row['batch']


def summarize(cases, observations, seconds):
    counts, failures = Counter(), []
    prefix = np.zeros(10, dtype=int)
    ranks = np.zeros_like(prefix)
    rr = recall = 0.
    success_ms = []
    for i, ((_, expected, gold), (ms, ids, batch, status)) in enumerate(zip(cases, observations, strict=True)):
        if status:
            failures.append(dict(offset=i, status=status))
            continue
        counts[str(batch)] += 1
        success_ms.append(ms)
        different = [a != b for a, b in zip(expected, ids, strict=True)]
        ranks += different
        prefix += np.logical_or.accumulate(different)
        hits = [j for j, doc in enumerate(ids, 1) if doc in gold]
        rr += 1/hits[0] if hits else 0
        recall += len(hits)/len(gold)
    summary = stats(success_ms)
    return dict(n=len(cases), seconds=seconds, qps=len(success_ms)/seconds,
                p50=summary['p50'], p95=summary['p95'], ms=[v[0] for v in observations],
                failures=failures, rows_per_batch_size=dict(counts),
                changed_by_prefix=prefix.tolist(), changed_by_rank=ranks.tolist(),
                mrr10=rr/len(cases), recall10=recall/len(cases),
                passed=not failures and not prefix[-1])


async def measure(http, process, cases, concurrency, clients=None):
    before = await counters(http)
    it = iter(enumerate(cases))
    observations = [None]*len(cases)
    cpu = process.cpu_times()
    rss = [process.memory_info().rss]

    async def sample():
        while True:
            await asyncio.sleep(.025)
            rss.append(process.memory_info().rss)

    async def sender(connection):
        for i, (q, _, _) in it:
            t = perf_counter()
            try:
                ids, batch = await send(connection, q)
                status = None
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in (429, 503, 504):
                    raise
                ids, batch = None, 0
            except httpx.TransportError as exc:
                ids, batch, status = None, 0, type(exc).__name__
            observations[i] = ((perf_counter()-t)*1000, ids, batch, status)

    sampler = asyncio.create_task(sample())
    try:
        t = perf_counter()
        async with asyncio.TaskGroup() as group:
            for connection in (clients or [http]*concurrency):
                group.create_task(sender(connection))
        seconds = perf_counter()-t
    finally:
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
    rss.append(process.memory_info().rss)
    end = process.cpu_times()
    cpu_s = (end.user-cpu.user)+(end.system-cpu.system)
    after = await counters(http)
    delta = {k: v-before[k] for k, v in after.items()}
    row = summarize(cases, observations, seconds)
    if not row['failures'] and (delta['rows'] + delta['coalesced'] != len(cases) or not 0 < delta['tokens'] <= delta['slots']):
        raise ValueError('Inconsistent dispatch metrics')
    return dict(**row, concurrency=concurrency, metrics=delta, sampled_peak_rss=max(rss),
                cpu_seconds=cpu_s, rss_samples=len(rss), end_rss=rss[-1])


def high_water(process):
    path = Path(f'/proc/{process.pid}/status')
    if path.exists():
        for line in path.read_text().splitlines():
            if line.startswith('VmHWM:'):
                return int(line.split()[1])*1024
    return None


async def persistent(http, process, cases, concurrency, warm):
    async with AsyncExitStack() as stack:
        clients = [await stack.enter_async_context(client(http.base_url.port)) for _ in range(concurrency)]

        async def prepare(conn, q):
            (await conn.get('/health')).raise_for_status()
            await send(conn, q)

        await asyncio.gather(*(prepare(conn, warm[i % len(warm)]) for i, conn in enumerate(clients)))
        return await measure(http, process, cases, concurrency, clients)


async def study(root, bundle, require_intel, progress, experiment):
    from ordered_replay import cpu_name
    if require_intel:
        import openvino as ov
        if 'intel' not in ov.Core().get_property('CPU', 'FULL_DEVICE_NAME').casefold():
            raise ValueError('Intel CPU required')
    files, warm, cases = inputs(root, bundle)
    report = dict(cpu=cpu_name(), platform=platform.platform(), python=platform.python_version(),
                  inputs=files, httpx=httpx.__version__, psutil=psutil.__version__, queries=len(cases),
                  threads=2, openblas=1, warm_queries=len(warm), workers=[])
    report.update(uvicorn=uvicorn.__version__, transport='IPv4 TCP_NODELAY asyncio')
    configs = {'live': CONFIGS, 'tuned': TUNED, 'packed': PACKED, 'scale': SCALE,
               'steady': {k: SCALE[k] for k in ('ort', 'passive8')}}[experiment]
    report['experiment'] = experiment
    steady = experiment == 'steady'
    if experiment in ('scale', 'steady'):
        from cls_model import checked
        from thread_study import available
        if available() < 8:
            raise ValueError('The scaling comparison needs at least 8 available CPUs')
        derived = checked(bundle, True)
        report['inputs'][derived.name] = digest(derived)
        report['available'] = available()
        if steady:
            report['persistent'] = True
    elif experiment == 'packed':
        from packed_bench import audit
        report['packing'] = audit(root, bundle)
        if not report['packing']['passed']:
            report['passed'] = False
            return report
        progress(report)
    elif experiment == 'tuned':
        from thread_study import calibrate
        report['tuning'] = calibrate(root, bundle)
        if not report['tuning']['passed']:
            report['passed'] = False
            return report
        progress(report)
    keys = list(configs)
    for block in range(4):
        batch = cases[128*block:128*(block+1)]
        if steady:
            batch = cases[128*block:]+cases[:128*block]
        rotate = block % len(keys)
        for key in keys[rotate:]+keys[:rotate]:
            threads = report['tuning']['selected'] if key in ('threads', 'both') else 2
            if key.startswith('passive') and key != 'passive':
                threads = int(key.removeprefix('passive'))
            async with worker(bundle, *configs[key], threads, require_intel) as (http, process, info):
                for i in range(0, len(warm), 8):
                    await asyncio.gather(*(send(http, q) for q in warm[i:i+8]))
                info.update(key=key, block=block, runs=[])
                for c in LEVELS[block:]+LEVELS[:block]:
                    if steady:
                        row = await persistent(http, process, batch, c, warm)
                    else:
                        row = await measure(http, process, batch, c)
                    info['runs'].append(row)
                info['high_water_rss'] = high_water(process)
                print(block, key, [round(r['qps'], 1) for r in info['runs']],
                      'peak MiB', round(max(r['sampled_peak_rss'] for r in info['runs'])/2**20),
                      'pass', all(r['passed'] for r in info['runs']), flush=True)
            report['workers'].append(info)
            progress(report)
    report['passed'] = all(row['passed'] for w in report['workers'] for row in w['runs'])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--bundle', type=Path, default=Path('local-results/api'))
    group = p.add_mutually_exclusive_group()
    p.set_defaults(experiment='live')
    group.add_argument('--steady', dest='experiment', action='store_const', const='steady',
                       help='Use preconnected clients for 512 rows')
    group.add_argument('--scale', dest='experiment', action='store_const', const='scale',
                       help='Compare 4, 6 and 8 passive threads with ORT')
    group.add_argument('--packed', dest='experiment', action='store_const', const='packed',
                       help='Audit and measure padding removal')
    group.add_argument('--tune', dest='experiment', action='store_const', const='tuned',
                       help='Compare ORT thread counts and final-layer CLS')
    p.add_argument('--out', type=Path)
    p.add_argument('--require-intel', action='store_true')
    args = p.parse_args()
    if not args.out:
        name = 'online' if args.experiment == 'live' else args.experiment
        args.out = Path('local-results')/(name+'.json')
    if os.getenv('OPENBLAS_NUM_THREADS') != '1' or os.name != 'posix':
        p.error('Set OPENBLAS_NUM_THREADS=1 before running on Linux or macOS')
    if (args.out.suffix != '.json' or any(args.out.resolve().is_relative_to(d.resolve())
                                         for d in [args.bundle, args.root])):
        p.error('Write JSON outside the model and fixture directories')
    args.out.parent.mkdir(exist_ok=True, parents=True)
    pending = args.out.with_suffix('.partial.json')

    def save(data):
        pending.write_text(json.dumps(data, allow_nan=False, separators=(',',':'))+'\n')
    result = asyncio.run(study(args.root, args.bundle, args.require_intel, save, args.experiment))
    save(result)
    pending.replace(args.out)
    return int(not result['passed'])


if __name__ == '__main__':
    raise SystemExit(main())
