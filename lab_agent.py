"""A finite, feedback-driven CPU experiment agent. No language model or shell tools."""

import asyncio
import json
from contextlib import AsyncExitStack
from pathlib import Path
from time import perf_counter
from typing import Literal

import httpx
import psutil
from pydantic import BaseModel, ConfigDict, Field, field_validator

from bulk_search import Runtime, load_bundle, search
from cls_model import PACKED_SHA256, checked
from cpu_trials import host, snapshot, switches, validate_trial
from http_bench import client
from online_bench import counters, worker
from t2_prepare import digest

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'demo/holdout.json'
BASE = 'ort-fifo'
OV = 'ov-cls'
SPLITS = ('screen', 'A', 'B')
WARM = '如何导出笔记？'


class Goal(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    objective: Literal['throughput', 'latency', 'cpu'] = 'throughput'
    clients: Literal[1, 8, 32, 64] = 32
    traffic: Literal['cyclic', 'burst'] = 'cyclic'
    p95_ms: int = Field(default=250, ge=1, le=5000)

    @field_validator('clients', mode='before')
    @classmethod
    def integer_clients(cls, value):
        if type(value) is not int:
            raise ValueError('Client count must be an integer')
        return value


def configs(budget):
    if type(budget) is not int or not 1 <= budget <= 8:
        raise ValueError('Bad thread budget')
    choices = {BASE: ('ort', 'fifo', 2), OV: ('ov-cls', 'hybrid', 2)}
    for n in {budget, max(1, budget // 2)}:
        choices[f'packed-{n}'] = ('ort-passive', 'hybrid', n)
        choices[f'fifo-{n}'] = ('ort-passive', 'fifo', n)
    return choices


def fixture(directory):
    tok, index, ids = load_bundle(directory)
    rows = json.loads(DATA.read_text(encoding='utf8'))
    if len(rows) != 48 or len(ids) != 6 or len({q for _, q in rows}) != 48:
        raise ValueError('Unexpected lab fixture')
    ref = Runtime(directory / 'fp32.onnx', 'ort')
    result = search(tok, index, ref, [q for _, q in rows], 3, False)
    order = [[ids[j] for j in indices] for indices in result.ids]
    hits = sum(order[i][0] == label for i, (label, _) in enumerate(rows))
    if hits < 44:
        raise ValueError('Invalid reference quality')
    identity = {
        'queries': digest(DATA),
        'manifest': digest(directory / 'manifest.json'),
        'packed': digest(checked(directory, True)),
        'hits': hits,
        'top3': order,
    }
    return identity, [q for _, q in rows]


def pattern(phase, goal):
    # All repetitions of a prompt stay inside a single partition.
    start = 16 * SPLITS.index(phase)
    copies = 4 if goal.traffic == 'burst' else 1
    indices = [i for i in range(start, start + 16) for _ in range(copies)]
    return indices * ((4 if phase == 'screen' else 8) // copies)


async def request(http, query):
    start = perf_counter()
    res = await http.post('/search', json={'query': query, 'k': 3})
    res.raise_for_status()
    row = res.json()
    if row['path'] != 'fp' or len(row['ids']) != 3:
        raise ValueError('Invalid search response')
    return (perf_counter() - start) * 1000, row['ids']


async def probe(directory, cfg, goal, indices, texts):
    async with (
        worker(directory, *cfg, False, documents=6) as (http, proc, info),
        AsyncExitStack() as stack,
    ):
        clients = [
            await stack.enter_async_context(client(http.base_url.port)) for _ in range(goal.clients)
        ]
        await asyncio.gather(*(request(conn, WARM) for conn in clients))
        old = await counters(http)
        it = iter(enumerate(indices))
        times, outputs = [None] * len(indices), [None] * len(indices)

        async def drive(conn):
            for j, i in it:
                times[j], outputs[j] = await request(conn, texts[i])

        first = snapshot(proc)
        cpu = proc.cpu_times()
        started = perf_counter()
        async with asyncio.TaskGroup() as group:
            for conn in clients:
                group.create_task(drive(conn))
        elapsed = perf_counter() - started
        end = proc.cpu_times()
        deltas = switches(first, snapshot(proc))
        new = await counters(http)
        metrics = {k: new[k] - old[k] for k in old}
        return {
            'seconds': elapsed,
            'ms': times,
            'rankings': outputs,
            'metrics': metrics,
            'cpu_seconds': (end.user - cpu.user) + (end.system - cpu.system),
            'rss_mib': proc.memory_info().rss / 2**20,
            'task_window': deltas,
            'runtime': info['health']['runtime'],
            'dispatch': info['health']['dispatch'],
            'startup_ms': info['ready_ms'],
        }


def score(row, identity, goal):
    indices = pattern(row['phase'], goal)
    n = len(indices)
    samples = validate_trial(
        row,
        requests=n,
        clients=goal.clients,
        distinct=len(set(indices)),
        cls_only=row['name'] != BASE,
        hybrid=row['dispatch'] == 'hybrid',
    )
    changed = sum(
        ids != identity['top3'][index] for ids, index in zip(row['rankings'], indices, strict=True)
    )
    p95 = samples['p95']
    return {
        'n': n,
        'qps': n / row['seconds'],
        'p95': p95,
        'cpu_ms': 1000 * row['cpu_seconds'] / n,
        'changed': changed,
        'qualified': not changed and p95 <= goal.p95_ms,
    }


def utility(row, goal):
    return {'throughput': row['qps'], 'latency': 1 / row['p95'], 'cpu': 1 / max(row['cpu_ms'], 1.0e-9)}[
        goal.objective
    ]


def improves(baseline, candidate, goal):
    if goal.objective == 'throughput':
        return candidate['qps'] >= baseline['qps'] * 1.05
    key = 'p95' if goal.objective == 'latency' else 'cpu_ms'
    return candidate[key] <= baseline[key] * 0.95


def plan(goal, budget, screens):
    """Choose a next tool from observations, with at most four challengers."""
    if not screens:
        return BASE, 'reference'
    full, small = f'packed-{budget}', f'packed-{max(1, budget // 2)}'
    first = small if goal.objective == 'cpu' or goal.clients == 1 else full
    if first not in screens:
        return first, 'reduce_threads' if first == small else 'use_budget'
    seen = screens[first]
    control = first.replace('packed-', 'fifo-')
    filters = seen.get('metrics', {})
    active = filters.get('coalesced', 0) or filters.get('deferred', 0)
    if (active or goal.traffic == 'burst') and control not in screens and not seen.get('error'):
        return control, 'isolate_queue'
    if seen.get('qualified') and improves(screens[BASE], seen, goal):
        if goal.objective == 'cpu' and OV not in screens:
            return OV, 'check_cpu_cost'
        return None, 'confirm_gain'
    if seen.get('changed') or seen.get('error'):
        return (OV, 'try_backend') if OV not in screens else (None, 'quality_guard')
    other = small if first == full else full
    if other not in screens:
        return other, 'adjust_threads'
    if OV not in screens and not screens[other].get('qualified'):
        return OV, 'try_backend'
    return None, 'confirm_best'


def finalist(screens, goal):
    valid = [name for name, row in screens.items() if name != BASE and row.get('qualified')]
    return max(valid, key=lambda name: utility(screens[name], goal), default=None)


def decide(rows, candidate, goal):
    """A recommendation must survive both unseen partitions. Never deploy here."""
    base = [r for r in rows if r['phase'] != 'screen' and r['name'] == BASE]
    alt = [r for r in rows if r['phase'] != 'screen' and r['name'] == candidate]
    if [r['phase'] for r in base] != ['A', 'B'] or any(r.get('error') or r['changed'] for r in base):
        raise ValueError('Missing or invalid baseline')
    safe = all(r['qualified'] for r in base)
    approved = (
        candidate and [r['phase'] for r in alt] == ['A', 'B'] and all(r.get('qualified') for r in alt)
    )
    if approved:
        if not safe:
            return {'choice': candidate, 'reason': 'only_feasible'}
        if all(
            improves(a, b, goal) and b['p95'] <= a['p95'] * 1.05 and b['qps'] >= a['qps'] * 0.95
            for a, b in zip(base, alt, strict=True)
        ):
            return {'choice': candidate, 'reason': 'both_won'}
    if safe:
        return {'choice': BASE, 'reason': 'inconclusive' if approved else 'guarded'}
    return {'choice': None, 'reason': 'no_feasible'}


def _verify(report):
    """Rebuild the experiment from the original samples and reject contradictory metadata."""
    goal = Goal.model_validate(report['goal'])
    budget = report['host']['thread_budget']
    names = configs(budget)
    data = report['inputs']
    labels = json.loads(DATA.read_text(encoding='utf8'))
    allowed = {k for k, _ in json.loads((ROOT / 'demo/documents.json').read_text(encoding='utf8'))}

    def valid_ranking(ids):
        return isinstance(ids, list) and len(ids) == 3 and len(set(ids)) == 3 and set(ids) <= allowed

    if (
        type(report.get('schema')) is not int
        or report['schema'] != 1
        or goal.model_dump() != report['goal']
        or data['packed'] != PACKED_SHA256
        or not all(valid_ranking(ids) for ids in data['top3'])
        or digest(DATA) != data['queries']
        or len(data['top3']) != 48
        or data['hits'] != sum(ids[0] == label for ids, (label, _) in zip(data['top3'], labels))
        or data['hits'] < 44
    ):
        raise ValueError('Bad fixture')
    screens = {}
    expected = []
    for row in report['runs']:
        name = row['name']
        if name not in names:
            raise ValueError('Unknown tool')
        if row['phase'] == 'screen':
            if name != plan(goal, budget, screens)[0] or expected:
                raise ValueError('Invalid screen sequence')
            screens[name] = row
        else:
            expected.append((row['phase'], name))
        if 'error' in row:
            if name == BASE or set(row) != {'phase', 'name', 'error'} or not row['error']:
                raise ValueError('Invalid failure record')
        else:
            backend, dispatch, threads = names[name]
            if row['dispatch'] != dispatch:
                raise ValueError('Dispatch mismatch')
            if not all(valid_ranking(ids) for ids in row['rankings']):
                raise ValueError('Malformed ranking')
            if type(row['qualified']) is not bool or type(row['changed']) is not int:
                raise ValueError('Invalid ranking verdict')
            runtime = row['runtime']
            if backend.startswith('ort'):
                if (
                    type(runtime['threads']) is not int
                    or runtime['threads'] != threads
                    or runtime['providers'] != ['CPUExecutionProvider']
                    or runtime['cls_only'] is not (name != BASE)
                    or runtime['packed'] is not (name != BASE)
                    or runtime['spin'] is not (name == BASE)
                ):
                    raise ValueError('Inconsistent ORT worker')
            elif runtime['devices'] != ['CPU'] or runtime['cls_only'] is not True:
                raise ValueError('Inconsistent OpenVINO worker')
            if any(row[k] != v for k, v in score(row, data, goal).items()):
                raise ValueError('Mismatched trial summary')
            if name == BASE and row['changed']:
                raise ValueError('Reference drift')
    selected = finalist(screens, goal)
    if plan(goal, budget, screens)[0] or expected != confirmation(selected):
        raise ValueError('Incomplete run')
    if report['decision'] != decide(report['runs'], selected, goal):
        raise ValueError('Mismatched decision')
    return True


def verify(report):
    """Replay plan, provenance checks, timings, quality gates and verdict from the export."""
    try:
        return _verify(report)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f'Malformed experiment report: {exc}') from exc


def confirmation(selected):
    return (
        [('A', BASE), ('A', selected), ('B', selected), ('B', BASE)]
        if selected
        else [('A', BASE), ('B', BASE)]
    )


async def execute(directory, goal, emit, *, measure=probe):
    machine = host()
    budget = machine['thread_budget']
    choices = configs(budget)
    emit('fixture', {'host': machine})
    preparation = asyncio.create_task(asyncio.to_thread(fixture, directory))
    try:
        identity, texts = await asyncio.shield(preparation)
    except asyncio.CancelledError:
        # A running native call cannot be cancelled. Wait before freeing the
        # single job slot so repeated cancels cannot stack reference sessions.
        await asyncio.gather(preparation, return_exceptions=True)
        raise
    report = {'schema': 1, 'host': machine, 'goal': goal.model_dump(), 'inputs': identity, 'runs': []}
    screens = {}

    async def run(name, phase, why):
        emit('start', {'name': name, 'phase': phase, 'why': why})
        if psutil.virtual_memory().available < 512 * 2**20:
            raise MemoryError('Insufficient available RAM')
        try:
            raw = await measure(directory, choices[name], goal, pattern(phase, goal), texts)
        except (httpx.HTTPError, RuntimeError, TimeoutError, ExceptionGroup) as exc:
            if name == BASE:
                raise
            row = {'name': name, 'phase': phase, 'error': type(exc).__name__}
        else:
            row = dict(name=name, phase=phase, **raw)
            row.update(score(row, identity, goal))
            if name == BASE and row['changed']:
                raise ValueError('Reference drift')
        report['runs'].append(row)
        emit('trial', {k: v for k, v in row.items() if k not in ('ms', 'rankings')})
        return row

    while True:
        name, reason = plan(goal, budget, screens)
        if not name:
            break
        screens[name] = await run(name, 'screen', reason)
    selected = finalist(screens, goal)
    emit('select', {'name': selected, 'why': reason})
    for phase, name in confirmation(selected):
        await run(name, phase, 'holdout')
    report['decision'] = decide(report['runs'], selected, goal)
    verify(report)
    emit('decision', report['decision'])
    return report
