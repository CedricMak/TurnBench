"""Local jobs, bounded planner and evidence acceptance tests. No model downloads."""

import asyncio
import json
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

try:
    import httpx
    from fastapi import HTTPException

    from cpu_trials import summary
    from lab import Jobs, attach
    from lab_agent import (
        BASE,
        OV,
        PACKED_SHA256,
        Goal,
        decide,
        execute,
        pattern,
        plan,
        verify,
    )
    from turn_api import create_app
except ImportError as exc:
    if exc.name not in ('httpx', 'fastapi', 'uvicorn', 'prometheus_client'):
        raise
    Jobs = None


@unittest.skipUnless(Jobs, 'Install API dependencies')
class AgentTests(unittest.IsolatedAsyncioTestCase):
    def test_disjoint_indices_and_repetitions(self):
        for traffic in ('cyclic', 'burst'):
            sets = []
            for split, n in [('screen', 64), ('A', 128), ('B', 128)]:
                ids = pattern(split, Goal(traffic=traffic))
                self.assertEqual(len(ids), n)
                self.assertEqual(len(set(ids)), 16)
                self.assertEqual(ids[0] == ids[1], traffic == 'burst')
                sets.append(set(ids))
            self.assertEqual(len(set.union(*sets)), 48)

    def test_feedback_changes_plan(self):
        base = {'qps': 100, 'p95': 30, 'cpu_ms': 4, 'qualified': True}
        seen = {BASE: base}
        self.assertEqual(plan(Goal(), 8, seen)[0], 'packed-8')
        seen['packed-8'] = dict(base, qps=110)
        self.assertIsNone(plan(Goal(), 8, seen)[0])
        self.assertEqual(plan(Goal(traffic='burst'), 8, seen)[0], 'fifo-8')
        seen['packed-8'] = dict(base, qps=90)
        self.assertEqual(plan(Goal(), 8, seen)[0], 'packed-4')
        seen['packed-8'] = {'qualified': False, 'changed': 1}
        self.assertEqual(plan(Goal(), 8, seen)[0], OV)
        self.assertEqual(plan(Goal(clients=1), 8, {BASE: base})[0], 'packed-4')

    def test_all_objectives_and_regressions(self):
        for objective in ('throughput', 'latency', 'cpu'):
            goal = Goal(objective=objective)
            rows = []
            for phase in ('A', 'B'):
                rows.extend(
                    [
                        {
                            'name': BASE,
                            'phase': phase,
                            'qualified': True,
                            'changed': 0,
                            'qps': 100,
                            'p95': 50,
                            'cpu_ms': 5,
                        },
                        {
                            'name': OV,
                            'phase': phase,
                            'qualified': True,
                            'changed': 0,
                            'qps': 110,
                            'p95': 40,
                            'cpu_ms': 4,
                        },
                    ]
                )
            self.assertEqual(decide(rows, OV, goal)['choice'], OV)
            rows[-1].update(p95=60)
            self.assertEqual(decide(rows, OV, goal)['choice'], BASE)
            rows[-1].update(qualified=False, changed=1)
            self.assertEqual(decide(rows, OV, goal)['choice'], BASE)
            rows[0].update(qualified=False)
            self.assertIsNone(decide(rows, OV, goal)['choice'])

    async def test_failed_probe_replans_without_corrupting_results(self):
        from lab_agent import DATA
        from t2_prepare import digest

        data = json.loads(DATA.read_text(encoding='utf8'))
        docs = sorted({k for k, _ in data})
        ids = [[k] + [d for d in docs if d != k][:2] for k, _ in data]
        fixture = {'queries': digest(DATA), 'packed': PACKED_SHA256, 'hits': 48, 'top3': ids}

        async def probe(directory, config, goal, indices, texts):
            if config[0] == 'ort-passive':
                raise RuntimeError('worker failed')
            n = len(indices)
            backend = config[0]
            runtime = (
                {
                    'threads': 2,
                    'providers': ['CPUExecutionProvider'],
                    'packed': False,
                    'spin': True,
                    'cls_only': False,
                }
                if backend == 'ort'
                else {'devices': ['CPU'], 'cls_only': True}
            )
            return {
                'seconds': 1 if backend == 'ort' else 0.6,
                'ms': [2] * n,
                'rankings': [ids[i] for i in indices],
                'cpu_seconds': 0.3,
                'runtime': runtime,
                'dispatch': config[1],
                'metrics': {
                    'wait_s': 0.0,
                    'inference_s': 0.05,
                    'rows': n,
                    'coalesced': 0,
                    'deferred': 0,
                    'slots': 10 * n,
                    'tokens': 9 * n,
                    'batches': n // 16,
                    'bytes': 2048 * n * (10 if backend == 'ort' else 1),
                },
            }

        with patch('lab_agent.fixture', return_value=(fixture, [])):
            report = await execute(None, Goal(), lambda *a: None, measure=probe)
        self.assertEqual(report['decision']['choice'], OV)
        self.assertTrue(verify(report))
        for key, value in [
            ('qps', 1),
            ('p95', 1000),
            ('phase', 'B'),
            ('name', 'unused'),
            ('rankings', []),
        ]:
            broken = deepcopy(report)
            broken['runs'][0][key] = value
            with self.assertRaises(ValueError):
                verify(broken)

    def test_recheck_matrix(self):
        report = json.loads((Path(__file__).parent / 'evidence/epyc-matrix.json').read_text())
        self.assertEqual(len(summary(report)), 15)
        report['runs'][0]['ms'].pop()
        with self.assertRaises(ValueError):
            summary(report)


@unittest.skipUnless(Jobs, 'Install API dependencies')
class JobTests(unittest.IsolatedAsyncioTestCase):
    async def test_cancel_before_start_and_retry(self):
        jobs = Jobs(None)
        j = jobs.start(Goal())
        with self.assertRaises(HTTPException):
            jobs.start(Goal())
        await jobs.stop()
        self.assertEqual(j['status'], 'cancelled')
        jobs.start(Goal())
        await jobs.stop()
        self.assertIsNone(jobs.active)

    async def test_timeout_cleanup_and_bounded_history(self):
        async def slow(*args):
            await asyncio.sleep(5)

        jobs = Jobs(None, slow, timeout=0.01)
        first = jobs.start(Goal())
        with self.assertLogs('turnbench', level='WARNING'):
            await jobs.task
        self.assertEqual(first['error'], 'TimeoutError')
        for _ in range(6):
            jobs.start(Goal())
            await jobs.stop()
        self.assertEqual(len(jobs.history), 5)
        with self.assertRaises(HTTPException):
            jobs.get(first['id'])

    async def test_routes(self):
        gate = asyncio.Event()

        async def fake(directory, goal, emit):
            emit('trial', {'seconds': 0.1})
            await gate.wait()
            return {'decision': {'choice': BASE}}

        app = create_app(lambda qs, adaptive: [])
        attach(app, None, runner=fake)
        h = {'x-turnbench-lab': '1'}
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://127.0.0.1') as c,
        ):
            self.assertEqual((await c.get('/lab')).status_code, 200)
            self.assertEqual((await c.get('/lab/reference')).status_code, 200)
            self.assertEqual((await c.post('/lab/jobs', json={})).status_code, 403)
            for bad in [{'clients': True}, {'clients': 256}, {'p95_ms': 0}, {'args': 'custom'}]:
                self.assertEqual((await c.post('/lab/jobs', headers=h, json=bad)).status_code, 422)
            j = await c.post('/lab/jobs', headers=h, json={})
            self.assertEqual(j.status_code, 202)
            path = '/lab/jobs/' + j.json()['id']
            self.assertEqual((await c.post('/lab/jobs', headers=h, json={})).status_code, 409)
            self.assertEqual((await c.get(path + '/export')).status_code, 409)
            gate.set()
            await app.state.lab.task
            self.assertEqual((await c.get(path + '/export')).json()['decision']['choice'], BASE)
            self.assertEqual((await c.get(path)).json()['status'], 'complete')
