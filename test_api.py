import asyncio
from threading import Event
import unittest
from unittest.mock import patch

try:
    import fastapi
except ImportError:
    fastapi = None
if fastapi:
    import httpx
    from turn_api import BatchSearch, create_app, Scheduler, Search


def fake(texts, adaptive):
    return [([q, 'second'], adaptive) for q in texts]


@unittest.skipUnless(fastapi, 'install requirements-api.txt for HTTP tests')
class ServiceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.app = create_app(fake, mode='adaptive')
        self.life = self.app.router.lifespan_context(self.app)
        await self.life.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url='http://test')

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.life.__aexit__(None, None, None)

    async def test_routes(self):
        self.assertIn('TurnBench', (await self.client.get('/')).text)
        r = await self.client.post('/search', json={'query': 'private-123', 'k': 1})
        self.assertEqual(r.json(), dict(ids=['private-123'], path='replay', batch=1))
        self.assertTrue((await self.client.get('/health')).json()['ready'])
        metrics = (await self.client.get('/metrics')).text
        self.assertIn('turnbench_requests_total{status="ok"} 1.0', metrics)
        self.assertNotIn('private-123', metrics)

    async def test_bulk_isolation(self):
        replies = await asyncio.gather(
            self.client.post('/search', json={'query': 'single'}),
            self.client.post('/batch', json={'queries': ['z', 'a', 'z'], 'k': 1}),
            self.client.post('/batch', json={'queries': ['b', 'c']}))
        self.assertEqual(replies[0].json()['batch'], 1)
        for reply, expected in zip(replies[1:], [['z', 'a', 'z'], ['b', 'c']]):
            rows = reply.json()['results']
            self.assertEqual([row['ids'][0] for row in rows], expected)
            self.assertEqual({row['batch'] for row in rows}, {len(expected)})
        self.assertEqual(replies[1].json()['results'][0]['ids'], ['z'])
        self.assertNotIn('single', (await self.client.get('/profile')).text)
        self.assertIn('/batch', (await self.client.get('/calibration')).text)

    async def test_explicit_reference_is_isolated(self):
        async def send(value):
            return await self.client.post('/batch', json=dict(queries=['q'], k=1, force_fp32=value))
        replies = await asyncio.gather(send(True), send(False), send('true'))
        self.assertEqual([r.json()['results'][0]['path'] for r in replies[:2]], ['fp', 'replay'])
        self.assertEqual(replies[2].status_code, 422)

    async def test_t2_top_k_guard(self):
        for flags, path in [({}, 'fp'), ({'experimental_t2': True}, 'replay'),
                            ({'experimental_t2': True, 'force_fp32': True}, 'fp')]:
            r = await self.client.post('/batch', json=dict(queries=['q'], k=3, **flags))
            self.assertEqual(r.json()['results'][0]['path'], path)
        r = await self.client.post('/search', json={'query':'q', 'k':2})
        self.assertEqual(r.json()['path'], 'fp')

    async def test_bulk_validation(self):
        for rows in ([], ['q', ' '], ['a']*33, ['a'*1025], [42]):
            r = await self.client.post('/batch', json={'queries': rows})
            self.assertEqual(r.status_code, 422)
        r = await self.client.post('/batch', json={'queries': ['a'*1024]*17})
        self.assertEqual(r.status_code, 413)

    async def test_reachable_batches(self):
        model = type('Model', (), {'approved': {1: 0., 4: 0.}, 'disabled': {}})()
        app = create_app(model, mode='auto', capacity=2, limit=8)
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as c:
                profile = (await c.get('/profile')).json()
                self.assertEqual(profile['active_batches'], [1])
                self.assertEqual(profile['batch_limit'], 2)
                self.assertIn('turnbench_auto_sizes 1.0', (await c.get('/metrics')).text)
                self.assertEqual((await c.post('/batch', json={'queries': ['a']*3})).status_code, 422)

    async def test_limits(self):
        for req in [{'query': ' '}, {'query': 'a', 'k': 11}, {'query': 'a', 'timeout_ms': 0},
                    {'query': 'x', 'k': True}, {'query': 'a'*1025}]:
            self.assertEqual((await self.client.post('/search', json=req)).status_code, 422)
        self.assertEqual((await self.client.post('/search', json={'query': 'z'*20000})).status_code, 413)

    async def test_order(self):
        results = await asyncio.gather(*(self.client.post('/search', json={'query': str(i)})
                                         for i in range(40)))
        self.assertEqual([r.json()['ids'][0] for r in results], list(map(str, range(40))))
        self.assertLessEqual(max(r.json()['batch'] for r in results), 32)

    async def test_overload_timeout_and_drain(self):
        gate, entered = Event(), Event()

        def slow(texts, adaptive):
            entered.set()
            gate.wait(2)
            return fake(texts, adaptive)

        s = Scheduler(slow, 'fp', 1, 1)
        async def send(timeout=2):
            return await s.search(Search(query='hello'), timeout)
        try:
            first = asyncio.create_task(send())
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            queued = asyncio.create_task(send(.1))
            await asyncio.sleep(0)
            with self.assertRaises(fastapi.HTTPException) as ex:
                await send()
            self.assertEqual(ex.exception.status_code, 429)
            with self.assertRaises(fastapi.HTTPException) as ex:
                await queued
            self.assertEqual(ex.exception.status_code, 504)
            self.assertFalse(s.queue)
            last = asyncio.create_task(send())
            await asyncio.sleep(0)
            gate.set()
            await s.close()
            self.assertEqual(await first, await last)
            with self.assertRaises(fastapi.HTTPException) as ex:
                await send()
            self.assertEqual(ex.exception.status_code, 503)
        finally:
            gate.set()
            await s.close()

    async def test_failure_does_not_kill_worker(self):
        def bad(texts, adaptive):
            raise ValueError('never expose')
        s = Scheduler(bad, 'fp', 2, 1)
        try:
            with self.assertLogs('turnbench', level='ERROR'), self.assertRaises(fastapi.HTTPException) as ex:
                await s.search(Search(query='x'), 1)
            self.assertEqual(ex.exception.status_code, 503)
            s.infer = fake
            self.assertEqual((await s.search(Search(query='x'), 1))['path'], 'fp')
        finally:
            await s.close()


@unittest.skipUnless(fastapi, 'install requirements-api.txt for HTTP tests')
class QueueRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def test_expired_batch_releases_capacity_before_timer_callback(self):
        entered, release = Event(), Event()
        calls = []

        def infer(texts, adaptive):
            calls.append(texts)
            entered.set()
            release.wait(3)
            return fake(texts, adaptive)

        s = Scheduler(infer, 'fp', 3, 2, 'hybrid')
        self.addAsyncCleanup(s.close)
        # Advance only the scheduler clock. asyncio's timer is still pending.
        with patch('turn_api.monotonic', return_value=1) as clock:
            active = asyncio.create_task(s.search(Search(query='active'), 5))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                waiting = asyncio.create_task(s.search(Search(query='first'), 5))
                expired = asyncio.create_task(s.search(BatchSearch(queries=['old', 'old']), 1))
                await asyncio.sleep(0)
                self.assertEqual(len(s.queue), 3)
                clock.return_value = 3
                fresh = asyncio.create_task(s.search(BatchSearch(queries=['new', 'new']), 5))
                await asyncio.sleep(0)
            finally:
                release.set()
            results = await asyncio.gather(active, waiting, expired, fresh, return_exceptions=True)
        self.assertEqual(results[2].status_code, 504)
        self.assertEqual(calls, [['active'], ['first'], ['new', 'new']])
        self.assertEqual(len(results[3]['results']), 2)
        self.assertEqual(s.registry.get_sample_value('turnbench_requests_total', {'status': 'timeout'}), 1)

    async def test_coalesced_failure_respects_independent_deadlines(self):
        with patch('turn_api.monotonic', return_value=1) as clock:
            def fail(texts, adaptive):
                clock.return_value = 3
                raise ValueError('backend unavailable')

            s = Scheduler(fail, 'fp', 2, 2, 'hybrid')
            self.addAsyncCleanup(s.close)
            req = Search(query='same')
            with self.assertLogs('turnbench', level='ERROR'):
                errors = await asyncio.gather(s.search(req, 1), s.search(req, 5), return_exceptions=True)
            self.assertEqual([e.status_code for e in errors], [504, 503])
            self.assertEqual(s.registry.get_sample_value('turnbench_coalesced_total'), 1)
            self.assertEqual(s.registry.get_sample_value('turnbench_inflight'), 0)

    async def test_auto_route_error_fails_only_one_dispatch(self):
        class Model:
            healthy = False

            def allows(self, size, k):
                if not self.healthy:
                    raise ValueError('private detail')
                return False

            __call__ = staticmethod(fake)

        model = Model()
        s = Scheduler(model, 'auto', 2, 2)
        self.addAsyncCleanup(s.close)
        req = BatchSearch(queries=['a', 'b'])
        with self.assertLogs('turnbench', level='ERROR') as logs, self.assertRaises(fastapi.HTTPException) as exc:
            await s.search(req, 2)
        self.assertEqual(exc.exception.status_code, 503)
        self.assertNotIn('private detail', str(logs.output))
        self.assertFalse(s.task.done())
        model.healthy = True
        reply = await s.search(req, 2)
        self.assertEqual([r['ids'][0] for r in reply['results']], req.queries)


class BundleTests(unittest.TestCase):
    def test_untrusted_tar_name(self):
        import io
        from pathlib import Path
        import tempfile
        import tarfile
        from seed_bundle import unpack
        with tempfile.TemporaryDirectory() as d:
            payload = io.BytesIO()
            with tarfile.open(fileobj=payload, mode='w') as archive:
                archive.addfile(tarfile.TarInfo('../outside'))
            payload.seek(0)
            with self.assertRaises(ValueError):
                unpack(payload, Path(d))

    def test_duplicate_ids(self):
        from seed_bundle import validate
        for items in [[], [['a', 'x'], ['a', 'y']], [['a', ''], ['b', 'x']]]:
            with self.assertRaises(ValueError):
                validate(items)
        validate([['a', 'text one'], ['b', 'text two']])

    def test_model_integrity(self):
        if not fastapi:
            self.skipTest('install requirements-api.txt')
        import json
        from pathlib import Path
        import tempfile
        from turn_api import Retriever
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root/'manifest.json').write_text(json.dumps(dict(files={'fp32.onnx': 'wrong'})))
            (root/'fp32.onnx').write_bytes(b'untrusted')
            with self.assertRaisesRegex(ValueError, 'digest'):
                Retriever(root, 'fp')


class RecordedHTTPTests(unittest.TestCase):
    def test_evidence_alignment(self):
        import json
        import numpy as np
        from pathlib import Path
        report = json.loads(Path('evidence/http.json').read_text())
        self.assertEqual({(r['rep'], r['concurrency']) for r in report['runs']},
                         {(i, c) for i in range(4) for c in [1, 8, 32]})
        for row in report['runs']:
            self.assertEqual(row['compared'], 160)
            self.assertEqual(row['changed'], 0)
            for mode in ['fp', 'switch']:
                stats = row[mode]
                self.assertEqual(stats['failures'], 0)
                self.assertEqual(sum(stats['paths'].values()), len(stats['ms']))
                self.assertAlmostEqual(stats['p95'], np.percentile(stats['ms'], 95))
        self.assertEqual(report['failure_checks']['recovery'], 200)
