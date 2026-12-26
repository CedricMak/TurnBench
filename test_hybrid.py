"""Adaptive queue invariants and process counter checks."""

import asyncio
import random
import unittest
from collections import deque

try:
    from cpu_trials import switches
    from turn_api import BatchSearch, Pending, Scheduler, Search, take_ready
except ImportError as exc:
    if exc.name not in ('fastapi', 'uvicorn', 'httpx', 'prometheus_client'):
        raise
    Scheduler = None


@unittest.skipUnless(Scheduler, 'Install API dependencies')
class HybridTests(unittest.IsolatedAsyncioTestCase):
    def items(self, texts):
        loop = asyncio.get_running_loop()
        return deque(Pending(q, 3, 0, 1, loop.create_future()) for q in texts)

    async def test_clustering_keeps_oldest_and_forces_the_remainder(self):
        queue = self.items(['a', 'b', 'a', 'b', 'c', 'd'])
        self.assertEqual([j.query for j in take_ready(queue, 2, 'hybrid', 0)], ['a', 'a'])
        self.assertTrue(queue[0].deferred)
        queue[1].future.cancel()
        self.assertEqual([j.query for j in take_ready(queue, 2, 'hybrid', 0)], ['b', 'c'])

    async def test_deadline_and_explicit_boundaries(self):
        queue = self.items(['a', 'b', 'a', 'b'])
        queue[-1].deadline = 0.025
        self.assertEqual([j.query for j in take_ready(queue, 2, 'hybrid', 0)], ['a', 'b'])
        queue = self.items(['a', 'b', 'a', 'b'])
        queue[2].group = queue[3].group = object()
        self.assertEqual([j.query for j in take_ready(queue, 2, 'hybrid', 0)], ['a', 'b'])
        self.assertEqual(len(queue), 2)

    async def test_random_arrivals_never_lose_or_starve_a_live_request(self):
        rng = random.Random(9)
        for limit in (1, 2, 3, 7, 16, 32):
            queue = self.items([rng.choice('abc') * rng.randint(1, 64) for _ in range(200)])
            while queue:
                old = list(queue)
                skipped = [j for j in old if j.deferred]
                live = take_ready(queue, limit, 'hybrid', 0)
                self.assertIs(old[0], live[0])
                self.assertEqual(len(live), min(limit, len(old)))
                self.assertCountEqual(map(id, old), map(id, [*live, *queue]))
                self.assertTrue(all(j in live for j in skipped))

    async def test_mapping_and_full_batch_preservation(self):
        calls = []

        def infer(texts, adaptive):
            calls.append(texts)
            return [([t, 'end'], False) for t in texts]

        s = Scheduler(infer, 'fp', 32, 2, 'hybrid')
        self.addAsyncCleanup(s.close)
        reqs = [Search(query=t, k=i % 2 + 1) for i, t in enumerate('abab')]
        results = await asyncio.gather(
            *(s.search(q, 2) for q in reqs), s.search(BatchSearch(queries=['z', 'z']), 2)
        )
        self.assertEqual([r['ids'] for r in results[:-1]], [['a'], ['b', 'end']] * 2)
        self.assertEqual(calls, [['a'], ['b'], ['z', 'z']])

    async def test_native_thread_affinity_and_shutdown(self):
        import threading

        threads = []

        def infer(texts, adaptive):
            threads.append(threading.current_thread())
            return [([t], False) for t in texts]

        s = Scheduler(infer, 'fp', 8, 1, 'hybrid')
        try:
            for _ in range(24):
                await s.search(Search(query='ping'), 2)
            self.assertEqual(len(set(threads)), 1)
            self.assertTrue(threads[0].name.startswith('turnbench-infer'))
        finally:
            await s.close()
        self.assertFalse(threads[0].is_alive())

    def test_thread_snapshots(self):
        self.assertIsNone(switches({}, {}))
        delta = switches({'0': [1, 5, 200, 30], '1': [1, 1]}, {'0': [3, 8, 300, 50], '2': [2, 2]})
        self.assertEqual(delta['matched'], 1)
        self.assertEqual(delta['voluntary'], 2)
        self.assertEqual(delta['involuntary'], 3)
        self.assertEqual(delta['runnable_wait_ms'], 0.00002)
