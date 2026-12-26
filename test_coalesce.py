"""Queue isolation and cancellation checks without models or network."""
import asyncio
from threading import Event
import unittest

from serving_config import validate_config

try:
    from fastapi import HTTPException
    from turn_api import BatchSearch, Scheduler, Search
except ImportError as exc:
    if exc.name not in ('fastapi', 'prometheus_client'):
        raise
    Scheduler = None


def ranked(texts, adaptive):
    return [([q, 'two', 'three'], False) for q in texts]


class ConfigTests(unittest.TestCase):
    def test_fp_only(self):
        validate_config('fp', 'ort-passive', 'coalesce', 4)
        for mode in ('auto', 'adaptive', 'switch'):
            with self.assertRaises(ValueError):
                validate_config(mode, 'ort', 'coalesce')


@unittest.skipUnless(Scheduler, 'Install API dependencies')
class CoalescingTests(unittest.IsolatedAsyncioTestCase):
    def scheduler(self, infer, capacity=32, limit=16, dispatch='coalesce'):
        scheduler = Scheduler(infer, 'fp', capacity, limit, dispatch)
        self.addAsyncCleanup(scheduler.close)
        return scheduler

    async def test_exact_text_and_independent_k(self):
        calls = []
        def infer(texts, adaptive):
            calls.append(list(texts))
            infer.input_stats = len(texts), len(texts)*3, len(texts)*2048
            return ranked(texts, adaptive)
        s = self.scheduler(infer)
        texts = ['A', 'a', 'A', 'Ａ', 'A ', ' A', 'a']
        replies = await asyncio.gather(*(s.search(Search(query=q, k=i%3+1), 3)
                                         for i, q in enumerate(texts)))
        self.assertEqual(calls, [['A','a','Ａ','A ',' A']])
        for i, (q, r) in enumerate(zip(texts, replies, strict=True)):
            self.assertEqual(r, {'ids': [q,'two','three'][:i%3+1], 'batch': 5, 'path':'fp'})
        get = s.registry.get_sample_value
        self.assertEqual(get('turnbench_coalesced_total'), 2)
        self.assertEqual(get('turnbench_batch_rows_sum'), 5)
        self.assertEqual(get('turnbench_routes_total', {'path':'fp'}), 7)
        self.assertEqual(get('turnbench_fp_output_bytes_total'), 5*2048)
        await s.search(Search(query='A'), 3)
        self.assertEqual(calls[-1], ['A'])

    async def test_no_crossing_batch_boundaries_or_reference(self):
        calls = []
        class Infer:
            def __call__(self, texts, adaptive):
                calls.append(('fp',len(texts)))
                return ranked(texts, adaptive)

            def reference(self, texts, adaptive):
                calls.append(('original',len(texts)))
                return ranked(texts, adaptive)
        s = self.scheduler(Infer(), limit=3)
        single = Search(query='same')
        repeated = BatchSearch(queries=['same']*3)
        reference = BatchSearch(queries=['same']*2, force_fp32=True)
        replies = await asyncio.gather(*(s.search(req, 3) for req in
            [single, single, repeated, single, reference, single, single, single, single]))
        self.assertEqual(calls, [('fp',1), ('fp',3), ('fp',1), ('original',2), ('fp',1), ('fp',1)])
        self.assertEqual([row['batch'] for row in replies[2]['results']], [3]*3)
        self.assertEqual([row['batch'] for row in replies[4]['results']], [2]*2)
        self.assertEqual(s.registry.get_sample_value('turnbench_coalesced_total'), 3)

    async def test_timeout_and_cancel_do_not_cancel_a_peer_or_bypass_capacity(self):
        entered, release = Event(), Event()
        calls = []
        def blocked(texts, adaptive):
            calls.append(list(texts))
            entered.set()
            release.wait(5)
            return ranked(texts, adaptive)
        s = self.scheduler(blocked, capacity=3)
        req = Search(query='same')
        try:
            tasks = [asyncio.create_task(s.search(req, t)) for t in (3,.1,3)]
            self.assertTrue(await asyncio.to_thread(entered.wait, 2))
            tasks[0].cancel()
            with self.assertRaises(asyncio.CancelledError):
                await tasks[0]
            with self.assertRaises(HTTPException) as caught:
                await tasks[1]
            self.assertEqual(caught.exception.status_code, 504)
            queued = asyncio.create_task(s.search(BatchSearch(queries=['same']*3), 3))
            await asyncio.sleep(0)
            with self.assertRaises(HTTPException) as caught:
                await s.search(req, 3)
            self.assertEqual(caught.exception.status_code, 429)
            queued.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await queued
            self.assertEqual(len(s.queue), 0)
        finally:
            release.set()
        self.assertEqual((await tasks[2])['ids'][0], 'same')
        self.assertEqual(calls, [['same']])

    async def test_failure_fans_out_and_next_dispatch_recovers(self):
        def missing(texts, adaptive):
            return []
        s = self.scheduler(missing)
        with self.assertLogs('turnbench', level='ERROR') as logs:
            errors = await asyncio.gather(*(s.search(Search(query='private text'), 3) for i in range(3)),
                                          return_exceptions=True)
        self.assertEqual([e.status_code for e in errors], [503]*3)
        self.assertNotIn('private text', str(logs.output))
        s.infer = ranked
        self.assertEqual((await s.search(Search(query='new'), 3))['ids'][0], 'new')

    async def test_existing_dispatch_modes_preserve_physical_rows(self):
        for policy in ('fifo', 'length'):
            s = self.scheduler(ranked, dispatch=policy)
            out = await asyncio.gather(*(s.search(Search(query='x'), 3) for i in range(4)))
            self.assertEqual([r['batch'] for r in out], [4]*4)
            self.assertEqual(s.registry.get_sample_value('turnbench_coalesced_total'), 0)
