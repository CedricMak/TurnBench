import json
import unittest
from pathlib import Path
from threading import Event
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from batching import BatchQueue


def echo(xs):
    return [dict(value=x) for x in xs]


class QueueTests(unittest.TestCase):
    def test_parallel_clients(self):
        q=BatchQueue(echo,limit=4,wait_ms=10)
        try:
            with ThreadPoolExecutor(max_workers=8) as pool:
                rows=list(pool.map(lambda x:q.submit(x).result(timeout=3),range(32)))
            self.assertEqual([r['value'] for r in rows],list(range(32)))
            self.assertTrue(all(r['size']<=4 for r in rows))
        finally:
            q.close()

    def test_budget(self):
        q=BatchQueue(echo,budget_mib=200,memory=lambda:201)
        futures=[q.submit(i) for i in range(12)]
        q.close()
        self.assertTrue(all(f.result()['size']==1 for f in futures))

    def test_cancel_overflow_shutdown(self):
        gate=Event()
        started=Event()
        def slow(xs):
            started.set()
            gate.wait(timeout=2)
            return echo(xs)
        q=BatchQueue(slow,capacity=1)
        try:
            first=q.submit(1)
            self.assertTrue(started.wait(timeout=1))
            next_item=q.submit(2)
            with self.assertRaises(BufferError):
                q.submit(3)
            self.assertTrue(next_item.cancel())
        finally:
            gate.set()
            q.close()
        self.assertEqual(first.result()['value'],1)
        self.assertTrue(next_item.cancelled())
        with self.assertRaises(RuntimeError):
            q.submit(4)

    def test_failure_recovery(self):
        q=BatchQueue(lambda xs: [] if xs==[0] else echo(xs),limit=1)
        try:
            with self.assertRaises(ValueError):
                q.submit(0).result(timeout=1)
            self.assertEqual(q.submit(1).result(timeout=1)['value'],1)
        finally:
            q.close()

    def test_saved_runs(self):
        for path in ('batch.json','batch-fp32.json'):
            runs=json.loads(Path(path).read_text())['runs']
            self.assertEqual(len(runs),32)
            for run in runs:
                rows=run['rows']
                self.assertEqual(len(rows),72)
                self.assertAlmostEqual(run['p95'],np.percentile([r['latency_ms'] for r in rows],95))
                for r in rows:
                    self.assertAlmostEqual(r['queue_ms']+r['service_ms'],r['latency_ms'])
                    self.assertEqual(r['size'],sum(t['batch']==r['batch'] for t in rows))
                    self.assertLessEqual(r['size'],1 if run['policy']=='single' else 8)
                    if r['checked']:
                        self.assertEqual(run['policy'],'check')

    def test_monitor_recovery(self):
        samples=iter([None,100,101])
        def read():
            value=next(samples)
            if value is None:
                raise OSError('missing sample')
            return value
        q=BatchQueue(echo,limit=1,memory=read)
        try:
            with self.assertRaises(OSError):
                q.submit(1).result(timeout=1)
            self.assertEqual(q.submit(2).result(timeout=1)['value'],2)
        finally:
            q.close()

    def test_isolation(self):
        recorded=json.loads(Path('isolation.json').read_text())
        for precision, rows in recorded.items():
            self.assertEqual(len(rows),72)
            def changes(a,b):
                return {i for i,row in enumerate(rows) if row[a]['prediction']!=row[b]['prediction']}
            self.assertEqual(changes('padded','copies'),set())
            self.assertEqual(changes('single','padded'),{34} if precision=='int8' else set())
            self.assertEqual(changes('copies','mixed'),{21,27,32} if precision=='int8' else set())
