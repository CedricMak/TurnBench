import unittest
from queue import Queue

import numpy as np

from t2_load import compare_runs, process, take


class LoadTests(unittest.TestCase):
    def test_coalescing(self):
        q = Queue()
        for i in range(36):
            q.put(i)
        self.assertEqual(take(q, 36, False), list(range(32)))
        self.assertEqual(take(q, 4, True), [32, 33, 34, 35])
        q.put(40)
        self.assertEqual(take(q, 12, False), [40])

    def test_final_partial_batch(self):
        rows = [(i, str(i), [i]) for i in range(35)]
        result = process(rows, 0, True, lambda batch: (list(map(int, batch)), 1))
        self.assertEqual(result['batch_hist'], {32: 1, 3: 1})
        self.assertEqual(result['hits'], [1]*35)
        self.assertEqual(result['top'], list(range(35)))
        self.assertEqual(result['replayed'], 2)
        self.assertGreaterEqual(result['p95_ms'], result['queue_p95_ms'])

    def test_compare_before_removing_reference(self):
        for order in [['adaptive-ready', 'fp-fixed'], ['fp-fixed', 'adaptive-ready']]:
            modes = {'fp-fixed': dict(hits=[1, 0, 1], top=[0, 2, 3]),
                     'adaptive-ready': dict(hits=[0, 1, 1], top=[1, 4, 3])}
            compare_runs({k: modes[k] for k in order})
            self.assertEqual(modes['fp-fixed']['changed'], 0)
            self.assertEqual(modes['adaptive-ready']['changed'], 2)
            self.assertEqual(modes['adaptive-ready']['quality']['lost'], [0])
            self.assertEqual(modes['adaptive-ready']['quality']['gained'], [1])

    def test_misaligned(self):
        with self.assertRaises(ValueError):
            compare_runs({'fp-fixed': dict(hits=[1], top=[0]), 'fp-ready': dict(hits=[], top=[])})

    def test_missing_output(self):
        with self.assertRaises(ValueError):
            process([(1, 'q', [1])], 0, False, lambda batch: (np.array([]), 0))

    def test_switch_responds_to_arrivals(self):
        from t2_load import ArrivalPolicy, schedule
        policy = ArrivalPolicy()
        self.assertFalse(policy.choose([0]))
        self.assertFalse(policy.choose(schedule(9, 100)))
        self.assertTrue(policy.choose([1+x for x in schedule(9, 300)]))
        self.assertFalse(policy.choose([2+x for x in schedule(9, 100)]))
        self.assertTrue(policy.choose([3]*32))
        self.assertEqual(len(policy.recent), 9)

    def test_segmented_load(self):
        from t2_load import schedule
        offsets = np.array(schedule(768, -1))
        self.assertEqual(len(offsets), 768)
        self.assertTrue((np.diff(offsets) >= 0).all())
        self.assertEqual(len(set(offsets[-192:])), 1)
        with self.assertRaises(ValueError):
            schedule(15, -1)

    def test_published_runs(self):
        import json
        from pathlib import Path
        from t2_load_report import render, followup
        first, second = [json.loads(Path(f'evidence/t2-{key}.json').read_text())
                         for key in ('load', 'switch')]
        self.assertEqual(first['index'], second['index'])
        self.assertEqual(first['candidate'], second['candidate'])
        self.assertEqual(first['threshold'], second['threshold'])
        for data in (first, second):
            for run in data['runs']:
                for row in run['modes'].values():
                    self.assertEqual(sum(int(k)*v for k, v in row['batch_hist'].items()), data['count'])
                    self.assertLessEqual(row['replayed'], row.get('adaptive_rows', data['count']))
                    self.assertLessEqual(row['queue_p95_ms'], row['p95_ms'])
        self.assertEqual(render(first)+'\n'+followup(second), Path('T2_LOAD.zh-CN.md').read_text())
