import unittest

import numpy as np

from t2_replay import fit, replay, gaps, assess


class Encoder:
    def __init__(self, values):
        self.values = np.array(values, dtype='float32')
        self.seen = []

    def run(self, names, feed):
        ids = feed['input_ids'][:, 0]
        self.seen.append(ids.tolist())
        return [self.values[ids, None, :].copy()]


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.fp = Encoder([[0, 1], [0, 1], [1, 0]])
        self.int8 = Encoder([[1, 1], [0, 1], [1, 1]])
        self.feed = {'input_ids': np.arange(3)[:, None]}
        self.index = np.eye(2)

    def test_threshold_cap(self):
        margins = np.array([.01, .02, .03, .04, .05, .06])
        self.assertIsNone(fit(margins, margins < 0))
        self.assertAlmostEqual(fit(margins, margins > .03), .02)
        self.assertAlmostEqual(fit(margins, margins < .02), .01)

    def test_scatter_and_ties(self):
        values, ranks, mask = replay(self.fp, self.int8, self.feed, self.index, 0)
        self.assertEqual(self.fp.seen, [[0, 2]])
        self.assertEqual(mask.tolist(), [True, False, True])
        self.assertEqual(ranks[:, 0].tolist(), [1, 1, 0])
        np.testing.assert_array_equal(values[:, 0], self.fp.values)

    def test_disabled(self):
        _, ranks, mask = replay(self.fp, self.int8, self.feed, self.index, None)
        self.assertEqual(self.fp.seen, [])
        self.assertFalse(mask.any())
        self.assertEqual(ranks[:, 0].tolist(), [0, 1, 0])

    def test_recovery_counts(self):
        row = assess(self.fp, self.int8, [self.feed], [[1], [1], [0]], self.index, 0)
        self.assertEqual(row['replayed'], 2)
        self.assertEqual(row['recovered'], 1)
        self.assertFalse(row['int8']['passed'])
        self.assertTrue(row['adaptive']['passed'])

    def test_sorted_gap(self):
        values = np.array([[.2, .1, .7]])
        np.testing.assert_allclose(gaps(values, np.array([[2, 0, 1]])), [.5])

    def test_recorded_evidence(self):
        import json
        from pathlib import Path
        data = json.loads(Path('evidence/t2-replay.json').read_text())
        self.assertEqual(len(data['timing']), 5)
        for trial in data['timing']:
            for key in ('original', 'adaptive'):
                row = trial[key]
                self.assertEqual(len(row['ms']), 64)
                self.assertAlmostEqual(row['p95'], np.percentile(row['ms'], 95))
            a, b = trial['original'], trial['adaptive']
            self.assertEqual(trial['passed'], b['p50'] < a['p50'] and b['p95'] <= .85*a['p95'])
        for split in ['validation', 'test']:
            r = data[split]
            self.assertEqual(r['replayed'], sum(r['per_batch']))
            self.assertEqual(r['n'], 32*len(r['per_batch']))
            self.assertEqual(r['int8']['metrics']['hit1']['lost']-r['recovered'],
                             r['adaptive']['metrics']['hit1']['lost'])
            self.assertEqual(r['adaptive']['changed_top1'], 0)
            self.assertFalse(r['adaptive']['passed'])
        self.assertEqual(data['selection'], 'original')
