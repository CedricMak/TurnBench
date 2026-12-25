import unittest

import numpy as np

from t2_eval import metrics, paired, top10
from t2_prepare import partition


class T2Tests(unittest.TestCase):
    def test_normalized_disjoint_queries(self):
        texts = {'a': 'Ａ B', 'b': 'ab', 'c': 'one', 'd': 'two', 'e': 'excluded'}
        positive = {key: {1, 2} for key in texts if key != 'e'}
        parts = partition(texts, positive, (1, 1, 1))
        self.assertEqual(parts, partition(texts, dict(reversed(list(positive.items()))), (1, 1, 1)))
        ids = {row[0] for rows in parts.values() for row in rows}
        self.assertEqual(len(ids & {'a', 'b'}), 1)
        self.assertNotIn('e', ids)
        with self.assertRaises(ValueError):
            partition(texts, positive, (1, 1, 2))

    def test_top10_ties(self):
        order = top10(np.ones((1, 2)), np.ones((12, 2)))
        np.testing.assert_array_equal(order, [np.arange(10)])

    def test_multi_positive(self):
        scores = metrics([list(range(12))]*3, [[1, 4, 10], [10], [0]])
        np.testing.assert_allclose(scores, [[.5, 2/3, 0], [0, 0, 0], [1, 1, 1]])
        with self.assertRaises(ValueError):
            metrics([[0]], [[]])

    def test_paired_changes(self):
        a = np.array([[1., 1., 1.], [0., 0., 0.]])
        result = paired(a, a[::-1])
        self.assertEqual(result['hit1']['lost'], 1)
        self.assertEqual(result['hit1']['gained'], 1)
        self.assertEqual(result['hit1']['change'], 0)
        self.assertEqual(paired(a, a)['mrr10']['ci95'], [0, 0])

    def test_recorded_gates(self):
        import json
        from pathlib import Path
        from cpu_search import eligible
        data = json.loads(Path('evidence/t2-result.json').read_text())
        for row in data['timing']:
            for key in ('original', 'mixed'):
                self.assertEqual(len(row[key]['ms']), 16)
                self.assertAlmostEqual(row[key]['p95'], np.percentile(row[key]['ms'], 95))
            self.assertEqual(row['pass'], eligible(row['original'], dict(row['mixed'], ok=True)))
        for key in ['validation', 'test']:
            row = data[key]
            self.assertEqual(len(row['relative_l2'])*32, row['n'])
            hit = row['metrics']['hit1']
            self.assertAlmostEqual(hit['change']*row['n'], hit['gained']-hit['lost'])
        self.assertEqual(data['selection'], 'original')
