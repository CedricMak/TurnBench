import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from corpus_profile import boundary, qualifies, selective, validate_queries, blocks


class Tokenizer:
    def encode(self, text):
        return SimpleNamespace(ids=list(map(ord, text[:64])))


class ProfileTests(unittest.TestCase):
    def test_published_gates(self):
        for name in ('demo', 'subset'):
            report = json.loads(Path(f'evidence/corpus-{name}.json').read_text())
            for row in report['batches'].values():
                for trial in row['trials']:
                    for stats in trial.values():
                        self.assertEqual(len(stats['ms']), 20)
                        for percentile in (50, 95):
                            self.assertAlmostEqual(stats[f'p{percentile}'], np.percentile(stats['ms'], percentile))
                self.assertEqual(row['approved'], qualifies(row))

    def test_no_overlap(self):
        data = json.loads(Path('demo/queries.json').read_text())
        validate_queries(data, Tokenizer())
        data['calibration'][0] = 'ＡＢＣ'
        data['validation'][1] = 'a b c'
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_queries(data, Tokenizer())
        data['calibration'][0] = 'q'*64+'x'
        data['validation'][1] = 'q'*64+'y'
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            validate_queries(data, Tokenizer())

    def test_prefix_and_cutoff(self):
        a = np.array([[.3, .6, .7, .99], [.2, .3, .7, .7]])
        np.testing.assert_allclose(boundary(a, 1), [.29, 0])
        np.testing.assert_allclose(boundary(a, 2), [.1, 0])
        np.testing.assert_allclose(boundary(a, 10), [.1, 0])

    def test_gate(self):
        row = dict(changed=0, max_l2=.02, trials=[
            dict(fp=dict(p50=9, p95=10), adaptive=dict(p50=8, p95=9.5)) for _ in range(2)])
        self.assertTrue(qualifies(row))
        self.assertFalse(qualifies(dict(row, trials=row['trials'][:1])))
        self.assertFalse(qualifies(dict(row, changed=1)))
        self.assertFalse(qualifies(dict(row, max_l2=.02001)))
        row['trials'][1]['adaptive']['p95'] = 9.51
        self.assertFalse(qualifies(row))

    def test_batches(self):
        groups = list(blocks(list(range(33)), 32))
        self.assertEqual([len(g) for g, _ in groups], [32, 32])
        self.assertEqual([i for batch, n in groups for i in batch[:n]], list(range(33)))

    def test_partial_replay(self):
        def run(session, feed, index):
            tensors = np.ones((len(feed['id']), 2, 4))
            scores = np.array([[.8, .7, .69], [.8, .5, .2]])[feed['id']]
            return tensors, np.argsort(-scores), scores
        with patch('corpus_profile.rank', side_effect=run) as mock:
            _, _, mask = selective('fp', 'mixed', {'id': np.arange(2)}, None, 2, .02)
        self.assertEqual(mask.tolist(), [True, False])
        self.assertEqual(mock.call_args.args[0], 'fp')
        self.assertEqual(mock.call_args.args[1]['id'].tolist(), [0])


try:
    import fastapi
except ImportError:
    fastapi = None


@unittest.skipUnless(fastapi, 'Install requirements-api.txt')
class GuardTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from turn_api import Retriever
        m = object.__new__(Retriever)
        m.profile = {'k': 3}
        m.approved, m.disabled, m.audits, m.calls = {1: .01, 4: .003}, {}, {}, {}
        m.fp, m.quant, m.index = object(), object(), None
        self.model = m
        self.values = np.ones((1, 1, 3))
        self.base = np.array([[0, 1, 2]])
        self.mask = np.array([False])

    def test_rank_mismatch_returns_baseline(self):
        m = self.model
        with patch('turn_api.selective', return_value=(self.values, np.array([[0, 2, 1]]), self.mask)), \
                patch('turn_api.rank', return_value=(self.values, self.base, None)):
            result, mask = m.checked({}, 1)
        self.assertIsNone(mask)
        self.assertTrue(np.array_equal(result, self.base))
        self.assertFalse(m.allows(1, 1))
        self.assertTrue(m.allows(4, 3))
        self.assertFalse(m.allows(4, 4))

    def test_recheck_interval(self):
        m = self.model
        with patch('turn_api.selective', return_value=(self.values, self.base, self.mask)), \
                patch('turn_api.rank', return_value=(self.values, self.base, None)) as check:
            for _ in range(64):
                m.checked({}, 1)
            self.assertEqual(check.call_count, 1)
            check.return_value = (self.values*2, self.base, None)
            self.assertIsNone(m.checked({}, 1)[1])
            self.assertEqual(check.call_count, 2)
            self.assertEqual(m.disabled[1], 'runtime_drift')

    def test_failure_disables_all(self):
        with patch('turn_api.selective', side_effect=RuntimeError('simulated')), \
                patch('turn_api.rank', return_value=(self.values, self.base, None)):
            self.assertIsNone(self.model.checked({}, 1)[1])
        self.assertFalse(self.model.approved)

    async def test_widest_k_controls_batch(self):
        from turn_api import Scheduler, Search
        class Fake:
            approved, disabled = {4: .01}, {}
            def allows(self, size, k):
                return size == 4 and k <= 3
            def __call__(self, texts, adaptive):
                return [([str(i) for i in range(10)], False) for _ in texts]
        s = Scheduler(Fake(), 'auto', 32, 32)
        try:
            for ks, path in [([1, 2, 3, 4], 'fp'), ([1, 2, 3, 1], 'int8'), ([1, 2], 'fp')]:
                results = await asyncio.gather(*(s.search(Search(query='query', k=k), 2) for k in ks))
                self.assertEqual([len(r['ids']) for r in results], ks)
                self.assertEqual({r['path'] for r in results}, {path})
        finally:
            await s.close()
