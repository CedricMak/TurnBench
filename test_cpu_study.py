"""Numerical invariants and offline audits. No downloads in CI."""
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from batch_bench import compare as http_compare, verdict
from ordered_replay import (K, evaluate, fit_cutoffs, full_sort, margins, ordered, paired_difference,
                            quality_ok)
from replay_core import stable_topk
from shape_bench import compile_cpu, compare, KEYS, measure, ORDERS, SIZES
from t2_prepare import digest


def evidence(name):
    return json.loads(Path(f'evidence/{name}.json').read_text())


class ExactSelection(unittest.TestCase):
    def test_reference_and_input_unchanged(self):
        rng = np.random.default_rng(2026)
        for dtype in (np.float32, np.float64):
            for n in (1, 6, 128, 129, 257, 8192):
                x = rng.normal(size=(16, n)).astype(dtype)
                x[::2] = x[::2].round(1)
                x[0] = -0.
                x[0, ::2] = 0.
                before = x.copy()
                expected = np.argsort(-x, axis=1, kind='stable')
                for k in (1, 3, 10, 11, n-1 if n > 1 else 1, n+1):
                    np.testing.assert_array_equal(stable_topk(x, k), expected[:, :k])
                np.testing.assert_array_equal(x, before)

    def test_ties_at_and_inside_cutoff(self):
        x = np.zeros((3, 512))
        x[:, [40, 20, 45]] = 1
        x[0, [501, 511]] = 2
        x[1, [35, 44]] = 1
        x[2, 511] = np.nextafter(1., 2.)
        np.testing.assert_array_equal(stable_topk(x, 3), [[501,511,20], [20,35,40], [511,20,40]])

    def test_invalid(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                stable_topk(np.array([[value]]))
        for x in (np.empty((1, 0)), np.ones(3), np.ones((1, 2), dtype=int)):
            with self.assertRaises(ValueError):
                stable_topk(x)


class ReplayStudy(unittest.TestCase):
    def test_set_crossings_and_cutoff(self):
        ref = np.tile(np.arange(K), (2, 1))
        ids = ref.copy()
        ids[0, :2] = [1, 0]
        ids[1, -1] = K
        gaps = np.arange(1., 21.).reshape(2, K)
        cuts, counts = fit_cutoffs(ref, ids, gaps)
        self.assertEqual(counts.tolist(), [1]+[0]*8+[1])
        self.assertEqual(cuts.tolist(), [1]+[0]*8+[20])
        with self.assertRaises(ValueError):
            margins(gaps, ids)
        with self.assertRaises(ValueError):
            fit_cutoffs(ref, ids, -gaps)

    def test_only_boundary_tie_replays(self):
        scores = np.tile(np.arange(11., 0., -1), (3, 1))
        scores[1, -1] = scores[1, -2]
        def fake(session, feed, index, k=K):
            x = scores[feed['id']]
            return x[:, None, :], stable_topk(x, k), x
        with patch('ordered_replay.rank', side_effect=fake) as run:
            _, ids, mask = ordered('fp', 'q', {'id':np.arange(3)}, None, np.zeros(K))
            self.assertEqual(mask.tolist(), [False, True, False])
            self.assertEqual(run.call_args.args[1]['id'].tolist(), [1])
            np.testing.assert_array_equal(ids, full_sort(scores))

    def test_end_to_end_small_index(self):
        from test_replay import Encoder
        vectors = np.eye(16, dtype=np.float32)
        feed = {'input_ids': np.arange(16)[:, None]}
        fp, q = Encoder(vectors), Encoder(vectors[::-1])
        labels = [[i] for i in range(16)]
        report = evaluate(fp, q, vectors, [feed], labels, 0., np.zeros(K), True)
        self.assertEqual(report['paths']['full']['hit1'], 1.)
        self.assertEqual(report['paths']['legacy']['hit1'], 0.)
        self.assertEqual(report['paths']['ordered']['hit1'], 1.)
        self.assertEqual(report['paths']['ordered']['replayed'], 16)

    def test_legacy_failure_and_replay_cost(self):
        r = evidence('ordered')
        self.assertEqual(r['calibration']['n'], 512)
        self.assertEqual(len(r['calibration']['cutoffs']), K)
        for split, n in [('validation', 512), ('regression', 896)]:
            rows = r[split]['paths']
            self.assertEqual(r[split]['queries'], n)
            for key in ('ordered', 'legacy'):
                row = rows[key]
                self.assertEqual(row['replayed'], sum(row['per_batch']))
                self.assertEqual(row['replay_fraction'], row['replayed']/n)
                self.assertEqual(row['max_l2'], max(row['relative_l2']))
                self.assertEqual(row['changed_by_prefix'], sorted(row['changed_by_prefix']))
            self.assertTrue(quality_ok(rows['ordered']))
            self.assertEqual(rows['ordered']['replayed'], n)
            self.assertFalse(quality_ok(rows['legacy']))
        for key in ('legacy', 'ordered'):
            self.assertFalse(rows[key]['screen_pass'])
        for x in [*r['regression']['selection_ms'].values(), *(v['timing_ms'] for v in rows.values())]:
            check_times(self, x, 56)

    def test_confirmation(self):
        x = evidence('confirmation')
        self.assertEqual(x['inputs'], evidence('ordered')['inputs'])
        c = x['confirmation']
        self.assertEqual(c['changed'], 0)
        self.assertEqual(len(c['blocks']), 4)
        for block in c['blocks']:
            for v in block.values():
                check_times(self, v, 56)
        difference = paired_difference(c['blocks'])
        self.assertEqual(difference['batch_groups'], 56)
        np.testing.assert_allclose(difference['ci95_ms'], c['difference']['ci95_ms'])
        self.assertAlmostEqual(difference['median_ms'], c['difference']['median_ms'])


def check_times(test, data, n):
    test.assertEqual(len(data['ms']), n)
    test.assertGreater(min(data['ms']), 0)
    for p in (50, 95):
        test.assertAlmostEqual(np.percentile(data['ms'], p), data[f'p{p}'])


class ShapeStudy(unittest.TestCase):
    def test_placement(self):
        for devices in ([], ['GPU'], ['CPU', 'GPU']):
            core = Mock()
            core.compile_model.return_value.get_property.return_value = devices
            with self.assertRaisesRegex(ValueError, 'placement'):
                compile_cpu(core, 'fp32.onnx')

    def test_shape_comparison(self):
        x = np.eye(3, dtype=np.float32)
        for y in (x.astype(float), x[1:], x*np.nan):
            with self.assertRaises(ValueError):
                compare(x, y)
        calls = []
        def fake(key, feed):
            calls.append(key)
            return feed if key != 'static' else feed[::-1]
        routes = {k:lambda f, k=k: fake(k, f) for k in KEYS}
        result = measure(routes, [x[:, None, :]], x, np.arange(3), 3)
        self.assertEqual(calls[3:], [k for order in ORDERS for k in order])
        self.assertTrue(result['dynamic']['passed'])
        self.assertFalse(result['static']['passed'])
        self.assertEqual(result['static']['changed'], 2)

    def test_raw_shapes(self):
        x = evidence('shapes')
        for f in ('documents.json', 'holdout.json'):
            self.assertEqual(x['inputs'][f], digest(Path('demo')/f))
        self.assertEqual(x['dynamic']['devices'], ['CPU'])
        for size in SIZES:
            b = x['batches'][str(size)]
            self.assertEqual(b['static']['devices'], ['CPU'])
            for key in KEYS:
                row = b['results'][key]
                check_times(self, row, x['queries']//size*len(ORDERS))
                self.assertTrue(row['passed'])
                self.assertEqual(row['changed'], 0)
                self.assertLessEqual(row['max_l2'], .02)


class HttpStudy(unittest.TestCase):
    def test_client_timeout(self):
        conn = Mock()
        profile = dict(active_batches=[1], audits={})
        with patch('batch_bench.request', side_effect=[
                dict(mode='auto', documents=1, batch_limit=1), profile,
                TimeoutError(), ConnectionResetError(), profile]):
            r = http_compare(conn, [['a', 'query']], 1, 1, 1)
        self.assertEqual(conn.close.call_count, 2)
        self.assertIsNone(r['replay_fraction'])
        self.assertEqual(r['paired_rows'], 0)
        self.assertEqual(verdict(r), 'request_failure')

    def test_http_evidence(self):
        for name in ('guarded', 'experimental'):
            row = evidence('epyc-'+name)
            self.assertFalse(row['failures'])
            self.assertEqual(row['paired_rows'], 896)
            self.assertEqual(verdict(row), row['verdict'])
            self.assertEqual(row['replay_fraction'], row['paths'].get('replay', 0)/896)
            self.assertEqual(row['changed_rows'], row['changed_by_prefix'][-1])
            for mode in ('fp', 'auto'):
                check_times(self, row[mode], 56)
            if name == 'guarded':
                self.assertEqual(row['direct_fp_fraction'], 1.)
                self.assertEqual(row['changed_rows'], 0)
            else:
                self.assertEqual(row['changed_by_rank'],
                                 evidence('ordered')['regression']['paths']['legacy']['changed_by_rank'])


class ChartTests(unittest.TestCase):
    def test_generated_charts_are_current(self):
        from cpu_report import figure, shapes
        self.assertEqual(Path('demo/cpu-study.svg').read_text(), figure(Path('evidence')))
        self.assertEqual(Path('cpu-shapes.html').read_text(), shapes(evidence('shapes')))

    def test_reject_invalid_summary(self):
        from cpu_report import shapes
        for key, value in [('p95', 0), ('changed', 1), ('ms', []), ('max_l2', float('nan'))]:
            data = evidence('shapes')
            data['batches']['1']['results']['static'][key] = value
            with self.assertRaises(ValueError):
                shapes(data)
