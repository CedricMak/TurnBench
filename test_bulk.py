"""No models or external data needed for the offline search and replay checks."""
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from bulk_bench import KEYS, schedule
from bulk_search import (BATCH, Result, Runtime, build, check, packs, search, stream,
                         windows)
from ordered_replay import ordered
from t2_mixed import DEPTHS, PLANS, select, trial
from test_cpu_study import check_times, evidence
from test_replay import Encoder


def token_row(n):
    return SimpleNamespace(ids=[n]*n, attention_mask=[1]*n, type_ids=[0]*n)


class ToyRuntime:
    static = False

    def __call__(self, feed):
        x = feed['input_ids']
        return np.eye(3, dtype='float32')[x % 3]


class SearchTests(unittest.TestCase):
    def test_windowing(self):
        groups = list(windows('q'+str(i)+'\n' for i in range(129)))
        self.assertEqual([(offset, len(rows)) for offset, rows in groups], [(0,64),(64,64),(128,1)])
        self.assertEqual(groups[1][1][0], 'q64')
        for lines in ([], ['x', ' '], ['A'*1025]):
            with self.assertRaises(ValueError):
                list(windows(lines))

    def test_stable_order_and_padding(self):
        rows = [token_row(n) for n in (17, 7, 7, 24)]
        (positions, feed), = packs(rows, True, True)
        self.assertEqual(positions, [1, 2, 0, 3])
        self.assertEqual(feed['input_ids'].shape, (BATCH, 24))
        self.assertEqual(feed['attention_mask'][0].sum(), 7)
        self.assertEqual(feed['input_ids'][0, 7:].sum(), 0)
        np.testing.assert_array_equal(feed['input_ids'][3], feed['input_ids'][-1])
        for n in (0, 65):
            with self.assertRaises(ValueError):
                list(packs([token_row(n)], False, False))

    def test_static_width_boundaries(self):
        for n, width in [(1,16),(16,16),(17,24),(24,24),(25,32),(32,32),(33,64),(64,64)]:
            (_, feed), = packs([token_row(n)], False, True)
            self.assertEqual(feed['input_ids'].shape, (16, width))
            self.assertEqual(feed['attention_mask'].sum(), 16*n)

    def test_scatter_dynamic_static_and_short_final_batch(self):
        tok = SimpleNamespace(encode_batch=lambda texts: [token_row(n) for n in texts])
        runtime = ToyRuntime()
        texts = [64,4,7,21,18,3]*3
        ref = search(tok, np.eye(3), runtime, texts, 2, False)
        self.assertEqual(ref.ids[:, 0].tolist(), [x % 3 for x in texts])
        for static in (False, True):
            runtime.static = static
            grouped = search(tok, np.eye(3), runtime, texts, 2, True)
            self.assertEqual(grouped.tokens, sum(texts))
            self.assertTrue(check(ref, grouped)['passed'])
            self.assertEqual(len(grouped.ids), len(texts))
        with self.assertRaises(ValueError):
            search(tok, np.eye(3), runtime, texts, 4, True)

    def test_vector_gate_is_per_query(self):
        vectors = np.ones((64, 2), dtype='float32')
        ref = Result(np.ones((64, 1)), vectors, 0, 0)
        alt = Result(ref.ids, vectors.copy(), 0, 0)
        alt.vectors[0] *= 1.03
        result = check(ref, alt)
        self.assertLess(result['relative_l2'], .02)
        self.assertFalse(result['passed'])

    def test_failed_verification_returns_reference(self):
        ref = Result(np.array([[0, 1]]), np.eye(1), 1, 1)
        bad = Result(np.array([[1, 0]]), np.eye(1), 1, 1)
        out = StringIO()
        with patch('bulk_search.load_bundle', return_value=(None, None, ['a', 'b'])), \
                patch('bulk_search.search', side_effect=[bad, ref]):
            report = stream(Path('.'), 'ov', True, 2, True, ['private query'], out)
        self.assertEqual(json.loads(out.getvalue()), dict(line=1, ids=['a','b'], fallback=True))
        self.assertEqual(report['fallback_rows'], 1)

    def test_static_runtime_reuses_width(self):
        model = lambda feed: {'last_hidden_state': np.zeros(1)}
        with patch('bulk_search.compile_cpu', return_value=(model, {})) as compile_model:
            runtime = Runtime(None, 'ov-static', core=object())
            for size in [16, 16, 24, 16]:
                runtime({'input_ids': np.ones((16, size))})
            self.assertEqual(compile_model.call_count, 2)
            with self.assertRaises(ValueError):
                runtime({'input_ids': np.ones((16, 65))})

    def test_build_preserves_existing_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileExistsError):
                build(None, None, Path(tmp))

    def test_schedule(self):
        for i in range(8):
            for pos in range(len(KEYS)):
                self.assertCountEqual([schedule(b, i)[pos] for b in range(len(KEYS))], KEYS)


class MixedTests(unittest.TestCase):
    def test_gates_and_tie_breaking(self):
        def plan(n, replays, err=.01, missed=0):
            return dict(nodes=['x']*n, max_l2=err, n=8,
                        depths={'3':dict(replayed=replays, missed=missed)})
        rows = dict(a=plan(1, 1, np.nan), b=plan(2, 8), c=plan(3, 1, missed=1),
                    d=plan(4, 0, .021))
        self.assertIsNone(select(rows, 3))
        rows.update(x=plan(1, 2), y=plan(3, 2), z=plan(3, 2))
        self.assertEqual(select(rows, 3), 'y')
        rows['x'] = plan(1, 1)
        self.assertEqual(select(rows, 3), 'x')

    def test_truncated_ranking(self):
        matrix = np.eye(12, dtype=np.float32)
        feed = {'input_ids': np.arange(12)[:, None]}
        fp, quant = Encoder(matrix), Encoder(matrix[::-1])
        row = trial(fp, quant, matrix, [feed], [[j] for j in range(12)], np.zeros(3), 0)
        self.assertEqual(row['changed_by_rank'], [0, 0, 0])
        self.assertEqual(row['replayed'], 12)
        self.assertEqual(row['candidate']['recall_at_k'], 1.)
        self.assertFalse(row['passed'])
        with self.assertRaises(ValueError):
            ordered(fp, quant, feed, matrix, [])

    def test_pinned_calibration(self):
        report = evidence('t2-mixed')
        self.assertEqual(tuple(report['plans']), PLANS)
        for k in DEPTHS:
            selected = select(report['plans'], k)
            self.assertEqual(selected, report['selected'][str(k)])
            row = report['validation'][str(k)]
            self.assertEqual(row['plan'], selected)
            self.assertEqual(len(row['blocks']), 2)
            for b in row['blocks']:
                self.assertEqual(b['replayed'], sum(b['per_batch']))
                self.assertEqual(b['max_l2'], max(b['relative_l2']))
                self.assertEqual(len(b['changed_by_rank']), k)
                a, c = [b['timing_ms'][name] for name in ('fp','candidate')]
                check_times(self, a, 32)
                check_times(self, c, 32)
                self.assertEqual(b['latency_pass'], c['p50'] < a['p50'] and c['p95'] <= .95*a['p95'])
                self.assertEqual(b['quality_pass'], b['max_l2'] <= .02 and b['changed_by_prefix'][-1] == 0)
            self.assertFalse(row['passed'])


class BulkEvidenceTests(unittest.TestCase):
    def test_reports_and_chart(self):
        from bulk_report import audit, render
        t2 = evidence('epyc-bulk')
        self.assertEqual(render(t2), Path('demo/bulk.svg').read_text())
        self.assertEqual(t2['inputs']['fresh-validation.json'], evidence('t2-mixed')['validation_hash'])
        self.assertEqual(t2['inputs']['index.npy'], evidence('t2-mixed')['inputs']['index.npy'])
        for doc in (t2, evidence('epyc-bulk-demo')):
            audit(doc)
            for row in doc['paths'].values():
                self.assertTrue(row['passed'])
                self.assertEqual(row['max_changes_per_window'], 0)
                check_times(self, row['warm_ms'], 5*doc['queries']//64)
            self.assertLess(doc['paths']['ov_grouped']['slots'], doc['paths']['ov']['slots'])

    def test_reject_incomplete_or_incorrect_data(self):
        from bulk_report import audit
        for edit in (lambda r: r['blocks'].pop(), lambda r: r['warm_ms'].update(p95=0),
                     lambda r: r.update(padding=0), lambda r: r['cold_checks'][0].update(passed=False),
                     lambda r: r['loads'].clear()):
            data = evidence('epyc-bulk-demo')
            edit(data['paths']['ov'])
            with self.assertRaises(ValueError):
                audit(data)

    def test_custom_query_file(self):
        from bulk_bench import custom_groups
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'queries.txt'
            tok = SimpleNamespace(encode=lambda text: SimpleNamespace(ids=list(text[:64])))
            lines = [str(i) for i in range(64)]
            path.write_text('\n'.join(lines))
            self.assertEqual(custom_groups(path, tok), [lines])
            for bad in [lines[:-1], lines[:-1]+['０'], lines[:-2]+['a'*64+'x', 'a'*64+'y']]:
                path.write_text('\n'.join(bad))
                with self.assertRaises(ValueError):
                    custom_groups(path, tok)
