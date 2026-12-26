import json
from pathlib import Path
import unittest
from unittest.mock import patch

from batch_bench import compare, RequestFailure, stats, validate, verdict


class BenchmarkTests(unittest.TestCase):
    def test_recorded_run(self):
        report = json.loads(Path('evidence/holdout-http.json').read_text())
        self.assertEqual(verdict(report), report['verdict'])
        for mode in ('fp', 'auto'):
            data = report[mode]
            self.assertEqual(len(data['ms'])*report['batch'], report['paired_rows'])
            for key in ('p50', 'p95'):
                self.assertAlmostEqual(stats(data['ms'])[key], data[key])

    def test_labels(self):
        labels = json.loads(Path('demo/holdout.json').read_text())
        docs = dict(json.loads(Path('demo/documents.json').read_text()))
        splits = json.loads(Path('demo/queries.json').read_text())
        validate(labels, 8)
        self.assertEqual(set(doc for doc, _ in labels), set(docs))
        self.assertFalse(set(q for _, q in labels).intersection(splits['calibration']+splits['validation']))
        for invalid in ([], [['a', 'x']], [['a', 'a'], ['b', 'Ａ']], [['a', ''], ['b', 'b']]):
            with self.assertRaises(ValueError):
                validate(invalid, 2)

    def run_pair(self, failure=False, flip=False):
        calls = []
        def fake(conn, path, data=None):
            if path == '/health':
                return dict(mode='auto', batch_limit=8, documents=3)
            if path == '/profile':
                return dict(active_batches=[2], audits={'2': int(bool(calls))})
            fp = data['force_fp32']
            calls.append(fp)
            if failure and len(calls) == 1:
                raise RequestFailure('504')
            ids = ['secret-ID', 'b', 'c']
            if flip and not fp:
                ids = [ids[0], 'c', 'b']
            return dict(results=[dict(ids=ids, path='fp' if fp else 'int8', batch=2)]*2)
        with patch('batch_bench.request', side_effect=fake):
            report = compare(None, [['secret-ID','private1'], ['b','private2']], 2, 3, 2)
        self.assertEqual(calls, [True, False, False, True])
        self.assertNotIn('private', json.dumps(report))
        self.assertNotIn('secret-ID', json.dumps(report))
        return report

    def test_multiple_labels(self):
        def fake(conn, path, data=None):
            if path == '/health':
                return dict(mode='adaptive', batch_limit=8, documents=4)
            if path == '/profile':
                return dict(active_batches=[], audits={})
            fp = data['force_fp32']
            self.assertEqual(data.get('experimental_t2', False), not fp)
            return dict(results=[dict(ids=['d', 'b', 'c'], path='fp' if fp else 'int8', batch=1)])
        with patch('batch_bench.request', side_effect=fake):
            d = compare(None, [[['a', 'b'], 'q']], 1, 3, 1, experimental_t2=True)
        self.assertEqual(d['auto']['recall_at_k'], .5)
        self.assertEqual(d['auto']['mrr_at_k'], .5)
        self.assertEqual(d['auto']['hit_at_k'], 1)
        for invalid in ([], ['x', 'x'], [True], ['']):
            with self.assertRaises(ValueError):
                validate([[invalid, 'query']], 1)

    def test_order_and_relevance(self):
        d = self.run_pair(flip=True)
        self.assertEqual(d['changed_rows'], 4)
        self.assertEqual(d['changed_by_prefix'], [0, 4, 4])
        self.assertEqual(d['changed_indices'], [0, 1])
        self.assertEqual(d['auto']['top1'], .5)
        self.assertEqual(d['auto']['hit_at_k'], 1)
        self.assertEqual(verdict(d), 'drift_or_fallback')

    def test_timeout_cannot_pass(self):
        d = self.run_pair(failure=True)
        self.assertEqual(d['failures'][0]['status'], '504')
        self.assertEqual(d['paired_rows'], 2)
        self.assertEqual(d['fp']['top1'], .25)
        self.assertEqual(verdict(d), 'request_failure')
        self.assertIsNone(stats([])['p95'])

    def test_threshold(self):
        d = self.run_pair()
        self.assertEqual(verdict(d), 'insufficient_samples')
        d.update(fp=stats([100]*40), auto=stats([95]*40))
        self.assertEqual(verdict(d), 'pass')
        d['auto'] = stats([96]*40)
        self.assertEqual(verdict(d), 'latency')
        d['active_after'] = False
        self.assertEqual(verdict(d), 'no_acceleration')

    def test_recorded_t2_guard(self):
        for name in ('holdout', 'experimental', 'guarded'):
            report = json.loads(Path(f'evidence/t2-{name}.json').read_text())
            self.assertEqual(report['paired_rows'], 896)
            self.assertFalse(report['failures'])
            counts = report['changed_by_prefix']
            self.assertEqual(counts, sorted(counts))
            self.assertEqual(counts[-1], report['changed_rows'])
            self.assertEqual(verdict(report), report['verdict'])
            if name == 'guarded':
                self.assertEqual(report['paths'], {'fp': 896})
                self.assertEqual(counts, [0]*10)
                self.assertFalse(report['active_after'])
            else:
                self.assertEqual(counts[:3], [1, 75, 187])
                self.assertEqual(counts[-1], 719)
