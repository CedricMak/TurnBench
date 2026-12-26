"""Audit raw measurements, chart inputs and validation gates. No network access."""
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from batch_bench import stats
from cls_model import SHA256, PACKED_SHA256
from online_report import read, STUDIES, summarize, svg, LEVELS
from remainder_audit import select
from thread_study import choose
from t2_prepare import digest


def load(name):
    return json.loads(Path('evidence/epyc-'+name+'.json').read_text())


class EvidenceTests(unittest.TestCase):
    def test_per_request_times_and_worker_counters(self):
        for name in STUDIES:
            d = load(name)
            for w in d['workers']:
                self.assertGreater(w['ready_rss'], 0)
                self.assertEqual(w['health']['mode'], 'fp')
                i = w['block']
                self.assertEqual([r['concurrency'] for r in w['runs']], list(LEVELS[i:]+LEVELS[:i]))
                for r in w['runs']:
                    raw = stats(r['ms'])
                    self.assertEqual((r['p50'],r['p95']), (raw['p50'],raw['p95']))
                    m = r['metrics']
                    self.assertEqual(r['n'], m['rows'])
                    self.assertEqual(r['n'], sum(r['rows_per_batch_size'].values()))
                    self.assertLessEqual(m['tokens'], m['slots'])
                    cls = w['health']['runtime'].get('cls_only',False)
                    self.assertEqual(m['bytes'], 2048*(r['n'] if cls else m['slots']))
                    self.assertGreaterEqual(r['sampled_peak_rss'], r['end_rss'])
                    self.assertTrue(r['passed'])

    def test_reports_rebuild(self):
        data = read(Path('evidence'))
        self.assertEqual(data['requests'], 49152)
        self.assertEqual(svg(data), Path('demo/online.svg').read_text(encoding='utf8'))
        html = Path('cpu-online.html').read_text(encoding='utf8')
        self.assertEqual(json.loads(html.split('const d=',1)[1].split(';\n',1)[0]), data)
        self.assertNotIn('__RESULTS__', html)

    def test_reject_partial_or_changed_trials(self):
        d = load('steady')
        d['workers'][0]['runs'][0]['changed_by_rank'][2] = 1
        with self.assertRaises(ValueError):
            summarize(d)
        d['workers'].pop()
        with self.assertRaises(ValueError):
            summarize(d)

    def test_offline_graph_audits(self):
        p = load('packed')['packing']
        self.assertEqual(p['inputs']['fp32-packed.onnx'], PACKED_SHA256)
        self.assertEqual(p['inputs']['fp32-cls.onnx'], SHA256)
        for name, n, passes in [('stress',48,1), ('validation',512,1), ('holdout',896,4)]:
            rows = p[name]['records']
            self.assertEqual(len(rows), passes*4)
            for row in rows:
                self.assertTrue(row['passed'])
                self.assertEqual(row['changed_by_rank'], [0]*10)
                self.assertLessEqual(row['max_l2'], .02)
                self.assertEqual(row['n'], n)
                if passes > 1:
                    self.assertEqual(len(row['ms']), 56)

    def test_thread_calibration(self):
        d = load('tuned')['tuning']
        self.assertEqual(d['selected'], choose(d['candidates']))
        self.assertEqual(len(d['samples']), 3*len(d['candidates']))
        for candidate in d['candidates']:
            values = [ms for row in d['samples'] if row['threads']==candidate['threads']
                      and row['graph']==candidate['graph'] for ms in row['ms']]
            self.assertEqual(len(values), 24)
            self.assertEqual(candidate['p50'], stats(values)['p50'])
        self.assertTrue(all(r['passed'] for r in d['audits']))

    def test_selection_and_final_check(self):
        d, check = load('scale'), load('remainder')
        self.assertEqual(check['scale_sha256'], digest(Path('evidence/epyc-scale.json')))
        with patch('remainder_audit.cpu_name', return_value=d['cpu']):
            choice = select(d)
            self.assertEqual(choice['key'], check['selection']['key'])
            self.assertEqual(choice['wins'], check['selection']['wins'])
            self.assertFalse(choice['across_loads'])
            broken = copy.deepcopy(d)
            broken['workers'][0]['runs'][0]['failures'] = [1]
            with self.assertRaises(ValueError):
                select(broken)
        self.assertEqual(check['prior']+check['n']+check['token_collisions'], 6637)
        self.assertTrue(check['passed'])
        self.assertEqual(check['reference'], check['candidate'])
        self.assertEqual(check['changed_by_prefix'], [0]*10)
