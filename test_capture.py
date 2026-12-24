import hashlib
import json
import unittest
from pathlib import Path

from bench import choose, validate
from experiment import build, STRATEGIES

ROOT = Path(__file__).parent


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((ROOT/'capture.json').read_text())

    def test_batch(self):
        for phase, count in [('cold', 1), ('warm', 0)]:
            jobs = build(self.data[phase], 15)
            validate(jobs)
            self.assertEqual(sum(len(j['feed']['input_ids']) > 1 for j in jobs), count)
            for job in jobs:
                if 'parent' in job:
                    parent = jobs[job['parent']]
                    self.assertEqual(job['turn'], parent['turn'])
                    self.assertEqual(job['due'], parent['due'])

    def test_window_uses_release(self):
        head = dict(id=0, at=0, due=115, ready_at=300, model='intent')
        hit = dict(id=1, at=250, due=365, ready_at=250, model='int8')
        def pick(now):
            return choose([head, hit], {'int8'}, 'window', now, {'int8': 30, 'intent': 65}, {})
        self.assertEqual(pick(394), hit)
        self.assertEqual(pick(395), head)

    def test_artifact(self):
        import numpy as np
        report = json.loads((ROOT/'agent.json').read_text())
        self.assertEqual(report['source'], hashlib.sha256((ROOT/'capture.json').read_bytes()).hexdigest())
        for name, scenario in report['scenarios'].items():
            jobs = scenario['jobs']
            self.assertEqual(jobs, build(self.data[name[:4]], int(name[4:])))
            self.assertEqual(len(scenario['checks']), len(jobs))
            leaves = set(range(len(jobs))) - {j.get('parent') for j in jobs}
            self.assertEqual(len(leaves), 20)
            for p in STRATEGIES:
                self.assertEqual(sum(r['policy']==p for r in scenario['runs']), 6)
            for r in scenario['runs']:
                ends = {}
                resident = set()
                for e in r['events']:
                    j = jobs[e['id']]
                    self.assertNotIn(j['id'], ends)
                    self.assertGreaterEqual(e['start'], j['at'])
                    if 'parent' in j:
                        self.assertGreaterEqual(e['start'], ends[j['parent']])
                    self.assertEqual(e['cold'], j['model'] not in resident)
                    if r['policy'] != 'dual':
                        resident.clear()
                    resident.add(j['model'])
                    ends[j['id']] = e['end']
                self.assertEqual(len(ends), len(jobs))
                latency = [ends[k]-jobs[k]['at'] for k in leaves]
                self.assertAlmostEqual(r['p95'], np.percentile(latency, 95), delta=.00051)
                self.assertEqual(r['missed'], sum(t>115 for t in latency))
                self.assertGreaterEqual(r['peak'], r['base'])
