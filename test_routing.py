import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from routing import MODES, classify, dataset, uncertain


class Routing(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual(classify(np.array([.5999, .2])), -1)
        self.assertEqual(classify(np.array([.6, .2])), 0)
        self.assertTrue(uncertain(np.array([.59,.3]), .02))
        self.assertFalse(uncertain(np.array([.52,.3]), .02))

    def test_close_competition(self):
        self.assertTrue(uncertain(np.array([.83,.81]), .02))
        self.assertFalse(uncertain(np.array([.83,.77]), .02))

    def test_bounded_error(self):
        gen = np.random.default_rng(42)
        for _ in range(2000):
            base = gen.uniform(.25,.85,6)
            if not uncertain(base,.04):
                self.assertEqual(classify(base), classify(base+gen.uniform(-.04,.04,6)))

    def test_no_exact_overlap(self):
        cal = {q for q,_ in dataset('cal')}
        test = {q for q,_ in dataset('test')}
        original = {r['question'] for r in json.loads(Path('capture.json').read_text())['cold']}
        self.assertEqual((len(cal),len(test)), (24,72))
        self.assertFalse(cal & test or test & original)
        self.assertEqual(sum(y==-1 for _,y in dataset('test')),24)

    def test_routing_records(self):
        for runtime in ('ort','ov'):
            data = json.loads(Path(f'routing-{runtime}.json').read_text())
            self.assertEqual(data['hashes']['retrieval.tsv'],
                             hashlib.sha256(Path('retrieval.tsv').read_bytes()).hexdigest())
            radius = np.quantile(data['calibration_errors'],.9,method='higher')
            self.assertEqual(radius,data['radius'])
            for i in range(1,5):
                groups = {r['mode']:r['rows'] for r in data['runs'] if r['round']==i}
                self.assertEqual(set(groups),set(MODES))
                for rows in groups.values():
                    self.assertEqual(len(rows),72)
                    for r in rows:
                        self.assertEqual(classify(np.array(r['scores'])),r['prediction'])
                for q, v, f in zip(groups['int8'],groups['verify'],groups['fp32']):
                    self.assertEqual(uncertain(np.array(q['scores']),radius),v['fallback'])
                    self.assertEqual((f if v['fallback'] else q)['prediction'],v['prediction'])
