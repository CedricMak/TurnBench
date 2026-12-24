import json
import unittest
from pathlib import Path

import numpy as np

from compare import CONFIGS, drift, normalize
from planner import evaluate, select, summarize


class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = json.loads(Path(__file__).with_name('comparison.json').read_text())['runs']

    def test_scores(self):
        for r in self.runs:
            self.assertEqual(len(r['timings']), 20)
            self.assertAlmostEqual(r['p95'], np.percentile(r['timings'],95))
            self.assertEqual(r['drift'], drift(self.runs[0]['decisions'],r['decisions']))
            self.assertEqual(sum('score' in d for d in r['decisions']), 11)
            for d in r['decisions']:
                if 'score' in d:
                    self.assertEqual(d['accept'], d['score'] >= .60)

    def test_rotation(self):
        for i in range(8):
            n = i % len(CONFIGS)
            self.assertEqual([r['config'] for r in self.runs if r['round']==i+1],
                             CONFIGS[n:]+CONFIGS[:n])

    def test_holdout(self):
        self.assertIsNone(evaluate(self.runs,330)['choice'])
        r = evaluate(self.runs,330,1)
        self.assertEqual(r['choice']['config'],'ort-int8')
        self.assertEqual(r['violations'],0)
        self.assertEqual(evaluate(self.runs,429)['violations'],1)
        self.assertIsNone(select(summarize(self.runs),429))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((2,3,4)))
        with self.assertRaises(ValueError):
            drift([{'intent':1}],[{'accept':True}])
