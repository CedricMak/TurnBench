import json
from pathlib import Path
import unittest

from recovery import dataset, metrics, np, threshold
from regression import compare, read_profiles


class RecoveryTests(unittest.TestCase):
    def test_independence(self):
        prompts={q for split in ['cal','test'] for q,_ in dataset(split)}
        new={s.split('\t')[1] for s in Path('holdout.tsv').read_text().splitlines()}
        self.assertEqual(len(new),64)
        self.assertFalse(new & prompts)

    def test_search(self):
        spec=json.loads(Path('calibration.json').read_text())
        prev=spec['initial']
        self.assertEqual(len(spec['steps']),16)
        for step in spec['steps']:
            self.assertEqual(step['losses'][0],prev)
            prev=min(step['losses'])
            self.assertEqual(step['losses'][spec['factors'].index(step['factor'])],prev)
        self.assertEqual(prev,spec['final'])

    def test_counts(self):
        data=read_profiles()
        labels=np.array([int(s.split('\t')[0]) for s in Path('holdout.tsv').read_text().splitlines()])
        for name,model in json.loads(Path('recovery.json').read_text())['models'].items():
            for stage in ('default','adjusted'):
                r=data[f'{name}-{stage}']
                self.assertEqual(metrics(np.array(model['scores']),labels,r['threshold']),model[stage])
                self.assertEqual(r['changes'],0)

    def test_threshold_tie(self):
        self.assertEqual(threshold(np.array([[.8,.2],[.15,.2]]),np.array([0,-1])),.6)

    def test_regression(self):
        profiles=read_profiles()
        base=profiles['fixed-default']
        self.assertTrue(compare(base,base)['passed'])
        self.assertFalse(compare(base,profiles['tuned-default'])['passed'])
        self.assertIn('false_accept',compare(base,profiles['fixed-adjusted'])['regressions'])
        reversed_rows=dict(base,rows=list(reversed(base['rows'])))
        with self.assertRaises(ValueError):
            compare(base,reversed_rows)
