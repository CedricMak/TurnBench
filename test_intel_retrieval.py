import unittest

from intel_retrieval import verify


class PlacementTests(unittest.TestCase):
    def test_require_intel_cpu(self):
        verify('Intel(R) Xeon', ['CPU'])
        for name, devices in [('AMD EPYC', ['CPU']), ('Apple M1', ['CPU']),
                              ('Intel', []), ('Intel', ['GPU']), ('Intel', ['CPU', 'GPU'])]:
            with self.assertRaises(ValueError):
                verify(name, devices)

    def test_device_evidence(self):
        import json
        from pathlib import Path
        from t2_prepare import digest
        import numpy as np
        for host in ('intel', 'apple'):
            report = json.loads(Path(f'evidence/{host}-retrieval.json').read_text())
            if host == 'intel':
                verify(report['cpu'], report['devices'])
            self.assertEqual(report['labels'], digest(Path('demo/holdout.json')))
            self.assertEqual(report['documents'], digest(Path('demo/documents.json')))
            self.assertEqual(report['changed'], 0)
            self.assertLessEqual(report['max_relative_l2'], .02)
            for row in report['timings'].values():
                self.assertEqual(len(row['ms']), 60)
                self.assertAlmostEqual(row['p95'], np.percentile(row['ms'], 95))
