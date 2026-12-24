import copy
import json
from pathlib import Path
import unittest

from device_report import render


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.base = json.loads(Path('evidence/devices.json').read_text())
        self.other = copy.deepcopy(self.base)
        self.cpu = self.other['results'][0]

    def test_recompute(self):
        self.cpu['ms'] = [x / 2 for x in self.cpu['ms']]
        self.cpu['device'] = '<script>'
        page = render([self.base, self.other])
        self.assertIn('2.00×', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertIn('unavailable', page)

    def test_incompatible(self):
        for key in ('model_sha256', 'sample_sha256', 'shapes', 'warmup', 'repeats'):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                render([self.base, dict(self.other, **{key: None})])

    def test_bad_samples(self):
        for values in ([], [0]*30, [float('nan')]*30):
            self.cpu['ms'] = values
            with self.assertRaises(ValueError):
                render([self.other])

    def test_failed_devices_excluded(self):
        self.cpu['status'] = 'output_difference'
        self.assertNotIn('1.00×', render([self.other]))

    def test_false_pass(self):
        self.cpu['execution_devices'] = ['GPU']
        with self.assertRaises(ValueError):
            render([self.other])
        self.cpu['execution_devices'] = ['CPU']
        self.cpu['checks']['digit']['match'] = False
        with self.assertRaises(ValueError):
            render([self.other])
