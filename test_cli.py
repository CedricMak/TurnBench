"""Offline tests for the dependency-free recording reader."""

import json
import re
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import turnbench as tb


class CliTests(unittest.TestCase):
    def run_command(self, *args):
        out = StringIO()
        with redirect_stdout(out):
            code = tb.main([*args, '--json'])
        return code, json.loads(out.getvalue())

    def test_check_recalculates_all_recordings(self):
        code, data = self.run_command('check')
        self.assertEqual((code, data['files'], data['timed_requests']), (0, 7, 23040))

    def test_reference_matters(self):
        _, original = self.run_command('compare')
        _, packed = self.run_command('compare', '--base', 'packed')
        self.assertEqual(original['medians']['hybrid'], packed['medians']['hybrid'])
        self.assertEqual((original['threads'], packed['threads']), ([2, 3], [3, 3]))
        self.assertAlmostEqual(original['change_percent']['qps'], 51.75, places=2)
        self.assertNotEqual(original['change_percent'], packed['change_percent'])
        self.assertEqual(original['dual_wins'], 2)
        self.assertFalse(original['queue_action'])

    def test_tail_regression_is_retained(self):
        _, row = self.run_command('compare', '--study', 'intel', '--copies', '4')
        self.assertGreater(row['change_percent']['p95_ms'], 0)
        self.assertTrue(row['queue_action'])
        self.assertLess(row['dual_wins'], 2)

    def test_invented_workload_is_rejected(self):
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            tb.main(['compare', '--clients', '64', '--copies', '4'])

    def test_edited_recording_rejected(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            shutil.copy(tb.ROOT / 'evidence/cpu-lab.sha256', root)
            key = tb.STUDIES['intel']
            (root / key).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'Changed recording'):
                tb.check_files(root, [key])

    def test_bad_inputs_and_bootstrap(self):
        with (
            TemporaryDirectory() as folder,
            patch('turnbench.requirements', return_value=({}, 'install')),
            patch('turnbench.platform.system', return_value='Linux'),
        ):
            root = Path(folder)
            self.assertTrue(tb.doctor(root, False)['ready'])
            self.assertFalse(tb.doctor(root, True)['ready'])
            (root / '.models').mkdir()
            (root / '.models/fp32.onnx').write_bytes(b'invalid')
            self.assertFalse(tb.doctor(root, False)['ready'])
            (root / 'local-results/fast-demo').mkdir(parents=True)
            self.assertFalse(tb.doctor(root, False)['ready'])

    def test_installer_matches_reference_environments(self):
        for intel, wheel in [(True, '1.23.2'), (False, '1.32.0')]:
            pins, _ = tb.requirements(tb.ROOT, intel)
            self.assertEqual(pins['onnxruntime'], wheel)
            self.assertIn('httpx', pins)
            self.assertIn('psutil', pins)

    def test_reader_survives_old_python_but_lab_requires_modern_runtime(self):
        with (
            TemporaryDirectory() as folder,
            patch('turnbench.requirements', return_value=({}, 'install')),
            patch('turnbench.sys.version_info', (3, 10, 0)),
        ):
            result = tb.doctor(Path(folder), False)
            self.assertFalse(result['ready'])
            self.assertTrue(any('3.11' in issue for issue in result['issues']))

    def test_getting_started_files_and_examples(self):
        for path in [
            'README.md',
            'README.zh-CN.md',
            'START.md',
            'LEARN.zh-CN.md',
            'CONTRIBUTING.md',
        ]:
            content = (tb.ROOT / path).read_text(encoding='utf8')
            for dest in re.findall(r'\]\(([^)]+)\)', content):
                if '://' not in dest:
                    with self.subTest(doc=path, link=dest):
                        self.assertTrue((tb.ROOT / dest.split('#')[0]).is_file())
            for line in content.splitlines():
                if line.startswith('python -S turnbench.py '):
                    with self.subTest(doc=path, command=line), redirect_stdout(StringIO()):
                        self.assertEqual(tb.main(line.split()[3:]), 0)

    def test_only_verified_positive_samples_contribute_to_count(self):
        report = json.loads((tb.ROOT / 'evidence' / tb.STUDIES['intel']).read_text())
        original = report['runs'][0]
        for value in [-1, float('nan'), float('inf'), 0]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                tb.measure({**original, 'ms': [value, *original['ms'][1:]]})
        report['runs'].append({**original, 'concurrency': 16})
        with self.assertRaisesRegex(ValueError, 'Unexpected number'):
            tb.verify_matrix(report)
