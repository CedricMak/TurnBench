"""Check that the public evidence and the offline review remain reproducible."""

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

try:
    from cpu_trials import summary
    from lab_agent import verify
    from lab_suite import audit
    from review import render
except ImportError as exc:
    if exc.name not in ('httpx', 'fastapi', 'uvicorn', 'prometheus_client'):
        raise
    summary = None


ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / 'evidence' / (name + '.json')).read_text(encoding='utf8'))


def check_soak(report):
    windows = report['windows']
    previous = 0
    checks = 0
    for i, row in enumerate(windows):
        if row['n'] != 512 or row['concurrency'] != (8, 32, 64, 32)[i % 4]:
            raise ValueError('Wrong load')
        if row['changed_by_prefix'] != [0] * 10 or row['failures']:
            raise ValueError('Rank mismatch or request failure')
        if row['check'] != ([422, 504, 200] if i % 10 == 0 else None):
            raise ValueError('Unverified canary')
        checks += bool(row['check'])
        if row['elapsed'] <= previous or not 0 < row['end_rss'] <= row['sampled_peak_rss']:
            raise ValueError('Invalid resource samples')
        previous = row['elapsed']
    if (
        previous != report['elapsed']
        or previous < report['requested_seconds']
        or report['requests'] != 512 * len(windows)
        or report['recoveries'] != checks
    ):
        raise ValueError('Incomplete soak')


class OfflineDownloadTests(unittest.TestCase):
    def test_shipped_zip_contains_only_the_current_review(self):
        filename = 'demo/TurnBench-offline.zip'
        with ZipFile(ROOT / filename) as archive:
            self.assertEqual(archive.namelist(), ['TurnBench.html'])
            page = (ROOT / 'TurnBench.html').read_text(encoding='utf8')
            self.assertEqual(archive.read('TurnBench.html'), page.encode('utf8'))

    def test_download_links_target_the_archive(self):
        for doc in ('README.md', 'README.zh-CN.md', 'START.md', 'LAB.md', 'VERIFICATION.zh-CN.md'):
            with self.subTest(doc=doc):
                content = (ROOT / doc).read_text(encoding='utf8')
                self.assertIn('/demo/TurnBench-offline.zip)', content)
                self.assertNotIn('/TurnBench.html)', content)


@unittest.skipUnless(summary, 'Install API dependencies')
class ProofTests(unittest.TestCase):
    def test_regenerate_offline_report(self):
        self.assertEqual(render(), (ROOT / 'TurnBench.html').read_text(encoding='utf8'))

    def test_paired_hosts(self):
        intel, amd = read('intel-matrix'), read('epyc-matrix')
        self.assertIn('Intel', intel['cpu'])
        self.assertIn('AMD', amd['cpu'])
        for k in ('documents', 'queries', 'packed'):
            self.assertEqual(intel['inputs'][k], amd['inputs'][k])
        for report in (intel, amd):
            self.assertEqual(len(summary(report)), 15)
            self.assertEqual(sum(row['n'] for row in report['runs']), 7680)

    def test_intel_repeat(self):
        first, repeat = read('intel-matrix'), read('intel-dedicated-matrix')
        self.assertEqual(first['inputs'], repeat['inputs'])
        self.assertEqual(first['configs'], repeat['configs'])
        self.assertEqual(len(summary(repeat)), 15)

    def test_dedicated_executor_soak(self):
        before, after = read('epyc-soak'), read('epyc-dedicated')
        check_soak(after)
        self.assertEqual(before['inputs'], after['inputs'])
        self.assertEqual(before['worker']['health'], after['worker']['health'])
        self.assertEqual(after['requested_seconds'], 600)
        self.assertLess(after['windows'][-1]['threads'], before['windows'][-1]['threads'])

    def test_goal_replay(self):
        reports = read('epyc-goals')
        self.assertEqual(len(audit(reports)), 4)
        reports[0]['decision']['choice'] = 'different'
        with self.assertRaises(ValueError):
            audit(reports)

    def test_reject_impossible_timings_even_with_adjusted_qps(self):
        task = read('epyc-goals')[0]
        baseline = task['runs'][0]
        baseline['seconds'] = min(baseline['ms']) / 2000
        baseline['qps'] = baseline['n'] / baseline['seconds']
        with self.assertRaisesRegex(ValueError, 'Impossible timing'):
            verify(task)

        matrix = read('epyc-matrix')
        single = matrix['runs'][0]
        # Even if every individual request fits, one client cannot overlap its requests.
        single['seconds'] = sum(single['ms']) / 2000
        single['qps'] = single['n'] / single['seconds']
        with self.assertRaisesRegex(ValueError, 'Impossible timing'):
            summary(matrix)

    def test_reject_mismatched_matrix_controls_and_quality(self):
        original = read('epyc-matrix')
        for key, value in [
            ('recall10', 0.125),
            ('changed_by_rank', [1] + [0] * 9),
            ('rows_per_batch_size', {'1': 255}),
        ]:
            with self.subTest(key=key):
                report = deepcopy(original)
                report['runs'][0][key] = value
                with self.assertRaises(ValueError):
                    summary(report)
        report = deepcopy(original)
        report['configs']['packed'][2] -= 1
        with self.assertRaisesRegex(ValueError, 'configuration'):
            summary(report)
        original['runs'][:2] = original['runs'][:2][::-1]
        with self.assertRaisesRegex(ValueError, 'out-of-order'):
            summary(original)

    def test_reject_worker_counters_and_metadata_drift(self):
        report = read('epyc-goals')[0]
        for counter, value in [
            ('batches', 1),
            ('coalesced', -1),
            ('bytes', 2048),
            ('deferred', 0.5),
            ('wait_s', 1e9),
        ]:
            with self.subTest(counter=counter):
                task = deepcopy(report)
                task['runs'][1]['metrics'][counter] = value
                with self.assertRaises(ValueError):
                    verify(task)
        task = deepcopy(report)
        task['runs'][0]['runtime']['cls_only'] = True
        with self.assertRaisesRegex(ValueError, 'ORT worker'):
            verify(task)
        del report['runs'][0]['metrics']['tokens']
        with self.assertRaisesRegex(ValueError, 'tokens'):
            verify(report)

    def test_reject_ambiguous_goal_and_ranking(self):
        report = read('epyc-goals')[0]
        task = deepcopy(report)
        del task['goal']['clients']
        with self.assertRaisesRegex(ValueError, 'fixture'):
            verify(task)
        trial = report['runs'][1]
        trial['rankings'][0] = ['export'] * 3
        trial.update(changed=1, qualified=False)
        with self.assertRaisesRegex(ValueError, 'Malformed ranking'):
            verify(report)

    def test_recovery_sequence(self):
        soak = read('epyc-soak')
        check_soak(soak)
        soak['windows'][0]['check'] = [422, 504, 504]
        with self.assertRaises(ValueError):
            check_soak(soak)

    @unittest.skipUnless(sys.platform.startswith('linux'), 'Linux locality probe')
    def test_working_sets(self):
        from locality import summary as locality_summary

        report = read('epyc-locality')
        self.assertEqual(report['index_bytes'], 64 * report['tile_bytes'])
        self.assertEqual(len(locality_summary(report)), 4)
