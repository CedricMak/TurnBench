"""Recheck the burst workload and its paired CPU results without model downloads."""
import json
from pathlib import Path
from statistics import median
from types import SimpleNamespace
import unittest

from burst_fixture import novel

try:
    from burst_bench import summarize
except ImportError as exc:
    if exc.name not in ('httpx', 'uvicorn', 'prometheus_client'):
        raise
    summarize = None


def read(name):
    return json.loads(Path(f'evidence/epyc-{name}.json').read_text())


class FixtureTests(unittest.TestCase):
    def test_truncation_collision_and_exhaustion(self):
        class Tokenizer:
            def encode(self, text):
                return SimpleNamespace(ids=list(text[:3]))
        choices = [('a','old!'), ('b','new.'), ('c','new?'), ('d','abc')]
        self.assertEqual(novel(Tokenizer(), ['old'], choices, 2), [['b','new.'],['d','abc']])
        with self.assertRaises(ValueError):
            novel(Tokenizer(), ['old'], choices, 3)

    def test_paired_launch_audits(self):
        data = read('startup')
        arms = ['before','after']
        order = [(block,arm) for block in range(6) for arm in (arms if block%2==0 else arms[::-1])]
        self.assertEqual([(t['block'], t['arm']) for t in data['trials']], order)
        for arm in arms:
            timings = [t['ready_ms'] for t in data['trials'] if t['arm'] == arm]
            self.assertEqual(median(timings), data['medians'][arm])
            self.assertGreater(min(timings), 0)
        for trial in data['trials']:
            data1, data2 = trial['startup'], trial['http']
            self.assertTrue(data1['passed'])
            self.assertEqual(data1['changed_by_prefix'], [0,0,0])
            self.assertEqual(data1['queries'], 48)
            self.assertEqual(data2['ordered_top3_matches'], 48)
            self.assertEqual(data1['top1_hits'], data2['top1_hits'])
            self.assertEqual(data2['output_bytes'], {'packed': 98304, 'original': 2162688})


@unittest.skipUnless(summarize, 'Install HTTP benchmark dependencies')
class BurstEvidenceTests(unittest.TestCase):
    def test_complete_measurements(self):
        rows = summarize(read('bursts'))
        self.assertEqual(sum(r['requests_per_arm']*2 for r in rows), 12288)
        self.assertEqual([r['avoided'] for r in rows[:2]], [0,0])
        self.assertTrue(all(r['avoided'] > 0 for r in rows[2:]))

    def test_reject_missing_duplicated_or_changed_evidence(self):
        for field, value in [('p95', 0), ('changed_by_rank', []), ('changed_by_prefix',[1]*10),
                             ('ms', []), ('mrr10', 0.1), ('copies', 9)]:
            data = read('bursts')
            data['workers'][0]['runs'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summarize(data)
        data = read('bursts')
        data['workers'][1]['runs'][2]['metrics']['coalesced'] += 1
        with self.assertRaises(ValueError):
            summarize(data)
        data = read('bursts')
        data['workers'][-1] = data['workers'][0]
        with self.assertRaises(ValueError):
            summarize(data)
