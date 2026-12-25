import json
from pathlib import Path
import unittest

import numpy as np

from bge_cross import cross, decisions
from bge_fixed_index import replay


class IndexTests(unittest.TestCase):
    def test_query_and_index_direction(self):
        docs = dict(fp=np.eye(2), mixed=np.eye(2)[::-1])
        queries = dict(fp=np.array([[1., 0.]]), mixed=np.array([[0., 1.]]))
        result = decisions(cross(docs, queries), np.array([0]))
        for key in ['fp_query_mixed_index', 'mixed_query_fp_index']:
            self.assertEqual(result['paired'][key]['lost'], [0])
        self.assertEqual(result['paired']['mixed_query_mixed_index']['lost'], [])
        self.assertEqual(result['flips'][0]['index'], 0)

    def test_threshold_crossing(self):
        scores = dict(fp_query_fp_index=np.array([[.601, .1]]),
                      mixed_query_fp_index=np.array([[.599, .1]]))
        result = decisions(scores, np.array([0]))
        self.assertEqual(result['flips'][0]['details']['mixed_query_fp_index']['prediction'], -1)
        self.assertEqual(result['paired']['mixed_query_fp_index']['lost'], [0])

    def test_replay_count(self):
        class Session:
            calls = 0

            def run(self, outputs, feed):
                self.calls += 1
                return [np.ones((2, 1, 2))]
        session = Session()
        result = replay(session, [{}, {}, {}], np.eye(2), 10)
        self.assertEqual(len(result['ms']), 30)
        self.assertEqual(session.calls, 33)

    def test_reproduce_original_flips(self):
        report = json.loads(Path('evidence/bge-channel.json').read_text())
        data = json.loads(Path('evidence/bge-cross.json').read_text())
        for row in report['backends']['ort']['audits']:
            result = data['plans'][row['plan']]
            self.assertEqual(result['sha256'], row['candidate'])
            for size, batch in row['batches'].items():
                scores = result['batches'][size]['paired']['mixed_query_mixed_index']
                self.assertEqual(scores, batch['retrieval'])

    def test_alternating_confirmation(self):
        from bge_fixed_index import confirm
        calls = []

        class Session:
            def __init__(self, key):
                self.key = key

            def run(self, outputs, feed):
                calls.append((self.key, feed))
                return [np.ones((2, 1, 2))]
        sessions = {key: Session(key) for key in ['original', 'candidate']}
        runs = confirm(sessions, [1, 2, 3], np.eye(2))
        self.assertEqual(len(runs), 5)
        self.assertEqual(len(calls), 306)
        self.assertEqual(calls[6:10], [('original', 1), ('candidate', 1),
                                      ('candidate', 2), ('original', 2)])
        self.assertEqual(calls[66], ('candidate', 1))

    def test_paired_evidence(self):
        a, b = [json.loads(Path(f'evidence/bge-{key}.json').read_text())
                for key in ('fixed-index', 'paired')]
        self.assertEqual(a['index_sha256'], b['index_sha256'])
        for key, row in b['plans'].items():
            self.assertEqual(row['sha256'], a['plans'][key]['sha256'])
            self.assertEqual(row['batches'], a['plans'][key]['batches'])
            for trial in row['timings']:
                for kind in ('original', 'candidate'):
                    self.assertEqual(len(trial[kind]['ms']), 30)
                    self.assertAlmostEqual(trial[kind]['p95'], np.percentile(trial[kind]['ms'], 95))
            self.assertEqual(row['passed'], row['ok'] and all(t['passed'] for t in row['timings']))
