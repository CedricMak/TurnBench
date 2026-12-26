import json
import unittest
from unittest.mock import Mock

from packed_check import DEMO, check


class DemoHTTP:
    """Model the HTTP contract without downloading weights or binding a port."""
    def __init__(self, fault=None):
        self.fault = fault
        self.docs = dict(json.loads((DEMO/'documents.json').read_text(encoding='utf8')))
        self.labels = {q: label for label, q in json.loads((DEMO/'holdout.json').read_text(encoding='utf8'))}
        self.slots, self.size = 64, 100000

    def request(self, method, path, body=None, headers=None):
        if path == '/metrics':
            self.payload = (f'turnbench_fp_slots_total {self.slots}.0\n'
                            f'turnbench_fp_output_bytes_total {self.size:.12e}\n').encode()
            return
        if path == '/health':
            runtime = dict(packed=self.fault != 'unpacked', cls_only=True, spin=False,
                           providers=['CPUExecutionProvider'], version='test', threads=2)
            data = dict(ready=True, demo=True, documents=6, mode='fp', batch_limit=16,
                        backend='ort-passive', runtime=runtime)
        else:
            if method != 'POST' or path != '/batch':
                raise AssertionError(path)
            batch = json.loads(body)
            original = batch['force_fp32']
            self.slots += 16 * 8
            self.size += 16 * 2048 * (8 if original and self.fault != 'same_graph' else 1)
            results = []
            for query in batch['queries']:
                key = self.labels[query]
                ids = [key] + [doc for doc in self.docs if doc != key][:2]
                if self.fault == 'changed' and original:
                    ids[1:] = ids[:0:-1]
                if self.fault == 'low_hits':
                    ids.reverse()
                if self.fault == 'duplicates':
                    ids[1] = ids[0]
                results.append(dict(ids=ids, path='fp', batch=16))
            data = dict(results=results[:-1] if self.fault == 'partial' else results)
        self.payload = json.dumps(data).encode()

    def getresponse(self):
        response = Mock(status=200)
        response.read.return_value = self.payload
        return response


class PackedDemoTests(unittest.TestCase):
    def test_matching_graphs_use_separate_tensor_sizes(self):
        result = check(DemoHTTP())
        self.assertEqual(result['ordered_top3_matches'], 48)
        self.assertEqual(result['output_bytes'], dict(packed=98304, original=786432))

    def test_bad_results_and_unverified_paths_fail(self):
        for fault, message in [('changed', 'Ordered top three'), ('unpacked', 'ort-passive'),
                               ('same_graph', 'original tensor'), ('duplicates', 'Invalid packed'),
                               ('partial', 'Incomplete packed'), ('low_hits', 'top-one regression')]:
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, message):
                check(DemoHTTP(fault))

    def test_explicit_policy_must_match(self):
        with self.assertRaisesRegex(ValueError, 'Unexpected dispatch policy'):
            check(DemoHTTP(), 'coalesce')
