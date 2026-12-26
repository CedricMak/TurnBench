"""Verify the native demo's session lifetime with no downloads."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from weakref import WeakSet

import numpy as np

from fast_demo import ROOT, prepare


class StartupTests(unittest.TestCase):
    def test_reference_session_is_released_before_packed_load(self):
        live = WeakSet()
        loads = []

        class Session:
            def __init__(self, path, backend, threads=2):
                loads.append((backend, threads, len(live)))
                live.add(self)

        ids = [k for k, _ in json.loads((ROOT/'demo/documents.json').read_text(encoding='utf8'))]
        labels = json.loads((ROOT/'demo/holdout.json').read_text(encoding='utf8'))
        order = np.array([[(ids.index(label) + i) % len(ids) for i in range(3)] for label, _ in labels])

        def rank(tok, index, runtime, queries, k, grouped):
            return SimpleNamespace(ids=order, vectors=np.ones((len(queries), 512)))

        with patch('bulk_search.Runtime', Session), patch('bulk_search.search', rank), \
                patch('bulk_search.load_bundle', return_value=(None, None, ids)), patch('cls_model.build'):
            result = prepare(ROOT, 4, Path('.models'))
        self.assertEqual(loads, [('ort', 2, 0), ('ort-packed', 4, 0)])
        self.assertTrue(result['passed'])
        self.assertEqual(result['top1_hits'], 48)
