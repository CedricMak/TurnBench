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

    def test_serving_uses_checked_session_and_rejects_index_drift(self):
        try:
            import turn_api
        except ImportError as exc:
            if exc.name in ('fastapi', 'prometheus_client'):
                self.skipTest('Install API dependencies')
            raise
        from fast_demo import _prepare
        from cls_model import PACKED_NAME
        from tempfile import TemporaryDirectory

        ids = [k for k, _ in json.loads((ROOT/'demo/documents.json').read_text(encoding='utf8'))]
        topics = json.loads((ROOT/'demo/holdout.json').read_text(encoding='utf8'))
        index = np.eye(len(ids), 512, dtype='float32')
        live = SimpleNamespace(ids=ids, index=index.copy(), fp=object())
        used = []
        def rank(tok, matrix, runtime, queries, k, grouped):
            used.append(getattr(runtime, 'session', None))
            return SimpleNamespace(ids=np.array([[ids.index(key)] for key, _ in topics]),
                                   vectors=np.ones((len(topics), 512)))

        with TemporaryDirectory() as tmp, patch('bulk_search.search', rank), \
                patch('bulk_search.load_bundle', return_value=(None, index, ids)), \
                patch('cls_model.build') as export, patch.object(turn_api, 'Retriever', return_value=live):
            directory = Path(tmp)
            (directory/PACKED_NAME).touch()
            audit, model = _prepare(directory, 2, Path('.models'), serve=True)
            self.assertIs(model, live)
            self.assertEqual(used, [None, model.fp])
            self.assertTrue(audit['passed'])
            export.assert_not_called()
            live.index[0,0] = 0
            with self.assertRaisesRegex(ValueError, 'index changed'):
                _prepare(directory, 2, Path('.models'), serve=True)

    def test_wrong_labels_block_an_otherwise_identical_pair(self):
        ids = [k for k, _ in json.loads((ROOT/'demo/documents.json').read_text(encoding='utf8'))]
        result = SimpleNamespace(ids=np.zeros((48,3), dtype=int), vectors=np.ones((48,512)))
        with patch('bulk_search.Runtime'), patch('bulk_search.search', return_value=result), \
                patch('bulk_search.load_bundle', return_value=(None, None, ids)), patch('cls_model.build'):
            audit = prepare(ROOT, 2, Path('.models'))
        self.assertEqual(audit['changed_by_prefix'], [0,0,0])
        self.assertFalse(audit['passed'])
