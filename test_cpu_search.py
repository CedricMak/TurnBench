from pathlib import Path
import tempfile
import unittest

import numpy as np
from onnx import helper, TensorProto

from cpu_search import eligible, groups, plans, screen
from operator_report import ort_events, summarize


class SearchTests(unittest.TestCase):
    def test_shared_activation(self):
        nodes = [helper.make_node('MatMul', [src, 'w'], [name], name=name)
                 for src, name in [('x', 'q'), ('x', 'k'), ('y', 'z')]]
        w = helper.make_tensor('w', TensorProto.FLOAT, [1, 1], [1.])
        graph = helper.make_graph(nodes, 'm', [], [], [w])
        model = helper.make_model(graph)
        self.assertEqual(groups(model), [['q', 'k'], ['z']])
        self.assertEqual(list(plans(groups(model), 2)), [('all', ['q', 'k', 'z']), ('group-0', ['q', 'k'])])
        model.graph.input.append(helper.make_tensor_value_info('w', TensorProto.FLOAT, [1, 1]))
        with self.assertRaises(ValueError):
            groups(model)

    def test_screen_limits(self):
        base = dict(p50=8, p95=10)
        self.assertTrue(eligible(base, dict(ok=True, p50=7, p95=9.5)))
        for row in [dict(ok=False, p50=5, p95=6), dict(ok=True, p50=8, p95=9),
                    dict(ok=True, p50=7, p95=9.51)]:
            self.assertFalse(eligible(base, row))

    def test_trace_excludes_warmup(self):
        events = [dict(name='model_run', ts=i*10, dur=9) for i in range(5)]
        events += [dict(name='m_kernel_time', ts=t, dur=4, cat='Node',
                        args=dict(op_name='MatMul', provider='CPU')) for t in [1, 31, 42]]
        result = summarize(ort_events(events, 2))
        self.assertEqual(result['groups'][0]['us'], 4)
        with self.assertRaises(ValueError):
            summarize(ort_events(events, 1))

    def test_demo(self):
        path, sample = Path('demo/digits.onnx'), Path('demo/digits.npz')
        with self.assertRaisesRegex(ValueError, 'distinct'):
            screen(path, sample, sample)
        with tempfile.TemporaryDirectory() as d:
            val = Path(d)/'val.npz'
            with np.load(sample) as data:
                np.savez(val, pixels=data['pixels'][::-1])
            result = screen(path, sample, val, repeats=5, classification='scores')
            for backend in ('ort', 'ov'):
                row = result['backends'][backend]['candidates']['all']
                self.assertIn('top_changes', row['checks']['scores'])
                self.assertEqual(len(row['ms']), 5)

    def test_reject_second_round_regression(self):
        from unittest.mock import patch
        path, sample = Path('demo/digits.onnx'), Path('demo/digits.npz')
        with tempfile.TemporaryDirectory() as d:
            val = Path(d)/'val.npz'
            with np.load(sample) as data:
                np.savez(val, pixels=data['pixels'][:10])
            counts = {'ort': 0, 'ov': 0}

            def fake(model, backend, feed, outputs, *args):
                candidate = model != path
                counts[backend] += 1
                latency = 6 if candidate else 10
                if backend == 'ov' and counts[backend] == 5:
                    latency = 11
                return dict(ok=True, p50=latency, p95=latency), [np.ones(1) for _ in outputs]

            with patch('cpu_search.measure', side_effect=fake):
                records = screen(path, sample, val)['backends']
            self.assertEqual(records['ort']['selected'], 'all')
            self.assertEqual(records['ov']['selected'], 'original')
            self.assertEqual(records['ov']['reason'], 'validation_failed')
