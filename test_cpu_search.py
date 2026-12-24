from pathlib import Path
import tempfile
import unittest

import numpy as np
from onnx import helper, TensorProto

from cpu_search import combinations, eligible, frontier, groups, plans, screen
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
                return dict(ok=True, p50=latency, p95=latency, checks={}), [np.ones(1) for _ in outputs]

            with patch('cpu_search.measure', side_effect=fake):
                out = Path(d)/'winners'
                records = screen(path, sample, val, per_channel=True, export_dir=out)['backends']
            import hashlib
            import onnx
            self.assertEqual([p.name for p in out.iterdir()], ['ort.onnx'])
            exported = out/'ort.onnx'
            self.assertEqual(hashlib.sha256(exported.read_bytes()).hexdigest(),
                             records['ort']['candidate_sha256'])
            graph = onnx.load(exported).graph
            self.assertTrue(any(t.name.endswith('_scale') and list(t.dims) == [10]
                                for t in graph.initializer))
            with self.assertRaises(FileExistsError):
                screen(path, sample, val, export_dir=out)
            self.assertEqual(records['ort']['selected'], 'all')
            self.assertEqual(records['ov']['selected'], 'original')
            self.assertEqual(records['ov']['reason'], 'validation_failed')

    def test_mixes_rank_by_worst_backend(self):
        choices = dict(plans([['a', 'b'], ['c'], ['d'], ['e']], 5))
        def record(errors):
            return dict(candidates={f'group-{i}': dict(ok=x <= .02, checks={'y': dict(relative_l2=x)})
                                    for i, x in enumerate(errors)})
        rows = dict(ort=record([.001, .003, .005, .001]), ov=record([.01, .004, .002, .03]))
        self.assertEqual(list(combinations(choices, rows, 1)), [('mix-1-2', ['c', 'd'])])
        self.assertEqual(len(list(combinations(choices, rows, 10))), 3)
        self.assertEqual(list(combinations(choices, rows, 0)), [])

    def test_skip_mix_equivalent_to_full(self):
        choices = dict(plans([['a'], ['b']], 3))
        records = dict(ort=dict(candidates={k: dict(ok=True, checks={}) for k in choices}))
        self.assertEqual(list(combinations(choices, records, 5)), [])

    def test_pareto(self):
        def point(p50, p95, drift, ok=True):
            return dict(p50=p50, p95=p95, checks={'x': dict(relative_l2=drift)}, ok=ok)
        rows = dict(original=point(10, 12, 0), quick=point(6, 10, .01),
                    slow=point(7, 11, .01), tail=point(7, 9, .015),
                    invalid=point(1, 1, .03, False))
        self.assertEqual(frontier(rows), ['original', 'quick', 'tail'])

    def test_html_escapes_names(self):
        import json
        from search_report import render
        data = json.loads(Path('evidence/bge-search.json').read_text())
        data['choices']['all'] = ['<script>alert(1)</script>']
        page = render(data)
        self.assertNotIn('<script>', page)
        self.assertIn('&lt;script&gt;', page)
        self.assertIn('OpenVINO', page)
        self.assertIn('ONNX Runtime', page)

    def test_bge_finalist_and_backup_rejected(self):
        import json
        from bge_audit import attach, backup
        from search_report import render
        data = json.loads(Path('evidence/bge-channel.json').read_text())
        record = data['backends']['ort']
        initial, second = record['audits']
        self.assertEqual(backup(record), second['plan'])
        self.assertTrue(all(t['passed'] for t in record['trials']))
        self.assertFalse(initial['approved'])
        self.assertFalse(second['approved'])
        attach(data, {'ort': initial}, {'ort': second})
        self.assertEqual(record['recommendation'], 'original')
        self.assertEqual(render(data).count('保留原模型'), 2)
        attach(data, {'ort': initial}, {'ort': dict(second, approved=True)})
        self.assertEqual(record['recommendation'], second['plan'])

    def test_no_bge_finalist(self):
        from bge_audit import verify
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            data = dict(backends=dict(ort=dict(selected='original')))
            self.assertEqual(verify(root, root, data, root)['backends']['ort']['recommendation'], 'original')
            self.assertFalse(list(root.iterdir()))
