"""No network or external models required."""
import asyncio
from collections import deque
import json
from pathlib import Path
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest

import numpy as np
import onnx
from onnx import helper, TensorProto

from cls_model import build, checked, pack, rewrite
from cpu_runtime import SETTINGS, first_token
from serving_config import validate_config
from thread_study import choose
from remainder_audit import unique_suffix

try:
    from fastapi import HTTPException
    from online_bench import summarize, validate_health
    from turn_api import BatchSearch, Pending, Scheduler, Search, take_ready
except ImportError as exc:
    if exc.name not in ('fastapi', 'uvicorn', 'httpx', 'prometheus_client'):
        raise
    Scheduler = None


class GraphTests(unittest.TestCase):
    def test_cls_only_projection(self):
        import openvino as ov
        x = ov.opset13.parameter([-1, -1, 512], np.float32, name='tokens')
        x.output(0).set_names({'last_hidden_state'})
        model = first_token(ov.Model([x], [x]))
        data = np.arange(3*7*512, dtype='float32').reshape(3,7,512)
        # Use the service's FP32 hint. CPU defaults may round the gathered
        # values to FP16 on Apple Silicon, including odd integers above 2048.
        value = ov.Core().compile_model(model, 'CPU', SETTINGS)([data])[0]
        np.testing.assert_array_equal(value, data[:, :1])

    def test_reject_wrong_output(self):
        import openvino as ov
        for name, shape in [('scores', [1, 4, 512]), ('last_hidden_state', [1, 4, 128])]:
            x = ov.opset13.parameter(shape, np.float32, name='x')
            x.output(0).set_names({name})
            with self.assertRaises(ValueError):
                first_token(ov.Model([x], [x]))

    def test_reject_other_exports(self):
        with self.assertRaises(ValueError):
            rewrite(onnx.load('demo/digits.onnx'))
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d/'fp32.onnx').write_bytes(b'not bge')
            with self.assertRaises(ValueError):
                build(d)
            for packed in (True, False):
                with self.assertRaises(ValueError):
                    checked(d, packed)

    def test_restore_indices_do_not_mix_queries(self):
        from engines import Engine
        # Substitute tiny token vectors for BGE projections. Inspect exactly
        # the GatherND, restore and final CLS edges used in the real export.
        from cls_model import PARENT
        def value(name, dtype, shape):
            return helper.make_tensor_value_info(name, dtype, shape)
        def identity(src, dst, name):
            return helper.make_node('Identity', [src], [dst], name=name)
        x = value('tokens', TensorProto.FLOAT, ['B','T',2])
        mask = value('attention_mask', TensorProto.INT64, ['B','T'])
        z = helper.make_tensor('turnbench.zero', TensorProto.INT64, [1], [0])
        ops = [identity('tokens', PARENT, '/embeddings/LayerNorm/Add_1'),
               identity(PARENT, 'keys', '/encoder/layer.3/attention/self/key/Add'),
               helper.make_node('Gather', [PARENT, 'turnbench.zero'], ['turnbench.cls'],
                                name='TurnBenchCLS', axis=1)]
        graph = helper.make_graph(ops, 'packing', [x, mask],
                                  [value('keys', TensorProto.FLOAT, ['B','T',2]),
                                   value('turnbench.cls', TensorProto.FLOAT, ['B',1,2])], [z])
        model = pack(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 11)], ir_version=8))
        onnx.checker.check_model(model)
        session = Engine(Path('.'), 'ort').compile(model.SerializeToString())
        data = np.arange(24, dtype='float32').reshape(3,4,2)
        valid = np.array([[1,0,0,0],[1,1,1,1],[1,1,0,0]], dtype=np.int64)
        keys, first = session.run(None, dict(tokens=data, attention_mask=valid))
        np.testing.assert_array_equal(first, data[:, :1])
        for i, n in enumerate(valid.sum(1)):
            np.testing.assert_array_equal(keys[i], data[i, np.minimum(np.arange(4), n-1)])

    def test_selection_requires_valid_pair(self):
        def pair(t, score, ok=True):
            return [dict(threads=t, graph=g, passed=ok, p50=score, p95=score+1)
                    for g in ('ort', 'ort-cls')]
        self.assertEqual(choose(pair(2,1)+pair(4,2,False)+pair(8,3)+pair(6,3)), 6)
        with self.assertRaises(ValueError):
            choose(pair(2,1)+pair(4,1)[:1])

    def test_token_collisions_excluded(self):
        tok = SimpleNamespace(encode=lambda q: SimpleNamespace(ids=list(q[:3])))
        rows = [(i, q, []) for i,q in enumerate(['old text', 'old!', 'new', 'new2', 'yes'])]
        self.assertEqual(unique_suffix(tok, rows[:1], rows[1:]), [rows[2],rows[4]])

    def test_safe_modes_and_thread_limits(self):
        for mode in ('auto', 'adaptive', 'switch'):
            validate_config(mode, 'ort', 'fifo')
            for backend, dispatch, threads in [('ort-cls', 'fifo', 2), ('ov', 'fifo', 2),
                                               ('ort','length',2), ('ort','fifo',4)]:
                with self.assertRaises(ValueError):
                    validate_config(mode, backend, dispatch, threads)
        for backend, t in [('ov',4), ('ort',0), ('ort-passive',65), ('unknown',2)]:
            with self.assertRaises(ValueError):
                validate_config('fp', backend, 'fifo', t)


@unittest.skipUnless(Scheduler, 'Install requirements-api.txt')
class DispatchTests(unittest.IsolatedAsyncioTestCase):
    def queue(self, lengths):
        return deque(Pending('文'*n, 1, 0., 10., asyncio.get_running_loop().create_future())
                     for n in lengths)

    async def test_short_and_long_oldest(self):
        for lengths, expected in [([1,44,2,45],[1,2]), ([44,1,45,2],[44,45])]:
            q = self.queue(lengths)
            live = take_ready(q, 2, 'length', 0)
            self.assertEqual([len(j.query) for j in live], expected)
            rest = list(q)
            self.assertTrue(all(j.deferred for j in rest))
            q.extend(self.queue([33,1,12]))
            self.assertEqual(take_ready(q, 2, 'length', 0), rest)

    async def test_deadline_and_equal_cost_keep_fifo(self):
        for lengths in ([1,55,2,53], [1,1,1,1]):
            q = self.queue(lengths)
            if lengths[1] > 1:
                q[-1].deadline = .02
            expected = list(q)[:2]
            self.assertEqual(take_ready(q, 2, 'length', 0), expected)
            self.assertFalse(any(j.deferred for j in q))

    async def test_expiry_cancel_boundary(self):
        q = self.queue([1,55,2,3,58,4])
        q[0].future.cancel()
        expired = q[1]
        expired.deadline = 0
        group = object()
        q[3].group = q[4].group = group
        self.assertEqual([len(j.query) for j in take_ready(q, 2, 'length', 0)], [2])
        self.assertIsInstance(expired.future.exception(), TimeoutError)
        self.assertEqual([len(j.query) for j in take_ready(q, 2, 'length', 0)], [3,58])
        self.assertEqual(len(q), 1)

    async def test_no_starvation_after_cancellation(self):
        q = self.queue([1,55,2,54])
        take_ready(q, 2, 'length', 0)
        q[0].future.cancel()
        expected = q[1]
        q.extend(self.queue([1,2,3,4]))
        self.assertIs(take_ready(q, 2, 'length', 0)[0], expected)

    async def test_cancel_overload_and_drain(self):
        gate, entered = Event(), Event()
        def infer(queries, adaptive):
            entered.set()
            gate.wait(3)
            return [([q], False) for q in queries]
        s = Scheduler(infer, 'fp', 3, 3, 'length')
        try:
            first = asyncio.create_task(s.search(Search(query='first'), 3))
            self.assertTrue(await asyncio.to_thread(entered.wait, 1))
            batch = BatchSearch(queries=['b','a','c'], force_fp32=True)
            task = asyncio.create_task(s.search(batch, 2))
            await asyncio.sleep(0)
            with self.assertRaises(HTTPException) as exc:
                await s.search(Search(query='busy'), .1)
            self.assertEqual(exc.exception.status_code, 429)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(s.queue)
            with self.assertRaises(HTTPException) as exc:
                await s.search(Search(query='late'), .01)
            self.assertEqual(exc.exception.status_code, 504)
            again = asyncio.create_task(s.search(batch, 2))
            await asyncio.sleep(0)
            gate.set()
            await s.close()
            self.assertEqual((await first)['ids'], ['first'])
            self.assertEqual([r['ids'][0] for r in (await again)['results']], batch.queries)
        finally:
            gate.set()
            await s.close()

    async def test_explicit_reference_only_for_forced_batch(self):
        class Backend:
            def __call__(self, qs, adaptive):
                return [(['packed'], False) for q in qs]

            def reference(self, qs, adaptive):
                return [(['original'], False) for q in qs]
        s = Scheduler(Backend(), 'fp', 12, 4, 'length')
        try:
            a, b, c = await asyncio.gather(s.search(Search(query='a'), 1),
                    s.search(BatchSearch(queries=['b'], force_fp32=True), 1),
                    s.search(BatchSearch(queries=['c']), 1))
            self.assertEqual(a['ids'], ['packed'])
            self.assertEqual(b['results'][0]['ids'], ['original'])
            self.assertEqual(c['results'][0]['ids'], ['packed'])
        finally:
            await s.close()

    async def test_response_mapping_and_metrics(self):
        def infer(qs, adaptive):
            infer.input_stats = (len(qs), 4*len(qs), len(qs)*2048)
            return [([q], False) for q in qs]
        s = Scheduler(infer, 'fp', 8, 2, 'length')
        try:
            queries = ['x','ab'*20,'yy','abc'*14]
            out = await asyncio.gather(*(s.search(Search(query=q), 1) for q in queries))
            self.assertEqual([r['ids'][0] for r in out], queries)
            self.assertEqual(s.registry.get_sample_value('turnbench_deferred_total'), 2)
            self.assertEqual(s.registry.get_sample_value('turnbench_fp_output_bytes_total'), 8192)
        finally:
            await s.close()


@unittest.skipUnless(Scheduler, 'Install requirements-api.txt')
class MetricsTests(unittest.TestCase):
    def test_failed_queries_contribute_zero(self):
        ids = list('abcdefghij')
        swapped = list('acbdefghij')
        rows = [('query',ids,{'c'})]*2
        r = summarize(rows, [(1.,swapped,1,None), (5.,None,0,504)], .5)
        self.assertEqual(r['changed_by_prefix'], [0]+[1]*9)
        self.assertEqual(r['changed_by_rank'], [0,1,1]+[0]*7)
        self.assertEqual((r['mrr10'], r['recall10'], r['qps']), (.25,.5,2))
        self.assertFalse(r['passed'])
        self.assertNotIn('query', json.dumps(r))

    def test_all_unsuccessful(self):
        r = summarize([('q',[],set())], [(1.,None,0,429)], 1)
        self.assertIsNone(r['p95'])
        self.assertFalse(r['passed'])

    def test_wrong_placement_or_thread_count(self):
        health = dict(ready=True, mode='fp', backend='ort-passive', dispatch='fifo',
                      documents=8192, batch_limit=16, queue=128, timeout_ms=5000,
                      runtime=dict(providers=['CPUExecutionProvider'], threads=4, spin=False,
                                   cls_only=True, packed=True))
        validate_health(health, 'ort-passive', 'fifo', 4, False)
        for field, wrong in [('threads',8),('spin',True),('providers',['unknown']),('packed',False)]:
            with self.assertRaises(ValueError):
                validate_health({**health, 'runtime': {**health['runtime'], field: wrong}},
                                'ort-passive', 'fifo', 4, False)
