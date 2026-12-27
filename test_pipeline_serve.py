"""Standalone export and loopback tests using only the generated demo fixture."""

import json
import shutil
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from demo_model import generate
from inspect_model import inspect
from pipeline_serve import HOST, Handler, Runtime, Server, load_config, parse_inputs


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='TurnBench 导出 ')
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.labels = generate(self.root)
        self.path = self.root / 'model.onnx'
        (self.root / 'digits.onnx').rename(self.path)
        self.sample = self.root / 'digits.npz'
        spec = inspect(self.path)
        self.config = {
            'schema': 'turnbench.local.v1',
            'mode': 'tensor',
            'model': 'model.onnx',
            'sha256': spec['sha256'],
            'threads': 1,
            'inputs': spec['inputs'],
            'outputs': spec['outputs'],
            'files': {},
        }
        self.write_config()

    def write_config(self, **updates):
        (self.root / 'config.json').write_text(json.dumps({**self.config, **updates}))

    def test_manifest_and_runtime_binding(self):
        for bad in [
            {'schema': 'unsupported'},
            {'threads': False},
            {'threads': 0},
            {'threads': 100},
            {'files': {'extra.json': 'a'}},
            {'model': 'other.onnx'},
            {'sha256': 'wrong'},
            {'files': {'model.onnx': 'override'}},
            {'mode': 'GPU'},
            {'mode': 'retrieval'},
            {'provider': 'GPU'},
            {'spinning': True},
            {'execution': 'parallel'},
        ]:
            self.write_config(**bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_config(self.root)
        for key, invalid in [('inputs', {}), ('outputs', ['scores'])]:
            self.write_config(**{key: invalid})
            with self.assertRaises(ValueError):
                Runtime(self.root)
        self.write_config()
        self.path.write_bytes(self.path.read_bytes() + b'changed')
        with self.assertRaisesRegex(ValueError, '摘要'):
            Runtime(self.root)

    def test_tensor_contract(self):
        spec = {'a': {'shape': ['N', 2], 'dtype': 'uint8'}, 'b': {'shape': ['N'], 'dtype': 'bool'}}
        ok = {'a': [[0, 255]], 'b': [True]}
        feed = parse_inputs(ok, spec)
        self.assertEqual(feed['a'].dtype, np.uint8)
        for bad in [
            None,
            {},
            {'b': [True]},
            {**ok, 'c': 3},
            {**ok, 'b': [True, False]},
            {**ok, 'b': [1]},
            {**ok, 'a': [[1], [5, 6]]},
            *({**ok, 'a': [[0, v]]} for v in [-1, 2.7, True, '7', 256, 2**70]),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse_inputs(bad, spec)
        with self.assertRaises(ValueError):
            parse_inputs(ok, spec, limit=2)
        scalar = {'score': {'shape': [], 'dtype': 'float32'}}
        self.assertEqual(parse_inputs({'score': 1}, scalar)['score'].shape, ())
        for bad in [float('nan'), float('inf'), 1e39, [1]]:
            with self.assertRaises(ValueError):
                parse_inputs({'score': bad}, scalar)

    def test_sample_and_search(self):
        runtime = Runtime(self.root)
        runtime.retriever = Mock()
        runtime.retriever.search.return_value = [{'id': 'one'}]
        preview = runtime.smoke(self.sample)
        self.assertEqual(preview['scores']['shape'], [100, 10])
        runtime.retriever.search.assert_called_once_with('测试', 1)
        self.assertEqual(runtime.handle('/search', {'query': '文档'})['results'], [{'id': 'one'}])
        for bad in [{'query': ' '}, {'query': 'x', 'k': True}, {'query': 'x', 'k': 0}]:
            with self.assertRaises(ValueError):
                runtime.handle('/search', bad)
        for name, value in [
            ('wrong', [3]),
            ('pixels', np.zeros((2, 3, 4))),
            ('pixels', np.array([{}])),
        ]:
            sample = BytesIO()
            np.savez(sample, **{name: value})
            with self.assertRaises(ValueError):
                runtime.preview(sample)

    def test_smoke_uses_the_users_query_for_a_restricted_vocabulary(self):
        runtime = Runtime(self.root)
        runtime.retriever = Mock()
        (self.root / 'smoke.txt').write_text('苹果', encoding='utf8')
        runtime.smoke(self.sample)
        runtime.retriever.search.assert_called_once_with('苹果', 1)

    def test_binding_loopback_does_not_need_reverse_dns(self):
        with (
            patch('socket.getfqdn', side_effect=AssertionError('unexpected DNS lookup')),
            Server((HOST, 0), Handler) as service,
        ):
            self.assertEqual(service.server_name, HOST)
            self.assertGreater(service.server_port, 0)
            self.assertEqual(service.server_address, (HOST, service.server_port))

    def test_portable_service(self):
        script = self.root / 'pipeline_serve.py'
        shutil.copy(Path(__file__).with_name(script.name), script)
        # The script runs without any TurnBench package or repository on its import path.
        with subprocess.Popen(
            [
                sys.executable,
                '-I',
                str(script),
                '--port',
                '0',
                '--watch-stdin',
                '--check-sample',
                str(self.sample),
            ],
            cwd=self.root,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ) as proc:
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    reader = pool.submit(proc.stdout.readline)
                    try:
                        line = reader.result(timeout=30)
                    except TimeoutError:
                        proc.kill()
                        raise
                self.assertTrue(line)
                state = json.loads(line)
                self.assertTrue(state['ready'])
                self.assertGreater(state['port'], 0)
                self.assertEqual(state['sha256'], self.config['sha256'])
                self.assertEqual(len(state['preview']['digit']['first']), 8)

                def request(method, path, status=200, data=None, **headers):
                    client = HTTPConnection('127.0.0.1', state['port'], timeout=8)
                    try:
                        if data is not None and not isinstance(data, bytes):
                            data = json.dumps(data).encode()
                        client.request(
                            method, path, data, {'Content-Type': 'application/json', **headers}
                        )
                        res = client.getresponse()
                        body = res.read()
                        self.assertEqual(res.status, status, body[:200])
                        return body if path == '/' else json.loads(body)
                    finally:
                        client.close()

                self.assertIn(b'/predict', request('GET', '/'))
                self.assertNotIn('preview', request('GET', '/health'))
                request('GET', '/health', 403, Host='example.invalid')
                request('POST', '/search', 404, {'query': 'test'})
                request('POST', '/predict', 403, {}, Origin='https://example.invalid')
                request('POST', '/predict', 415, {}, **{'Content-Type': 'text/plain'})
                request('POST', '/predict', 413, {}, **{'Content-Length': '9000000'})
                request('POST', '/predict', 400, {'inputs': {'pixels': [42]}})
                request('POST', '/preview', 415, {})
                npz = {'Content-Type': 'application/x-npz'}
                request('POST', '/preview', 400, b'not NPZ', **npz)
                rerun = request('POST', '/preview', 200, self.sample.read_bytes(), **npz)
                self.assertEqual(rerun['preview'], state['preview'])
                with np.load(self.sample) as data:
                    pixels = data['pixels']
                prediction = request(
                    'POST', '/predict', 200, {'inputs': {'pixels': pixels.tolist()}}
                )
                self.assertGreaterEqual(np.mean(prediction['outputs']['digit'] == self.labels), 0.9)
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise
            self.assertEqual(proc.returncode, 0, proc.stderr.read())
