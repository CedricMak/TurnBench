"""An offline upload-to-search test with a tiny, deterministic two-coordinate encoder."""

import json
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit

from pipeline_serve import load_config
from pipeline_worker import RankingGate, digest, run, write_json


def make_fixture(folder):
    """Create a self-contained retrieval upload. No saved weights or external datasets."""
    folder.mkdir(exist_ok=True, parents=True)
    vocab = {'[PAD]': 0, '[UNK]': 1, '苹果': 2, '香蕉': 3, '梨': 4}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token='[UNK]'))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    tokenizer.save(str(folder / 'tokenizer.json'))
    write_json(
        folder / 'options.json',
        {'mode': 'retrieval', 'demo': False, 'objective': 'latency', 'int8': False},
    )
    write_json(folder / 'documents.json', [['apple', '苹果'], ['banana', '香蕉'], ['pear', '梨']])
    write_json(folder / 'queries.json', ['苹果', '香蕉', '梨', '苹果 苹果'])
    # Unknown tokens have a nonzero vector, including the generic service smoke query.
    vectors = np.array([[0, 0], [0.25, 0.25], [1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    graph = h.make_graph(
        [
            h.make_node('Mul', ['input_ids', 'attention_mask'], ['ids']),
            h.make_node('Gather', ['vectors', 'ids'], ['tokens'], axis=0),
            h.make_node('ReduceSum', ['tokens', 'axes'], ['sentence_embedding'], keepdims=0),
        ],
        'tiny_embedding',
        [
            h.make_tensor_value_info(name, T.INT64, ['batch', 8])
            for name in ('input_ids', 'attention_mask')
        ],
        [h.make_tensor_value_info('sentence_embedding', T.FLOAT, ['batch', 2])],
        [
            numpy_helper.from_array(vectors, 'vectors'),
            numpy_helper.from_array(np.array([1], dtype=np.int64), 'axes'),
        ],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid('', 13)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, folder / 'source.onnx')


def search(port, payload):
    client = HTTPConnection('127.0.0.1', port, timeout=8)
    try:
        client.request(
            'POST', '/search', json.dumps(payload).encode(), {'Content-Type': 'application/json'}
        )
        response = client.getresponse()
        return response.status, json.loads(response.read())
    finally:
        client.close()


class RetrievalExportTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix='TurnBench 检索 ')
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / 'upload'
        make_fixture(self.folder)

    def test_real_bundle(self):
        questions = digest(self.folder / 'queries.json')
        run(self.folder)
        report = json.loads((self.folder / 'report.json').read_text(encoding='utf8'))
        self.assertTrue(report['validation'])
        self.assertEqual(report['retrieval']['query_sha256'], questions)
        self.assertEqual(report['retrieval']['k'], 3)
        self.assertTrue(
            any(
                c['sha256'] == report['model_sha256']
                and c['threads'] == report['selected']['threads']
                and c['changed'] == 0
                for c in report['retrieval']['checks']
            )
        )
        extracted = self.folder.parent / '解压目录'
        assets = {'documents.json', 'index.npy', 'pipeline_retrieval.py', 'tokenizer.json'}
        with ZipFile(self.folder / 'bundle.zip') as z:
            # No original graph, raw samples, queries, or other job files should ship.
            self.assertCountEqual(
                z.namelist(),
                [
                    *assets,
                    'model.onnx',
                    'pipeline_serve.py',
                    'config.json',
                    'requirements.txt',
                    'README.md',
                ],
            )
            z.extractall(extracted)
        config = load_config(extracted)
        self.assertEqual(set(config['files']), assets)
        self.assertEqual(digest(extracted / 'config.json'), report['config_sha256'])
        self.assertEqual(config['sha256'], report['model_sha256'])
        self.assertEqual(np.load(extracted / 'index.npy', allow_pickle=False).shape, (3, 2))
        with subprocess.Popen(
            [sys.executable, '-E', 'pipeline_serve.py', '--port', '0', '--watch-stdin'],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=extracted,
        ) as proc:
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    try:
                        line = pool.submit(proc.stdout.readline).result(timeout=30)
                    except TimeoutError:
                        proc.kill()
                        raise
                self.assertTrue(line)
                state = json.loads(line)
                self.assertTrue(state['ready'])
                self.assertEqual(state['mode'], 'retrieval')
                self.assertEqual(state['sha256'], report['model_sha256'])
                for bad in [{'query': ' '}, {'query': '香蕉', 'k': 0}, {'query': '香蕉', 'k': '3'}]:
                    self.assertEqual(search(state['port'], bad)[0], 400)
                status, payload = search(state['port'], {'query': '香蕉 香蕉', 'k': 2})
                self.assertEqual(status, 200)
                results = payload['results']
                # The other two documents tie at zero. The earlier one should win.
                self.assertEqual([r['id'] for r in results], ['banana', 'apple'])
                self.assertEqual(results[0]['text'], '香蕉')
                self.assertAlmostEqual(results[0]['score'], 1.0)
            finally:
                proc.stdin.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    raise
            self.assertEqual(proc.returncode, 0, proc.stderr.read())
        (extracted / 'documents.json').write_text('[]')
        with self.assertRaisesRegex(ValueError, '摘要'):
            load_config(extracted)

    def test_invalid_upload(self):
        for name, bad in [
            ('documents.json', [['same', '苹果'], ['same', '香蕉']]),
            ('queries.json', ['苹果', '苹果', '香蕉', '梨']),
            ('queries.json', ['苹果', '香蕉', '梨']),
            ('queries.json', ['苹果', ' ', '香蕉', '梨']),
        ]:
            with self.subTest(name=name, bad=bad):
                make_fixture(self.folder)
                write_json(self.folder / name, bad)
                with self.assertRaises(ValueError):
                    run(self.folder)
                self.assertFalse((self.folder / 'bundle.zip').exists())

    def test_ranking_guard_rejects_changed_neighbors(self):
        gate = RankingGate(self.folder)
        path = self.folder / 'source.onnx'
        self.assertIsNone(gate(path, 1))
        model = onnx.load(path)
        weights = model.graph.initializer[0]
        values = numpy_helper.to_array(weights).copy()
        values[4] = values[3]
        weights.CopyFrom(numpy_helper.from_array(values, 'vectors'))
        modified = self.folder / 'changed.onnx'
        onnx.save(model, modified)
        self.assertTrue(gate(modified, 1))
        self.assertGreater(gate.audit[-1]['changed'], 0)
