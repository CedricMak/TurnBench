import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from onnx import helper as h, TensorProto as T, numpy_helper, checker
from optimize import fold_weight_reshapes
from public_bench import paired, fetch


def fixture(overridable):
    data=h.make_tensor_value_info('x',T.FLOAT,[1,2])
    weights=h.make_tensor_value_info('w',T.FLOAT,[1,2,3])
    result=h.make_tensor_value_info('y',T.FLOAT,[1,3])
    reshape=h.make_node('Reshape',['w','shape'],['flat'])
    mm=h.make_node('MatMul',['x','flat'],['y'])
    graph=h.make_graph([reshape,mm],'test',[data,weights] if overridable else [data],[result],
                       [numpy_helper.from_array(np.arange(6,dtype=np.float32).reshape(1,2,3),'w'),
                        numpy_helper.from_array(np.array([-1,3],np.int64),'shape')])
    return h.make_model(graph,opset_imports=[h.make_opsetid('',12)])


class PublicSuite(unittest.TestCase):
    def test_fold(self):
        m=fixture(False)
        self.assertEqual(fold_weight_reshapes(m),['flat'])
        checker.check_model(m)
        self.assertEqual(len(m.graph.node),1)
        np.testing.assert_array_equal(numpy_helper.to_array(m.graph.initializer[-1]),np.arange(6).reshape(2,3))

    def test_preserve_input(self):
        m=fixture(True)
        self.assertEqual(fold_weight_reshapes(m),[])
        self.assertEqual(len(m.graph.node),2)

    def test_checksum(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/'mnist-12.tar.gz'
            path.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                fetch(Path(tmp),path.name)

    def test_wrong_to_wrong(self):
        r=paired(np.array([0,0,0]),np.array([0,1,2]),np.array([1,0,3]))
        self.assertEqual(r['changed'],[0,1,2])
        self.assertEqual(r['lost'],[0])
        self.assertEqual(r['gained'],[1])

    def test_reports(self):
        for name in ['mnist-12','mobilenetv2-12','bge']:
            r=json.loads(Path('evidence',name+'.json').read_text())
            self.assertEqual(len(r['trials']),2)
            self.assertGreater(r['candidate']['operators']['MatMulInteger'],0)
            for engine in ['ort','ov']:
                if name=='mnist-12':
                    self.assertEqual(r['fold_verification'][engine]['max_abs'],0)
                if name!='bge':
                    self.assertTrue(r['reference'][engine][0]['comparison']['match'])
                if name!='mobilenetv2-12':
                    a=r['accuracy'][engine]
                    self.assertEqual(a['n'],10000 if name=='mnist-12' else 72)
                    self.assertEqual(a['original']-len(a['lost'])+len(a['gained']),a['candidate'])
                    self.assertTrue(set(a['lost']+a['gained'])<=set(a['changed']))
