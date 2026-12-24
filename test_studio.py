from pathlib import Path
import tempfile
import unittest

import numpy as np

from demo_model import generate
from inspect_model import benchmark, compare_output, inspect, prepare


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.labels=generate(self.root)
        self.model=self.root/'digits.onnx'
        self.sample=self.root/'digits.npz'
        self.spec=inspect(self.model)

    def test_dual_runtime(self):
        r=benchmark(self.model,self.sample,repeats=5)
        self.assertEqual(set(r['checks']),{'scores','digit'},r['backend'])
        self.assertTrue(all(v['match'] for v in r['checks'].values()))
        self.assertEqual(r['actual']['pixels'],[100,1,11,8])
        self.assertTrue(all(len(v['ms'])==5 for v in r['backend'].values()))

    def test_accuracy_distinct_from_parity(self):
        from engines import Engine
        feed=prepare(self.spec,self.sample,{})
        for name in ('ort','ov'):
            model=Engine(self.root,name).compile(str(self.model))
            result=model.run(['digit'],feed)[0] if name=='ort' else model(feed)['digit']
            self.assertGreaterEqual(np.mean(result==self.labels),.90)

    def test_shapes(self):
        for shape in ([],[2,1,11,7],[0,1,11,8],[1000000,1,11,8],[False,1,11,8]):
            with self.assertRaises(ValueError):
                prepare(self.spec,None,{'pixels':shape})
        self.assertEqual(prepare(self.spec,None,{'pixels':[2,1,11,8]})['pixels'].shape,(2,1,11,8))

    def test_shared_dims(self):
        spec={'inputs':{n:{'shape':['N',2],'dtype':'int64'} for n in ('x','mask')}}
        with self.assertRaises(ValueError):
            prepare(spec,None,{'x':[1,2],'mask':[2,2]})
        self.assertTrue(prepare(spec,None,{'x':[1,2],'mask':[1,2]})['mask'].all())

    def test_sample_types(self):
        for kw in ({'bad':np.ones(1)},{'pixels':np.ones((1,1,11,8),dtype='float64')}):
            np.savez(self.sample,**kw)
            with self.assertRaises(ValueError):
                prepare(self.spec,self.sample,{})

    def test_output_checks(self):
        self.assertTrue(compare_output(np.array([.1]),np.array([.100001]))['match'])
        self.assertFalse(compare_output(np.array([1]),np.array([2]))['match'])
        self.assertFalse(compare_output(np.array([1]),np.array([1.]))['match'])
        self.assertFalse(compare_output(np.array([1]),np.array([[1]]))['match'])
