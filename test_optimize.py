import json
import tempfile
from pathlib import Path
import unittest

import numpy as np

from optimize import decision, drift, convert


class QuantTests(unittest.TestCase):
    def test_top_class(self):
        x=np.array([[1.,1.001],[1.,0.]])
        y=np.array([[1.001,1.],[1.,0.]])
        self.assertTrue(drift(x,y,.02)['ok'])
        r=drift(x,y,.02,True)
        self.assertFalse(r['ok'])
        self.assertEqual(r['top_changes'],1)
        self.assertFalse(drift(x[0],y[0],.02,True)['ok'])

    def test_integer_mismatch(self):
        self.assertFalse(drift(np.array([1]),np.array([2]),1)['ok'])

    def test_limits(self):
        a=dict(p95=10,peak=100)
        b=dict(p95=9,peak=108)
        runs=dict(original=[a,a],int8=[b,b])
        checks=[{'output':{'ok':True}}]*2
        def status():
            return decision(runs,checks,True)['status']
        self.assertEqual(status(),'candidate')
        self.assertEqual(decision(runs,checks,False)['status'],'need_sample')
        runs['int8'][0]=dict(b,p95=10)
        self.assertEqual(status(),'latency')
        runs['int8'][0]=dict(b,peak=120)
        self.assertEqual(status(),'memory')
        checks[0]={}
        self.assertEqual(status(),'output_drift')
        runs['int8'][0]=dict(error='timeout')
        self.assertEqual(status(),'incomplete')

    def test_convert(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/'demo.onnx'
            spec=convert(Path('demo/digits.onnx'),dest)
            self.assertGreater(spec['operators']['MatMulInteger'],0)
            with self.assertRaises(ValueError):
                convert(dest,Path(d)/'double.onnx')
            with self.assertRaises(FileExistsError):
                convert(Path('demo/digits.onnx'),dest)

    def test_intent_records(self):
        data=json.loads(Path('demo/intent-check.json').read_text())
        report=json.loads(Path('demo/intent-quant.json').read_text())
        self.assertEqual(data['candidate_sha256'],report['candidate']['sha256'])
        for backend in ('ort','ov'):
            row=data[backend]
            self.assertEqual(row['changed'],[i for i,(a,b) in enumerate(zip(
                row['original']['top'],row['candidate']['top'])) if a!=b])
            self.assertEqual(report['decisions'][backend]['status'],'output_drift')
