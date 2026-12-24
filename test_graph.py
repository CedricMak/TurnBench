import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from graph_eval import VARIANTS, groups
from routing import dataset


class GraphTests(unittest.TestCase):
    def test_calibration(self):
        p=json.loads(Path('probe.json').read_text())
        self.assertEqual(len(p['params']),16)
        for scale,zero in p['params'].values():
            self.assertGreater(scale,0)
            self.assertTrue(0<=zero<=255)
        for i in ('21','27','32'):
            first=next(row for row in p['traces'][i] if row['changed_codes'])
            self.assertEqual(first['input_delta'],0)
            self.assertNotEqual(first['scales'][0],first['scales'][1])
            self.assertGreater(first['restored_mae'],0)

    def test_exclusions(self):
        variants=json.loads(Path('probe.json').read_text())['excluded']
        names=[]
        for i in range(4):
            layer=variants[f'layer{i}']
            self.assertEqual(len(layer),6)
            names.extend(layer)
        self.assertEqual(len(set(names)),24)
        self.assertEqual(set(names),set(variants['embedding_only']))

    def test_artifacts(self):
        data=json.loads(Path('graph.json').read_text())
        self.assertEqual(len(data['runs']),32)
        for f in ('capture.json','retrieval.tsv'):
            self.assertEqual(data['hashes'][f],hashlib.sha256(Path(f).read_bytes()).hexdigest())
        for v in VARIANTS:
            runs=[r for r in data['runs'] if r['variant']==v]
            self.assertEqual({r['round'] for r in runs},{1,2,3,4})
        labels=[y for _,y in dataset('test')]
        for run in data['runs']:
            self.assertEqual(len(run['single']),72)
            self.assertEqual(len(run['trials']),6)
            for trial in run['trials']:
                preds=trial['predictions']
                self.assertEqual(len(preds),72)
                self.assertEqual(trial['changed'],sum(x!=y for x,y in zip(preds,run['single'])))
                self.assertEqual(trial['correct'],sum(x==y for x,y in zip(preds,labels)))
                self.assertTrue(all(t>0 for t in trial['ms']))
                self.assertEqual(len(trial['ms']),9)
                if run['variant'] in ('fp32','fixed','embedding_only'):
                    self.assertEqual(trial['changed'],0)

    def test_orders(self):
        orders=list(groups(72))
        self.assertEqual(len(set(map(tuple,orders))),6)
        for order in orders:
            self.assertEqual(sorted(order),list(range(72)))

    def test_freeze(self):
        import onnx
        from onnx import helper,TensorProto
        from quant_graph import freeze
        def value(name):
            return helper.make_tensor_value_info(name,TensorProto.FLOAT,[2])
        q=helper.make_node('DynamicQuantizeLinear',['x'],['y','s','z'],name='q')
        dq=helper.make_node('DequantizeLinear',['y','s','z'],['out'])
        graph=helper.make_graph([q,dq],'tiny',[value('x')],[value('out')])
        model=helper.make_model(graph,opset_imports=[helper.make_opsetid('',11)])
        result=freeze(model,{'q':(.25,100)})
        self.assertEqual(result.graph.node[0].op_type,'QuantizeLinear')
        self.assertEqual(list(result.graph.node[0].input),['x','s','z'])
        self.assertEqual([i.name for i in result.graph.initializer],['s','z'])
