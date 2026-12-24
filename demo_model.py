"""Generate an independent, deterministic seven-segment classifier and sample batch."""
from pathlib import Path
import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper, save


def examples(rng, count):
    digits = ['abcdef','bc','abdeg','abcdg','bcfg','acdfg','acdefg','abc','abcdefg','abcdfg']
    lines = [(1,slice(2,6)),(slice(2,5),6),(slice(6,9),6),(9,slice(2,6)),
             (slice(6,9),1),(slice(2,5),1),(5,slice(2,6))]
    y=np.arange(count)%10
    x=np.zeros((count,11,8),np.float32)
    for i,label in enumerate(y):
        for letter in digits[label]:
            x[i][lines[ord(letter)-97]]=rng.uniform(.6,1)
    x+=rng.normal(0,.18,x.shape)
    return np.clip(x,0,1)[:,None,:,:],y


def generate(folder):
    folder.mkdir(parents=True,exist_ok=True)
    x,y=examples(np.random.default_rng(18),2000)
    design=np.column_stack((x.reshape(len(y),-1),np.ones(len(y))))
    weights=np.linalg.solve(design.T@design+np.eye(89),design.T@np.eye(10)[y]).astype('float32')
    nodes=[h.make_node('Flatten',['pixels'],['flat'],axis=1),
           h.make_node('MatMul',['flat','W'],['raw']),
           h.make_node('Add',['raw','bias'],['scores']),
           h.make_node('ArgMax',['scores'],['digit'],axis=1,keepdims=0)]
    graph=h.make_graph(nodes,'seven_segment',
        [h.make_tensor_value_info('pixels',T.FLOAT,['N',1,11,8])],
        [h.make_tensor_value_info('scores',T.FLOAT,['N',10]),
         h.make_tensor_value_info('digit',T.INT64,['N'])],
        [numpy_helper.from_array(weights[:-1],'W'),numpy_helper.from_array(weights[-1],'bias')])
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',13)],ir_version=9)
    checker.check_model(model)
    save(model,folder/'digits.onnx')
    pixels,labels=examples(np.random.default_rng(123),100)
    np.savez(folder/'digits.npz',pixels=pixels)
    return labels


if __name__=='__main__':
    generate(Path('demo'))
