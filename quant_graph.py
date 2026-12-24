"""Instrument the ONNX encoder and build independently testable precision variants."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from tokenizers import Tokenizer

from routing import dataset


def dynamic_nodes(model):
    return [n for n in model.graph.node if n.op_type=='DynamicQuantizeLinear']


def probe(model, tokenizer):
    nodes = dynamic_nodes(model)
    names = []
    for node in nodes:
        for name, dtype, shape in zip([node.input[0],*node.output],
                                      [TensorProto.FLOAT,TensorProto.UINT8,TensorProto.FLOAT,TensorProto.UINT8],
                                      [[None,None,None],[None,None,None],[],[]]):
            model.graph.output.append(helper.make_tensor_value_info(name,dtype,shape))
            names.append(name)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    # Exposing intermediate results changes available fusions. Do not time this graph.
    session=ort.InferenceSession(model.SerializeToString(),opts,providers=['CPUExecutionProvider'])

    def observe(feed):
        values=session.run(names,{k:np.asarray(v,dtype=np.int64) for k,v in feed.items()})
        return [values[i:i+4] for i in range(0,len(values),4)]

    def encode(texts):
        rows=tokenizer.encode_batch(texts)
        return {name:[getattr(row,key) for row in rows] for name,key in
                [('attention_mask','attention_mask'),('input_ids','ids'),('token_type_ids','type_ids')]}

    tokenizer.enable_padding()
    bounds=np.zeros((len(nodes),2))
    docs,=[c['feed'] for t in json.loads(Path('capture.json').read_text())['cold']
           for c in t['calls'] if len(c['feed']['input_ids'])>1]
    for feed in [docs]+[encode([q]) for q,_ in dataset('cal')]:
        for bound,(x,*_) in zip(bounds,observe(feed),strict=True):
            bound[0]=min(bound[0],x.min())
            bound[1]=max(bound[1],x.max())
    params={}
    for n,(low,high) in zip(nodes,bounds,strict=True):
        scale=float(np.float32((high-low)/255))
        if not np.isfinite(scale) or scale<=0:
            raise ValueError(n.name)
        params[n.name]=[scale,int(np.clip(np.rint(-low/scale),0,255))]

    traces={}
    questions=[q for q,_ in dataset('test')]
    for index in (21,27,32,34):
        offset=index%8
        feed=encode(questions[index-offset:index-offset+8])
        repeated={name:[values[offset]]*8 for name,values in feed.items()}
        rows=[]
        for n,a,b in zip(nodes,observe(repeated),observe(feed),strict=True):
            def restored(v):
                return (v[1][offset].astype(np.float32)-float(v[3]))*float(v[2])
            delta=abs(restored(a)-restored(b))
            rows.append(dict(node=n.name, restored_mae=float(delta.mean()),
                             restored_max=float(delta.max()), input_delta=float(abs(a[0][offset]-b[0][offset]).max()),
                             scales=[float(a[2]),float(b[2])],zero=[int(a[3]),int(b[3])],
                             changed_codes=int(np.count_nonzero(a[1][offset]!=b[1][offset])),
                             codes=int(a[1][offset].size)))
        traces[index]=rows
    return params,traces


def freeze(model,params):
    for node in dynamic_nodes(model):
        scale,zero=params[node.name]
        _,s,z=node.output
        model.graph.initializer.extend([helper.make_tensor(s,TensorProto.FLOAT,[],[scale]),
                                        helper.make_tensor(z,TensorProto.UINT8,[],[zero])])
        node.op_type='QuantizeLinear'
        node.input.extend([s,z])
        del node.output[1:]
    onnx.checker.check_model(model)
    return model


def build(root,out):
    out.mkdir(parents=True,exist_ok=True)
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    tok.enable_truncation(max_length=512)
    params,traces=probe(onnx.load(root/'int8.onnx'),tok)
    onnx.save(freeze(onnx.load(root/'int8.onnx'),params),out/'fixed.onnx')
    graph=onnx.load(root/'fp32.onnx').graph
    weights={v.name for v in graph.initializer}
    names=[n.name for n in graph.node if n.op_type=='MatMul' and n.input[1] in weights]
    variants={f'layer{i}':[n for n in names if f'/layer.{i}/' in n] for i in range(4)}
    variants['embedding_only']=names
    if any(len(variants[f'layer{i}'])!=6 for i in range(4)):
        raise ValueError('unexpected encoder layout')
    for name,exclude in variants.items():
        quantize_dynamic(str(root/'fp32.onnx'),str(out/(name+'.onnx')),
                         weight_type=QuantType.QInt8,nodes_to_exclude=exclude)
    Path('probe.json').write_text(json.dumps(dict(params=params,traces=traces,excluded=variants),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    p.add_argument('--out',type=Path,default=Path('graph_models'))
    args=p.parse_args()
    build(args.models,args.out)
