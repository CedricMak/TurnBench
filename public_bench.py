"""Pinned public-model suite. Downloads are local and never packaged."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import onnx
from tokenizers import Tokenizer

from engines import Engine
from inspect_model import compare_output, inspect
from optimize import optimize, fold_weight_reshapes
from recovery import encode
from routing import dataset

from model_assets import FILES, fetch


def images(cache):
    x=gzip.decompress(fetch(cache,'t10k-images-idx3-ubyte.gz').read_bytes())
    y=gzip.decompress(fetch(cache,'t10k-labels-idx1-ubyte.gz').read_bytes())
    return np.frombuffer(x,np.uint8,offset=16).reshape(10000,1,28,28).astype(np.float32)/255, np.frombuffer(y,np.uint8,offset=8)


def paired(labels,a,b):
    if labels.shape!=a.shape or a.shape!=b.shape:
        raise ValueError('prediction count mismatch')
    return dict(n=len(labels),original=int(sum(labels==a)),candidate=int(sum(labels==b)),
                changed=np.flatnonzero(a!=b).tolist(),lost=np.flatnonzero((a==labels)&(b!=labels)).tolist(),
                gained=np.flatnonzero((a!=labels)&(b==labels)).tolist())


def run(name,cache,root):
    sample=root/'input.npz'
    candidate=root/'candidate.onnx'
    if name=='bge':
        model=fetch(cache,'fp32.onnx')
        tok=Tokenizer.from_file(str(fetch(cache,'tokenizer.json')))
        tok.enable_padding()
        feed=encode(tok,[q for q,_ in dataset('cal')])
        classification=None
    else:
        model=root/'original.onnx'
        with tarfile.open(fetch(cache,name+'.tar.gz')) as archive:
            model.write_bytes(archive.extractfile(name+'/'+name+'.onnx').read())
            def read(key):
                pb=archive.extractfile(f'{name}/test_data_set_0/{key}_0.pb').read()
                return onnx.numpy_helper.to_array(onnx.TensorProto.FromString(pb))
            spec=inspect(model)
            feed={next(iter(spec['inputs'])):read('input')}
            target=read('output')
            classification=spec['outputs'][0]
    verified={}
    if name=='mnist-12':
        graph=onnx.load(model)
        if not fold_weight_reshapes(graph):
            raise ValueError('Expected a constant reshape')
        folded=root/'folded.onnx'
        onnx.save(graph,folded)
        xs,labels=images(cache)
        for backend in ('ort','ov'):
            engine=Engine(root,backend)
            before,after=(engine.compile(str(p)) for p in (model,folded))
            worst=0.
            for x in xs:
                batch={'Input3':x[None]}
                a,b=[engine.run(s,dict(outputs=[classification]),batch) for s in (before,after)]
                np.testing.assert_allclose(b,a,rtol=1e-4,atol=1e-5)
                worst=max(worst,float(np.max(abs(a-b))))
            verified[backend]=dict(samples=len(labels),max_abs=worst)
            del before,after
    np.savez(sample,**feed)
    result=optimize(model,sample,classification=classification,export=candidate)
    result['fixture']={k:hashlib.sha256(x.tobytes()).hexdigest() for k,x in feed.items()}
    if name=='bge':
        from compare import normalize
        from routing import classify
        capture=Path('capture.json')
        docs,=[c['feed'] for turn in json.loads(capture.read_text())['cold']
               for c in turn['calls'] if len(c['feed']['input_ids'])>1]
        docfeed={k:np.asarray(v,dtype=np.int64) for k,v in docs.items()}
        test=dataset('test')
        labels=np.array([y for _,y in test])
        result['task_hashes']={str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in [capture,Path('retrieval.tsv')]}
        result['accuracy']={}
        for backend in ('ort','ov'):
            engine=Engine(root,backend)
            predictions=[]
            for path in (model,candidate):
                session=engine.compile(str(path))
                def embed(feed):
                    return normalize(engine.run(session,dict(outputs=['last_hidden_state']),feed))
                matrix=embed(docfeed)
                predicted=[]
                for start in range(0,len(test),8):
                    queries=[q for q,_ in test[start:start+8]]
                    predicted.extend(classify(v) for v in embed(encode(tok,queries)) @ matrix.T)
                predictions.append(np.asarray(predicted))
                del session
            result['accuracy'][backend]=paired(labels,*predictions)
        return result
    result['reference']={}
    result['accuracy']={}
    result['fold_verification']=verified
    for backend in ('ort','ov'):
        engine=Engine(root,backend)
        predictions=[]
        reference=[]
        for path in (model,candidate):
            session=engine.compile(str(path))
            def forward(batch):
                return engine.run(session,dict(outputs=[classification]),batch)
            scores=forward(feed)
            reference.append(dict(top=int(scores.argmax()),expected=int(target.argmax()),
                                  comparison=compare_output(target,scores)))
            if name=='mnist-12':
                preds=np.array([int(forward({'Input3':x[None]}).argmax()) for x in xs])
                predictions.append(preds)
            del session
        result['reference'][backend]=reference
        if predictions:
            result['accuracy'][backend]=paired(labels,*predictions)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache',type=Path,default=Path('.models'))
    parser.add_argument('--out',type=Path,default=Path('local-results'))
    parser.add_argument('--model',choices=['mnist-12','mobilenetv2-12','bge'])
    args=parser.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    args.out.mkdir(parents=True,exist_ok=True)
    for name in ([args.model] if args.model else ['mnist-12','mobilenetv2-12','bge']):
        with tempfile.TemporaryDirectory() as d:
            report=run(name,args.cache,Path(d))
            (args.out/(name+'.json')).write_text(json.dumps(report,allow_nan=False))
            print(name,report['decisions'],report.get('accuracy'),flush=True)
