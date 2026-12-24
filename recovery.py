"""Tune static scales against FP32 retrieval scores, then evaluate held-out prompts."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
from tokenizers import Tokenizer

from compare import normalize
from quant_graph import freeze
from routing import dataset

FACTORS = (1., .90, .95, 1.05, 1.10)
NAMES = ('fp32','fixed','tuned')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def encode(tok, texts):
    rows=tok.encode_batch(texts)
    return {k:np.asarray([getattr(r,attr) for r in rows],dtype=np.int64)
            for k,attr in [('input_ids','ids'),('attention_mask','attention_mask'),
                           ('token_type_ids','type_ids')]}


class Index:
    def __init__(self, model):
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=2
        opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(model,opts,providers=['CPUExecutionProvider'])
        docs,=[c['feed'] for t in json.loads(Path('capture.json').read_text())['cold']
               for c in t['calls'] if len(c['feed']['input_ids'])>1]
        self.docs=self.embed({k:np.asarray(v,dtype=np.int64) for k,v in docs.items()})

    def embed(self,feed):
        return normalize(self.session.run(['last_hidden_state'],feed)[0])

    def score(self,feed):
        return self.embed(feed) @ self.docs.T


def predict(scores,t):
    return np.where(scores.max(axis=1)>=t,scores.argmax(axis=1),-1)


def threshold(scores,labels):
    # Equal weight for answering the supported queries and rejecting unsupported ones.
    known=labels>=0
    def key(t):
        correct=predict(scores,t)==labels
        balanced=(correct[known].mean()+correct[~known].mean())/2
        return (-balanced,abs(round(t-.60,3)),-t)
    return min((i/100 for i in range(45,81)),key=key)


def tune(args,tok):
    root=args.models
    questions,labels=zip(*dataset('cal'))
    feeds=[encode(tok,questions[i:i+8]) for i in range(0,len(questions),8)]
    def collect(model):
        index=Index(model)
        return np.concatenate([index.score(f) for f in feeds])
    target=collect(str(root/'fp32.onnx'))
    params=json.loads(Path('probe.json').read_text())['params']
    source=(root/'int8.onnx').read_bytes()
    def evaluate(settings):
        model=freeze(onnx.load_from_string(source),settings)
        scores=collect(model.SerializeToString())
        return float(np.mean((scores-target)**2)),scores
    loss,scores=evaluate(params)
    initial=loss
    scores_by_name={'fp32':target,'fixed':scores}
    steps=[]
    for name in list(params):
        original,zero=params[name]
        trials=[loss]
        chosen=1.
        for factor in FACTORS[1:]:
            candidate={**params,name:[original*factor,zero]}
            value,new_scores=evaluate(candidate)
            trials.append(value)
            if value<loss:
                loss,scores,chosen=value,new_scores,factor
        params[name]=[original*chosen,zero]
        steps.append(dict(node=name,losses=trials,factor=chosen))
        print(len(steps),chosen,loss,flush=True)
    scores_by_name['tuned']=scores
    args.graphs.mkdir(exist_ok=True,parents=True)
    onnx.save(freeze(onnx.load_from_string(source),params),args.graphs/'tuned.onnx')
    report=dict(initial=initial,final=loss,steps=steps,factors=FACTORS,params=params,
                thresholds={k:threshold(v,np.array(labels)) for k,v in scores_by_name.items()},
                hashes={p.name:digest(p) for p in [root/'fp32.onnx',root/'int8.onnx',
                        root/'tokenizer.json',args.graphs/'fixed.onnx',args.graphs/'tuned.onnx',
                        Path('capture.json'),Path('probe.json'),Path('retrieval.tsv')]})
    Path('calibration.json').write_text(json.dumps(report,indent=2))


def metrics(scores,labels,t):
    pred=predict(scores,t)
    return dict(correct=int(sum(pred==labels)),false_accept=int(sum((pred>=0)&(labels<0))),
                false_reject=int(sum((pred<0)&(labels>=0))),
                wrong_topic=int(sum((pred>=0)&(labels>=0)&(pred!=labels))))


def test(args,tok):
    manifest=Path('calibration.json')
    spec=json.loads(manifest.read_text())
    for name,expected in spec['hashes'].items():
        folder=args.graphs if name in ('fixed.onnx','tuned.onnx') else (
            args.models if name.endswith('.onnx') or name=='tokenizer.json' else Path('.'))
        if digest(folder/name)!=expected:
            raise ValueError(f'Recalibrate after changing {name}')
    holdout=Path('holdout.tsv')
    pairs=[line.split('\t') for line in holdout.read_text().splitlines()]
    labels=np.array([int(y) for y,_ in pairs])
    questions=[q for _,q in pairs]
    report=dict(ort=ort.__version__,calibration=digest(manifest),holdout=digest(holdout),models={})
    for name in NAMES:
        path=(args.models if name=='fp32' else args.graphs)/(name+'.onnx')
        index=Index(str(path))
        single=np.vstack([index.score(encode(tok,[q])) for q in questions])
        result=dict(scores=single.tolist(),trials=[])
        for seed in range(6):
            order=np.random.default_rng(seed).permutation(len(labels))
            batch=np.empty_like(single)
            times=[]
            for start in range(0,len(labels),8):
                ids=order[start:start+8]
                tick=perf_counter()
                batch[ids]=index.score(encode(tok,[questions[i] for i in ids]))
                times.append((perf_counter()-tick)*1000)
            result['trials'].append(dict(ms=times,max_delta=float(np.max(abs(single-batch))),
                changes={str(t):int(sum(predict(single,t)!=predict(batch,t)))
                         for t in (.60,spec['thresholds'][name])}))
        result['default']=metrics(single,labels,.60)
        result['adjusted']=metrics(single,labels,spec['thresholds'][name])
        report['models'][name]=result
        print(name,spec['thresholds'][name],result['default'],result['adjusted'])
    Path('recovery.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['tune','test'])
    p.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    p.add_argument('--graphs',type=Path,default=Path('graph_models'))
    args=p.parse_args()
    tok=Tokenizer.from_file(str(args.models/'tokenizer.json'))
    tok.enable_truncation(max_length=512)
    tok.enable_padding()
    (tune if args.stage=='tune' else test)(args,tok)
