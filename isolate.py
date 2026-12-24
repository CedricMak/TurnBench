"""Change one aspect of batch composition at a time, retaining the target row."""
import json
from pathlib import Path
import sys
from batching import BatchEncoder
from routing import classify, dataset


def isolate(model, group, index):
    tok = model.retriever.tok
    target = group[index]
    tok.enable_padding()
    single = model.scores([target])[0]
    length = max(len(x.ids) for x in tok.encode_batch(group))
    tok.enable_padding(length=length)
    try:
        padded = model.scores([target])[0]
        copies = model.scores([target]*len(group))[index]
        mixed = model.scores(group)[index]
    finally:
        tok.enable_padding()
    return {name:dict(prediction=classify(scores), score=float(scores.max()))
            for name,scores in zip(('single','padded','copies','mixed'),(single,padded,copies,mixed))}


if __name__=='__main__':
    root=Path(sys.argv[1] if len(sys.argv)>1 else '../TraceFAQ/edge_models')
    questions=[q for q,_ in dataset('test')]
    results={}
    for precision in ('int8','fp32'):
        model=BatchEncoder(root,precision=precision)
        rows=[]
        for start in range(0,len(questions),8):
            group=questions[start:start+8]
            for i in range(len(group)):
                rows.append(isolate(model,group,i))
        results[precision]=rows
        for a,b in [('single','padded'),('padded','copies'),('copies','mixed'),('single','mixed')]:
            diff=[i for i,r in enumerate(rows) if r[a]['prediction']!=r[b]['prediction']]
            print(precision,a,b,diff)
    Path('isolation.json').write_text(json.dumps(results))
