"""Check task decisions on a batch of 24 synthetic prompts (not a labeled accuracy test)."""
import json
import tempfile
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from engines import Engine
from optimize import convert
from recovery import encode
from routing import dataset


def evaluate(root):
    model=root/'intent.onnx'
    tok=Tokenizer.from_file(str(root/'tokenizer.json'))
    tok.enable_padding()
    prompts=[text for text,_ in dataset('cal')]
    feed=encode(tok,prompts)
    report={}
    with tempfile.TemporaryDirectory() as tmp:
        quant=Path(tmp)/'quant.onnx'
        spec=convert(model,quant)
        report['candidate_sha256']=spec['sha256']
        for backend in ['ort','ov']:
            engine=Engine(root,backend)
            results=[]
            for path in [model,quant]:
                session=engine.compile(str(path))
                logits=engine.run(session,dict(outputs=['intent_logits']),feed)
                probs=np.exp(logits-logits.max(axis=1,keepdims=True))
                probs/=probs.sum(axis=1,keepdims=True)
                results.append(dict(top=probs.argmax(axis=1).tolist(),
                                    confidence=probs.max(axis=1).tolist()))
                del session
            original,candidate=results
            report[backend]=dict(original=original,candidate=candidate,
                changed=[i for i,(a,b) in enumerate(zip(original['top'],candidate['top'])) if a!=b],
                confidence_crossings=[i for i,(a,b) in enumerate(zip(original['confidence'],candidate['confidence']))
                                      if (a>=.75)!=(b>=.75)])
    return report


if __name__=='__main__':
    print(json.dumps(evaluate(Path('../TraceFAQ/edge_models'))))
