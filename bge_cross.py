"""Separate BGE query drift from index drift on previously inspected examples."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from onnxruntime.quantization import quantize_dynamic, QuantType
from tokenizers import Tokenizer

from compare import normalize
from engines import Engine
from public_bench import fetch, paired
from recovery import encode
from routing import classify, dataset, THRESHOLD


def cross(matrices, vectors):
    return {f'{q}_query_{d}_index': x @ y.T
            for q, x in vectors.items() for d, y in matrices.items()}


def decisions(scores, labels):
    names = list(scores)
    predictions = {k: np.array(list(map(classify, v))) for k, v in scores.items()}
    ref = predictions['fp_query_fp_index']
    changed = np.flatnonzero(np.any([predictions[k] != ref for k in names], axis=0))
    rows = []
    for i in changed:
        details = {}
        for key, values in scores.items():
            a = values[i]
            details[key] = dict(best=int(a.argmax()), score=float(a.max()),
                                prediction=int(predictions[key][i]),
                                gap=float(a.max()-np.partition(a, -2)[-2]))
        rows.append(dict(index=int(i), truth=int(labels[i]), details=details))
    return dict(paired={k: paired(labels, ref, pred) for k, pred in predictions.items()}, flips=rows)


def study(cache, report, destination):
    source = fetch(cache, 'fp32.onnx')
    if hashlib.sha256(source.read_bytes()).hexdigest() != report['model']:
        raise ValueError('Source mismatch')
    tok = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tok.enable_padding()
    questions, labels = zip(*dataset('test'))
    docs, = [c['feed'] for t in json.loads(Path('capture.json').read_text())['cold']
             for c in t['calls'] if len(c['feed']['input_ids']) > 1]
    docfeed = {k: np.asarray(v, dtype=np.int64) for k, v in docs.items()}
    engine = Engine(cache, 'ort')
    baseline = engine.compile(str(source))
    result = dict(threshold=THRESHOLD, runtime=engine.version, source=report['model'], plans={})
    for audit in report['backends']['ort']['audits']:
        plan = audit['plan']
        path = destination/'candidate.onnx'
        quantize_dynamic(str(source), str(path), op_types_to_quantize=['MatMul'],
                         nodes_to_quantize=report['choices'][plan], per_channel=True,
                         weight_type=QuantType.QInt8, extra_options={'MatMulConstBOnly': True})
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != audit['candidate']:
            raise ValueError('Rebuilt candidate mismatch')
        sessions = dict(fp=baseline, mixed=engine.compile(str(path)))

        def embed(feed):
            return {k: normalize(s.run(['last_hidden_state'], feed)[0]) for k, s in sessions.items()}

        indexes = embed(docfeed)
        batches = {}
        for size in (24, 8, 1):
            parts = [cross(indexes, embed(encode(tok, list(questions[i:i+size]))))
                     for i in range(0, len(labels), size)]
            scores = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            batches[size] = decisions(scores, np.asarray(labels))
            if batches[size]['paired']['mixed_query_mixed_index'] != audit['batches'][str(size)]['retrieval']:
                raise ValueError('Failed to reproduce previous retrieval results')
        result['plans'][plan] = dict(sha256=digest, batches=batches)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('.models'))
    parser.add_argument('--report', type=Path, default=Path('evidence/bge-channel.json'))
    args = parser.parse_args()
    args.cache.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as folder:
        data = study(args.cache, json.loads(args.report.read_text()), Path(folder))
    print(json.dumps(data, indent=2, allow_nan=False))
