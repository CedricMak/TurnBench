"""Audit the BGE finalist on more query batches and six-document retrieval."""
import argparse
import hashlib
import json
import tempfile
import shutil

from onnxruntime.quantization import quantize_dynamic, QuantType
from cpu_search import eligible, error, measure
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from compare import normalize
from engines import Engine
from optimize import drift
from public_bench import fetch, paired
from recovery import encode
from routing import classify, dataset


def backup(record):
    choices = [k for k, row in record['candidates'].items()
               if k != record['selected'] and error(row) <= .015 and eligible(record['original'], row)]
    return min(choices, key=lambda k: record['candidates'][k]['p95'], default=None)


def audit(cache, folder, retry=False, publish=None):
    if publish and publish.exists():
        raise FileExistsError('Use a new destination')
    with tempfile.TemporaryDirectory() as tmp:
        return evaluate(cache, folder, retry, publish, Path(tmp))


def evaluate(cache, folder, retry, publish, scratch):
    report = json.loads((folder/'channel.json').read_text())
    tokenizer = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tokenizer.enable_padding()
    source = fetch(cache, 'fp32.onnx')
    if hashlib.sha256(source.read_bytes()).hexdigest() != report['model']:
        raise ValueError('Different source model')
    docs, = [c['feed'] for t in json.loads(Path('capture.json').read_text())['cold']
             for c in t['calls'] if len(c['feed']['input_ids']) > 1]
    documents = {k: np.asarray(v, dtype=np.int64) for k, v in docs.items()}
    questions, labels = zip(*dataset('test'))
    results = {}
    for backend in ('ort', 'ov'):
        record = report['backends'][backend]
        if 'exported' not in record:
            continue
        candidate = folder/'channel-winners'/(backend+'.onnx')
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if digest != record['candidate_sha256']:
            raise ValueError('Export hash mismatch')
        key = record['selected']
        trials = []
        if retry:
            previous = json.loads((folder/'audit.json').read_text())[backend]
            if previous['candidate'] != digest or previous['approved']:
                continue
            key = backup(record)
            if key is None:
                continue
            candidate = scratch/(backend+'.onnx')
            quantize_dynamic(str(source), str(candidate), op_types_to_quantize=['MatMul'],
                             nodes_to_quantize=report['choices'][key], per_channel=True,
                             weight_type=QuantType.QInt8, extra_options={'MatMulConstBOnly': True})
            digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
            feed = encode(tokenizer, list(questions[:24]))
            for k, v in feed.items():
                if hashlib.sha256(v.tobytes()).hexdigest() != report['validation'][k]['sha256']:
                    raise ValueError('Validation fixture mismatch')
            for order in [(source, candidate), (candidate, source)]:
                pair = {p: measure(p, backend, feed, ['last_hidden_state'], report['repeats']) for p in order}
                base, ref = pair[source]
                trial, outputs = pair[candidate]
                trial['checks'] = {'last_hidden_state': drift(ref[0], outputs[0], report['tolerance'])}
                trial['ok'] = trial['checks']['last_hidden_state']['ok']
                trials.append(dict(original=base, candidate=trial, passed=eligible(base, trial)))
        engine = Engine(folder, backend)
        sessions = [engine.compile(str(p)) for p in (source, candidate)]

        def forward(feed):
            tensors = [engine.run(s, dict(outputs=['last_hidden_state']), feed) for s in sessions]
            return [normalize(x) for x in tensors], drift(*tensors, report['tolerance'])

        indexes, doc_check = forward(documents)
        result = dict(plan=key, trials=trials, candidate=digest, version=engine.version, documents=doc_check, batches={})
        results[backend] = result
        for size in [24, 8, 1]:
            predictions = [[], []]
            checks = []
            for start in range(0, len(labels), size):
                vectors, check = forward(encode(tokenizer, list(questions[start:start+size])))
                checks.append(check)
                for pred, matrix, queries in zip(predictions, indexes, vectors, strict=True):
                    pred.extend(classify(v) for v in queries @ matrix.T)
            scores = paired(np.asarray(labels), *map(np.asarray, predictions))
            result['batches'][size] = dict(retrieval=scores, checks=checks,
                                           violations=sum(not x['ok'] for x in checks))
        result['passes_all_batches'] = doc_check['ok'] and all(
            not row['violations'] and not row['retrieval']['lost'] for row in result['batches'].values())
        result['approved'] = result['passes_all_batches'] and all(t['passed'] for t in trials or record['trials'])
        if publish and result['approved']:
            publish.mkdir(parents=True, exist_ok=True)
            with candidate.open('rb') as src, (publish/(backend+'.onnx')).open('xb') as dst:
                shutil.copyfileobj(src, dst)
    if not results and not retry:
        raise ValueError('No exported BGE finalist to audit')
    return results


def attach(report, first, second):
    for name, record in report['backends'].items():
        audits = [group[name] for group in (first, second) if name in group]
        record.pop('exported', None)
        record['audits'] = audits
        record['recommendation'] = next((a['plan'] for a in audits if a['approved']), 'original')
    return report


def verify(cache, staging, report, out):
    first, second = {}, {}
    if any('exported' in r for r in report['backends'].values()):
        (staging/'channel.json').write_text(json.dumps(report, allow_nan=False))
        first = audit(cache, staging, publish=out/'approved')
        (staging/'audit.json').write_text(json.dumps(first, allow_nan=False))
        if any(not row['approved'] for row in first.values()):
            second = audit(cache, staging, retry=True, publish=out/'approved-backup')
    return attach(report, first, second)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('.models'))
    parser.add_argument('--folder', type=Path, default=Path('local-results/bge-channel'))
    parser.add_argument('--retry', action='store_true')
    parser.add_argument('--publish-dir', type=Path, help='Local directory for approved models only')
    args = parser.parse_args()
    print(json.dumps(audit(args.cache, args.folder, args.retry, args.publish_dir), allow_nan=False, indent=2))
