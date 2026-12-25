"""Prepare fresh queries and build a reusable FP32 document index."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from t2_prepare import digest, obtain, partition


def prepare_extra(root):
    import pyarrow.parquet as pq
    positions = {k: i for i, (k, _) in enumerate(json.loads((root/'documents.json').read_text()))}
    positives = defaultdict(set)
    for row in pq.read_table(obtain(root, 'labels')).to_pylist():
        if row['score'] > 0 and row['pid'] in positions:
            positives[row['qid']].add(positions[row['pid']])
    queries = {r['id']: r['text'] for r in pq.read_table(obtain(root, 'queries')).to_pylist()}
    parts = partition(queries, positives, (3072, 512, 2048))
    previous = sum((json.loads((root/(k+'.json')).read_text())
                    for k in ('calibration', 'validation', 'test')), [])
    if parts.pop('calibration') != previous:
        raise ValueError('Prior split mismatch')
    for k, rows in parts.items():
        path = root/('fresh-'+k+'.json')
        path.write_bytes(json.dumps(rows, ensure_ascii=False).encode())
        print(k, len(rows), digest(path))


def build_index(root, cache):
    import numpy as np
    from t2_eval import batches, output, normalize, Tokenizer, fetch, Engine
    cache.mkdir(exist_ok=True, parents=True)
    docs = root/'documents.json'
    prior = json.loads(Path('evidence/t2-result.json').read_text())
    if digest(docs) != prior['fixtures']['documents']:
        raise ValueError('Document pool mismatch')
    tok = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    engine = Engine(cache, 'ort')
    model = engine.compile(str(fetch(cache, 'fp32.onnx')))
    parts = []
    for i, feed in enumerate(batches(tok, json.loads(docs.read_text()))):
        parts.append(normalize(output(model, feed)))
        if (i+1) % 64 == 0:
            print('Indexed', (i+1)*32, flush=True)
    dest = root/'fp32-index.npy'
    np.save(dest, np.concatenate(parts), allow_pickle=False)
    (root/'index-meta.json').write_text(json.dumps(dict(sha256=digest(dest), runtime=engine.version,
                                                       source=prior['source'], documents=digest(docs))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['split', 'index'])
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--cache', type=Path, default=Path('.models'))
    args = p.parse_args()
    if args.stage == 'split':
        prepare_extra(args.root)
    else:
        build_index(args.root, args.cache)
