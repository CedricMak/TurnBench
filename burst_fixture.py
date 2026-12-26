"""Prepare a disjoint Chinese retrieval pool for the duplicate-request experiment."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

from tokenizers import Tokenizer

from bulk_search import build, load_bundle
from cls_model import build as pack
from model_assets import fetch
from t2_prepare import digest, obtain, rank

DOCUMENTS = 8192
WARM = 32
BLOCKS = 4
ROWS = 128


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def novel(tok, previous, candidates, count):
    """Reject collisions after the exact truncation used by the service."""
    seen = {tuple(tok.encode(text).ids) for text in previous}
    kept = []
    for key, text in candidates:
        tokens = tuple(tok.encode(text).ids)
        if tokens not in seen:
            seen.add(tokens)
            kept.append([key, text])
            if len(kept) == count:
                return kept
    raise ValueError('Too few distinct token sequences')


def select(root, tok):
    import pyarrow.parquet as pq
    docs = obtain(root, 'docs')
    keys = sorted(set(pq.read_table(docs, columns=['id'])['id'].to_pylist()), key=rank)
    prior = keys[:DOCUMENTS]
    candidates = keys[DOCUMENTS:3*DOCUMENTS]
    wanted = set(prior + candidates)
    texts = {}
    for batch in pq.ParquetFile(docs).iter_batches(batch_size=2048, columns=['id','text']):
        for row in batch.to_pylist():
            if row['id'] in wanted:
                texts[row['id']] = row['text']
    selected = novel(tok, (texts[k] for k in prior), ((k, texts[k]) for k in candidates), DOCUMENTS)
    positions = {k: i for i, (k, _) in enumerate(selected)}
    prior = set(prior)
    if prior.intersection(positions) or len(positions) != DOCUMENTS:
        raise ValueError('Document pools overlap')
    old, labels = set(), defaultdict(set)
    for row in pq.read_table(obtain(root, 'labels')).to_pylist():
        if row['score'] <= 0:
            continue
        if row['pid'] in prior:
            old.add(row['qid'])
        if row['pid'] in positions:
            labels[row['qid']].add(positions[row['pid']])
    queries = {r['id']: r['text'] for r in pq.read_table(obtain(root, 'queries')).to_pylist()}
    selected_queries = novel(tok, (queries[k] for k in old),
                             ((k, queries[k]) for k in sorted(labels.keys()-old, key=rank)),
                             WARM + BLOCKS*ROWS)
    return selected, [[k, q, sorted(labels[k])] for k, q in selected_queries]


def prepare(root, cache, destination):
    root.mkdir(exist_ok=True, parents=True)
    cache.mkdir(exist_ok=True, parents=True)
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError('Choose a fresh destination for the burst fixture')
    tok = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tok.enable_truncation(max_length=64)
    documents, rows = select(root, tok)
    print('Selected', len(documents), 'documents and', len(rows), 'queries', flush=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)/'fixture'
        folder.mkdir()
        source = Path(tmp)/'documents.json'
        source.write_text(json.dumps(documents, ensure_ascii=False), encoding='utf8')
        bundle = folder/'bundle'
        build(source, cache, bundle)
        pack(bundle, True)
        _, _, ids = load_bundle(bundle)
        if ids != [k for k, _ in documents]:
            raise ValueError('Index order mismatch')
        meta = dict(documents=fingerprint(documents), queries=fingerprint(rows),
                    manifest=digest(bundle/'manifest.json'))
        (folder/'fixture.json').write_text(json.dumps(dict(meta=meta, rows=rows), ensure_ascii=False), encoding='utf8')
        folder.rename(destination)
        print(json.dumps(meta))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--cache', type=Path, default=Path('.models'))
    p.add_argument('--out', type=Path, default=Path('local-results/bursts'))
    a = p.parse_args()
    prepare(a.root, a.cache, a.out)
