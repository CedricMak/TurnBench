"""Download and prepare a deterministic T2 retrieval subset. Requires pyarrow."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unicodedata
from urllib.request import urlopen

FILES = {
    'queries': ('T2Retrieval', '8731a845f1bf500a4f111cf1070785c793d10e64',
                'queries-00000-of-00001-930bf3b805a80dd9.parquet',
                '47a5866f1e668700420f44b200f9808c9e799208a46da147dfe380b40fb406ec'),
    'docs': ('T2Retrieval', '8731a845f1bf500a4f111cf1070785c793d10e64',
             'corpus-00000-of-00001-8afe7b7a7eca49e3.parquet',
             'd4a207a9277eb1cf31f68ab6a7236cbf3e8fbf9493e0e2b577a34660929fcd17'),
    'labels': ('T2Retrieval-qrels', '1c83b8d1544e529875e3f6930f3a1fcf749a8e97',
               'dev-00000-of-00001-92ed0416056ff7e1.parquet',
               'a283ce5c8bd739e7f5524107586eb21e68d7736172524b79eb5bd844c4b78c00')
}


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def obtain(root, key):
    repo, rev, name, expected = FILES[key]
    dest = root/name
    if not dest.exists():
        url = f'https://huggingface.co/datasets/C-MTEB/{repo}/resolve/{rev}/data/{name}?download=true'
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            target = Path(tmp)/name
            with urlopen(url, timeout=300) as stream, target.open('wb') as output:
                shutil.copyfileobj(stream, output)
            if digest(target) != expected:
                raise ValueError('Download mismatch: '+name)
            target.replace(dest)
    if digest(dest) != expected:
        raise ValueError('Cache mismatch: '+name)
    return dest


def rank(key):
    return hashlib.sha256(('turnbench-t2-v1/'+key).encode()).digest()


def partition(queries, positives, sizes=(512, 512, 2048)):
    rows, seen = [], set()
    for key in sorted(positives, key=rank):
        text = queries[key]
        norm = ''.join(unicodedata.normalize('NFKC', text).casefold().split())
        if not norm or norm in seen or not positives[key]:
            continue
        seen.add(norm)
        rows.append([key, text, sorted(positives[key])])
        if len(rows) == sum(sizes):
            break
    if len(rows) < sum(sizes):
        raise ValueError(f'Only {len(rows)} queries matched the pool')
    a, b, _ = sizes
    return dict(calibration=rows[:a], validation=rows[a:a+b], test=rows[a+b:])


def prepare(root):
    import pyarrow.parquet as pq
    root.mkdir(exist_ok=True, parents=True)
    docs = obtain(root, 'docs')
    ids = pq.read_table(docs, columns=['id'])['id'].to_pylist()
    selected = sorted(set(ids), key=rank)[:8192]
    positions = {key: i for i, key in enumerate(selected)}
    positives = defaultdict(set)
    for row in pq.read_table(obtain(root, 'labels')).to_pylist():
        if row['score'] > 0 and row['pid'] in positions:
            positives[row['qid']].add(positions[row['pid']])
    queries = {r['id']: r['text'] for r in pq.read_table(obtain(root, 'queries')).to_pylist()}
    splits = partition(queries, positives)
    corpus = {}
    for block in pq.ParquetFile(docs).iter_batches(batch_size=2048):
        for row in block.to_pylist():
            if row['id'] in positions:
                corpus[row['id']] = row['text']
    for key, rows in dict(documents=[[k, corpus[k]] for k in selected], **splits).items():
        data = json.dumps(rows, ensure_ascii=False).encode()
        (root/(key+'.json')).write_bytes(data)
        print(key, len(rows), hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    prepare(p.parse_args().root)
