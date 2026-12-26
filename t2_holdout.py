"""Reserve previously unused, multi-positive T2 queries from the pinned document pool."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

from t2_prepare import digest, obtain, partition

SPLITS = ('calibration', 'validation', 'test', 'fresh-validation', 'fresh-test')


def prepare(root):
    import pyarrow.parquet as pq
    docs = root/'documents.json'
    if digest(docs) != json.loads(Path('evidence/t2-result.json').read_text())['fixtures']['documents']:
        raise ValueError('Unexpected T2 document pool')
    ids = [row[0] for row in json.loads(docs.read_text())]
    positions = {key: i for i, key in enumerate(ids)}
    positives = defaultdict(set)
    for row in pq.read_table(obtain(root, 'labels')).to_pylist():
        if row['score'] > 0 and row['pid'] in positions:
            positives[row['qid']].add(positions[row['pid']])
    queries = {r['id']: r['text'] for r in pq.read_table(obtain(root, 'queries')).to_pylist()}
    parts = partition(queries, positives, (5632, 0, 896))
    old = [row for name in SPLITS for row in json.loads((root/(name+'.json')).read_text())]
    if parts['calibration'] != old:
        raise ValueError('Previous splits changed')
    labels = [[[ids[i] for i in indices], q] for _, q, indices in parts['test']]
    target = root/'holdout.json'
    target.write_bytes(json.dumps(labels, ensure_ascii=False).encode())
    print(len(labels), 'queries,', sum(len(p)>1 for p,_ in labels), 'multi-positive,', digest(target))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('local-results/t2'))
    prepare(parser.parse_args().root)
