"""Check the isolated six-document ort-passive demo over HTTP. Standard library only."""
import argparse
from contextlib import closing
from http.client import HTTPConnection
import json
from pathlib import Path

from batch_bench import request, validate

DEMO = Path(__file__).resolve().parent/'demo'
BATCH = 16
VECTOR_BYTES = 512 * 4


def counters(conn):
    conn.request('GET', '/metrics')
    response = conn.getresponse()
    payload = response.read().decode()
    if response.status != 200:
        raise ValueError(f'/metrics returned HTTP {response.status}')
    names = ('turnbench_fp_slots_total', 'turnbench_fp_output_bytes_total')
    values = {}
    for line in payload.splitlines():
        name, _, value = line.partition(' ')
        if name in names:
            values[name] = float(value)
    if len(values) != len(names) or not all(v.is_integer() and v >= 0 for v in values.values()):
        raise ValueError('Invalid or missing FP32 counters')
    return tuple(int(values[name]) for name in names)


def check(conn, expected_dispatch=None):
    health = request(conn, '/health')
    runtime = health['runtime']
    if expected_dispatch is not None and health.get('dispatch') != expected_dispatch:
        raise ValueError('Unexpected dispatch policy')
    if not (health['ready'] and health['demo'] and health['documents'] == 6
            and health['mode'] == 'fp' and health['batch_limit'] >= BATCH
            and health['backend'] == 'ort-passive' and runtime['packed'] and runtime['cls_only']
            and not runtime['spin'] and runtime['providers'] == ['CPUExecutionProvider']):
        raise ValueError('Start the ort-passive CPU demo with at least 16 rows per batch')
    rows = json.loads((DEMO/'holdout.json').read_text(encoding='utf8'))
    docs = dict(json.loads((DEMO/'documents.json').read_text(encoding='utf8')))
    validate(rows, BATCH)
    if len(rows) != 48 or len(docs) != 6 or any(key not in docs for key, _ in rows):
        raise ValueError('Unexpected demo corpus or labels')

    hits = 0
    totals = {'packed': 0, 'original': 0}
    slots, output = counters(conn)
    for offset in range(0, len(rows), BATCH):
        group = rows[offset:offset+BATCH]
        rankings = {}
        for path in ('packed', 'original'):
            body = dict(queries=[q for _, q in group], k=3, force_fp32=path == 'original')
            results = request(conn, '/batch', body)['results']
            if len(results) != BATCH:
                raise ValueError(f'Incomplete {path} batch at row {offset}')
            for result in results:
                ids = result['ids']
                if (result['path'] != 'fp' or result['batch'] != BATCH or not isinstance(ids, list)
                        or len(ids) != 3 or len(set(ids)) != 3 or not set(ids) <= docs.keys()):
                    raise ValueError(f'Invalid {path} result in batch at row {offset}')
            rankings[path] = [r['ids'] for r in results]

            # A forced request must actually return the full tensor to the ranker.
            # Comparing identical IDs alone would miss two calls to the same graph.
            new_slots, new_output = counters(conn)
            positions = new_slots - slots
            size = new_output - output
            expected = (BATCH if path == 'packed' else positions) * VECTOR_BYTES
            if not BATCH < positions <= BATCH * 64 or positions % BATCH or size != expected:
                raise ValueError(f'Unexpected {path} tensor size at row {offset}. Use an idle demo.')
            totals[path] += size
            slots, output = new_slots, new_output
        if rankings['packed'] != rankings['original']:
            raise ValueError(f'Ordered top three changed in batch at row {offset}')
        hits += sum(ids[0] == key for ids, (key, _) in zip(rankings['packed'], group, strict=True))
    if hits < 44:
        raise ValueError(f'Demo top-one regression: {hits}/{len(rows)}')
    return dict(queries=len(rows), ordered_top3_matches=len(rows), top1_hits=hits,
                output_bytes=totals, threads=runtime['threads'], ort=runtime['version'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=18772)
    parser.add_argument('--expect-dispatch', help='Require an exact /health dispatch policy')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('Invalid port')
    with closing(HTTPConnection('127.0.0.1', args.port, timeout=20)) as client:
        print(json.dumps(check(client, args.expect_dispatch), allow_nan=False))
