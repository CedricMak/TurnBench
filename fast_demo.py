"""Check the packed CPU backend against the original graph, then serve the local demo."""
import argparse
import json
import os
from pathlib import Path
import sys

from serving_config import DISPATCH

ROOT = Path(__file__).resolve().parent


def thread_limit():
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    # Leave room for HTTP handling. Respect a Linux container CPU quota where available.
    quota = Path('/sys/fs/cgroup/cpu.max')
    if quota.is_file():
        cap, period = quota.read_text().split()
        if cap != 'max':
            cpus = min(cpus, max(1, int(cap)//int(period)))
    return max(1, min(8, cpus-1))


class _PackedFeed:
    """Use the live service's ORT session for the vector-level startup check."""
    static = False
    cls_only = True

    def __init__(self, session):
        self.session = session

    def __call__(self, feed):
        return self.session.run(['last_hidden_state'], feed)[0]


def prepare(directory, threads, cache):
    """Check without importing the optional web stack."""
    audit, _ = _prepare(directory, threads, cache, serve=False)
    return audit


def _prepare(directory, threads, cache, *, serve):
    from bulk_search import Runtime, build, check, load_bundle, search
    from cls_model import PACKED_NAME, build as compile_packed
    from batch_bench import validate
    docs = ROOT/'demo/documents.json'
    if not directory.exists():
        build(docs, cache, directory)
    tok, index, ids = load_bundle(directory)
    if ids != [key for key, _ in json.loads(docs.read_text(encoding='utf8'))]:
        raise ValueError('Use a separate directory for the demo')
    # Both the service and the standalone runtime check the graph digest
    # immediately before loading it. Only run the exporter on a cache miss.
    if not (directory/PACKED_NAME).exists():
        compile_packed(directory, True)
    tests = json.loads((ROOT/'demo/holdout.json').read_text(encoding='utf8'))
    validate(tests, 16)
    if len(tests) != 48 or any(key not in ids for key, _ in tests):
        raise ValueError('Unexpected demo query set')
    queries = [q for _, q in tests]
    # Each search returns independent arrays, so the two sessions need not coexist.
    model = directory/'fp32.onnx'
    baseline = search(tok, index, Runtime(model, 'ort'), queries, 3, False)
    retriever = None
    if serve:
        import numpy as np
        from turn_api import Retriever
        retriever = Retriever(directory, 'fp', 'ort-passive', threads)
        if retriever.ids != ids or not np.array_equal(retriever.index, index):
            raise ValueError('Demo index changed during startup')
        packed = _PackedFeed(retriever.fp)
    else:
        packed = Runtime(model, 'ort-packed', threads=threads)
    result = search(tok, index, packed, queries, 3, False)
    audit = check(baseline, result)
    audit.update(queries=len(tests), threads=threads, top1_hits=sum(
        ids[row[0]] == label for row, (label, _) in zip(result.ids, tests, strict=True)))
    audit['passed'] = audit['passed'] and audit['top1_hits'] >= 44
    return audit, retriever


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='Test and exit without starting a server')
    p.add_argument('--port', type=int, default=18771)
    p.add_argument('--threads', type=int, default=thread_limit())
    p.add_argument('--dispatch', choices=DISPATCH, default='fifo')
    p.add_argument('--directory', type=Path, default=ROOT/'local-results/fast-demo')
    p.add_argument('--cache', type=Path, default=ROOT/'.models')
    args = p.parse_args()
    if not 1 <= args.threads <= 64 or not 1 <= args.port <= 65535:
        p.error('Invalid thread count or port')
    os.environ.update(OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    if not args.check:
        # Keep the module-level ASGI defaults independent of inherited settings.
        os.environ.update(TURN_MODE='fp', TURN_BACKEND='ort-passive', TURN_THREADS=str(args.threads),
                          TURN_DISPATCH=args.dispatch, TURN_BATCH='16', TURN_QUEUE='128',
                          TURN_TIMEOUT_MS='5000')
    result, retriever = _prepare(args.directory.resolve(), args.threads, args.cache, serve=not args.check)
    print(json.dumps(result, allow_nan=False), flush=True)
    if not result['passed']:
        print('Local quality check failed. No server started.', file=sys.stderr)
        return 1
    if not args.check:
        import uvicorn
        from turn_api import configured_app
        app = configured_app(infer=retriever)
        uvicorn.run(app, host='127.0.0.1', port=args.port, access_log=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
