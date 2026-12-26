"""Bounded offline FP32 search. Read one UTF-8 query per line and emit JSONL."""
import argparse
from dataclasses import dataclass
from itertools import islice
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
from tokenizers import Tokenizer

from model_assets import FILES, fetch
from replay_core import normalize, stable_topk
from seed_bundle import make_index
from cpu_runtime import compile_cpu, compile_ort
from t2_prepare import digest

BATCH = 16
WINDOW = 64
WIDTHS = (16, 24, 32, 64)
BACKENDS = ('ort', 'ort-cls', 'ort-packed', 'ov', 'ov-static')


def build(documents, cache, directory):
    if directory.exists():
        raise FileExistsError('Choose a new bundle path')
    cache.mkdir(parents=True, exist_ok=True)
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
        stage = Path(tmp)/'bundle'
        stage.mkdir()
        for name in ('tokenizer.json', 'fp32.onnx'):
            shutil.copyfile(fetch(cache, name), stage/name)
        shutil.copyfile(documents, stage/'documents.json')
        make_index(stage)
        stage.rename(directory)


def load_bundle(directory):
    files = json.loads((directory/'manifest.json').read_text(encoding='utf8'))['files']
    for name in ('tokenizer.json', 'fp32.onnx', 'ids.json', 'index.npy'):
        if digest(directory/name) != files[name] or (name in FILES and files[name] != FILES[name][1]):
            raise ValueError(f'Unexpected file {name}')
    ids = json.loads((directory/'ids.json').read_text(encoding='utf8'))
    index = np.load(directory/'index.npy', allow_pickle=False)
    if (not isinstance(ids, list) or not 2 <= len(ids) <= 50000
            or not all(isinstance(x, str) and x.strip() for x in ids) or len(set(ids)) != len(ids)
            or index.shape != (len(ids), 512) or index.dtype != np.float32
            or not np.isfinite(index).all()):
        raise ValueError('Invalid document index')
    tok = Tokenizer.from_file(str(directory/'tokenizer.json'))
    tok.no_padding()
    tok.enable_truncation(max_length=64)
    return tok, index, ids


class Runtime:
    """Keep one dynamic model or at most four static widths for the whole stream."""

    def __init__(self, path, backend, core=None, threads=2):
        if backend not in BACKENDS:
            raise ValueError('Unknown backend')
        if not 1 <= threads <= 64 or (backend.startswith('ov') and threads != 2):
            raise ValueError('Use 1..64 threads for ORT or 2 for OpenVINO')
        self.threads = threads
        self.cls_only = backend in ('ort-cls', 'ort-packed')
        if self.cls_only:
            from cls_model import checked
            path = checked(path.parent, backend == 'ort-packed')
        self.path, self.backend, self.core = path, backend, core
        self.models, self.loads = {}, {}
        self.static = backend == 'ov-static'

    def __call__(self, feed):
        key = str(feed['input_ids'].shape[1]) if self.static else 'dynamic'
        if key not in self.models:
            if self.backend.startswith('ort'):
                model, ms = compile_ort(self.path, self.threads)
                meta = dict(load_ms=ms, providers=model.get_providers(), threads=self.threads)
            else:
                if self.core is None:
                    import openvino as ov
                    self.core = ov.Core()
                if self.static:
                    if int(key) not in WIDTHS:
                        raise ValueError('Unexpected static width')
                    model, meta = compile_cpu(self.core, self.path, BATCH, int(key))
                else:
                    model, meta = compile_cpu(self.core, self.path)
            self.models[key], self.loads[key] = model, meta
        model = self.models[key]
        if self.backend.startswith('ort'):
            return model.run(['last_hidden_state'], feed)[0]
        return model(feed)['last_hidden_state']


def packs(rows, grouped, static):
    lengths = [len(r.ids) for r in rows]
    if not lengths or min(lengths) < 1 or max(lengths) > 64:
        raise ValueError('Invalid token length')
    order = list(range(len(rows)))
    if grouped:
        order.sort(key=lengths.__getitem__)
    for start in range(0, len(order), BATCH):
        positions = order[start:start+BATCH]
        width = max(lengths[i] for i in positions)
        if static:
            width = next(n for n in WIDTHS if n >= width)
        # The final static batch duplicates a real row. Never publish filler results.
        padded = positions+[positions[-1]]*(BATCH-len(positions)) if static else positions
        shape = len(padded), width
        feed = {key: np.zeros(shape, dtype=np.int64)
                for key in ('input_ids', 'attention_mask', 'token_type_ids')}
        for j, i in enumerate(padded):
            n, row = lengths[i], rows[i]
            feed['input_ids'][j, :n] = row.ids
            feed['attention_mask'][j, :n] = row.attention_mask
            feed['token_type_ids'][j, :n] = row.type_ids
        yield positions, feed


@dataclass
class Result:
    ids: np.ndarray
    vectors: np.ndarray
    tokens: int
    slots: int


def search(tok, index, runtime, texts, k, grouped):
    if not 1 <= len(texts) <= WINDOW or not 1 <= k <= min(10, len(index)):
        raise ValueError('Check window size, k and number of documents')
    rows = tok.encode_batch(texts)
    vectors = np.empty((len(rows), index.shape[1]), dtype=np.float32)
    ids = np.empty((len(rows), k), dtype=np.intp)
    slots = 0
    for positions, feed in packs(rows, grouped, runtime.static):
        tensor = runtime(feed)
        batch, width = feed['input_ids'].shape
        if (tensor.shape != (batch, 1 if getattr(runtime, 'cls_only', False) else width, index.shape[1])
                or tensor.dtype != np.float32 or not np.isfinite(tensor).all()):
            raise ValueError('Invalid hidden state')
        v = normalize(tensor[:len(positions)])
        vectors[positions] = v
        ids[positions] = stable_topk(v @ index.T, k)
        slots += feed['input_ids'].size
    return Result(ids, vectors, sum(len(r.ids) for r in rows), slots)


def check(ref, trial):
    if ref.ids.shape != trial.ids.shape or ref.vectors.shape != trial.vectors.shape:
        raise ValueError('Unaligned results')
    a = ref.vectors.astype(np.float64)
    delta = a-trial.vectors
    l2 = float(np.linalg.norm(delta)/max(np.linalg.norm(a), 1e-12))
    worst = float(np.max(np.linalg.norm(delta, axis=1)/np.maximum(np.linalg.norm(a, axis=1), 1e-12)))
    changed = np.logical_or.accumulate(ref.ids != trial.ids, axis=1).sum(axis=0).tolist()
    return dict(relative_l2=l2, worst_row=worst, changed_by_prefix=changed,
                passed=changed[-1] == 0 and l2 <= .02 and worst <= .02)


def windows(lines):
    it = iter(lines)
    offset = 0
    while group := list(islice(it, WINDOW)):
        texts = [line.rstrip('\r\n') for line in group]
        for i, text in enumerate(texts, offset+1):
            if not text.strip() or len(text) > 1024:
                raise ValueError(f'Invalid query on line {i}')
        yield offset, texts
        offset += len(texts)
    if not offset:
        raise ValueError('No queries')


def stream(directory, backend, grouped, k, verify, lines, out, threads=2):
    tok, index, keys = load_bundle(directory)
    runtime = Runtime(directory/'fp32.onnx', backend, threads=threads)
    reference = Runtime(directory/'fp32.onnx', 'ort') if verify else None
    queries = rejected = 0
    for offset, texts in windows(lines):
        result = search(tok, index, runtime, texts, k, grouped)
        fallback = False
        if verify:
            baseline = search(tok, index, reference, texts, k, False)
            if not check(baseline, result)['passed']:
                result, fallback = baseline, True
                rejected += len(texts)
        for i, ids in enumerate(result.ids, offset+1):
            print(json.dumps(dict(line=i, ids=[keys[j] for j in ids], fallback=fallback),
                             ensure_ascii=False), file=out)
        queries += len(texts)
        out.flush()
    return dict(queries=queries, verified=verify, fallback_rows=rejected, models=runtime.loads)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    create = sub.add_parser('build')
    create.add_argument('--documents', type=Path, default=Path('demo/documents.json'))
    create.add_argument('--cache', type=Path, default=Path('.models'))
    query = sub.add_parser('search')
    query.add_argument('--backend', choices=BACKENDS, default='ort')
    query.add_argument('--group-by-length', action='store_true')
    query.add_argument('--verify', action='store_true')
    query.add_argument('--threads', type=int, default=2)
    query.add_argument('--k', type=int, default=3)
    for cmd in (create, query):
        cmd.add_argument('--bundle', type=Path, default=Path('local-results/bulk'))
    args = p.parse_args()
    try:
        if args.command == 'build':
            build(args.documents, args.cache, args.bundle)
            return 0
        report = stream(args.bundle, args.backend, args.group_by_length, args.k,
                        args.verify, sys.stdin, sys.stdout, args.threads)
        print(json.dumps(report), file=sys.stderr)
        return int(report['fallback_rows'] > 0)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        p.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
