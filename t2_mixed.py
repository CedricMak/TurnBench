"""Select mixed precision on calibration data only. See MIXED_PROTOCOL.md."""
import argparse
import json
import os
from pathlib import Path
import platform
import tempfile

import numpy as np
import onnx
from onnxruntime.quantization import QuantType, quantize_dynamic
from tokenizers import Tokenizer

from engines import Engine
from model_assets import FILES
from optimize import drift
from ordered_replay import BATCH, K, cpu_name, fit_cutoffs, margins, measure, ordered
from replay_core import rank, encode
from t2_eval import metrics
from t2_prepare import digest
from t2_replay import summary

PLANS = ('group-1', 'group-13', 'mix-5-9', 'mix-1-13-0', 'all')
DEPTHS = (3, 10)


def provenance(root, bundle, runtime):
    prior = json.loads(Path('evidence/t2-replay.json').read_text())
    meta = json.loads((root/'index-meta.json').read_text())
    if (meta['runtime'] != runtime or meta['source'] != prior['index']['source']
            or meta['documents'] != prior['index']['documents']):
        raise ValueError('Rebuild the index for this model and ORT version')
    files = {bundle/'fp32.onnx': meta['source'], bundle/'index.npy': meta['sha256'],
             bundle/'tokenizer.json': FILES['tokenizer.json'][1], root/'documents.json': meta['documents']}
    for path, expected in files.items():
        if digest(path) != expected:
            raise ValueError(f'Unexpected asset {path.name}')
    return {p.name: value for p, value in files.items()}, prior['fixtures']


def fixture(root, bundle, runtime):
    inputs, hashes = provenance(root, bundle, runtime)
    index = np.load(bundle/'index.npy', allow_pickle=False)
    if index.shape != (8192, 512) or index.dtype != np.float32 or not np.isfinite(index).all():
        raise ValueError('Invalid index')
    tok = Tokenizer.from_file(str(bundle/'tokenizer.json'))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    return tok, index, inputs, hashes


def split(root, name, tok, hashes):
    path = root/(name+'.json')
    if digest(path) != hashes[name]:
        raise ValueError('Query split mismatch')
    rows = json.loads(path.read_text())
    if len(rows) != 512:
        raise ValueError('Expected 512 queries')
    groups = [encode(tok, [q for _, q, _ in rows[i:i+BATCH]]) for i in range(0, len(rows), BATCH)]
    return groups, [labels for _, _, labels in rows]


def build(source, path, nodes):
    if not nodes or len(nodes) != len(set(nodes)):
        raise ValueError('Expected distinct quantization targets')
    quantize_dynamic(str(source), str(path), op_types_to_quantize=['MatMul'],
                     nodes_to_quantize=nodes, per_channel=True, weight_type=QuantType.QInt8,
                     extra_options={'MatMulConstBOnly': True})
    graph = onnx.load(path).graph
    actual = [n.name for n in graph.node if n.op_type == 'MatMulInteger']
    if sorted(actual) != sorted(n+'_quant' for n in nodes):
        raise ValueError('Quantization coverage mismatch')
    return digest(path)


def calibrate(refs, quant, feeds, index):
    gaps, errors, candidates = [], [], []
    for (values, _), feed in zip(refs, feeds, strict=True):
        out, ids, scores = rank(quant, feed, index, k=K+1)
        errors.append(drift(values, out, .02)['relative_l2'])
        candidates.append(ids[:, :K])
        gaps.append(margins(scores, ids))
    ref = np.concatenate([ids for _, ids in refs])
    candidate, gaps = np.concatenate(candidates), np.concatenate(gaps)
    cuts, crossed = fit_cutoffs(ref, candidate, gaps)
    depths = {}
    for k in DEPTHS:
        replay = (gaps[:, :k] <= cuts[:k]).any(axis=1)
        changed = (ref[:, :k] != candidate[:, :k]).any(axis=1)
        depths[str(k)] = dict(changed=int(changed.sum()), replayed=int(replay.sum()),
                              missed=int((changed & ~replay).sum()))
    return dict(n=len(ref), relative_l2=errors, max_l2=max(errors), cutoffs=cuts.tolist(),
                crossed=crossed.tolist(), depths=depths)


def select(plans, k):
    choices = []
    for key, row in plans.items():
        group = row['depths'][str(k)]
        if 0 <= row['max_l2'] <= .02 and not group['missed'] and group['replayed'] < row['n']:
            choices.append((group['replayed'], -len(row['nodes']), key))
    return min(choices)[2] if choices else None


def relevance(ids, labels):
    mrr, recall, hit = metrics(ids, labels).mean(axis=0)
    return dict(mrr_at_k=float(mrr), recall_at_k=float(recall), hit1=float(hit))


def trial(fp, quant, index, feeds, labels, cuts, block):
    k = len(cuts)
    times = {'fp': [], 'candidate': []}
    baseline, ranked, replays, errors = [], [], [], []
    for i, feed in enumerate(feeds):
        calls = dict(fp=lambda: rank(fp, feed, index, k=k),
                     candidate=lambda: ordered(fp, quant, feed, index, cuts))
        results, elapsed = measure(calls, i+block)
        for key in times:
            times[key].append(elapsed[key])
        a, b, _ = results['fp']
        x, y, mask = results['candidate']
        baseline.append(b)
        ranked.append(y)
        replays.append(int(mask.sum()))
        errors.append(drift(a, x, .02)['relative_l2'])
    ref, ids = np.concatenate(baseline), np.concatenate(ranked)
    timings = {key: summary(ms) for key, ms in times.items()}
    diff = ids != ref
    quality = not diff.any() and max(errors) <= .02
    a, b = timings['fp'], timings['candidate']
    latency = b['p50'] < a['p50'] and b['p95'] <= .95*a['p95']
    return dict(n=len(ref), timing_ms=timings, replayed=sum(replays), per_batch=replays,
                changed_by_rank=diff.sum(axis=0).tolist(),
                changed_by_prefix=np.logical_or.accumulate(diff, axis=1).sum(axis=0).tolist(),
                fp=relevance(ref, labels), candidate=relevance(ids, labels),
                relative_l2=errors, max_l2=max(errors), quality_pass=quality, latency_pass=latency,
                passed=quality and latency and sum(replays) < len(ref))


def study(root, bundle, tmp):
    engine = Engine(bundle, 'ort')
    tok, index, inputs, hashes = fixture(root, bundle, engine.version)
    plans_path = Path('evidence/bge-channel.json')
    registry = json.loads(plans_path.read_text())
    if registry['model'] != inputs['fp32.onnx']:
        raise ValueError('Wrong plan registry')
    source = bundle/'fp32.onnx'
    fp = engine.compile(str(source))
    feeds, _ = split(root, 'calibration', tok, hashes)
    refs = [rank(fp, f, index)[:2] for f in feeds]
    plans = {}
    for name in PLANS:
        path = tmp/(name+'.onnx')
        nodes = registry['choices'][name]
        sha = build(source, path, nodes)
        quant = engine.compile(str(path))
        plans[name] = dict(nodes=nodes, sha256=sha, **calibrate(refs, quant, feeds, index))
        del quant
        print(name, plans[name]['max_l2'], plans[name]['depths'], flush=True)
    decisions = {str(k): select(plans, k) for k in DEPTHS}
    print('Locked', decisions, flush=True)
    validation = {}
    if any(decisions.values()):
        groups, labels = split(root, 'fresh-validation', tok, hashes)
        for depth, name in decisions.items():
            if name is None:
                continue
            cuts = np.asarray(plans[name]['cutoffs'][:int(depth)])
            quant = engine.compile(str(tmp/(name+'.onnx')))
            rank(fp, feeds[0], index, k=len(cuts))
            ordered(fp, quant, feeds[0], index, cuts)
            blocks = [trial(fp, quant, index, groups, labels, cuts, i) for i in range(2)]
            validation[depth] = dict(plan=name, blocks=blocks, passed=all(b['passed'] for b in blocks))
            del quant
    return dict(cpu=cpu_name(), platform=platform.platform(), python=platform.python_version(),
                ort=engine.version, onnx=onnx.__version__, numpy=np.__version__, threads=2,
                batch=BATCH, inputs=inputs, registry=digest(plans_path),
                calibration=hashes['calibration'], validation_hash=hashes['fresh-validation'],
                plans=plans, selected=decisions, validation=validation)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--bundle', type=Path, default=Path('local-results/api'))
    p.add_argument('--out', type=Path, default=Path('local-results/mixed.json'))
    args = p.parse_args()
    if os.getenv('OPENBLAS_NUM_THREADS') != '1':
        p.error('Set OPENBLAS_NUM_THREADS=1 before running')
    if (args.out.suffix != '.json' or any(args.out.resolve().is_relative_to(d.resolve())
                                         for d in (args.root, args.bundle))):
        p.error('Write JSON outside the dataset and model directories')
    with tempfile.TemporaryDirectory() as tmp:
        report = study(args.root, args.bundle, Path(tmp))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for k, result in report['validation'].items():
        print('k', k, 'passed', result['passed'])
