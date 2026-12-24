"""Screen bounded MatMul precision choices, then verify finalists on a second input."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import numpy as np
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

from engines import Engine
from inspect_model import inspect, prepare
from optimize import drift


def groups(model):
    """Keep projections sharing an activation together to amortize quantization."""
    graph = model.graph
    fixed = {t.name for t in graph.initializer if t.data_type == onnx.TensorProto.FLOAT}
    fixed -= {v.name for v in graph.input}
    buckets = defaultdict(list)
    named = set()
    for node in graph.node:
        if node.name and node.name in named:
            raise ValueError('Duplicate node names')
        named.add(node.name)
        if node.op_type == 'MatMul' and node.domain in ('', 'ai.onnx') and node.input[1] in fixed:
            if not node.name:
                raise ValueError('Name each eligible MatMul before selective quantization')
            buckets[node.input[0]].append(node.name)
    if not buckets:
        raise ValueError('No named FP32 constant-weight MatMul found')
    return list(buckets.values())


def plans(buckets, limit):
    yield 'all', [name for group in buckets for name in group]
    if len(buckets) > 1:
        for i in np.linspace(0, len(buckets)-1, min(len(buckets), limit-1), dtype=int):
            yield f'group-{i}', buckets[i]


def measure(path, backend, feed, outputs, repeats, reference=None, tolerance=.02, classification=None):
    engine = Engine(path.parent, backend)
    compiled = engine.compile(str(path))
    if backend == 'ort':
        def run():
            return compiled.run(outputs, feed)
    else:
        def run():
            result = compiled(feed)
            return [result[name] for name in outputs]
    for _ in range(3):
        run()
    times = []
    for _ in range(repeats):
        start = perf_counter()
        values = run()
        times.append((perf_counter()-start)*1000)
    if not all(np.isfinite(x).all() and x.size for x in values):
        raise ValueError('Non-finite or empty output')
    checks = {}
    if reference is not None:
        checks = {k: drift(x, y, tolerance, k == classification)
                  for k, x, y in zip(outputs, reference, values, strict=True)}
    return dict(ms=times, p50=float(np.median(times)), p95=float(np.percentile(times, 95)),
                checks=checks, ok=all(c['ok'] for c in checks.values())), values


def eligible(base, candidate):
    return (candidate['ok'] and candidate['p50'] < base['p50']
            and candidate['p95'] <= .95 * base['p95'])


def screen(path, sample, validation, limit=8, repeats=15, tolerance=.02, classification=None):
    import hashlib
    if not (1 <= limit <= 32 and 5 <= repeats <= 200 and math.isfinite(tolerance) and tolerance >= 0):
        raise ValueError('Invalid limit (1–32), repeats (5–200) or tolerance')
    spec = inspect(path)
    if not spec['outputs']:
        raise ValueError('At least one output is required')
    if classification is not None and classification not in spec['outputs']:
        raise ValueError('Unknown classification output')
    if set(spec['operators']) & {'DynamicQuantizeLinear', 'QuantizeLinear', 'MatMulInteger', 'QLinearMatMul'}:
        raise ValueError('Expected an unquantized model')
    train, valid = [prepare(spec, p, {}) for p in (sample, validation)]
    if all(np.array_equal(train[k], valid[k]) for k in train):
        raise ValueError('Supply distinct screening and validation tensors')
    graph = onnx.load(path, load_external_data=False)
    existing = {node.name for node in graph.graph.node}
    renamed = False
    for index, node in enumerate(graph.graph.node):
        if not node.name and node.op_type == 'MatMul':
            node.name = f'TurnBench_MatMul_{index}'
            while node.name in existing:
                node.name += '_'
            existing.add(node.name)
            renamed = True
    buckets = groups(graph)
    choices = dict(plans(buckets, limit))
    def hashes(feed):
        return {k: dict(shape=list(v.shape), sha256=hashlib.sha256(v.tobytes()).hexdigest())
                for k, v in feed.items()}
    result = dict(model=spec['sha256'], system=platform.platform(), choices=choices,
                  screening=hashes(train), validation=hashes(valid), repeats=repeats,
                  tolerance=tolerance, classification=classification, backends={})
    def build(key, dest):
        quantize_dynamic(str(source), str(dest), op_types_to_quantize=['MatMul'],
                         nodes_to_quantize=choices[key], weight_type=QuantType.QInt8,
                         extra_options={'MatMulConstBOnly': True})
        info = inspect(dest)
        if (info['operators'].get('MatMulInteger') != len(choices[key])
                or info['outputs'] != spec['outputs'] or info['inputs'] != spec['inputs']):
            raise ValueError('Unexpected conversion coverage or interface change')
        return info['sha256']
    with tempfile.TemporaryDirectory() as tmp:
        source = path
        if renamed:
            source = Path(tmp)/'named.onnx'
            onnx.save(graph, source)
        del graph
        candidate = Path(tmp)/'candidate.onnx'
        refs = {}
        for backend in ('ort', 'ov'):
            base, refs[backend] = measure(path, backend, train, spec['outputs'], repeats)
            if classification is not None:
                scores = refs[backend][spec['outputs'].index(classification)]
                if scores.ndim != 2 or scores.shape[1] < 2 or scores.dtype.kind != 'f':
                    raise ValueError('Expected a 2D floating classification output with at least two classes')
            result['backends'][backend] = dict(original=base, candidates={}, selected='original')
        for key in choices:
            build(key, candidate)
            for backend, record in result['backends'].items():
                row, _ = measure(candidate, backend, train, spec['outputs'], repeats,
                                 refs[backend], tolerance, classification)
                record['candidates'][key] = row
        for backend, record in result['backends'].items():
            accepted = [k for k, v in record['candidates'].items() if eligible(record['original'], v)]
            if not accepted:
                record['reason'] = 'no_screening_pass'
                continue
            best = min(accepted, key=lambda k: record['candidates'][k]['p95'])
            record['finalist'] = best
            record['candidate_sha256'] = build(best, candidate)
            trials = record['trials'] = []
            for order in [(path, candidate), (candidate, path)]:
                runs = {}
                for p in order:
                    runs[p] = measure(p, backend, valid, spec['outputs'], repeats)
                base, ref = runs[path]
                trial, values = runs[candidate]
                trial['checks'] = {k: drift(x, y, tolerance, k == classification)
                                   for k, x, y in zip(spec['outputs'], ref, values, strict=True)}
                trial['ok'] = all(c['ok'] for c in trial['checks'].values())
                trials.append(dict(original=base, candidate=trial, passed=eligible(base, trial)))
            if all(t['passed'] for t in trials):
                record['selected'] = best
                record['reason'] = 'both_validation_rounds_passed'
            else:
                record['reason'] = 'validation_failed'
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ['model', 'sample', 'validation']:
        p.add_argument(key, type=Path)
    p.add_argument('--limit', type=int, default=8)
    p.add_argument('--repeats', type=int, default=15)
    p.add_argument('--tolerance', type=float, default=.02)
    p.add_argument('--classification')
    a = p.parse_args()
    print(json.dumps(screen(a.model, a.sample, a.validation, a.limit, a.repeats,
                            a.tolerance, a.classification), allow_nan=False, indent=2))
