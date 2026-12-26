"""Paired CPU shape study on the pinned BGE retrieval fixture."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
from tokenizers import Tokenizer

from intel_retrieval import verify
from model_assets import fetch
from replay_core import encode, normalize, stable_topk
from t2_prepare import digest

KEYS = ('ort', 'dynamic', 'static')
ORDERS = tuple(permutations(KEYS))
LENGTH = 32
SIZES = (1, 4, 8, 16)
SETTINGS = {'INFERENCE_NUM_THREADS': 2, 'NUM_STREAMS': 1, 'INFERENCE_PRECISION_HINT': 'f32'}


def compile_cpu(core, path, size=None, length=LENGTH):
    start = perf_counter_ns()
    graph = core.read_model(str(path))
    if size is not None:
        graph.reshape({port: [size, length] for port in graph.inputs})
    model = core.compile_model(graph, 'CPU', SETTINGS)
    elapsed = (perf_counter_ns()-start)/1e6
    devices = list(model.get_property('EXECUTION_DEVICES'))
    if not devices or any(d.split('.')[0] != 'CPU' for d in devices):
        raise ValueError(f'Unverified OpenVINO placement: {devices}')
    if size is not None and any(list(p.shape) != [size, length] for p in model.inputs):
        raise ValueError('Unexpected static shape')
    if size is None and not all(p.partial_shape.is_dynamic for p in model.inputs):
        raise ValueError('Expected dynamic BGE inputs')
    return model, dict(load_ms=elapsed, devices=devices)


def compile_ort(path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    start = perf_counter_ns()
    session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
    load_ms = (perf_counter_ns()-start)/1e6
    if session.get_providers() != ['CPUExecutionProvider']:
        raise ValueError('Unexpected ORT provider')
    return session, load_ms


def compare(ref, out):
    if out.shape != ref.shape or out.dtype != ref.dtype or not np.isfinite(out).all():
        raise ValueError('Invalid output')
    a = ref.astype(np.float64)
    diff = float(np.linalg.norm(out-a)/max(np.linalg.norm(a), 1e-12))
    if not np.isfinite(diff):
        raise ValueError('Invalid reference or relative error')
    return diff


def measure(calls, feeds, index, labels, size):
    if not feeds or len(feeds)*size != len(labels):
        raise ValueError('Expected complete batches')
    rows = {k: dict(changed=0, top1_hits=0, max_l2=0., ms=[]) for k in KEYS}
    expected = []
    for i, feed in enumerate(feeds):
        # Warm each backend on every group and check the entire hidden state.
        ref = calls['ort'](feed)
        for key in KEYS:
            values = ref if key == 'ort' else calls[key](feed)
            diff = compare(ref, values)
            ids = stable_topk(normalize(values) @ index.T, 3)
            if key == 'ort':
                expected.append(ids)
            rec = rows[key]
            rec['max_l2'] = max(rec['max_l2'], diff)
            rec['changed'] += int(np.any(ids != expected[i], axis=1).sum())
            rec['top1_hits'] += int((ids[:, 0] == labels[i*size:(i+1)*size]).sum())
    for cycle in range(len(ORDERS)):
        for i, feed in enumerate(feeds):
            for key in ORDERS[(i+cycle) % len(ORDERS)]:
                start = perf_counter_ns()
                values = calls[key](feed)
                elapsed = (perf_counter_ns()-start)/1e6
                rows[key]['ms'].append(elapsed)
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite timed output')
    for row in rows.values():
        row.update(p50=float(np.median(row['ms'])), p95=float(np.percentile(row['ms'], 95)),
                   passed=row['changed'] == 0 and row['max_l2'] <= .02)
    return rows


def run(cache, require_intel):
    import onnxruntime as ort
    import openvino as ov
    core = ov.Core()
    cpu = core.get_property('CPU', 'FULL_DEVICE_NAME').strip()
    if require_intel and 'intel' not in cpu.casefold():
        raise ValueError('Intel CPU required')
    cache.mkdir(parents=True, exist_ok=True)
    path, tokenizer = (fetch(cache, p) for p in ('fp32.onnx', 'tokenizer.json'))
    docs, labels = Path('demo/documents.json'), Path('demo/holdout.json')
    pairs, tests = [json.loads(p.read_text()) for p in (docs, labels)]
    positions = {doc: i for i, (doc, _) in enumerate(pairs)}
    targets = np.asarray([positions[doc] for doc, _ in tests])
    tok = Tokenizer.from_file(str(tokenizer))
    tok.enable_truncation(max_length=64)
    tok.enable_padding()
    session, load_ms = compile_ort(path)

    def reference(feed):
        return session.run(['last_hidden_state'], feed)[0]

    index = normalize(reference(encode(tok, [q for _, q in pairs])))
    if any(len(tok.encode(q).ids) > LENGTH for _, q in tests):
        raise ValueError('Fixed padding would truncate a query')
    tok.enable_padding(length=LENGTH)
    dynamic, meta = compile_cpu(core, path)
    if require_intel:
        verify(cpu, meta['devices'])
    report = dict(cpu=cpu, system=platform.platform(), arch=platform.machine(),
                  python=platform.python_version(), numpy=np.__version__, openvino=ov.__version__,
                  onnxruntime=ort.__version__, settings=SETTINGS, ort_spinning=False,
                  inputs={p.name: digest(p) for p in (path, tokenizer, docs, labels)},
                  queries=len(tests), length=LENGTH, orders=ORDERS, batches={},
                  ort=dict(load_ms=load_ms, providers=session.get_providers()), dynamic=meta)
    for size in SIZES:
        static, info = compile_cpu(core, path, size)
        if require_intel:
            verify(cpu, info['devices'])
        feeds = [encode(tok, [q for _, q in tests[i:i+size]]) for i in range(0, len(tests), size)]
        if any(x.shape != (size, LENGTH) for feed in feeds for x in feed.values()):
            raise ValueError('Unexpected input shape')
        calls = dict(ort=reference, dynamic=lambda f: dynamic(f)['last_hidden_state'],
                     static=lambda f: static(f)['last_hidden_state'])
        rows = measure(calls, feeds, index, targets, size)
        report['batches'][str(size)] = dict(static=info, results=rows)
        print(size, {k: round(v['p95'], 3) for k, v in rows.items()}, flush=True)
        del calls, static
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=Path('.models'))
    parser.add_argument('--require-intel', action='store_true')
    parser.add_argument('--out', type=Path, default=Path('local-results/shapes.json'))
    args = parser.parse_args()
    result = run(args.cache, args.require_intel)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    raise SystemExit(int(not all(r['passed'] for b in result['batches'].values()
                                 for r in b['results'].values())))
