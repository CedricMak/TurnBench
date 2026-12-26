"""Check CPU placement and retrieval against ONNX Runtime on the six-document fixture."""
import argparse
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer

from engines import Engine
from model_assets import fetch
from replay_core import encode, normalize, output, rank
from t2_prepare import digest


def verify(cpu, devices):
    if 'intel' not in cpu.casefold() or not devices or any(d.split('.')[0] != 'CPU' for d in devices):
        raise ValueError('Intel CPU placement required')


def run(cache, require_intel):
    import openvino as ov
    cache.mkdir(exist_ok=True, parents=True)
    core = ov.Core()
    name = core.get_property('CPU', 'FULL_DEVICE_NAME').strip()
    path = fetch(cache, 'fp32.onnx')
    tok = Tokenizer.from_file(str(fetch(cache, 'tokenizer.json')))
    tok.enable_padding()
    tok.enable_truncation(max_length=64)
    engine = Engine(cache, 'ort')
    ort = engine.compile(str(path))
    model = core.compile_model(str(path), 'CPU', {'INFERENCE_NUM_THREADS': 2, 'NUM_STREAMS': 1,
                                                'INFERENCE_PRECISION_HINT': 'f32'})
    devices = list(model.get_property('EXECUTION_DEVICES'))
    if require_intel:
        verify(name, devices)
    docs, labels = Path('demo/documents.json'), Path('demo/holdout.json')
    pairs = json.loads(docs.read_text())
    tests = json.loads(labels.read_text())
    index = normalize(output(ort, encode(tok, [text for _, text in pairs])))
    feeds = [encode(tok, [q for _, q in tests[i:i+8]]) for i in range(0, len(tests), 8)]

    def infer(feed):
        values = model(feed)['last_hidden_state']
        scores = normalize(values) @ index.T
        return values, np.argsort(-scores, axis=1, kind='stable'), scores

    timings = {'ort': [], 'ov': []}
    changed = hits = 0
    errors = []
    for i, feed in enumerate(feeds):
        ref, order, _ = rank(ort, feed, index)
        values, actual, _ = infer(feed)
        if values.shape != ref.shape or not np.isfinite(values).all():
            raise ValueError('Invalid output')
        errors.append(float(np.linalg.norm(values-ref)/max(np.linalg.norm(ref), 1e-12)))
        changed += int(np.any(actual[:, :3] != order[:, :3], axis=1).sum())
        hits += sum(pairs[row[0]][0] == tests[i*8+j][0] for j, row in enumerate(actual))
    for cycle in range(10):
        for i, feed in enumerate(feeds):
            for key in (('ort', 'ov') if (i+cycle)%2 else ('ov', 'ort')):
                start = perf_counter()
                if key == 'ort':
                    rank(ort, feed, index)
                else:
                    infer(feed)
                timings[key].append((perf_counter()-start)*1000)
    return dict(cpu=name, devices=devices, system=platform.system(), arch=platform.machine(),
                openvino=ov.__version__, onnxruntime=engine.version, model=digest(path),
                documents=digest(docs), labels=digest(labels), batch=8, queries=len(tests),
                top1_hits=hits, changed=changed, max_relative_l2=max(errors),
                timings={k: dict(ms=v, p50=float(np.median(v)), p95=float(np.percentile(v,95)))
                         for k,v in timings.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', type=Path, default=Path('.models'))
    p.add_argument('--require-intel', action='store_true')
    p.add_argument('--out', type=Path, default=Path('local-results/retrieval.json'))
    args = p.parse_args()
    report = run(args.cache, args.require_intel)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(report['cpu'], report['devices'], report['changed'], report['max_relative_l2'])
    raise SystemExit(int(report['changed'] > 0 or not report['max_relative_l2'] <= .02))
