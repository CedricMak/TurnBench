"""Bounded FP32 CPU retrieval benchmark on T2 or user-supplied queries."""
import argparse
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np

from bulk_search import BATCH, WINDOW, WIDTHS, Runtime, check, load_bundle, search, windows
from intel_retrieval import verify
from cpu_runtime import SETTINGS
from t2_prepare import digest
from batch_bench import query_key, stats as summary

PATHS = {'ort': ('ort', False), 'ort_grouped': ('ort', True),
         'ov': ('ov', False), 'ov_grouped': ('ov', True), 'ov_static_grouped': ('ov-static', True)}
KEYS = list(PATHS)


def schedule(block, window):
    first = (block+window) % len(KEYS)
    return KEYS[first:]+KEYS[:first]


def timed(tok, index, runtime, texts, grouped, k):
    start = perf_counter_ns()
    result = search(tok, index, runtime, texts, k, grouped)
    return result, (perf_counter_ns()-start)/1e6


def custom_groups(path, tok):
    with path.open(encoding='utf8') as source:
        groups = []
        for offset, group in windows(source):
            if offset >= 4096:
                raise ValueError('Use up to 4096 queries for the benchmark')
            groups.append(group)
    texts = [text for group in groups for text in group]
    if len(texts) % WINDOW:
        raise ValueError('Provide complete windows of 64 queries')
    if len({query_key(text) for text in texts}) != len(texts):
        raise ValueError('Duplicate normalized query')
    if len({tuple(tok.encode(text).ids) for text in texts}) != len(texts):
        raise ValueError('Duplicate token sequence after truncation')
    return groups


def run(root, bundle, require_intel, queries=None, k=None):
    import onnxruntime as ort
    import openvino as ov
    import tokenizers
    core = ov.Core()
    cpu = core.get_property('CPU', 'FULL_DEVICE_NAME').strip()
    if require_intel and 'intel' not in cpu.casefold():
        raise ValueError('Intel CPU required')
    tok, index, ids = load_bundle(bundle)
    if queries is None:
        from t2_mixed import provenance
        inputs, hashes = provenance(root, bundle, ort.__version__)
        if ids != [key for key, _ in json.loads((root/'documents.json').read_text())]:
            raise ValueError('Document IDs do not match the T2 index')
        path = root/'fresh-validation.json'
        if digest(path) != hashes['fresh-validation']:
            raise ValueError('Validation data mismatch')
        inputs[path.name] = digest(path)
        texts = [q for _, q, _ in json.loads(path.read_text())]
        groups = [texts[i:i+WINDOW] for i in range(0, len(texts), WINDOW)]
    else:
        groups = custom_groups(queries, tok)
        inputs = {name: digest(bundle/name) for name in ('fp32.onnx','index.npy','tokenizer.json')}
        inputs['queries'] = digest(queries)
    inputs['ids.json'] = digest(bundle/'ids.json')
    k = min(10, len(ids)) if k is None else k
    if not 1 <= k <= min(10, len(ids)):
        raise ValueError('Check k against the document count')
    runtime = {key: Runtime(bundle/'fp32.onnx', backend, core)
               for key, (backend, _) in PATHS.items()}
    rows, cold_ref = {}, []
    for key, (_, grouped) in PATHS.items():
        cold_ms, checks = [], []
        slots = tokens = 0
        for i, group in enumerate(groups):
            output, elapsed = timed(tok, index, runtime[key], group, grouped, k)
            if key == 'ort':
                cold_ref.append(output)
            checks.append(check(cold_ref[i], output))
            slots += output.slots
            tokens += output.tokens
            cold_ms.append(elapsed)
        if require_intel and key.startswith('ov'):
            for meta in runtime[key].loads.values():
                verify(cpu, meta['devices'])
        rows[key] = dict(loads=dict(runtime[key].loads), cold_ms=cold_ms, cold_checks=checks,
                         tokens=tokens, slots=slots, padding=slots-tokens, blocks=[])
        print(key, 'first pass ms', round(sum(cold_ms), 2), 'slots', slots, flush=True)
    for block in range(len(KEYS)):
        block_ms = {key: [] for key in KEYS}
        quality = {key: [] for key in KEYS}
        for i, group in enumerate(groups):
            results = {}
            for key in schedule(block, i):
                output, elapsed = timed(tok, index, runtime[key], group, PATHS[key][1], k)
                if runtime[key].loads != rows[key]['loads']:
                    raise ValueError('Unexpected compile during warm pass')
                results[key] = output
                block_ms[key].append(elapsed)
            for key in KEYS:
                quality[key].append(check(results['ort'], results[key]))
        for key in KEYS:
            rows[key]['blocks'].append(dict(ms=block_ms[key], checks=quality[key]))
        print('Block', block+1, 'complete', flush=True)
    for row in rows.values():
        checks = row['cold_checks']+[x for b in row['blocks'] for x in b['checks']]
        samples = [v for b in row['blocks'] for v in b['ms']]
        row.update(warm_ms=summary(samples), passed=all(c['passed'] for c in checks),
                   worst_row=max(c['worst_row'] for c in checks),
                   worst_window=max(c['relative_l2'] for c in checks),
                   max_changes_per_window=max(c['changed_by_prefix'][-1] for c in checks))
    return dict(cpu=cpu, platform=platform.platform(), python=platform.python_version(),
                numpy=np.__version__, tokenizers=tokenizers.__version__, ort=ort.__version__,
                openvino=ov.__version__, settings=SETTINGS, ort_spinning=False,
                queries=sum(map(len, groups)), inputs=inputs, window=WINDOW, batch=BATCH,
                k=k, documents=len(ids), dataset='t2' if queries is None else 'custom',
                widths=WIDTHS, order=KEYS, paths=rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, default=Path('local-results/api'))
    p.add_argument('--root', type=Path, default=Path('local-results/t2'))
    p.add_argument('--out', type=Path, default=Path('local-results/bulk.json'))
    p.add_argument('--queries', type=Path, help='UTF-8 query lines in complete windows of 64')
    p.add_argument('--k', type=int, choices=range(1,11))
    p.add_argument('--require-intel', action='store_true')
    args = p.parse_args()
    if os.getenv('OPENBLAS_NUM_THREADS') != '1':
        p.error('Set OPENBLAS_NUM_THREADS=1 before starting Python')
    if (args.queries and args.queries.resolve() == args.out.resolve()) or args.out.suffix != '.json':
        p.error('Use a separate JSON output')
    if args.out.resolve().is_relative_to(args.root.resolve()):
        p.error('Write the report outside the dataset directory')
    if args.out.resolve().is_relative_to(args.bundle.resolve()):
        p.error('Write the report outside the model bundle')
    try:
        report = run(args.root, args.bundle, args.require_intel, args.queries, args.k)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        p.error(str(exc))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for key, row in report['paths'].items():
        print(key, 'pass', row['passed'], 'P50', row['warm_ms']['p50'], 'P95', row['warm_ms']['p95'])
    raise SystemExit(int(not all(x['passed'] for x in report['paths'].values())))
