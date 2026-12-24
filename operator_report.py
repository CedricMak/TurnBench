"""Compare executed CPU operator counters, separately from latency measurements."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

from inspect_model import inspect, prepare


def summarize(events):
    totals = defaultdict(float)
    nodes = defaultdict(float)
    for op, kernel, name, us in events:
        totals[op, kernel] += us
        nodes[op, kernel, name] += us
    if not sum(totals.values()):
        raise ValueError('No executed operator counters')
    return dict(groups=[dict(op=k[0], kernel=k[1], us=v) for k, v in
                        sorted(totals.items(), key=lambda p: -p[1])],
                top_nodes=[dict(op=k[0], kernel=k[1], name=k[2], us=v) for k, v in
                           sorted(nodes.items(), key=lambda p: -p[1])[:15]])


def ort_events(trace, repeats):
    runs = sorted((e['ts'], e['ts']+e['dur']) for e in trace if e['name'] == 'model_run')
    if len(runs) != repeats+3:
        raise ValueError('Incomplete runtime trace')
    start, end = runs[-repeats][0], runs[-1][1]
    for e in trace:
        if (e.get('cat') == 'Node' and e['name'].endswith('_kernel_time')
                and start <= e['ts'] < end):
            yield (e['args']['op_name'], e['args']['provider'],
                   e['name'].removesuffix('_kernel_time'), e['dur']/repeats)


def counters(path, feed, backend, repeats):
    if backend == 'ort':
        import onnxruntime as ort
        with tempfile.TemporaryDirectory() as d:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(d)/'trace')
            session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
            for _ in range(3+repeats):
                session.run(None, feed)
            trace = json.loads(Path(session.end_profiling()).read_text())
            return dict(version=ort.__version__, **summarize(ort_events(trace, repeats)))
    import openvino as ov
    compiled = ov.Core().compile_model(str(path), 'CPU', {
        'PERF_COUNT': 'YES', 'INFERENCE_NUM_THREADS': 2, 'NUM_STREAMS': 1,
        'INFERENCE_PRECISION_HINT': 'f32'})
    req = compiled.create_infer_request()
    for _ in range(3+repeats):
        req.infer(feed)
    # OpenVINO exposes accumulated average times. Take one final snapshot.
    rows = ((x.node_type, x.exec_type, x.node_name, x.real_time.total_seconds()*1e6)
            for x in req.profiling_info if x.status == ov.ProfilingInfo.Status.EXECUTED)
    return dict(version=ov.__version__, **summarize(rows))


def compare(original, candidate, sample, repeats=10):
    if not 5 <= repeats <= 100:
        raise ValueError('Use 5–100 repeats')
    a, b = inspect(original), inspect(candidate)
    if a['inputs'] != b['inputs'] or a['outputs'] != b['outputs']:
        raise ValueError('Incompatible model interfaces')
    feed = prepare(a, sample, {})
    result = dict(original=a['sha256'], candidate=b['sha256'], repeats=repeats,
                  fixture={k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in feed.items()})
    for backend in ('ort', 'ov'):
        before, after = [counters(p, feed, backend, repeats) for p in (original, candidate)]
        delta = defaultdict(float)
        for sign, report in [(-1, before), (1, after)]:
            for group in report['groups']:
                delta[group['op'], group['kernel']] += sign * group['us']
        result[backend] = dict(original=before, candidate=after,
                               delta_us=[dict(op=k[0], kernel=k[1], change=v)
                                         for k, v in sorted(delta.items(), key=lambda p: -p[1])])
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('original', 'candidate', 'sample'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    print(json.dumps(compare(args.original, args.candidate, args.sample), indent=2, allow_nan=False))
