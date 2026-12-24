"""Replay captured tensor calls in fresh workers. macOS / Linux."""
import argparse
import hashlib
import json
import platform
import resource
import statistics
import subprocess
import sys
from pathlib import Path

from bench import CPU, MODELS, replay

STRATEGIES = ['fifo', 'edf', 'sticky', 'drain', 'window', 'dual']


def build(turns, interval):
    jobs = []
    for i, turn in enumerate(turns):
        at = i * interval
        for step, call in enumerate(turn['calls']):
            job = dict(id=len(jobs), at=at, due=at+115, fg=True, turn=i,
                       text=turn['question'], **call)
            if step:
                job['parent'] = len(jobs)-1
            jobs.append(job)
    return jobs


def peak():
    scale = 1024**2 if sys.platform == 'darwin' else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/scale, 2)


def worker(models):
    jobs, policy, load = json.load(sys.stdin)
    cpu = CPU(models)
    if policy == 'reference':
        import time
        for m in MODELS:
            samples = []
            for _ in range(5):
                start = time.perf_counter()
                cpu.load(m, 1)
                samples.append((time.perf_counter()-start)*1000)
            load[m] = statistics.median(samples)
        cpu.sessions.clear()
        for m in MODELS:
            cpu.load(m, 2)
        checks = [hashlib.sha256(cpu.infer(j).tobytes()).hexdigest() for j in jobs]
        return dict(load=load, checks=checks, ort=cpu.ort.__version__)

    # Keep only digests during replay so a batch of hidden states does not
    # accumulate in memory. Timing includes hashing in every worker.
    infer = cpu.infer
    checks = [None]*len(jobs)

    def measured(j):
        return hashlib.sha256(infer(j).tobytes()).hexdigest()

    cpu.infer = measured
    base = peak()
    result = replay(jobs, policy, cpu, load, {}, None)
    for event in result['events']:
        checks[event['id']] = event.pop('digest')
    result.update(peak=peak(), base=base, checks=checks)
    return result


def invoke(models, jobs, policy, load):
    return json.loads(subprocess.check_output(
        [sys.executable, __file__, '--worker', '--models', str(models)],
        input=json.dumps([jobs, policy, load]), text=True, timeout=90))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--models', type=Path, default=Path('../TraceFAQ/edge_models'))
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--out', type=Path, default=Path('agent.json'))
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.models)))
        return
    if args.rounds < 1:
        parser.error('rounds must be positive')
    raw = Path('capture.json').read_bytes()
    data = json.loads(raw)
    report = dict(machine=platform.machine(), system=platform.system(), scenarios={},
                  source=hashlib.sha256(raw).hexdigest(), hashes={})
    for model in MODELS:
        with (args.models/(model+'.onnx')).open('rb') as f:
            report['hashes'][model] = hashlib.file_digest(f, 'sha256').hexdigest()
    for phase, interval in [('cold', 15), ('warm', 15), ('warm', 60)]:
        name = f'{phase}{interval}'
        jobs = build(data[phase], interval)
        ref = invoke(args.models, jobs, 'reference', {})
        report['ort'] = ref['ort']
        runs = []
        report['scenarios'][name] = dict(jobs=jobs, runs=runs, **ref)
        for i in range(args.rounds):
            k = i % len(STRATEGIES)
            for policy in STRATEGIES[k:] + STRATEGIES[:k]:
                r = invoke(args.models, jobs, policy, ref['load'])
                if r.pop('checks') != ref['checks']:
                    raise RuntimeError((name, i, policy, 'output mismatch'))
                runs.append(r)
            print(name, i+1, flush=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
