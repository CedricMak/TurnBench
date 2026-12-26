"""Exercise the real experiment planner and independently verify each job export."""

import argparse
import asyncio
import json
import os
from pathlib import Path

from fast_demo import ROOT, prepare, thread_limit
from lab_agent import Goal, execute, verify

CASES = [
    Goal(objective='throughput', clients=32, traffic='burst', p95_ms=500),
    Goal(objective='latency', clients=8, traffic='cyclic', p95_ms=500),
    Goal(objective='cpu', clients=8, traffic='burst', p95_ms=500),
    Goal(objective='latency', clients=32, traffic='cyclic', p95_ms=1),
]


def audit(reports):
    decisions = []
    for goal, report in zip(CASES, reports, strict=True):
        verify(report)
        if goal.model_dump() != report['goal'] or any('error' in r for r in report['runs']):
            raise ValueError('Wrong task or failed worker')
        choice = report['decision']['choice']
        if (goal.p95_ms == 1) != (choice is None):
            raise ValueError('Expected a feasible target at 500ms and abstention at 1ms')
        decisions.append((goal.objective, goal.p95_ms, choice, report['decision']['reason']))
    return decisions


async def run():
    directory = ROOT / 'local-results/fast-demo'
    check = await asyncio.to_thread(prepare, directory, thread_limit(), ROOT / '.models')
    if not check['passed']:
        raise ValueError('Failed startup validation')
    reports = []
    for goal in CASES:
        print(goal, flush=True)
        async with asyncio.timeout(300):
            report = await execute(directory, goal, lambda *args: None)
        print(report['decision'], flush=True)
        reports.append(report)
    return reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', type=Path)
    parser.add_argument('--out', type=Path, default=Path('local-results/goals.json'))
    args = parser.parse_args()
    if args.verify:
        reports = json.loads(args.verify.read_text())
    else:
        os.environ.update(
            OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', OPENVINO_TELEMETRY_OPTOUT='1'
        )
        reports = asyncio.run(run())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(reports, allow_nan=False, separators=(',', ':')) + '\n')
    print(audit(reports))
