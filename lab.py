"""Start the loopback experiment console, run a single goal, or verify an export."""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from cpu_trials import host, summary
from fast_demo import ROOT, _prepare, thread_limit
from lab_agent import Goal, execute, verify


class Jobs:
    """One active experiment. Retain only the last five jobs in memory."""

    def __init__(self, directory, runner=execute, timeout=300):
        self.directory = directory
        self.runner = runner
        self.timeout = timeout
        self.task = None
        self.history = {}
        self.active = None

    def start(self, goal):
        if self.task and not self.task.done():
            raise HTTPException(409, 'An experiment is already running')
        key = uuid4().hex
        job = {'id': key, 'goal': goal.model_dump(), 'status': 'running', 'events': []}
        if len(self.history) >= 5:
            del self.history[next(iter(self.history))]
        self.history[key] = job
        self.active = key
        self.task = asyncio.create_task(self.run(job, goal))
        return job

    async def run(self, job, goal):
        start = monotonic()

        def emit(kind, detail):
            job['events'].append(dict(event=kind, at=round(monotonic() - start, 3), **detail))

        try:
            async with asyncio.timeout(self.timeout):
                result = await self.runner(self.directory, goal, emit)
            job.update(status='complete', report=result)
        except asyncio.CancelledError:
            job.update(status='cancelled')
        except Exception as exc:  # noqa: BLE001 - isolate the job and expose only the error type
            logging.getLogger('turnbench').warning('Lab stopped (%s)', type(exc).__name__)
            job.update(status='failed', error=type(exc).__name__)
        finally:
            job.update(seconds=round(monotonic() - start, 3))
            self.active = None

    def get(self, key):
        if key not in self.history:
            raise HTTPException(404, 'Job not found')
        return self.history[key]

    async def stop(self):
        task, key = self.task, self.active
        if task and key and not task.done():
            job = self.get(key)
            if job['status'] != 'cancelling':
                job['status'] = 'cancelling'
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            # A task cancelled before its first coroutine step has no finally.
            if task.cancelled() and self.active == key:
                job.update(status='cancelled')
                self.active = None


def local_write(req):
    if req.headers.get('x-turnbench-lab') != '1' or req.headers.get(
        'sec-fetch-site', 'same-origin'
    ) not in ('same-origin', 'none'):
        raise HTTPException(403, 'Local console requests only')


def recorded(cpu):
    data = json.loads((ROOT / 'evidence' / f'{cpu}-matrix.json').read_text())
    actions = [
        {
            'clients': r['concurrency'],
            'copies': r['copies'],
            'shared': r['metrics']['coalesced'],
            'deferred': r['metrics']['deferred'],
        }
        for r in data['runs']
        if r['config'] == 'hybrid'
    ]
    return {
        'cpu': data['cpu'],
        'threads': data['thread_budget'],
        'trials': summary(data),
        # Keep paired measurements at their original precision for deltas.
        # Per-query samples and document IDs stay out of the UI payload.
        'rounds': [
            {
                'name': r['config'],
                'block': r['block'],
                'clients': r['concurrency'],
                'copies': r['copies'],
                'n': r['n'],
                'qps': r['qps'],
                'p95': r['p95'],
                'shared': r['metrics']['coalesced'],
                'deferred': r['metrics']['deferred'],
            }
            for r in data['runs']
        ],
        'actions': actions,
        'requests': sum(r['n'] for r in data['runs']),
    }


def attach(app, directory, **options):
    from pipeline import attach_studio

    studio = attach_studio(app)
    jobs = Jobs(directory, **options)
    machine = host()
    app.state.lab = jobs
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=['localhost', '127.0.0.1', '[::1]'])

    @app.get('/lab', include_in_schema=False)
    async def console():
        return Response(
            (ROOT / 'lab.html').read_bytes(),
            media_type='text/html',
            headers={'X-Frame-Options': 'DENY', 'Cache-Control': 'no-store'},
        )

    archive = {name: recorded(name) for name in ('intel', 'intel-dedicated', 'epyc')}

    @app.get('/lab/reference')
    async def reference():
        return archive

    @app.get('/lab/jobs')
    async def index():
        return {
            'host': machine,
            'active': jobs.active,
            'jobs': [
                {k: j[k] for k in ('id', 'goal', 'status')} for j in reversed(jobs.history.values())
            ],
        }

    @app.post('/lab/jobs', status_code=202)
    async def start(goal: Goal, req: Request):
        local_write(req)
        if studio.lock.locked() or studio.running():
            raise HTTPException(409, "Model optimization in progress")
        return jobs.start(goal)

    @app.get('/lab/jobs/{key}')
    async def read(key: str):
        return JSONResponse(jobs.get(key), headers={'Cache-Control': 'no-store'})

    @app.delete('/lab/jobs/{key}')
    async def cancel(key: str, req: Request):
        local_write(req)
        if key == jobs.active:
            await jobs.stop()
        return jobs.get(key)

    @app.get('/lab/jobs/{key}/export')
    async def download(key: str):
        job = jobs.get(key)
        if job['status'] != 'complete':
            raise HTTPException(409, 'No complete report')
        return JSONResponse(
            job['report'],
            headers={'Content-Disposition': f'attachment; filename="turnbench-{key[:8]}.json"'},
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--port', type=int, default=18773)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--verify', type=Path)
    group.add_argument('--run', type=Path, help='Write the completed report as JSON')
    p.add_argument('--objective', choices=['throughput', 'latency', 'cpu'], default='throughput')
    p.add_argument('--clients', type=int, choices=[1, 8, 32, 64], default=32)
    p.add_argument('--traffic', choices=['burst', 'cyclic'], default='cyclic')
    p.add_argument('--p95-ms', type=int, default=250)
    args = p.parse_args()
    if args.verify:
        verify(json.loads(args.verify.read_text(encoding='utf8')))
        print('Plan, measurements and decision are internally consistent.')
        return
    if os.name != 'posix' or not 1 <= args.port <= 65535:
        p.error('Use Linux/macOS and a valid local port')
    goal = Goal(objective=args.objective, traffic=args.traffic, clients=args.clients, p95_ms=args.p95_ms)
    directory = ROOT / 'local-results/fast-demo'
    os.environ.update(
        OPENBLAS_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', OPENVINO_TELEMETRY_OPTOUT='1'
    )
    threads = thread_limit()
    audit, model = _prepare(directory, threads, ROOT / '.models', serve=not args.run)
    if not audit['passed']:
        raise ValueError('Failed startup comparison')
    if args.run:

        def notice(kind, detail):
            print(kind, detail, flush=True)

        report = asyncio.run(execute(directory, goal, notice))
        args.run.parent.mkdir(parents=True, exist_ok=True)
        args.run.write_text(json.dumps(report, allow_nan=False, indent=2) + '\n', encoding='utf8')
        return
    import uvicorn

    from turn_api import create_app

    app = create_app(
        model,
        backend='ort-passive',
        threads=threads,
        dispatch='hybrid',
        limit=16,
        capacity=128,
        timeout_ms=5000,
    )
    attach(app, directory)
    print(f'TurnBench  http://127.0.0.1:{args.port}/lab', flush=True)
    uvicorn.run(app, host='127.0.0.1', port=args.port, access_log=False)


if __name__ == '__main__':
    main()
