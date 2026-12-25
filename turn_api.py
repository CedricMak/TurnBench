"""Local CPU retrieval. One ASGI process owns one bounded inference queue."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
from time import monotonic

from fastapi import FastAPI, HTTPException, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import numpy as np
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field, field_validator
from tokenizers import Tokenizer

from engines import Engine
from replay_core import ArrivalPolicy, encode, rank, replay
from t2_prepare import digest

LOG = logging.getLogger('turnbench')
MODES = ('fp', 'adaptive', 'switch')


class Search(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    query: str = Field(min_length=1, max_length=1024)
    k: int = Field(default=5, ge=1, le=10)
    timeout_ms: int | None = Field(default=None, ge=1, le=60000)

    @field_validator('query')
    @classmethod
    def validate_query(cls, value):
        if not value.strip():
            raise ValueError('Blank query')
        value.encode('utf8')
        return value


class Retriever:
    def __init__(self, directory, mode):
        meta = json.loads((directory/'manifest.json').read_text())
        for name in ('fp32.onnx', 'index.npy', 'ids.json', 'tokenizer.json', 'int8.onnx'):
            if name == 'int8.onnx' and mode == 'fp':
                continue
            if digest(directory/name) != meta['files'][name]:
                raise ValueError('Invalid bundle digest: '+name)
        self.ids = json.loads((directory/'ids.json').read_text())
        self.index = np.load(directory/'index.npy', allow_pickle=False)
        if (len(self.ids) < 2 or len(set(self.ids)) != len(self.ids)
                or self.index.shape != (len(self.ids), 512)
                or self.index.dtype != np.float32 or not np.isfinite(self.index).all()):
            raise ValueError('Invalid document index')
        self.threshold = meta['threshold']
        self.tok = Tokenizer.from_file(str(directory/'tokenizer.json'))
        self.tok.enable_padding()
        self.tok.enable_truncation(max_length=64)
        engine = Engine(directory, 'ort')
        self.fp = engine.compile(str(directory/'fp32.onnx'))
        self.quant = None if mode == 'fp' else engine.compile(str(directory/'int8.onnx'))
        self(['启动检查'], False)
        if self.quant is not None:
            self(['启动检查'], True)

    def __call__(self, queries, adaptive):
        feed = encode(self.tok, queries)
        if adaptive:
            _, order, mask = replay(self.fp, self.quant, feed, self.index, self.threshold)
        else:
            _, order, _ = rank(self.fp, feed, self.index)
            mask = np.zeros(len(queries), dtype=bool)
        return [([self.ids[i] for i in ids], bool(flag))
                for ids, flag in zip(order, mask, strict=True)]


@dataclass
class Pending:
    query: str
    arrival: float
    deadline: float
    future: asyncio.Future


class Scheduler:
    def __init__(self, infer, mode, capacity, limit):
        if mode not in MODES or not 1 <= capacity <= 4096 or not 1 <= limit <= 32:
            raise ValueError('Invalid mode, queue capacity or batch size')
        self.infer, self.mode, self.limit = infer, mode, limit
        self.queue = deque()
        self.capacity = capacity
        self.wake = asyncio.Event()
        self.policy = ArrivalPolicy()
        self.closed = False
        self.registry = CollectorRegistry()
        self.outcomes = Counter('turnbench_requests', 'Search outcomes', ['status'], registry=self.registry)
        self.routes = Counter('turnbench_routes', 'Rows inferred per path', ['path'], registry=self.registry)
        self.elapsed = Histogram('turnbench_request_seconds', 'From admission to response', registry=self.registry)
        self.wait = Histogram('turnbench_wait_seconds', 'Time waiting for dispatch', registry=self.registry)
        self.batches = Histogram('turnbench_batch_rows', 'Active rows per inference', buckets=(1,2,4,8,16,32),
                                 registry=self.registry)
        Gauge('turnbench_queue_depth', 'Waiting requests', registry=self.registry).set_function(lambda: len(self.queue))
        self.active = Gauge('turnbench_inflight', 'Rows in native inference', registry=self.registry)
        self.task = asyncio.create_task(self.consume())

    async def search(self, req, timeout):
        if self.closed or self.task.done():
            self.outcomes.labels('unavailable').inc()
            raise HTTPException(503, 'Worker unavailable')
        start = monotonic()
        future = asyncio.get_running_loop().create_future()
        pending = Pending(req.query, start, start+timeout, future)
        if len(self.queue) >= self.capacity:
            self.outcomes.labels('overload').inc()
            raise HTTPException(429, 'Queue full', headers={'Retry-After': '1'}) from None
        self.queue.append(pending)
        self.wake.set()
        try:
            result = await asyncio.wait_for(future, timeout)
            self.outcomes.labels('ok').inc()
            return {**result, 'ids': result['ids'][:req.k]}
        except TimeoutError:
            self.outcomes.labels('timeout').inc()
            raise HTTPException(504, 'Search deadline exceeded') from None
        except asyncio.CancelledError:
            self.outcomes.labels('cancelled').inc()
            raise
        except RuntimeError:
            self.outcomes.labels('failed').inc()
            raise HTTPException(503, 'Inference failed') from None
        finally:
            if future.cancelled() and pending in self.queue:
                self.queue.remove(pending)
            self.elapsed.observe(monotonic()-start)

    async def consume(self):
        while self.queue or not self.closed:
            if not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            items = [self.queue.popleft() for _ in range(min(self.limit, len(self.queue)))]
            live = []
            for job in items:
                if job.future.done():
                    continue
                if monotonic() >= job.deadline:
                    job.future.set_exception(TimeoutError())
                else:
                    live.append(job)
                    self.wait.observe(monotonic()-job.arrival)
            if not live:
                continue
            adaptive = self.mode == 'adaptive' or (
                self.mode == 'switch' and self.policy.choose([j.arrival for j in live]))
            self.active.set(len(live))
            self.batches.observe(len(live))
            try:
                outputs = await asyncio.to_thread(self.infer, [j.query for j in live], adaptive)
                if len(outputs) != len(live):
                    raise RuntimeError('Output count mismatch')
                for job, (ids, checked) in zip(live, outputs, strict=True):
                    path = ('replay' if checked else 'int8') if adaptive else 'fp'
                    self.routes.labels(path).inc()
                    if job.future.done():
                        continue
                    if monotonic() >= job.deadline:
                        job.future.set_exception(TimeoutError())
                    else:
                        job.future.set_result(dict(ids=ids, path=path, batch=len(live)))
            except Exception as exc:
                LOG.error('Inference error (%s)', type(exc).__name__)
                for job in live:
                    if not job.future.done():
                        job.future.set_exception(RuntimeError('Inference failed'))
            finally:
                self.active.set(0)

    async def close(self):
        self.closed = True
        self.wake.set()
        await self.task


class BodyLimit:
    """Bound incoming search JSON before parsing, including chunked uploads."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['method'] != 'POST':
            return await self.app(scope, receive, send)
        size = 0

        async def bounded():
            nonlocal size
            message = await receive()
            size += len(message.get('body', b''))
            if size > 16384:
                raise HTTPException(413, 'Request body exceeds 16 KiB')
            return message
        return await self.app(scope, bounded, send)


def create_app(infer=None, mode='fp', capacity=64, limit=32, timeout_ms=1000):
    @asynccontextmanager
    async def lifespan(app):
        if not 1 <= timeout_ms <= 60000:
            raise ValueError('Invalid timeout')
        model = infer or Retriever(Path(os.getenv('TURN_BUNDLE', 'local-results/api')), mode)
        scheduler = Scheduler(model, mode, capacity, limit)
        app.state.scheduler = scheduler
        try:
            yield
        finally:
            await scheduler.close()

    api = FastAPI(title='TurnBench Retrieval', lifespan=lifespan)

    api.add_middleware(BodyLimit)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({'detail': 'Invalid query, k or timeout_ms'}, status_code=422)

    @api.get('/', include_in_schema=False)
    async def home():
        return Response(Path(__file__).with_name('search.html').read_bytes(), media_type='text/html',
                        headers={'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer'})

    @api.get('/health')
    async def health():
        scheduler = api.state.scheduler
        if scheduler.closed or scheduler.task.done():
            raise HTTPException(503, 'Worker unavailable')
        ids = getattr(scheduler.infer, 'ids', [])
        demo = ids == ['restore', 'export', 'search', 'share', 'sync', 'storage']
        return dict(ready=True, mode=mode, queue=capacity, batch_limit=limit, timeout_ms=timeout_ms,
                    documents=len(ids), demo=demo)

    @api.get('/metrics')
    async def metrics():
        return Response(generate_latest(api.state.scheduler.registry), media_type=CONTENT_TYPE_LATEST)

    @api.post('/search')
    async def search(req: Search):
        timeout = min(timeout_ms, req.timeout_ms or timeout_ms)/1000
        return await api.state.scheduler.search(req, timeout)

    return api


app = create_app(mode=os.getenv('TURN_MODE', 'fp'), capacity=int(os.getenv('TURN_QUEUE', '64')),
                 limit=int(os.getenv('TURN_BATCH', '32')), timeout_ms=int(os.getenv('TURN_TIMEOUT_MS', '1000')))
