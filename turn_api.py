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

from corpus_profile import qualifies, selective, SIZES
from engines import Engine
from replay_core import ArrivalPolicy, encode, rank, replay
from t2_prepare import digest

LOG = logging.getLogger('turnbench')
MODES = ('fp', 'adaptive', 'switch', 'auto')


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


class BatchSearch(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    force_fp32: bool = False
    experimental_t2: bool = False
    queries: list[str] = Field(min_length=1, max_length=32)
    k: int = Field(default=3, ge=1, le=10)
    timeout_ms: int | None = Field(default=None, ge=1, le=60000)

    @field_validator('queries')
    @classmethod
    def check_queries(cls, values):
        for value in values:
            Search(query=value)
        return values


class Retriever:
    def __init__(self, directory, mode):
        meta = json.loads((directory/'manifest.json').read_text())
        use_quant = mode in ('adaptive', 'switch')
        self.profile = None
        self.approved = {}
        self.disabled = {}
        self.audits = {}
        self.calls = {}
        engine = Engine(directory, 'ort')
        if mode == 'auto':
            path = directory/'profile.json'
            if digest(path) != meta['files']['profile.json']:
                raise ValueError('Profile digest mismatch')
            self.profile = json.loads(path.read_text())
            if self.profile['runtime'] == engine.version and self.profile['version'] == 1:
                self.approved = {int(size): row['threshold'] for size, row in self.profile['batches'].items()
                                 if int(size) in SIZES and row['approved'] and qualifies(row)}
        elif mode != 'fp' and 'inputs' in meta:
            raise ValueError('Custom profiles require auto or fp mode')
        use_quant = use_quant or bool(self.approved)
        if mode == 'auto' and use_quant:
            quant_path = directory/'int8.onnx'
            if not quant_path.is_file() or digest(quant_path) != meta['files'].get('int8.onnx'):
                self.disable_all('candidate_integrity')
                use_quant = False
        for name in ('fp32.onnx', 'index.npy', 'ids.json', 'tokenizer.json', 'int8.onnx'):
            if name == 'int8.onnx' and not use_quant:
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
        self.fp = engine.compile(str(directory/'fp32.onnx'))
        self.quant = None
        self(['启动检查'], False)
        if use_quant:
            try:
                self.quant = engine.compile(str(directory/'int8.onnx'))
                if self.profile is None:
                    self(['启动检查'], True)
            except Exception:
                if self.profile is None:
                    raise
                self.disable_all('candidate_load')

    def disable_all(self, reason):
        self.disabled.update({size: reason for size in self.approved})
        self.approved.clear()

    def checked(self, feed, size):
        k = self.profile['k']
        self.calls[size] = self.calls.get(size, 0)+1
        try:
            values, order, mask = selective(self.fp, self.quant, feed, self.index, k, self.approved[size])
        except Exception:
            self.disable_all('candidate_error')
            return rank(self.fp, feed, self.index)[1], None
        if (self.calls[size]-1) % 64 == 0:
            self.audits[size] = self.audits.get(size, 0)+1
            original, baseline, _ = rank(self.fp, feed, self.index)
            a = original.astype('float64')
            delta = np.linalg.norm(a-values)/max(np.linalg.norm(a), 1e-12)
            if not np.array_equal(order[:, :k], baseline[:, :k]) or not delta <= .02:
                self.disabled[size] = 'runtime_drift'
                self.approved.pop(size)
                return baseline, None
        return order, mask

    def allows(self, size, k):
        return size in self.approved and k <= self.profile['k']

    def __call__(self, queries, adaptive):
        feed = encode(self.tok, queries)
        if adaptive and self.profile is not None:
            order, mask = self.checked(feed, len(queries))
            if mask is None:
                return [([self.ids[i] for i in ids], None) for ids in order]
        elif adaptive:
            _, order, mask = replay(self.fp, self.quant, feed, self.index, self.threshold)
        else:
            _, order, _ = rank(self.fp, feed, self.index)
            mask = np.zeros(len(queries), dtype=bool)
        return [([self.ids[i] for i in ids], bool(flag))
                for ids, flag in zip(order, mask, strict=True)]


@dataclass
class Pending:
    query: str
    k: int
    arrival: float
    deadline: float
    future: asyncio.Future
    group: object = None
    force_fp32: bool = False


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
        if mode == 'auto':
            Gauge('turnbench_auto_sizes', 'Eligible batch sizes', registry=self.registry).set_function(
                lambda: sum(s <= min(limit, capacity) for s in self.infer.approved.copy()))
            Gauge('turnbench_auto_disabled', 'Disabled batch sizes', registry=self.registry).set_function(
                lambda: len(self.infer.disabled))
        self.task = asyncio.create_task(self.consume())

    async def search(self, req, timeout):
        if self.closed or self.task.done():
            self.outcomes.labels('unavailable').inc()
            raise HTTPException(503, 'Worker unavailable')
        start = monotonic()
        bulk = isinstance(req, BatchSearch)
        texts = req.queries if bulk else [req.query]
        if len(texts) > min(self.limit, self.capacity):
            raise HTTPException(422, 'Batch exceeds server limit')
        if len(self.queue)+len(texts) > self.capacity:
            self.outcomes.labels('overload').inc()
            raise HTTPException(429, 'Queue full', headers={'Retry-After': '1'}) from None
        group = object() if bulk else None
        loop = asyncio.get_running_loop()
        # The legacy T2 threshold uses only the first/second score gap.
        reference = bulk and req.force_fp32
        if self.mode in ('adaptive', 'switch') and req.k > 1 and not (bulk and req.experimental_t2):
            reference = True
        pending = [Pending(q, req.k, start, start+timeout, loop.create_future(), group,
                           reference) for q in texts]
        self.queue.extend(pending)
        self.wake.set()
        try:
            results = await asyncio.wait_for(asyncio.gather(*(j.future for j in pending)), timeout)
            self.outcomes.labels('ok').inc()
            rows = [{**r, 'ids': r['ids'][:req.k]} for r in results]
            return dict(results=rows) if bulk else rows[0]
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
            for job in pending:
                if job.future.cancelled() and job in self.queue:
                    self.queue.remove(job)
            self.elapsed.observe(monotonic()-start)

    async def consume(self):
        while self.queue or not self.closed:
            if not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            items = [self.queue.popleft()]
            while self.queue and len(items) < self.limit and self.queue[0].group is items[0].group:
                items.append(self.queue.popleft())
            live = []
            now = monotonic()
            for job in items:
                if job.future.done():
                    continue
                if now >= job.deadline:
                    job.future.set_exception(TimeoutError())
                else:
                    live.append(job)
                    self.wait.observe(monotonic()-job.arrival)
            if not live:
                continue
            adaptive = self.mode == 'adaptive' or (
                self.mode == 'switch' and self.policy.choose([j.arrival for j in live]))
            if any(job.force_fp32 for job in live):
                adaptive = False
            elif self.mode == 'auto':
                adaptive = self.infer.allows(len(live), max(j.k for j in live))
            self.active.set(len(live))
            self.batches.observe(len(live))
            try:
                outputs = await asyncio.to_thread(self.infer, [j.query for j in live], adaptive)
                if len(outputs) != len(live):
                    raise RuntimeError('Output count mismatch')
                now = monotonic()
                for job, (ids, checked) in zip(live, outputs, strict=True):
                    path = ('replay' if checked else 'int8') if adaptive else 'fp'
                    if checked is None:
                        path = 'fallback'
                    self.routes.labels(path).inc()
                    if job.future.done():
                        continue
                    if now >= job.deadline:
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

    @api.get('/calibration', include_in_schema=False)
    async def calibration():
        return Response(Path(__file__).with_name('calibration.html').read_bytes(), media_type='text/html',
                        headers={'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer'})

    @api.get('/health')
    async def health():
        scheduler = api.state.scheduler
        if scheduler.closed or scheduler.task.done():
            raise HTTPException(503, 'Worker unavailable')
        ids = getattr(scheduler.infer, 'ids', [])
        demo = ids == ['restore', 'export', 'search', 'share', 'sync', 'storage']
        return dict(ready=True, mode=mode, queue=capacity, batch_limit=min(limit, capacity), timeout_ms=timeout_ms,
                    documents=len(ids), demo=demo)

    @api.get('/profile')
    async def profile():
        model = api.state.scheduler.infer
        return dict(mode=mode, active_batches=sorted(s for s in getattr(model, 'approved', {}).copy() if s <= min(limit, capacity)),
                    disabled=getattr(model, 'disabled', {}).copy(), audits=getattr(model, 'audits', {}).copy(),
                    batch_limit=min(limit, capacity),
                    report=getattr(model, 'profile', None))

    @api.get('/metrics')
    async def metrics():
        return Response(generate_latest(api.state.scheduler.registry), media_type=CONTENT_TYPE_LATEST)

    @api.post('/search')
    async def search(req: Search):
        timeout = min(timeout_ms, req.timeout_ms or timeout_ms)/1000
        return await api.state.scheduler.search(req, timeout)

    @api.post('/batch')
    async def batch(req: BatchSearch):
        timeout = min(timeout_ms, req.timeout_ms or timeout_ms)/1000
        return await api.state.scheduler.search(req, timeout)

    return api


app = create_app(mode=os.getenv('TURN_MODE', 'fp'), capacity=int(os.getenv('TURN_QUEUE', '64')),
                 limit=int(os.getenv('TURN_BATCH', '32')), timeout_ms=int(os.getenv('TURN_TIMEOUT_MS', '1000')))
