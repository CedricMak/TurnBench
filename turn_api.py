"""Local CPU retrieval. One ASGI process owns one bounded inference queue."""
import asyncio
from collections import deque
from concurrent.futures import ThreadPoolExecutor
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
from serving_config import MODES, validate_config
from t2_prepare import digest

LOG = logging.getLogger('turnbench')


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
    def __init__(self, directory, mode, backend='ort', threads=2):
        validate_config(mode, backend, 'fifo', threads)
        self.input_stats = None
        meta = json.loads((directory/'manifest.json').read_text())
        use_quant = mode in ('adaptive', 'switch')
        self.profile = None
        self.approved = {}
        self.disabled = {}
        self.audits = {}
        self.calls = {}
        engine = None
        if backend.startswith('ort'):
            engine = Engine(directory, 'ort', threads=threads, spin=backend != 'ort-passive')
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
        if engine is not None:
            path = directory/'fp32.onnx'
            packed = backend in ('ort-packed', 'ort-passive')
            if backend != 'ort':
                from cls_model import checked
                from model_assets import FILES
                for name in ('fp32.onnx', 'tokenizer.json'):
                    if meta['files'][name] != FILES[name][1]:
                        raise ValueError('CLS path requires the pinned BGE model and tokenizer')
                path = checked(directory, packed)
            self.fp = engine.compile(str(path))
            self.runtime = dict(version=engine.version, providers=self.fp.get_providers(),
                                threads=self.fp.get_session_options().intra_op_num_threads,
                                cls_only=backend != 'ort', packed=packed, spin=backend != 'ort-passive')
            if self.runtime['providers'] != ['CPUExecutionProvider']:
                raise ValueError('Expected CPUExecutionProvider')
        else:
            from cpu_runtime import OpenVINOQuery
            self.fp = OpenVINOQuery(directory/'fp32.onnx', cls_only=backend == 'ov-cls')
            self.runtime = self.fp.meta
        self.original = self.fp if backend == 'ort' and threads == 2 else None
        self.source = directory/'fp32.onnx'
        self.source_digest = meta['files']['fp32.onnx']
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

    def reference(self, queries, adaptive):
        # Only an explicitly forced /batch occupies the second session.
        # The queue's single consumer also serializes its first load.
        if adaptive:
            raise ValueError('Reference cannot use an adaptive profile')
        if self.original is None:
            if digest(self.source) != self.source_digest:
                raise ValueError('Original model changed after startup')
            self.original = Engine(self.source.parent, 'ort').compile(str(self.source))
        return self(queries, False, reference=True)

    def __call__(self, queries, adaptive, *, reference=False):
        self.input_stats = None
        feed = encode(self.tok, queries)
        if adaptive and self.profile is not None:
            order, mask = self.checked(feed, len(queries))
            if mask is None:
                return [([self.ids[i] for i in ids], None) for ids in order]
        elif adaptive:
            _, order, mask = replay(self.fp, self.quant, feed, self.index, self.threshold)
        else:
            tensor, order, _ = rank(self.original if reference else self.fp, feed, self.index)
            mask_in = feed['attention_mask']
            self.input_stats = (int(mask_in.sum()), mask_in.size, tensor.nbytes)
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
    deferred: bool = False

    def keep_if_live(self, now):
        """Settle expired callers even if their asyncio timer has not fired."""
        if self.future.done():
            return False
        if now >= self.deadline:
            self.future.set_exception(TimeoutError())
            return False
        return True


def hybrid_group(candidates, limit, lengths):
    """Compare two bounded batches after exact sharing, including attention padding.

    Keep arrival zero. Never wait for a new request. The age/deadline guard
    in take_ready overrides this choice before looking at text.
    """
    keys = [job.query for job in candidates]
    fifo = set(range(limit))
    indices = set(range(len(keys)))

    def cost(group):
        # Packed layers operate on valid tokens. The main shape-dependent
        # work left is attention. A floor discourages splitting duplicates.
        return len({keys[i] for i in group}) * (1024 + max(lengths[i] for i in group)**2)

    def total(group):
        return cost(group) + cost(indices - group)

    order = sorted(range(1, len(keys)), key=lengths.__getitem__)
    # Cluster equal texts in order of first occurrence without sorting strings.
    positions = {}
    for i, key in enumerate(keys):
        positions.setdefault(key, []).append(i)
    clustered = [i for group in positions.values() for i in group]
    choices = (fifo, set(clustered[:limit]), {0, *order[:limit-1]},
               {0, *order[len(order)-limit+1:]})
    winner = min(choices, key=total)
    return winner if total(winner) * 10 <= total(fifo) * 9 else fifo


def take_ready(queue, limit, dispatch, now):
    """Dispatch immediately. An isolated /batch is always a hard boundary."""
    first = queue[0]
    bound = limit * 2 if dispatch in ('length', 'hybrid') and first.group is None else limit
    candidates = []
    while queue and len(candidates) < bound and queue[0].group is first.group:
        job = queue.popleft()
        if job.keep_if_live(now):
            candidates.append(job)
    if len(candidates) <= limit:
        return candidates
    # The overflow from a two-batch window fits in one batch. Once skipped,
    # all remaining rows must run at the next dispatch, even after cancellation.
    if (any(j.deferred for j in candidates) or
            min(j.deadline for j in candidates)-now <= .05):
        chosen = set(range(limit))
    else:
        # Avoid running the tokenizer on the event loop. This proxy targets
        # Chinese BGE queries. The model still receives the real tokenization.
        lengths = [min(64, len(j.query)+2) for j in candidates]
        # Compare FIFO with the shortest and longest feasible groups.
        # The first arrival stays in this batch, even if it is an outlier.
        def slots(group):
            rest = set(range(len(lengths))) - group
            return (limit * max(lengths[i] for i in group) +
                    len(rest) * max(lengths[i] for i in rest))

        fifo = set(range(limit))
        if dispatch == 'hybrid':
            chosen = hybrid_group(candidates, limit, lengths)
        else:
            order = sorted(range(1, len(lengths)), key=lengths.__getitem__)
            chosen = min((fifo, {0, *order[:limit-1]}, {0, *order[len(order)-limit+1:]}),
                         key=slots)
        if chosen != fifo:
            for i, job in enumerate(candidates):
                if i not in chosen:
                    job.deferred = True
    queue.extendleft(candidates[i] for i in reversed(range(len(candidates))) if i not in chosen)
    return [j for i, j in enumerate(candidates) if i in chosen]


class Scheduler:
    def __init__(self, infer, mode, capacity, limit, dispatch='fifo'):
        validate_config(mode, 'ort', dispatch)
        self.dispatch = dispatch
        if mode not in MODES or not 1 <= capacity <= 4096 or not 1 <= limit <= 32:
            raise ValueError('Invalid mode, queue capacity or batch size')
        self.infer, self.mode, self.limit = infer, mode, limit
        self.queue = deque()
        self.capacity = capacity
        self.earliest_deadline = float('inf')
        self.wake = asyncio.Event()
        self.policy = ArrivalPolicy()
        self.closed = False
        self.registry = CollectorRegistry()
        self.outcomes = Counter('turnbench_requests', 'Search outcomes', ['status'], registry=self.registry)
        self.routes = Counter('turnbench_routes', 'Logical rows per path', ['path'], registry=self.registry)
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
        self.compute = Histogram('turnbench_inference_seconds', 'Worker dispatch through ranking',
                                 registry=self.registry)
        self.deferred = Counter('turnbench_deferred', 'Rows served after a length-based deferral',
                                registry=self.registry)
        self.coalesced = Counter('turnbench_coalesced', 'Duplicate search rows sharing a native result',
                                 registry=self.registry)
        self.tokens = Counter('turnbench_fp_tokens', 'Non-padding FP32 input tokens', registry=self.registry)
        self.slots = Counter('turnbench_fp_slots', 'FP32 input positions with padding', registry=self.registry)
        self.output_bytes = Counter('turnbench_fp_output_bytes', 'FP32 output bytes exposed to Python',
                                    registry=self.registry)
        # Keep all native calls on one thread. The shared asyncio pool may
        # rotate threads between batches and retain per-thread runtime state.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='turnbench-infer')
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
        # A ready HTTP task can run before the timeout callbacks of older
        # requests. Reclaim expired rows before rejecting a whole new group.
        # This lower bound may be stale after a dispatch, never too late.
        if len(self.queue)+len(texts) > self.capacity and start >= self.earliest_deadline:
            self.queue = deque(job for job in self.queue if job.keep_if_live(start))
            self.earliest_deadline = min((job.deadline for job in self.queue), default=float('inf'))
        if len(self.queue)+len(texts) > self.capacity:
            self.outcomes.labels('overload').inc()
            raise HTTPException(429, 'Queue full', headers={'Retry-After': '1'}) from None
        group = object() if bulk else None
        loop = asyncio.get_running_loop()
        # The legacy T2 threshold uses only the first/second score gap.
        reference = bulk and req.force_fp32
        if self.mode in ('adaptive', 'switch') and req.k > 1 and not (bulk and req.experimental_t2):
            reference = True
        deadline = start + timeout
        pending = [Pending(q, req.k, start, deadline, loop.create_future(), group,
                           reference) for q in texts]
        self.earliest_deadline = min(self.earliest_deadline, deadline) if self.queue else deadline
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
                if not job.future.done():
                    job.future.cancel()
            # One bounded pass for a cancelled bulk request, even at capacity.
            if self.queue and any(job.future.cancelled() for job in pending):
                self.queue = deque(job for job in self.queue if not job.future.done())
            self.elapsed.observe(monotonic()-start)

    async def consume(self):
        while self.queue or not self.closed:
            if not self.queue:
                self.wake.clear()
                await self.wake.wait()
                continue
            await self._dispatch()

    async def _dispatch(self):
        # Drop references to texts and results before the worker goes idle.
        now = monotonic()
        live = take_ready(self.queue, self.limit, self.dispatch, now)
        for job in live:
            self.wait.observe(now-job.arrival)
            if job.deferred:
                self.deferred.inc()
        if not live:
            return
        try:
            await self._infer(live)
        except Exception as exc:
            # Routing failures must settle every admitted future just like
            # native failures, without taking down the queue consumer.
            LOG.error('Inference error (%s)', type(exc).__name__)
            now = monotonic()
            for job in live:
                if job.keep_if_live(now):
                    job.future.set_exception(RuntimeError('Inference failed'))

    async def _infer(self, live):
        adaptive = self.mode == 'adaptive' or (
            self.mode == 'switch' and self.policy.choose([j.arrival for j in live]))
        if any(job.force_fp32 for job in live):
            adaptive = False
        elif self.mode == 'auto':
            adaptive = self.infer.allows(len(live), max(j.k for j in live))
        queries = [j.query for j in live]
        positions = None
        # A single FP search always computes ten ranks before per-client slicing.
        # Share exact strings only inside this dispatch. Explicit batches preserve
        # their full input shapes, including forced original-model comparisons.
        if self.dispatch in ('coalesce', 'hybrid') and live[0].group is None and len(live) > 1:
            unique = list(dict.fromkeys(queries))
            if len(unique) < len(queries):
                positions = {text: i for i, text in enumerate(unique)}
                self.coalesced.inc(len(queries) - len(unique))
                queries = unique
        self.active.set(len(queries))
        self.batches.observe(len(queries))
        dispatch_start = monotonic()
        try:
            infer = self.infer
            if self.mode == 'fp' and live[0].force_fp32:
                infer = getattr(self.infer, 'reference', self.infer)
            loop = asyncio.get_running_loop()
            outputs = await loop.run_in_executor(self.executor, infer, queries, adaptive)
            stats = getattr(self.infer, 'input_stats', None)
            if stats is not None and not adaptive:
                tokens, slots, output_bytes = stats
                self.tokens.inc(tokens)
                self.slots.inc(slots)
                self.output_bytes.inc(output_bytes)
            if len(outputs) != len(queries):
                raise RuntimeError('Output count mismatch')
            if positions is not None:
                outputs = [outputs[positions[job.query]] for job in live]
            now = monotonic()
            for job, (ids, checked) in zip(live, outputs, strict=True):
                path = ('replay' if checked else 'int8') if adaptive else 'fp'
                if checked is None:
                    path = 'fallback'
                self.routes.labels(path).inc()
                if job.keep_if_live(now):
                    job.future.set_result(dict(ids=ids, path=path, batch=len(queries)))
        finally:
            self.compute.observe(monotonic()-dispatch_start)
            self.active.set(0)

    async def close(self):
        self.closed = True
        self.wake.set()
        try:
            await self.task
        finally:
            self.executor.shutdown(wait=True)


class BodyLimit:
    """Bound incoming search JSON before parsing, including chunked uploads."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http' or scope['method'] != 'POST':
            return await self.app(scope, receive, send)
        # Studio streams model uploads with separate per-file limits.
        if scope['path'] in ('/studio/inspect', '/studio/start'):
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


def create_app(infer=None, mode='fp', capacity=64, limit=32, timeout_ms=1000,
               backend='ort', dispatch='fifo', threads=2):
    validate_config(mode, backend, dispatch, threads)

    @asynccontextmanager
    async def lifespan(app):
        if not 1 <= timeout_ms <= 60000:
            raise ValueError('Invalid timeout')
        model = infer or Retriever(Path(os.getenv('TURN_BUNDLE', 'local-results/api')), mode, backend, threads)
        scheduler = Scheduler(model, mode, capacity, limit, dispatch)
        app.state.scheduler = scheduler
        try:
            yield
        finally:
            if hasattr(app.state, 'lab'):
                await app.state.lab.stop()
            await scheduler.close()

    api = FastAPI(title='TurnBench Retrieval', lifespan=lifespan)

    api.add_middleware(BodyLimit)

    @api.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({'detail': 'Invalid query, k or timeout_ms'}, status_code=422)

    @api.get('/', include_in_schema=False)
    async def home():
        page = Path(__file__).with_name('search.html').read_bytes()
        if hasattr(api.state, 'lab'):
            page = page.replace(b'<nav>', b'<nav><a href="/lab">CPU Lab</a>', 1)
        return Response(page, media_type='text/html',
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
                    documents=len(ids), demo=demo, backend=backend, dispatch=dispatch,
                    runtime=getattr(scheduler.infer, 'runtime', {}))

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


def configured_app(infer=None):
    return create_app(
        infer=infer, mode=os.getenv('TURN_MODE', 'fp'), capacity=int(os.getenv('TURN_QUEUE', '64')),
        limit=int(os.getenv('TURN_BATCH', '32')), timeout_ms=int(os.getenv('TURN_TIMEOUT_MS', '1000')),
        backend=os.getenv('TURN_BACKEND', 'ort'), dispatch=os.getenv('TURN_DISPATCH', 'fifo'),
        threads=int(os.getenv('TURN_THREADS', '2')))


app = configured_app()
