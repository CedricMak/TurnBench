"""Bounded FIFO microbatching with one inference worker."""
from collections import deque
from concurrent.futures import Future
from threading import Condition, Thread
from time import perf_counter

import psutil

from compare import normalize
from routing import Retriever, classify, uncertain


def rss():
    return psutil.Process().memory_info().rss / 2**20


class BatchEncoder:
    def __init__(self, root, backend='ort', precision='int8', radius=None):
        self.retriever = Retriever(root, backend, precision, None)
        self.retriever.tok.enable_padding()
        self.radius = radius

    def scores(self, texts):
        r = self.retriever
        rows = r.tok.encode_batch(texts)
        fields = {'input_ids':'ids', 'attention_mask':'attention_mask', 'token_type_ids':'type_ids'}
        feed = {key:[getattr(row, attr) for row in rows] for key,attr in fields.items()}
        hidden = r.engine.infer(dict(feed=feed, model=r.primary, outputs=['last_hidden_state']))
        return normalize(hidden) @ r.docs[r.primary].T

    def __call__(self, texts):
        results = []
        for text, scores in zip(texts, self.scores(texts), strict=True):
            initial = classify(scores)
            check = len(texts)>1 and self.radius is not None and uncertain(scores, self.radius)
            if check:
                scores = self.scores([text])[0]
            results.append(dict(initial=initial, prediction=classify(scores),
                                score=float(scores.max()), checked=bool(check)))
        return results


class BatchQueue:
    def __init__(self, infer, limit=8, wait_ms=0, capacity=128, budget_mib=None, memory=rss):
        if limit < 1 or capacity < 1 or wait_ms < 0:
            raise ValueError('invalid queue settings')
        self.infer, self.limit, self.delay = infer, limit, wait_ms/1000
        self.capacity, self.budget, self.memory = capacity, budget_mib, memory
        self.pending = deque()
        self.cv = Condition()
        self.closed = False
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    def submit(self, text):
        future = Future()
        with self.cv:
            if self.closed:
                raise RuntimeError('queue closed')
            if len(self.pending) >= self.capacity:
                raise BufferError('queue full')
            self.pending.append((text, future, perf_counter()))
            self.cv.notify()
        return future

    def close(self):
        with self.cv:
            self.closed = True
            self.cv.notify_all()
        self.worker.join()

    def _run(self):
        batch_id = 0
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.pending or self.closed)
                if not self.pending:
                    return
                try:
                    before = self.memory()
                except Exception as exc:
                    # Fail this submission without leaving the other futures stranded.
                    _, failed, _ = self.pending.popleft()
                    if failed.set_running_or_notify_cancel():
                        failed.set_exception(exc)
                    continue
                cap = 1 if self.budget is not None and before >= self.budget else self.limit
                remaining = self.pending[0][2] + self.delay - perf_counter()
                if remaining > 0:
                    self.cv.wait_for(lambda: len(self.pending)>=cap or self.closed, remaining)
                items = [self.pending.popleft() for _ in range(min(cap,len(self.pending)))]
            active = [item for item in items if item[1].set_running_or_notify_cancel()]
            if not active:
                continue
            batch_id += 1
            start = perf_counter()
            try:
                outputs = self.infer([item[0] for item in active])
                if len(outputs)!=len(active):
                    raise ValueError('wrong batch size')
                after = self.memory()
                end = perf_counter()
                results = [dict(output, batch=batch_id, size=len(active),
                                queue_ms=(start-at)*1000, service_ms=(end-start)*1000,
                                latency_ms=(end-at)*1000, rss_before=before, rss_after=after)
                           for output, (_,_,at) in zip(outputs,active)]
            except Exception as exc:
                for _,future,_ in active:
                    future.set_exception(exc)
                continue
            for (_,future,_),result in zip(active,results):
                future.set_result(result)
