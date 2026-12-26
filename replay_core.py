"""Shared CPU inference and arrival policy for offline replay and HTTP."""
from collections import deque

import numpy as np


def normalize(matrix):
    v = matrix[:, 0, :]
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.isfinite(v).all() or np.any(norms == 0):
        raise ValueError('bad embedding')
    return v/norms


def encode(tok, texts):
    rows=tok.encode_batch(texts)
    return {k:np.asarray([getattr(r,attr) for r in rows],dtype=np.int64)
            for k,attr in [('input_ids','ids'),('attention_mask','attention_mask'),
                           ('token_type_ids','type_ids')]}


def output(session, feed):
    values = session.run(['last_hidden_state'], feed)[0]
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite model output')
    return values


def stable_topk(scores, k=10):
    """Match a descending stable sort, including ties across the cutoff."""
    if scores.ndim != 2 or scores.dtype.kind != 'f' or k < 1 or not scores.shape[1]:
        raise ValueError('Expected floating point scores and positive k')
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite scores')
    if scores.shape[1] <= max(128, k+1):
        return np.argsort(-scores, axis=1, kind='stable')[:, :k]

    # Partition also selects a witness just outside the requested prefix.
    # No unseen item can tie rank k unless that witness ties it too.
    candidates = np.argpartition(-scores, k, axis=1)[:, :k+1]
    values = np.take_along_axis(scores, candidates, axis=1)
    order = np.lexsort((candidates, -values), axis=1)
    result = np.take_along_axis(candidates, order[:, :k], axis=1)
    edge = np.take_along_axis(values, order[:, -2:], axis=1)
    tied = edge[:, 0] == edge[:, 1]
    if tied.any():
        result[tied] = np.argsort(-scores[tied], axis=1, kind='stable')[:, :k]
    return result


def rank(session, feed, index, *, k=10):
    tensor = output(session, feed)
    scores = normalize(tensor) @ index.T
    order = stable_topk(scores, k)
    return tensor, order, scores


def gaps(scores, order):
    best = np.take_along_axis(scores, order[:, :2], axis=1)
    return best[:, 0]-best[:, 1]


def replay(fp, quant, feed, index, threshold):
    tensor, order, scores = rank(quant, feed, index)
    mask = np.zeros(len(order), dtype=bool) if threshold is None else gaps(scores, order) <= threshold
    if mask.any():
        sub = {key: values[mask] for key, values in feed.items()}
        revised, ranks, _ = rank(fp, sub, index)
        tensor[mask] = revised
        order[mask] = ranks
    return tensor, order, mask


class ArrivalPolicy:
    """Use only observed arrivals up through the current batch."""
    def __init__(self):
        self.recent = deque(maxlen=9)

    def choose(self, times):
        self.recent.extend(times)
        if len(self.recent) < 2:
            return False
        return self.recent[-1]-self.recent[0] <= .005*(len(self.recent)-1)
