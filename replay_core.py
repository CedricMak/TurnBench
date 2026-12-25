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


def rank(session, feed, index):
    tensor = output(session, feed)
    scores = normalize(tensor) @ index.T
    order = np.argsort(-scores, axis=1, kind='stable')[:, :10]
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
