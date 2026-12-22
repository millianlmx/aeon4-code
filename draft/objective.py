"""Train the candidate selector and the seven parallel draft predictions together."""

import mlx.core as mx
import numpy as np

from . import network


# Splash chooses one vocabulary for the whole block from the anchor and 63
# preceding tokens. The final 320 rows (including tool tags) are always present.
SPECIALS = 320


def proposal_widths(ids, anchors):
    past = np.maximum(anchors[:, None] - np.arange(64), 0)
    history = ids[past]
    high = np.where(history < 248000, history, -1).max(axis=1)
    return np.where(high < 95744, 95744, np.where(high < 148288, 148288, 248000)).astype(np.int32)


def _logits(rows, head, widths):
    # Slice the frozen head before multiplying. Never gather/copy a vocabulary
    # matrix or score the full prompt. Only anchors x seven proposals need logits.
    front = int(widths.max())
    tail = head.size - SPECIALS
    if front == tail:
        result = head(rows)
    else:
        result = mx.concatenate([head(rows, 0, front), head(rows, tail)], axis=-1)
    if widths.min() != front:
        columns = mx.arange(front + SPECIALS)
        allowed = (columns < mx.array(widths)[:, None, None]) | (columns >= front)
        result = mx.where(allowed, result, -mx.inf)
    return result, front, tail


def _local(ids, limits, front, tail):
    valid = (ids < limits) | (ids >= tail)
    index = mx.where(ids >= tail, ids - (tail - front), ids)
    return mx.where(valid, index, 0), valid


def _shortlist(logits, front, tail, k, *, ordered):
    rank = -mx.stop_gradient(logits)
    # The Metal tree breaks ties in candidate order. A stable sort also gets
    # the correct IDs when equal logits straddle the last shortlist slot.
    order = mx.argsort(rank) if ordered else mx.argpartition(rank, k - 1)
    slots = order[..., :k].astype(mx.int32)
    unary = mx.take_along_axis(logits, slots, axis=-1)
    return unary, mx.where(slots >= front, slots + (tail - front), slots)


def lattice(weights, config, embedding, head, context, anchors, tokens, widths):
    """Score all predecessor edges without using future teacher tokens."""
    rows = network.forward(weights, config, context, anchors, tokens, embedding)
    k = config["dflash_config"]["selector_top_k"]
    unary, candidates = _shortlist(*_logits(rows, head, widths), k, ordered=True)
    first = mx.broadcast_to(tokens[:, None, None], (tokens.size, 1, k))
    previous = mx.concatenate([first, candidates[:, :-1]], axis=1)
    return candidates, network.select(weights, rows, unary, candidates, previous)


def _prefix_loss(log_prob, supported):
    # A missing candidate makes all longer paths unreachable. Its vocabulary
    # prediction still gets a gradient, but no gold edge is inserted.
    log_prob = mx.where(supported, log_prob, 0.0)
    reached = mx.cumprod(supported.astype(mx.float32), axis=1)
    return reached * (1.0 - mx.exp(mx.cumsum(log_prob, axis=1)))


def loss(weights, config, embedding, head, batch):
    tokens = batch.tokens
    rows = network.forward(weights, config, batch.context, batch.anchors, tokens[:, 0], embedding)
    logits, front, tail = _logits(rows, head, batch.widths)
    unary, candidates = _shortlist(logits, front, tail, config["dflash_config"]["selector_top_k"], ordered=False)
    scores = network.select(weights, rows, unary, candidates, tokens[:, :-1])
    labels = tokens[:, 1:]
    limits = mx.array(batch.widths)[:, None]
    target, reachable = _local(labels, limits, front, tail)
    teacher, valid = _local(batch.teacher_ids, limits[..., None], front, tail)
    q = mx.softmax(mx.where(valid, batch.teacher_logits / 0.9, -1e9), axis=-1) * valid

    hard = mx.take_along_axis(logits, target[..., None], axis=-1)[..., 0]
    soft = mx.take_along_axis(logits, teacher, axis=-1)
    expected = hard + 0.9 * (q * (soft - hard[..., None])).sum(axis=-1)
    token_loss = mx.logsumexp(logits, axis=-1) - expected

    hit = candidates == labels[..., None]
    match = candidates[..., None] == batch.teacher_ids[..., None, :]
    mass = (match * q[..., None, :]).sum(axis=-1)
    mass /= mx.maximum(mass.sum(axis=-1, keepdims=True), 1e-12)
    chosen = (scores * hit).sum(axis=-1)
    expected = chosen + 0.8 * (mass * (scores - chosen[..., None])).sum(axis=-1)
    supported = hit.any(axis=-1)
    log_z = mx.logsumexp(scores, axis=-1)
    selector_loss = mx.where(supported, log_z - expected, 0.0)

    position = mx.arange(labels.shape[1])
    weight = mx.cumprod(reachable.astype(mx.float32), axis=1) * mx.exp(-position / 5.0)
    # Lookup already covers many edit prefixes. Keep some supervision there
    # but spend most of the update on actual prediction and copy boundaries.
    scale = mx.where(position < batch.copied[:, None], 0.25, 1.0)
    losses = token_loss + selector_loss + _prefix_loss(chosen - log_z, supported)
    return (losses * scale * weight).sum() / mx.maximum(weight.sum(), 1.0)
