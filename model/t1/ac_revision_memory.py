"""Transfer past corrections of AC-Audit's full vote to similar retrievals.

Each memory row describes a solved out-of-fold training query. Its solution
is the change from the OOF vote to the verified answer. The search key uses
only a weighted displacement and retrieval statistics. Even the local linear
estimate is a weighted sum of the retrieved historical changes.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from model.t1.ac_contrast import prob


SETTINGS = dict(version=1, near=12, smooth=128, ridge=.006, clip=5.,
                vote_weight=.50, context_weight=.25, offset_prior=.35,
                support_radius=2.)
ARMS = ("revision_near", "revision_smooth", "revision_local")


def _episodes(ctx, part):
    """Summarize a retrieval without reading the query's solution."""
    cases = np.asarray(ctx["case_z"], dtype=np.float64)
    q = np.asarray(part["query_z"], dtype=np.float64)
    p = np.asarray(part["p0_all"], dtype=np.float64)
    top = np.asarray(part["p0"], dtype=np.float64)
    ids = np.asarray(part["indices"])
    w = np.asarray(part["weights"], dtype=np.float64)
    mass = np.asarray(part["mass"], dtype=np.float64).reshape(-1, 1)
    if (q.ndim != 2 or q.shape[1] != cases.shape[1] or ids.ndim != 2
            or len(ids) != len(q) or not ids.shape[1] or ids.shape != w.shape
            or p.shape != (len(q), ctx["case_targets"].shape[1]) or top.shape != p.shape
            or mass.shape != (len(q), 1) or not np.issubdtype(ids.dtype, np.integer)
            or np.any(ids < 0) or np.any(ids >= len(cases)) or np.any(w < 0)
            or not np.allclose(w.sum(1), 1.) or np.any(mass <= 0) or np.any(mass > 1.00001)):
        raise ValueError("Invalid retrieval for adaptation memory")
    if ctx["task_type"] == "classification" and (
            np.any(p < 0) or not np.allclose(p.sum(1), 1., atol=1.e-5)):
        raise ValueError("Expected class probabilities")
    # Accumulate differences directly so a common feature origin cancels.
    offset = np.zeros_like(q)
    radius = np.zeros(len(q))
    for j in range(w.shape[1]):
        diff = q - cases[ids[:, j]]
        offset += w[:, j, None] * diff
        radius += w[:, j] * np.einsum("ij,ij->i", diff, diff)
    context = np.column_stack((top - p, mass, (w*w).sum(1), np.sqrt(radius)))
    if any(not np.isfinite(a).all() for a in (offset, p, context)):
        raise ValueError("Invalid adaptation episode")
    return offset, p, context


def _metric(offset, vote, context, delta):
    """Scale three blocks and favor offsets associated with a solution edit.

    Relevance pools squared correlations across outputs, with a uniform
    prior and a noise floor of 1/n. It cannot distinguish class names.
    """
    blocks = (offset, vote, context)
    mean = np.concatenate([a.mean(0) for a in blocks])
    scales = []
    for block in blocks:
        sd = block.std(0)
        scales.append(np.maximum(sd, max(.1 * np.sqrt(np.mean(sd**2)), 1.e-7)))
    z = (offset - offset.mean(0)) / scales[0]
    residual = delta - delta.mean(0)
    n, d = z.shape
    assoc = np.square(z.T @ residual).sum(1) / max(n * np.square(residual).sum(), 1.e-20)
    signal = np.maximum(assoc - 1./n, 0.)
    relevance = np.full(d, 1./d)
    if signal.sum() > 0:
        prior = SETTINGS["offset_prior"]
        relevance = prior * relevance + (1.-prior) * signal / signal.sum()
    # Give each block a fixed distance budget independent of feature count.
    vote_weight = np.full(vote.shape[1], SETTINGS["vote_weight"]/vote.shape[1])
    ctx_weight = np.full(context.shape[1], SETTINGS["context_weight"]/context.shape[1])
    return dict(mean=mean, scale=np.concatenate(scales),
                weight=np.sqrt(np.concatenate((relevance, vote_weight, ctx_weight))))


def _key(metric, blocks):
    z = (np.column_stack(blocks) - metric["mean"]) / metric["scale"]
    return np.clip(z, -SETTINGS["clip"], SETTINGS["clip"]) * metric["weight"]


def fit(ctx, val, seed):
    """The calling context loader verifies all fold exclusions before fit."""
    train = ctx["train"]
    labels = np.asarray(ctx["case_targets"], dtype=np.float64)
    cls = ctx["task_type"] == "classification"
    expected = labels.argmax(1) if cls else labels[:, 0]
    if (not len(labels) or not np.array_equal(train["query_z"], ctx["case_z"])
            or not np.array_equal(expected, train["target"].reshape(-1))
            or np.any(train["indices"] == np.arange(len(labels))[:, None])):
        raise ValueError("Expected aligned out-of-fold training cases")
    blocks = _episodes(ctx, train)
    delta = labels - blocks[1]
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite stored solution difference")
    metric = _metric(*blocks, delta)
    return dict(task_type=ctx["task_type"], metric=metric,
                keys=_key(metric, blocks), delta=delta)


def _local_weights(diff, w):
    """Local affine ridge with a free intercept, evaluated at displacement 0.

    Express the fitted intercept as coefficients on the historical edits.
    Solve in the smaller of key space and neighbor space.
    """
    mean = np.einsum("nk,nkd->nd", w, diff)
    s = np.sqrt(w)
    centered = (diff - mean[:, None]) * s[:, :, None]
    transposed = centered.swapaxes(1, 2)
    dual = diff.shape[2] > diff.shape[1]
    gram = centered @ transposed if dual else transposed @ centered
    j = np.arange(gram.shape[1])
    gram[:, j, j] += SETTINGS["ridge"]
    rhs = mean[:, :, None]
    solved = np.linalg.solve(gram, centered @ rhs if dual else rhs)
    adjustment = s * (solved if dual else centered @ solved)[:, :, 0]
    # Limit signed extrapolation to L1 norm at most three.
    return w - adjustment / np.maximum(1., .5*np.abs(adjustment).sum(1, keepdims=True))


def _transfer(keys, bank, delta):
    # Round away summation noise before ranking ties under class permutations.
    distances = cdist(keys, bank, "sqeuclidean").round(11)
    k = min(SETTINGS["smooth"], len(bank))
    idx = np.argpartition(distances, k-1, axis=1)[:, :k]
    dist = np.take_along_axis(distances, idx, axis=1)
    order = dist.argsort(axis=1)
    dist = np.take_along_axis(dist, order, axis=1)
    idx = np.take_along_axis(idx, order, axis=1)
    edits = delta[idx]
    # Inverse squared distance gives an exact match precedence. A wider
    # Gaussian window trades resolution for resistance to noisy edits.
    m = min(k, SETTINGS["near"])
    near = 1. / np.maximum(dist[:, :m], 1.e-12)
    near /= near.sum(1, keepdims=True)
    smooth = np.exp(-2.*dist / np.maximum(dist[:, -1:], 1.e-12))
    smooth /= smooth.sum(1, keepdims=True)
    local = _local_weights(bank[idx] - keys[:, None], smooth)
    # Outside the historical support, shrink all edits toward no change.
    support = np.maximum(0., 1. - dist[:, :1] / SETTINGS["support_radius"]**2)
    return [support * np.einsum("nk,nkc->nc", w, edits[:, :w.shape[1]])
            for w in (near, smooth, local)]


def predict(state, ctx, part):
    """Return three adaptations of the full vote on its original scale."""
    if state["task_type"] != ctx["task_type"] or len(state["delta"]) != len(ctx["case_z"]):
        raise ValueError("Mismatched revision memory")
    blocks = _episodes(ctx, part)
    keys = _key(state["metric"], blocks)
    vote = blocks[1]
    bank, delta = state["keys"], state["delta"]
    n, d = bank.shape
    k = min(n, SETTINGS["smooth"])
    # Bound both the query-by-memory slab and batched ridge systems.
    step = min(256, max(1, (1 << 20) // max(n, k*d, k*delta.shape[1])))
    out = {arm: np.empty_like(vote) for arm in ARMS}
    with threadpool_limits(limits=1, user_api="blas"):
        for start in range(0, len(keys), step):
            sl = slice(start, start + step)
            for arm, edit in zip(ARMS, _transfer(keys[sl], bank, delta)):
                pred = vote[sl] + edit
                out[arm][sl] = prob(pred) if ctx["task_type"] == "classification" else pred
    return out
