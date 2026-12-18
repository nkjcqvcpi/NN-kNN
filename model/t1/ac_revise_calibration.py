"""Select residual updates using forward validation within one verified prefix.

Every predictor accepts a memory of earlier queries, their residuals, and
unlabelled query features. Support is the same for both reuse predictors.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist

from model.t1 import ac_revise as rev

SOURCES = ("correct", "fixed")
STRATEGIES = ("frozen", "cv", "safe", "local")
KERNELS = ("support", "nearby", "knn", "ridge")
STEPS = (.125, .25, .5, 1.)
BLOCKS = 4
HIT = .5
K = 8
LAMBDA = 1.


def take(part, rows):
    """Explicitly whitelist the model inputs. No reference labels in either part."""
    return {k: part[k][rows] for k in ("indices", "weights", "query_z")}


def target(y, width):
    y = np.asarray(y).reshape(-1)
    return np.eye(width)[y.astype(int)] if width > 1 else y.astype(np.float64)[:, None]


def radial_kernel(d2, bandwidth):
    return np.exp(-d2 / bandwidth)


def updates(memory, query, residual, n_train):
    """All four kernels share the same memory and the same labelled residual matrix."""
    a, b = rev._directions(query, n_train), rev._directions(memory, n_train)
    m = len(residual)
    if b.shape[0] != m or m < 1:
        raise ValueError("Unaligned feedback memory")
    sim = (a @ b.T).tocsr()
    hit = np.asarray(sim.max(axis=1).toarray()).ravel() >= HIT
    values = {"support": (sim @ residual) / (rev.PRIOR + np.asarray(sim.sum(axis=1)))}
    sim.data[sim.data < HIT] = 0.
    sim.eliminate_zeros()
    values["nearby"] = (sim @ residual) / (1. + np.asarray(sim.sum(axis=1)))
    del sim
    x = np.asarray(memory["query_z"], dtype=np.float64)
    d = cdist(query["query_z"], x, "sqeuclidean")
    k = min(K, m)
    idx = np.argpartition(d, k - 1, axis=1)[:, :k]
    distances = np.take_along_axis(d, idx, axis=1)
    weights = radial_kernel(distances, np.maximum(distances.max(1, keepdims=True), 1.e-12))
    values["knn"] = np.einsum("nk,nkc->nc", weights, residual[idx]) / weights.sum(axis=1, keepdims=True)
    # RBF length scale from the earlier block only, excluding self via k+1.
    gram = cdist(x, x, "sqeuclidean")
    j = min(K, m - 1)
    h2 = np.median(np.partition(gram, j, axis=1)[:, j])
    h2 = h2 if h2 > 1.e-12 else 1.
    gram = radial_kernel(gram, h2)
    gram.flat[::m+1] += LAMBDA
    coefficients = solve(gram, residual, assume_a="pos", check_finite=True)
    values["ridge"] = radial_kernel(d, h2) @ coefficients
    if not all(np.isfinite(v).all() for v in values.values()):
        raise FloatingPointError("Non-finite residual proposal")
    return values, hit


def forward(part, residual, n_train):
    """A block can use only strictly earlier feedback labels."""
    blocks = np.array_split(np.arange(len(residual)), BLOCKS)
    prior = blocks[0]
    values = {k: np.zeros_like(residual) for k in KERNELS}
    hit = np.zeros(len(residual), dtype=bool)
    block = np.zeros(len(residual), dtype=np.int64)
    for j, rows in enumerate(blocks[1:], 1):
        if not len(rows):
            break
        z, found = updates(take(part, prior), take(part, rows), residual[prior], n_train)
        for k in values:
            values[k][rows] = z[k]
        hit[rows], block[rows] = found, j
        prior = np.concatenate((prior, rows))
    return values, hit, block


def _apply(p, d, alpha):
    if not alpha:
        return p.copy()
    return rev._project(p + alpha * d, p.shape[1] > 1)


def _select(p, y, values, block, mask):
    """Shrink toward zero, with the identity winning exact ties."""
    keep = (block > 0) & mask
    zero = dict(kernel="off", alpha=0., gain=0., se=0., n=int(keep.sum()))
    if not keep.any():
        return zero
    groups = block[keep]
    loss = np.square(p[keep] - y[keep]).sum(1)
    best = zero
    for name in KERNELS:
        for alpha in STEPS:
            trial = _apply(p[keep], values[name][keep], alpha)
            gain = loss - np.square(trial - y[keep]).sum(1)
            g = float(gain.mean())
            if g <= best["gain"] + 1.e-12:
                continue
            # Batch variability is a heuristic for regularization, not a significance test.
            means = [gain[groups == j].mean() for j in np.unique(groups)]
            se = float(np.std(means, ddof=1) / np.sqrt(len(means))) if len(means) > 1 else None
            best = dict(kernel=name, alpha=alpha, gain=g, se=se, n=len(gain))
    return best


def fit(part, base, y, n_train):
    """Fit both families on the identical prefix. Neither future X nor y is required."""
    width = base[SOURCES[0]].shape[1]
    truth = target(y, width)
    residual = np.concatenate([truth - base[name] for name in SOURCES], axis=1)
    values, hit, block = forward(part, residual, n_train)
    selection = {}
    for j, name in enumerate(SOURCES):
        cols = slice(width * j, width * (j + 1))
        updates_j = {k: v[:, cols] for k, v in values.items()}
        cv = _select(base[name], truth, updates_j, block, np.ones(len(hit), bool))
        local = _select(base[name], truth, updates_j, block, hit)
        safe = cv if cv["se"] is not None and cv["gain"] > cv["se"] else dict(cv, kernel="off", alpha=0.)
        selection[name] = dict(cv=cv, safe=safe, local=local)
    return selection, residual


def predict(memory, query, residual, n_train, base, selection):
    values, hit = updates(memory, query, residual, n_train)
    out = {}
    for j, name in enumerate(SOURCES):
        p = base[name]
        cols = slice(j * p.shape[1], (j + 1) * p.shape[1])
        out[name + "_frozen"] = p
        for strategy in STRATEGIES[1:]:
            choice = selection[name][strategy]
            pred = p.copy()
            if choice["alpha"]:
                keep = hit if strategy == "local" else np.ones(len(hit), dtype=bool)
                pred[keep] = _apply(p[keep], values[choice["kernel"]][keep, cols], choice["alpha"])
            out[name + "_" + strategy] = pred
    return out, hit
