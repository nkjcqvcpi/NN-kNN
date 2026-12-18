"""Query-local kernel ridge adaptation using only retrieved case solutions.

For a case kernel K, query covariances k and relative reliability d=w/max(w),
minimize v'Kv - 2k'v + ridge * sum(v_i**2 / d_i) subject to sum(v)=1.
This is ordinary kriging with diagonal noise, or kernel ridge with a free
intercept. Zero-weight cases are excluded. The solution can assign signed
coefficients to cases, enabling a local slope correction to the original vote.
"""
from __future__ import annotations

import numpy as np

NEIGHBORS = 48
RIDGES = {"local_matern": .01, "local_smooth": .25, "local_linear": .05}


def _coefficients(kernel, query, w, ridge):
    # Substitute v = diag(s) u to avoid dividing by tiny retrieval weights.
    s = np.sqrt(w / w.max(axis=1, keepdims=True))
    system = s[:, :, None] * kernel * s[:, None, :]
    i = np.arange(w.shape[1])
    system[:, i, i] += ridge
    rhs = np.stack((s * query, s), axis=-1)
    solution = np.linalg.solve(system, rhs) * s[:, :, None]
    a, b = solution[..., 0], solution[..., 1]
    # b sums to a positive quadratic form since the matrix is positive definite.
    v = a + b * ((1. - a.sum(1, keepdims=True)) / b.sum(1, keepdims=True))

    # Bound extrapolation on one-sided neighborhoods. By convexity the
    # resulting L1 norm is at most two, and the constant response is unchanged.
    strength = 1. / np.maximum(1., np.abs(v).sum(1, keepdims=True) - 1.)
    return w + strength * (v - w)


def _kernels(diff, w):
    # Normalize each neighborhood by its own RMS distance. A relative floor
    # bounds the scale when almost all mass falls on an exact duplicate.
    sq = np.einsum("bkd,bkd->bk", diff, diff)
    r2 = np.maximum((sq * w).sum(1), 1e-12 * sq.max(1))
    diff /= np.sqrt(np.where(r2 > 0, r2, 1.))[:, None, None]
    gram = diff @ diff.swapaxes(1, 2)
    sq = np.diagonal(gram, axis1=1, axis2=2)
    pair = sq[:, :, None] + sq[:, None, :] - 2 * gram

    def matern(distance_squared):
        r = np.sqrt(3. * np.maximum(distance_squared, 0.))
        return (1. + r) * np.exp(-r)

    # The query is the origin in this coordinate system.
    return (matern(pair), matern(sq)), (gram, np.zeros_like(sq))


def predict(x_train, x_query, y, indices, weights, cls):
    """Return three [queries, outputs] predictions for a frozen retrieval.

    Inputs share a standardized feature space. Each row of indices is ordered
    best first. Labels are one-hot for classification and scalar for regression.
    This routine never fits or consults a global predictor.
    """
    x = np.asarray(x_train, dtype=np.float64)
    q = np.asarray(x_query, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ids = np.asarray(indices)
    weights = np.asarray(weights, dtype=np.float64)
    if y.ndim == 1 and not cls:
        y = y[:, None]
    if (x.ndim != 2 or q.ndim != 2 or x.shape[1] != q.shape[1] or not x.shape[1]
            or y.ndim != 2 or len(y) != len(x) or not y.shape[1]):
        raise ValueError("Expected aligned feature and solution matrices")
    if (ids.ndim != 2 or ids.shape != weights.shape or len(ids) != len(q) or not ids.shape[1]
            or not np.issubdtype(ids.dtype, np.integer) or np.any(ids < 0) or np.any(ids >= len(x))
            or not np.isfinite(weights).all() or np.any(weights < 0)):
        raise ValueError("Invalid retrieved indices or weights")
    k = min(NEIGHBORS, ids.shape[1])
    w = weights[:, :k]
    total = w.sum(1, keepdims=True)
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("A neighborhood has no usable weight")
    w = w / total
    out = {name: np.empty((len(q), y.shape[1])) for name in RIDGES}
    step = max(1, min(128, (1 << 20) // (k * max(x.shape[1], y.shape[1]))))
    for start in range(0, len(q), step):
        sl = slice(start, start + step)
        p = w[sl]
        chosen = ids[sl, :k]
        anchor = np.take_along_axis(chosen, p.argmax(1)[:, None], axis=1)
        chosen = np.where(p > 0, chosen, anchor)
        diff = x[chosen] - q[sl, None, :]
        labels = y[chosen]
        if not np.isfinite(diff).all() or not np.isfinite(labels).all():
            raise ValueError("Nonfinite query or retrieved case")
        offset = y[anchor[:, 0]]
        changes = labels - offset[:, None, :]
        matern, linear = _kernels(diff, p)
        for name, ridge in RIDGES.items():
            kernel, query = linear if name == "local_linear" else matern
            v = _coefficients(kernel, query, p, ridge)
            # A constant neighborhood returns its exact stored answer.
            pred = offset + np.einsum("bk,bkc->bc", v, changes)
            if cls:
                np.maximum(pred, 0., out=pred)
                denom = pred.sum(1, keepdims=True)
                if np.any(denom <= 0):
                    raise ValueError("Expected probability-vector case solutions")
                pred /= denom
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite local estimate")
            out[name][sl] = pred
    return out
