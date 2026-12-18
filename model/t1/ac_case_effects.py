"""Validation-only shrinkage of anchored case adaptations, including controls."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from model.t1.ac_contrast import prob, transfer


def effects(vote, estimate, anchors, cls):
    """Each effect estimates y(q)-y(i). Keep a trace per candidate."""
    changes = transfer(vote, estimate, anchors)
    if cls:
        changes = prob(changes.reshape(-1, vote.shape[1])).reshape(changes.shape)
    if not np.isfinite(changes).all():
        raise ValueError("Invalid adaptation")
    return changes


def mixture(predictions, weights):
    if set(weights) != set(predictions):
        raise ValueError("Mismatched candidate names")
    scale = np.asarray(list(weights.values()))
    if not np.isfinite(scale).all() or min(scale) < 0 or abs(scale.sum() - 1.0) > 1.0e-7:
        raise ValueError("Not a convex combination")
    return sum(predictions[name] * w for name, w in weights.items())


def solve(valid, labels, cls, shrink=1.0, prior=None):
    """Minimize squared loss with a simplex constraint and shrink to the prior.

    Shrinkage scales with the pilot's prediction error and inverse sqrt(n).
    The ridge is dimensionless relative to the pilot loss.
    """
    keys = tuple(valid)
    stack = np.stack([valid[k] for k in keys], axis=-1)
    n, c, k = stack.shape
    target = np.eye(c)[np.asarray(labels).reshape(n).astype(int)] if cls else np.asarray(labels).reshape(n, 1)
    if not np.isfinite(stack).all() or not np.isfinite(target).all():
        raise ValueError("Invalid fitted data")
    prior = np.ones(k) / k if prior is None else np.asarray([prior[t] for t in keys], dtype=float)
    if min(prior) < 0 or not np.isclose(sum(prior), 1.0):
        raise ValueError("Invalid prior")
    error = (stack - target[..., None]).reshape(-1, k)
    gram = (error.T @ error) / n
    scale = max(float(prior @ gram @ prior), 1.0e-12)
    gram /= scale
    l2 = shrink / np.sqrt(n)

    def objective(w):
        v = gram @ w
        d = w - prior
        return w @ v + l2 * (d @ d), 2 * (v + l2 * d)

    sol = minimize(
        objective,
        prior,
        jac=True,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[dict(type="eq", fun=lambda x: x.sum() - 1.0, jac=lambda x: np.ones_like(x))],
        options=dict(maxiter=400, ftol=1.0e-11),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    w = np.clip(sol.x, 0, 1)
    return {k: float(v) for k, v in zip(keys, w / w.sum())}


def pilot(valid, target, cls, mass=0.35, shrink=1.0):
    p = {k: (1.0 - mass) / (len(valid) - 1) for k in valid}
    p["base"] = mass
    return solve(valid, target, cls, shrink, p)


def anchored(vote, values, anchors, names, cls):
    v = effects(vote, values, anchors, cls)
    return dict(base=vote, **{name: v[:, i] for i, name in enumerate(names)})


def apply(w, pred):
    return mixture({k: pred[k] for k in w}, w)
