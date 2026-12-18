"""Fit solution changes on full-retrieval displacements with no free intercept.

If D holds the out-of-fold displacement of each solved problem and R its
verified solution minus the corresponding vote, the query edit is

    d @ (D.T @ D + lambda * I)^(-1) @ D.T @ R.

The coefficients on R depend only on the displacement geometry for fixed
regularization. Expose them for tracing the support of individual edits.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh

from model.t1.ac_contrast import prob

SETTINGS = dict(version=1, ridge=[.0001, .001, .01, .1, 1., 10., 100.],
                min_scale=.025, clip=8., max_tv=.5, max_rms=2.5)
ARMS = ("linear", "hinge", "fourier", "expanded")


def design(x, scale):
    return np.clip(x/scale, -SETTINGS["clip"], SETTINGS["clip"])


def _fit(x, r):
    # Keep the zero displacement at the origin, including during scaling.
    scale = np.sqrt(np.mean(x*x, axis=0)).clip(min=SETTINGS["min_scale"])
    a = design(x, scale)
    ev, v = eigh(a.T @ a, driver="evd")
    ev = ev.clip(min=0.)
    z = v.T @ (a.T @ r)
    base = (r*r).sum()
    total = ev.sum()/max(len(x), 1)
    options = []
    for strength in SETTINGS["ridge"]:
        lam = max(total, 1.) * strength
        inv = 1./(ev+lam)
        # Generalized cross-validation for the fixed, cross-fitted design.
        rss = base - ((z*z).sum(1) * inv * (2.-ev*inv)).sum()
        df = (ev*inv).sum()
        options.append((max(rss, 0.) / max(len(x)-df, 1.e-8)**2, lam))
    _, lam = min(options)
    inv = 1./(ev+lam)
    return dict(scale=scale, coef=v @ (inv[:, None]*z), ridge=lam)


def fit(delta, answers, vote, meta):
    x = np.asarray(delta, dtype=float)
    r = np.asarray(answers, dtype=float) - np.asarray(vote, dtype=float)
    if len(x) != len(r) or r.ndim != 2 or not np.isfinite(x).all() or not np.isfinite(r).all():
        raise ValueError("Mismatched correction history")
    d, h = meta["linear"], meta["knots"]
    ix = np.arange(x.shape[1])
    blocks = (ix[:d], ix[:d+h], np.r_[ix[:d], ix[d+h:]], ix)
    models = {k: dict(ids=indices, **_fit(x[:, indices], r)) for k, indices in zip(ARMS, blocks)}
    return dict(models=models, limit=SETTINGS["max_rms"] * np.sqrt(np.mean(r*r)))


def trace(model, history, delta):
    """Return signed multipliers on historical edits, before the final bound."""
    ix, s = model["ids"], model["scale"]
    a = design(np.asarray(history, dtype=float)[:, ix], s)
    b = design(np.asarray(delta, dtype=float)[:, ix], s)
    return np.linalg.solve(a.T@a + model["ridge"]*np.eye(len(ix)), b.T).T @ a.T


def predict(state, delta, vote, cls):
    out = {}
    for name, m in state["models"].items():
        x = np.asarray(delta, dtype=float)[:, m["ids"]]
        edit = design(x, m["scale"]) @ m["coef"]
        if cls:
            # Preserve total mass, then cap the amount moved across classes.
            edit -= edit.mean(1, keepdims=True)
            edit /= np.maximum(1., np.abs(edit).sum(1, keepdims=True)/(2*SETTINGS["max_tv"]))
            out[name] = prob(vote+edit)
        else:
            out[name] = vote + edit.clip(-state["limit"], state["limit"])
    return out
