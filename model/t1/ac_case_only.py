"""Local adaptation with no predictor on individual query features.

Each branch forms coefficients from retrieved feature differences. The only
target-valued inputs are the retrieved solutions. The validation mixture
contains a scalar per branch shared across all classes and queries.
"""
from __future__ import annotations

import numpy as np
from model.t1 import ac_local_transfer as local, ac_case_effects as ce
from model.t1.ac_contrast import prob

SETTINGS = dict(version=1, anchors=8, cases=16, bandwidth=.25,
                local=local.RIDGES, local_cases=local.NEIGHBORS,
                shrink=.25, vote_prior=.50)


def analogies(diff, y, w, cls):
    """Adapt i using observed changes j -> k parallel to i -> query.

    All displacements use the query as origin. Exclude j=i, k=i and j=k.
    A zero edit carries a small prior mass. The matching kernel shrinks as
    the anchor approaches the query. An exact match needs no correction.
    """
    n = min(diff.shape[1], SETTINGS["cases"])
    m = min(n, SETTINGS["anchors"])
    y, w = y[:, :n], w[:, :n]
    mass = w[:, :m].sum(1, keepdims=True)
    if not np.all(mass > 0):
        raise ValueError("No positive mass among the anchor cases")
    mix = w[:, :m] / mass
    original = (mix[:, :, None] * y[:, :m]).sum(1)
    if n < 3:
        return original
    d = diff[:, :n]
    # Squared norm of (x_i-q) + (x_k-x_j) for every candidate analogy.
    gram = d @ d.transpose(0, 2, 1)
    sq = gram.diagonal(axis1=1, axis2=2)
    v2 = (sq[:, :, None] + sq[:, None, :] - 2 * gram).clip(min=0)
    h2 = sq[:, :m, None, None]
    dot = gram[:, :m, :, None] - gram[:, :m, None, :]
    errors = (h2 + v2[:, None] - 2 * dot).clip(min=0)
    a = np.arange(m)[:, None, None]
    j, k = np.arange(n)[None, :, None], np.arange(n)[None, None, :]
    allowed = (j != k) & (a != j) & (a != k)
    # Match direction and magnitude, then temper the edit for long steps.
    denom = np.maximum(SETTINGS["bandwidth"] * h2, 1.e-15)
    r = w / w.sum(1, keepdims=True)
    pair = r[:, None, :, None] * r[:, None, None, :]
    score = np.exp(-errors / denom) * allowed * pair
    score /= score.sum((2, 3), keepdims=True) + np.exp(-1. / SETTINGS["bandwidth"])
    score *= np.clip(dot / np.maximum(v2[:, None], 1.e-15), 0., 1.)
    # Collapse pair coefficients before consulting the stored solutions.
    coef = ((score.sum(2) - score.sum(3)) * mix[:, :, None]).sum(1)
    result = original + np.einsum("bk,bkc->bc", coef, y - y[:, :1])
    return prob(result) if cls else result


def candidates(train, q, y, ids, w, cls):
    """Predict only from the selected rows and their solutions, never the full vote."""
    predictions = local.predict(train, q, y, ids, w, cls)
    vote, transported = [], []
    m = SETTINGS["cases"]
    step = min(256, max(1, (1 << 20) // (m * train.shape[1])))
    for b in range(0, len(q), step):
        s = slice(b, b + step)
        labels = y[ids[s]]
        vote.append(np.einsum("bk,bkc->bc", w[s], labels))
        diff = train[ids[s, :m]] - q[s, None, :]
        transported.append(analogies(diff, labels, w[s], cls))
    return dict(vote=np.concatenate(vote), analogy=np.concatenate(transported), **predictions)


def fit(valid, targets, cls, prior="vote"):
    mass = SETTINGS["vote_prior"]
    u = {k: (1. - mass) / (len(valid) - 1) for k in valid}
    if prior not in valid:
        raise ValueError("Unknown prior branch")
    u[prior] = mass
    return ce.solve(valid, targets, cls, shrink=SETTINGS["shrink"], prior=u)
