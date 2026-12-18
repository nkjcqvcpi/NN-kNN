"""Query-level corrections of a frozen all-case prediction.

Each training prediction and neighbour list must come from a retriever that
excluded the query's fold. Indices refer to the original training rows. Query
and case inputs are in the same preprocessed input space across folds, and all
regression predictions and targets must share a scale. No learned embedding is
carried between retrievers.

The caller selects between these candidates and the unchanged prediction on
validation data. This module fits on the out-of-fold training rows alone.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


CANDIDATES = ("local", "context")


def _features(ctx, part, *, centered=True):
    """Return the full vote, local contrasts and the extended input for trees."""
    cases = np.asarray(ctx["case_z"], dtype=np.float32)
    x = np.asarray(part["query_z"], dtype=np.float32)
    y = np.asarray(ctx["case_targets"], dtype=np.float64)
    p = np.asarray(part["p0_all"], dtype=np.float64)
    w = np.asarray(part["weights"], dtype=np.float64)
    i = np.asarray(part["indices"])
    mass = np.asarray(part["mass"], dtype=np.float64).reshape(-1, 1)
    n = len(x)
    if (cases.ndim != 2 or x.shape != (n, cases.shape[1]) or y.ndim != 2 or len(y) != len(cases)
            or p.shape != (n, y.shape[1]) or mass.shape != (n, 1) or w.ndim != 2
            or len(w) != n or i.shape != w.shape or not np.issubdtype(i.dtype, np.integer)
            or np.any(i < 0) or np.any(i >= len(cases))):
        raise ValueError("Misaligned queries, case indices or labels")
    if np.any(w < 0) or not np.allclose(w.sum(1), 1.) or np.any((mass <= 0) | (mass > 1 + 1e-5)):
        raise ValueError("Invalid neighbour weights or mass")
    if ctx["task_type"] == "classification":
        if p.shape[1] < 2 or np.any(p < 0) or not np.allclose(p.sum(1), 1., atol=1e-5):
            raise ValueError("Expected full class probabilities")
    elif ctx["task_type"] != "regression" or p.shape[1] != 1:
        raise ValueError("Expected classification or scalar regression")

    # Weighted centroid and distance in common input coordinates. Avoid an
    # n_queries x K x d copy on the largest datasets.
    centroid = np.zeros_like(x, dtype=np.float64)
    if centered:
        offset = np.zeros_like(centroid)
    distance = np.zeros((n, 1))
    for column in range(i.shape[1]):
        neighbours = cases[i[:, column]]
        weight = w[:, column, None]
        centroid += weight * neighbours
        if centered:
            # Accumulate differences, so an identical column has exactly zero
            # contrast even when the normalized weights sum to 1 +/- 1 ulp.
            offset += weight * np.subtract(x, neighbours, dtype=np.float64)
        distance += weight * np.mean(np.square(x - neighbours), axis=1, keepdims=True)
    labels = y[i]
    vote = np.einsum("nk,nkc->nc", w, labels)
    disagreement = np.einsum("nk,nkc->n", w, np.square(labels - vote[:, None]))
    concentration = np.square(w).sum(1, keepdims=True)
    sharp = np.einsum("nk,nkc->nc", np.square(w), labels) / concentration
    local = np.column_stack((offset if centered else x - centroid, vote - p, sharp - vote, mass, concentration,
                             np.sqrt(distance), np.sqrt(disagreement)))
    context = np.column_stack((local, p, x, centroid)).astype(np.float32)
    if not np.isfinite(context).all():
        raise ValueError("Non-finite adaptation features")
    return p, local, context


def _design(local, mean, scale):
    # Limit the leverage of rare categories and outlying neighbourhoods.
    return np.column_stack((np.ones(len(local)), np.clip((local - mean) / scale, -4., 4.)))


def _log_vote(p, n_train):
    # A half-observation spread over classes keeps zero votes recoverable.
    return np.log((n_train * p + .5 / p.shape[1]) / (n_train + .5))


def _fit_logits(x, log_vote, target, penalty):
    """Penalized cross-entropy with the full vote as a fixed logit offset.

    A shared positive slope on log probabilities recalibrates confidence.
    Shrink the slope toward one and all local corrections toward zero.
    """
    def objective(params):
        slope = params[0]
        coef = params[1:].reshape(x.shape[1], -1)
        logits = slope * log_vote + x @ coef
        logp = log_softmax(logits, axis=1)
        diff = np.exp(logp) - target
        loss = -(target * logp).sum() + 4. * (slope - 1.) ** 2 + .5 * penalty * np.square(coef).sum()
        grad = np.empty_like(params)
        grad[0] = (diff * log_vote).sum() + 8. * (slope - 1.)
        grad[1:] = (x.T @ diff + penalty * coef).ravel()
        return loss, grad

    start = np.zeros(1 + x.shape[1] * target.shape[1])
    start[0] = 1.
    result = minimize(objective, start, method="L-BFGS-B", jac=True,
                      bounds=[(.25, 3.)] + [(None, None)] * (len(start) - 1))
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Local logit correction failed: {result.message}")
    return float(result.x[0]), result.x[1:].reshape(x.shape[1], -1)


def fit(ctx, seed, *, centered=True):
    """Fit both candidates on one out-of-fold row per original training query."""
    train = ctx["train"]
    p, local, context = _features(ctx, train, centered=centered)
    n, width = p.shape
    if n != len(ctx["case_z"]) or n < 2:
        raise ValueError("Expected one out-of-fold query per training case")
    if np.any((np.asarray(train["indices"]) == np.arange(n)[:, None]) & (np.asarray(train["weights"]) > 0)):
        raise ValueError("Out-of-fold retrieval contains a self pair")
    cls = ctx["task_type"] == "classification"
    target = np.asarray(train["target"]).reshape(-1)
    if len(target) != n or not np.isfinite(target).all():
        raise ValueError("Invalid training targets")
    if cls and (np.any(target != target.astype(int)) or np.any((target < 0) | (target >= width))):
        raise ValueError("Invalid class indices")
    y = np.eye(width)[target.astype(int)] if cls else target[:, None].astype(np.float64)
    if not np.allclose(y, ctx["case_targets"]):
        raise ValueError("Training targets are not in case order")

    mean, scale = local.mean(0), local.std(0).clip(.1)
    x = _design(local, mean, scale)
    penalty = max(16., 2. * x.shape[1])
    residual = y - p
    with threadpool_limits(limits=1):
        if cls:
            slope, coef = _fit_logits(x, _log_vote(p, n), y, penalty)
            # Multi-output trees share splits across classes and fit the
            # residual of the whole probability vector under squared loss.
            tree = ExtraTreesRegressor(n_estimators=80, max_depth=10, max_features=.7,
                                       min_samples_leaf=max(8, int(np.sqrt(n) / 2)),
                                       random_state=int(seed), n_jobs=1)
            tree.fit(context, residual)
        else:
            slope = 1.
            ridge = Ridge(alpha=penalty, fit_intercept=False).fit(x, residual[:, 0])
            coef = ridge.coef_[:, None]
            tree = HistGradientBoostingRegressor(max_iter=80, max_leaf_nodes=15, max_bins=63,
                                                 learning_rate=.05, l2_regularization=2.,
                                                 min_samples_leaf=max(10, int(np.sqrt(n) / 3)),
                                                 early_stopping=False, random_state=int(seed))
            tree.fit(context, residual[:, 0])
    return dict(task_type=ctx["task_type"], n_train=n, mean=mean, scale=scale,
                slope=slope, coef=coef, tree=tree, **({"centered": True} if centered else {}))


def predict(fitted, ctx, part):
    """One prediction matrix per candidate. The query target is never read."""
    if ctx["task_type"] != fitted["task_type"] or len(ctx["case_z"]) != fitted["n_train"]:
        raise ValueError("Adaptation context differs from training")
    p, local, context = _features(ctx, part, centered=fitted.get("centered", False))
    with threadpool_limits(limits=1):
        linear = _design(local, fitted["mean"], fitted["scale"]) @ fitted["coef"]
        delta = fitted["tree"].predict(context).reshape(p.shape)
    if fitted["task_type"] == "classification":
        offset = _log_vote(p, fitted["n_train"])
        corrected = softmax(fitted["slope"] * offset + linear, axis=1)
        # Dampen the probability adjustment and retain some of every
        # class's smoothed vote even when the estimated residual is negative.
        base = np.exp(offset)
        boosted = np.maximum(base + .5 * delta, .25 * base)
        boosted /= boosted.sum(1, keepdims=True)
    else:
        corrected, boosted = p + linear, p + delta
    return {"local": corrected, "context": boosted}
