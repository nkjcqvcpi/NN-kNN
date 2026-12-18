"""Learn pair effects as differences of a function shared by all anchors.

f(q) - f(i) is antisymmetric and has zero effect at identical inputs.
Only a weighted sum of differences enters the adapter. Unanchored f(q)
is evaluated separately to quantify the contribution of case retrieval.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.distance import cdist

from model.t1 import allcase_fix

SETTINGS = dict(
    version=1,
    kernel_limit=1550,
    ridge_grid=[0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
    kernels=["gauss", "matern", "poly"],
    trees=128,
    cat_depth=6,
    cat_rounds=520,
    cat_lr=0.065,
    linear_c=1.0,
    l2_leaf=2.0,
    et_depth=20,
)


def prob(a):
    a = np.maximum(np.asarray(a, dtype=np.float64), 0.0)
    den = a.sum(1, keepdims=True)
    return np.divide(a, den, out=np.full_like(a, 1 / a.shape[1]), where=den > 0)


def kernel(a, b, kind):
    d = a.shape[1]
    if kind == "poly":
        return (1.0 + a @ b.T / d) ** 3
    z = cdist(a, b, "sqeuclidean") / max(1, d)
    if kind == "gauss":
        return 0.5 * np.exp(-0.22 * z) + 0.5 * np.exp(-1.5 * z)
    if kind != "matern":
        raise ValueError(kind)
    v = np.sqrt(3.0 * z)
    return (1.0 + v) * np.exp(-v)


def fit_kernel(x, y, kind, grid):
    """Approximate training-only GCV, treating the fitted target mean as fixed."""
    from scipy.linalg import eigh

    eig, u = eigh(kernel(x, x, kind), driver="evd", check_finite=False)
    eig = np.maximum(eig, 0.0)[:, None]
    mu = y.mean(0)
    h = u.T @ (y - mu)

    def risk(lam):
        resid = lam / (eig + lam)
        return np.mean((resid * h) ** 2) / np.mean(resid) ** 2

    lam = min(grid, key=risk)
    return dict(kernel=kind, ridge=lam, coef=u @ (h / (eig + lam)), mean=mu)


def fit(x, target, cls, seed, cfg=SETTINGS):
    from catboost import CatBoostClassifier, CatBoostRegressor
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    from sklearn.linear_model import LogisticRegression, RidgeCV

    x = x.astype(np.float64)
    y = np.asarray(target).ravel()
    if cls:
        labels = np.unique(y)
        if not np.array_equal(labels, np.arange(len(labels))):
            raise ValueError("Noncontiguous training labels")
        yy = np.eye(len(labels))[y.astype(int)]
        linear = LogisticRegression(C=cfg["linear_c"], max_iter=600, random_state=seed)
    else:
        yy = y[:, None].astype(np.float64)
        linear = RidgeCV(alphas=cfg["ridge_grid"])
    heads = {"linear": linear.fit(x, y)}
    if cls and x.shape[1] <= 512:
        heads["lda"] = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(x, y)
    if len(x) <= cfg["kernel_limit"]:
        for name in cfg["kernels"]:
            heads[name] = fit_kernel(x, yy, name, cfg["ridge_grid"])
    extra = ExtraTreesClassifier if cls else ExtraTreesRegressor
    heads["extra"] = extra(
        n_estimators=cfg["trees"],
        max_depth=cfg["et_depth"],
        min_samples_leaf=2,
        max_features=0.8,
        n_jobs=1,
        random_state=seed,
    ).fit(x, y)
    cat = CatBoostClassifier if cls else CatBoostRegressor
    heads["boost"] = cat(
        iterations=cfg["cat_rounds"],
        depth=cfg["cat_depth"],
        learning_rate=cfg["cat_lr"],
        l2_leaf_reg=cfg["l2_leaf"],
        verbose=False,
        allow_writing_files=False,
        random_seed=seed,
        thread_count=1,
    ).fit(x, y)
    return heads


def values(heads, train, query, cls):
    x = np.asarray(query, dtype=np.float64)
    outputs = []
    for name, model in heads.items():
        if isinstance(model, dict):
            pred = model["mean"] + kernel(x, train, model["kernel"]) @ model["coef"]
            if cls:
                pred = prob(pred)
        else:
            options = {"thread_count": 1} if name == "boost" else {}
            pred = model.predict_proba(x, **options) if cls else model.predict(x, **options)[:, None]
        outputs.append(pred)
    out = np.stack(outputs, axis=1).astype(np.float64)
    if not np.isfinite(out).all():
        raise ValueError("Invalid fitted function")
    return out


@torch.no_grad()
def project(model, query, case_values, *, shuffle_seed):
    """Apply the full learned NN-kNN weights to all functions in a shared pass."""
    base = model.base
    model.eval()
    n, heads, c = case_values.shape
    if n != base.case_count():
        raise ValueError("Mismatched reference rows")
    y = base.labels[:n].double().cpu().numpy().reshape(n, c)
    # A common permutation moves each case label and its predicted solution together.
    idx = np.random.default_rng(shuffle_seed).permutation(n)
    features = np.column_stack((y, case_values.reshape(n, -1)))
    matrix = torch.from_numpy(np.column_stack((features, features[idx])))
    step = allcase_fix.eval_rows(n, base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
    blocks = []
    for chunk in query.split(step):
        r = model.retrieve(chunk)
        w = r["weights"].double()
        w = w / w.sum(1, keepdim=True)
        blocks.append((w @ matrix).cpu().numpy())
    natural, shuffled = np.split(np.concatenate(blocks), 2, axis=1)
    return tuple(a.reshape(len(query), heads + 1, c) for a in (natural, shuffled))


def transfer(base, query_values, projected, strength=1.0):
    if projected.shape != query_values.shape:
        raise ValueError("Different query and case heads")
    return base[:, None, :] + strength * (query_values - projected)


def predict_features(model, heads, train, query, cls, seed):
    x = train.numpy().astype(np.float64)
    vals = values(heads, x, x, cls)
    q = values(heads, x, query.numpy(), cls)
    natural, shuffled = project(model, query, vals, shuffle_seed=seed + 1443)
    return dict(
        vote=natural[:, 0],
        estimate=q,
        anchors=natural[:, 1:],
        perm_vote=shuffled[:, 0],
        perm_anchors=shuffled[:, 1:],
    )
