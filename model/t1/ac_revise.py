"""Retrospective feedback simulation for the frozen AC-Audit + centered OOF release.

Propose and rank queries before any verification. A separate reveal supplies
prefix solutions. Future labels are not arguments of any prediction function.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix

from model.t1 import audit_ablate, insert_clean, oof_adaptation

ARMS = ("frozen", "pseudo", "verified", "delta", "posterior", "random", "active")
SALT = 20261217
PRIOR = 4.


def partition(n, seed):
    """Random stream order, independent of features and labels."""
    if n < 3:
        raise ValueError("Expected a feedback prefix and future queries")
    order = np.random.default_rng([seed, SALT]).permutation(n)
    return order[:n // 3], order[n // 3:]


def request_sets(uncertainty, seed):
    budget = max(1, len(uncertainty) // 2)
    rnd = np.random.default_rng([seed, SALT, 1])
    return dict(random=np.sort(rnd.choice(len(uncertainty), budget, replace=False)),
                active=np.sort(np.argsort(-uncertainty, kind="stable")[:budget]))


@torch.no_grad()
def propose(reuse, X, seed):
    p = reuse.predict(X)
    ctx = reuse._neighbours(X)
    part = ctx["test"]
    ids, w = part["indices"], part["weights"]
    if ctx["task_type"] == "classification":
        guessed, risk = p.argmax(1), 1. - p.max(1)
    else:
        guessed = p[:, 0]
        diff = ctx["case_targets"][ids, 0] - p
        risk = (w * np.square(diff)).sum(1)
    # Both append controls use the SAME new scores, independent of the proposed and reviewed solutions.
    base = reuse.retriever.base
    weight = torch.as_tensor(w, dtype=base.biases.dtype)
    b = (weight * base.biases[ids]).sum(1)
    g = (weight[..., None] * base.glocal_weights[ids]).sum(1)
    return dict(X=X, p=p, guessed=guessed, risk=risk, indices=ids, weights=w,
                bias=b, glocal=g, **request_sets(risk, seed))


def _project(p, classification):
    if not classification:
        return p
    positive = np.maximum(p, 0.)
    return positive / positive.sum(1, keepdims=True)


def _directions(part, n_train):
    i, w = part["indices"], part["weights"]
    u = w / np.linalg.norm(w, axis=1, keepdims=True)
    return csr_matrix((u.ravel(), i.ravel(), np.arange(len(i) + 1) * i.shape[1]), shape=(len(i), n_train))


def posterior(p, query, feedback, solutions, n_train, classification):
    """Residual regression on shared retrieval support with PRIOR zero-residual votes."""
    a, b = _directions(query, n_train), _directions(feedback, n_train)
    y = np.asarray(solutions).reshape(-1)
    targets = np.eye(p.shape[1])[y.astype(int)] if classification else y[:, None]
    residual = targets - feedback["p"]
    # Associativity avoids the potentially dense future-by-feedback matrix.
    mass = a @ np.asarray(b.sum(axis=0)).reshape(-1, 1)
    update = (a @ (b.T @ residual)) / (PRIOR + mass)
    return _project(p + update, classification)


def _append_vote(reuse, feedback, y, X, frozen_context):
    m = reuse.retriever
    base = insert_clean.with_inserted(m, feedback["X"], y, feedback["bias"], feedback["glocal"]).base
    # insert_clean was written for AllCaseFix. Preserve AC-Audit's own distance and normalisation.
    model = audit_ablate.AuditFix(m.spec, base).eval()
    vote = audit_ablate.predict(model, X).astype(np.float64)
    if reuse.choice == "base":
        return vote
    ctx = insert_clean.extend_context(frozen_context, model, X)
    # Input scaling, classifier/regressor and calibration coefficients stay frozen.
    # The half-count smoothing uses the actual size of the extended memory.
    fitted = dict(reuse.fitted, n_train=model.case_count())
    return oof_adaptation.predict(fitted, ctx, dict(ctx["test"], p0_all=vote))[reuse.choice]


@torch.no_grad()
def predict(reuse, feedback, verified, X):
    """Apply a batch of already verified solutions, then predict an unseen batch."""
    if len(verified) != len(feedback["p"]) or len(X) < 1:
        raise ValueError("Expected exactly one verified solution per feedback query")
    ctx = reuse._neighbours(X)
    cls = ctx["task_type"] == "classification"
    p = reuse.predict(X)
    pseudo = _append_vote(reuse, feedback, torch.as_tensor(feedback["guessed"]), X, ctx)
    true = _append_vote(reuse, feedback, verified, X, ctx)
    out = dict(frozen=p, pseudo=pseudo, verified=true, delta=_project(p + (true - pseudo), cls))
    # The two limited-budget arms only receive the solutions at their requested indices.
    for name in ("posterior", "random", "active"):
        ids = np.arange(len(verified)) if name == "posterior" else feedback[name]
        local = {k: feedback[k][ids] for k in ("indices", "weights", "p")}
        out[name] = posterior(p, ctx["test"], local, verified[ids].numpy(), len(ctx["case_z"]), cls)
    for val in out.values():
        if val.shape != p.shape or not np.isfinite(val).all():
            raise ValueError("Invalid prediction")
        if cls and (val.min() < 0 or not np.allclose(val.sum(1), 1., atol=1e-5)):
            raise ValueError("Expected class probabilities")
    return out
