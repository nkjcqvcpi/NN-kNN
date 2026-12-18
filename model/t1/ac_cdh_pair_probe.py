"""Historical per-case networks on standardized, cross-fitted AC-Audit cases."""
from __future__ import annotations

from types import SimpleNamespace
import math

import numpy as np
import torch
import torch.nn.functional as F

from model.t1 import reuse_variants as rv

SETTINGS = dict(version=1, hidden_dims=[64, 32], classification_dropout=.2,
                lr=.001, weight_decay=0., epochs=120, patience=25, batch_min=64,
                max_batches=48, loss="pair_mse_plus_query_ce_or_mse", scale=1.,
                reference_seed=2517, random_k=10)


def random_references(fold, parts, seed):
    """Draw uniform training references independent of similarity, outside a query's fold."""
    rng = np.random.default_rng(seed + SETTINGS["reference_seed"])
    k = SETTINGS["random_k"]
    result = []
    for j, part in enumerate(parts):
        q = part["query_z"]
        ids = np.empty((len(q), k), dtype=int)
        groups = fold if j == 0 else np.full(len(q), -1)
        for group in np.unique(groups):
            pool = np.flatnonzero(fold != group)
            for i in np.flatnonzero(groups == group):
                ids[i] = rng.choice(pool, k, replace=False)
        result.append(dict(query_z=q, indices=ids, weights=np.full(ids.shape, 1./k)))
    return result


def network(cls, features, classes, seed):
    torch.manual_seed(seed)
    hidden = tuple(SETTINGS["hidden_dims"])
    if cls:
        return rv.PerCaseClassificationAdapter(features, classes, hidden, SETTINGS["classification_dropout"])
    return rv.PerCaseRegressionAdapter(features, hidden)


def tensors(ctx, part):
    f = lambda a: torch.as_tensor(a, dtype=torch.float32)
    return (f(part["query_z"]), f(ctx["case_z"]), f(ctx["case_targets"]),
            torch.as_tensor(part["indices"], dtype=torch.long), f(part["weights"]))


def forward(net, cls, stream, rows):
    q, x, y, ix, w = stream
    query, ids, p = q[rows], ix[rows], w[rows]
    cases, labels = x[ids], y[ids]
    if cls:
        delta = net.pair_residuals(query, cases)
        _, score = net.combine(delta, p, labels)
    else:
        delta = net.pair_deltas(query, cases)
        score = (p[..., None]*(labels + delta)).sum(1)
    return score, delta, labels, p


def fit(ctx, train, val, train_target, val_target, seed):
    cls = ctx["task_type"] == "classification"
    net = network(cls, ctx["case_z"].shape[1], ctx["case_targets"].shape[1], seed)
    tr, va = tensors(ctx, train), tensors(ctx, val)
    y, v = [torch.as_tensor(a.reshape(-1), dtype=torch.long if cls else torch.float32)
            for a in (train_target, val_target)]

    def loss(part, rows, target):
        pred, delta, labels, w = forward(net, cls, part, rows)
        reference = F.one_hot(target, labels.shape[2]).float() if cls else target[:, None]
        diff = rv._masked_pair_mse(delta, reference[:, None] - labels, w)
        objective = F.cross_entropy(SETTINGS["scale"]*pred, target) if cls else F.mse_loss(pred, reference)
        return dict(loss=diff+objective, l_diff=diff, l_cls=objective)

    bs = max(SETTINGS["batch_min"], math.ceil(len(y) / SETTINGS["max_batches"]))
    cfg = SimpleNamespace(**SETTINGS, seed=seed, batch_size=bs)
    log = rv._fit(net, cfg, len(y), lambda b: loss(tr, b, y[b]),
                  lambda: loss(va, slice(None), v), torch.device("cpu"))
    return net, log


@torch.no_grad()
def predict(net, ctx, part):
    cls = ctx["task_type"] == "classification"
    st = tensors(ctx, part)
    preds = []
    net.eval()
    for start in range(0, len(st[0]), 256):
        score = forward(net, cls, st, slice(start, start+256))[0]
        preds.append((SETTINGS["scale"]*score).softmax(1) if cls else score)
    return torch.cat(preds).double().numpy()
