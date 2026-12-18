"""Sequential aggregate NN-CDH on frozen, shared-input AC-Audit neighborhoods.

Training uses out-of-fold retrieval. Neither a case ID nor the query itself
is an adapter feature. A supervised example is a whole neighborhood.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
import torch.nn.functional as F

from model.nn_cdh import ClassificationNNCDHAdapter, NNCDHAdapter
from model.t1.adapter_regularization import add_hidden_dropout
from model.t1.sota_gap import score_rows


SETTINGS = dict(hidden=[64, 32], dropout=.2, lr=.001, epochs=120, patience=25,
                batch_min=64, batches_max=48, members=3, restart_stride=1009,
                alphas=[.25, .5, 1.], interaction_clip=6., score_scale=4.)
ARMS = ("base", "aggregate", "interaction", "neural")


def check_training(ctx, fold):
    """Reject in-fold training pairs, including zero-weight placeholders."""
    train = ctx["train"]
    ids, cases = train["indices"], ctx["case_targets"]
    if (fold.shape != (len(cases),) or not np.array_equal(np.unique(fold), np.arange(3))
            or ids.shape[0] != len(cases) or ids.min() < 0 or ids.max() >= len(cases)
            or np.any(fold[ids] == fold[:, None])):
        raise ValueError("Expected three-fold out-of-fold training neighbors")
    np.testing.assert_array_equal(train["query_z"], ctx["case_z"])
    y = cases.argmax(1) if ctx["task_type"] == "classification" else cases.reshape(-1)
    np.testing.assert_array_equal(train["target"].reshape(-1), y)


def features(ctx, part):
    """Compute differences and local label associations in bounded chunks.

    The strict adapter receives only (x - weighted_center, top_k_vote).
    The extension also sees feature spread, association of each feature
    difference with local solution changes, support, and the all-case vote.
    No argument from the query's target is read here.
    """
    q, ids, w = part["query_z"], part["indices"], part["weights"]
    x, y = ctx["case_z"], ctx["case_targets"]
    local, full = part["p0"], part["p0_all"]
    if (ids.min() < 0 or ids.max() >= len(x) or ids.shape != w.shape
            or np.any(w < 0) or local.shape != full.shape
            or local.shape != (len(q), y.shape[1])):
        raise ValueError("Invalid neighborhood")
    np.testing.assert_allclose(w.sum(1), 1., atol=1e-7)
    dz, spread, alignment = (np.empty_like(q) for _ in range(3))
    cls = ctx["task_type"] == "classification"
    for start in range(0, len(q), 256):
        sl = slice(start, start + 256)
        ws, target = w[sl], y[ids[sl]]
        vote = np.einsum("nk,nkc->nc", ws, target)
        np.testing.assert_allclose(vote, local[sl], atol=1e-7)
        dx = q[sl, None] - x[ids[sl]]
        dz[sl] = np.einsum("nk,nkd->nd", ws, dx)
        centered = dx - dz[sl, None]
        spread[sl] = np.sqrt(np.einsum("nk,nkd->nd", ws, centered**2))
        # Covariance with class support for the all-case leading class,
        # or with the scalar solution. Both use only retrieved case labels.
        if cls:
            signal = target.argmax(2) == full[sl].argmax(1)[:, None]
        else:
            signal = target[..., 0]
        alignment[sl] = np.einsum("nk,nkd->nd", ws*signal, centered)
    extra = np.column_stack((dz, spread, alignment, local, part["mass"], (w*w).sum(1)))
    if any(not np.isfinite(a).all() for a in (extra, full)):
        raise ValueError("Nonfinite NN-CDH features")
    return dict(aggregate=(torch.as_tensor(dz, dtype=torch.float32),
                           torch.as_tensor(local, dtype=torch.float32)),
                interaction=(torch.as_tensor(extra, dtype=torch.float32),
                             torch.as_tensor(full, dtype=torch.float32)))


def _model(cls, width, classes):
    dims = tuple(SETTINGS["hidden"])
    adapter = (ClassificationNNCDHAdapter(width, classes, hidden_dims=dims) if cls
               else NNCDHAdapter(width, hidden_dims=dims))
    add_hidden_dropout(adapter, SETTINGS["dropout"])
    # Only the aggregate path is trainable. Omit the unused pair module.
    return adapter if cls else adapter.adapt_net_final


def _residual(model, cls, x, vote):
    if cls:
        return model(x, vote)[0]
    return model(torch.cat((x, vote), 1))


def _loss(model, cls, x, vote, y, scale):
    delta = _residual(model, cls, x, vote)
    if cls:
        target = F.one_hot(y, vote.shape[1]).float()
        return F.mse_loss(delta, target-vote) + F.cross_entropy(scale*(vote+delta), y)
    return F.mse_loss(delta, y.reshape_as(vote)-vote)


def _normalize(x, stats):
    if stats is None:
        return x
    mean, sd = stats
    limit = SETTINGS["interaction_clip"]
    return ((x-mean)/sd).clamp(-limit, limit)


def _fit_one(cls, train, val, seed, scale):
    torch.manual_seed(seed)
    x, p, y = train
    model = _model(cls, x.shape[1], p.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=SETTINGS["lr"])
    generator = torch.Generator().manual_seed(seed)
    batch = max(SETTINGS["batch_min"], int(np.ceil(len(y)/SETTINGS["batches_max"])))
    history, best, best_loss = [], None, float("inf")
    for epoch in range(1, SETTINGS["epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(y), generator=generator).split(batch):
            optimizer.zero_grad(set_to_none=True)
            loss = _loss(model, cls, x[idx], p[idx], y[idx], scale)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = float(_loss(model, cls, *val, scale))
        if not np.isfinite(value):
            raise ValueError("Nonfinite validation loss")
        history.append(value)
        if value < best_loss - 1e-9:
            best_loss = value
            best = dict(weights=deepcopy(model.state_dict()), best_epoch=epoch)
        elif epoch - best["best_epoch"] >= SETTINGS["patience"]:
            break
    return dict(**best, seed=seed, batch=batch, history=history)


def fit(ctx, fold, val, seed):
    """Only training labels enter gradients. Validation selects checkpoints."""
    check_training(ctx, fold)
    cls = ctx["task_type"] == "classification"
    tr, va = features(ctx, ctx["train"]), features(ctx, val)
    return fit_features(cls, tr, va, ctx["train"]["target"], val["target"], seed)


def fit_features(cls, tr, va, train_target, val_target, seed):
    """Run the same schedule on real neighborhoods and query-only controls."""
    y, yv = [torch.as_tensor(y.reshape(-1), dtype=torch.long if cls else torch.float32)
             for y in (train_target, val_target)]
    fitted = {}
    for name, (x, p) in tr.items():
        extra = name == "interaction"
        stats = (x.mean(0), x.std(0, unbiased=False).clamp_min(.05)) if extra else None
        scale = SETTINGS["score_scale"] if cls and extra else 1.
        train = (_normalize(x, stats), p, y)
        valid = (_normalize(va[name][0], stats), va[name][1], yv)
        reps = SETTINGS["members"] if extra else 1
        members = [_fit_one(cls, train, valid, seed+j*SETTINGS["restart_stride"], scale)
                   for j in range(reps)]
        # Protect the extended regression arm from extrapolating further
        # than its most extreme observed OOF training correction.
        bound = float((y-p[:, 0]).abs().max()) if extra and not cls else None
        fitted[name] = dict(members=members, stats=stats, scale=scale, bound=bound)
    return fitted


@torch.no_grad()
def predict(fitted, ctx, part):
    """Fixed arms before shrinkage, on the source training scale."""
    cls = ctx["task_type"] == "classification"
    outputs = {"base": part["p0_all"]}
    for name, (x, p) in features(ctx, part).items():
        state = fitted[name]
        x = _normalize(x, state["stats"])
        model = _model(cls, x.shape[1], p.shape[1]).eval()
        predictions = []
        for member in state["members"]:
            model.load_state_dict(member["weights"])
            delta = _residual(model, cls, x, p)
            if state["bound"] is not None:
                delta = delta.clamp(-state["bound"], state["bound"])
            score = p + delta
            predictions.append((state["scale"] * score).softmax(1) if cls else score)
        outputs[name] = torch.stack(predictions).double().mean(0).numpy()
        if not np.isfinite(outputs[name]).all():
            raise ValueError("Nonfinite predictions")
    return outputs


def blend(preds, choice):
    alpha = choice["alpha"]
    if not alpha:
        return preds["base"]
    return (1.-alpha)*preds["base"] + alpha*preds[choice["arm"]]


def select(preds, y_val, kind):
    """Error, then loss. The unchanged all-case prediction wins exact ties."""
    rows = []
    for name in ARMS[:-1]:
        for alpha in ([0.] if name == "base" else SETTINGS["alphas"]):
            choice = dict(arm=name, alpha=alpha)
            rows.append(dict(**choice, **score_rows(blend(preds, choice), y_val, kind)))
    return dict(options=rows, winner=min(rows, key=lambda r: (r["err"], r["loss"])))
