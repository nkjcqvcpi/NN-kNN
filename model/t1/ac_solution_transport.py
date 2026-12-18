"""Learn bounded edits of frozen AC votes from cross-fitted neighborhoods.

For anchor a and retrieved solutions y_i the only possible edit is
    sum_i rho_i * b * tanh(s_i) * (y_i - a).
rho is the normalized square root of the retrieved weights. Each scalar
score is shared by all solution coordinates. Two heads share a case scorer
and use the recorded full and top-K votes as their respective anchors.
The top-K head still observes the full-vote contrasts. Neither head can
generate an answer if the retrieved solutions and votes coincide.

For the mismatched retrieval control use
    moved = tools.t1_ac_cdh_probe.replace(test, donor, rows)
    predict(state, ctx, moved)
This keeps queries fixed and moves indices, weights, mass and both votes
together. The donor and recipient must refer to the same training cases.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch import nn

from model.t1 import ac_neural_cdh as cdh, sota_gap as sg


SETTINGS = dict(version=1, folds=3, hidden=24, dropout=.12, bound=1.5, power=.5,
                lr=.003, decay=.001, epochs=60, patience=12, min_batch=96,
                max_batches=24, clip=6., scale_floor=.03, loss="brier_or_mse")
HEADS = ("transport", "transport_top")


def _features(ctx, part):
    """Case tokens, pooled statistics, transport weights, edits and anchors.

    Subtract solutions in double precision before forming any neural input.
    Class labels enter the scorer only through distances to votes. For a
    one-hot case this distinguishes support without revealing class IDs.
    """
    x, y = ctx["case_z"], np.asarray(ctx["case_targets"], dtype=np.float64)
    q, ids, w = part["query_z"], part["indices"], np.asarray(part["weights"], dtype=float)
    mass = np.asarray(part["mass"]).reshape(-1)
    full, top = np.asarray(part["p0_all"], dtype=float), np.asarray(part["p0"], dtype=float)
    n, d = q.shape
    if (not n or x.shape[1] != d or y.ndim != 2 or len(y) != len(x)
            or w.ndim != 2 or len(w) != n or w.shape != ids.shape
            or not np.issubdtype(ids.dtype, np.integer) or ids.min() < 0 or ids.max() >= len(x)
            or full.shape != top.shape or top.shape != (n, y.shape[1])):
        raise ValueError("Misaligned queries, cases or votes")
    if (mass.shape != (n,) or not np.all((mass > 0) & (mass <= 1.00001))
            or (w < 0).any() or not np.allclose(w.sum(1), 1., rtol=1.e-6)):
        raise ValueError("Invalid weights or mass")
    cls = ctx["task_type"] == "classification"
    if cls:
        if y.shape[1] < 2 or np.any(full < 0) or not np.allclose(full.sum(1), 1., atol=1.e-5):
            raise ValueError("Expected class probabilities")
        full = full / full.sum(1, keepdims=True)
    elif ctx["task_type"] != "regression" or y.shape[1] != 1:
        raise ValueError("Expected classification or scalar regression")
    labels = y[ids]
    if not np.allclose((labels * w[..., None]).sum(1), top, rtol=1.e-6, atol=1.e-7):
        raise ValueError("Stored top vote disagrees with retrieved solutions")
    anchors = np.stack((full, top), axis=1)
    edits = labels[:, :, None] - anchors[:, None]
    rho = w ** SETTINGS["power"]
    rho /= rho.sum(1, keepdims=True)

    # A centered label contrast distinguishes the high and low sides of a
    # regression neighborhood or the supported and rare classes in a vote.
    distance = np.linalg.norm(edits, axis=-1)
    contrast = -.5 * distance[:, :, 1] ** 2 if cls else edits[:, :, 1, 0]
    contrast = contrast - (contrast * rho).sum(1, keepdims=True)
    spread = np.sqrt((rho * contrast**2).sum(1, keepdims=True))
    signal = contrast / np.maximum(spread, SETTINGS["scale_floor"])
    tokens = np.empty((*ids.shape, 3*d + 6), dtype=np.float32)
    pooled = np.empty((n, 3*d + 3), dtype=np.float32)
    for start in range(0, n, 256):
        s = slice(start, start + 256)
        diff = np.subtract(q[s, None], x[ids[s]], dtype=np.float64)
        p = rho[s, :, None]
        mean = (p * diff).sum(1, keepdims=True)
        centered = diff - mean
        alignment = (p * centered * signal[s, :, None]).sum(1)
        rms = np.sqrt((p * centered**2).sum(1))
        pooled[s] = np.column_stack((mean[:, 0], rms, alignment, spread[s],
                                     mass[s], (w[s]**2).sum(1)))
        scalars = np.stack((w[s], np.log(w[s].clip(min=1.e-8)), signal[s],
                            np.linalg.norm(diff, axis=2)), axis=2)
        tokens[s] = np.concatenate((diff, centered * mean, signal[s, :, None] * mean,
                                    distance[s], scalars), axis=2)
    arrays = (tokens, pooled, rho.astype(np.float32), edits.astype(np.float32), anchors)
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("Nonfinite transport inputs")
    return tuple(torch.from_numpy(a) for a in arrays)


def _stats(train):
    # Zero-weight placeholders must not affect scaling or the learned edits.
    tokens, pooled, rho, *_ = train
    return [(x.mean(0), x.std(0, unbiased=False).clamp_min(SETTINGS["scale_floor"]))
            for x in (tokens[rho > 0], pooled)]


def _normalize(batch, stats):
    clip = SETTINGS["clip"]
    norm = [((x - mean) / sd).clamp_(-clip, clip) for x, (mean, sd) in zip(batch, stats)]
    return (*norm, *batch[2:])


class _Scorer(nn.Module):
    def __init__(self, stats):
        super().__init__()
        h = SETTINGS["hidden"]
        self.case = nn.Linear(stats[0][0].numel(), h)
        self.neighborhood = nn.Linear(stats[1][0].numel(), h, bias=False)
        self.head = nn.Sequential(nn.SiLU(), nn.Dropout(SETTINGS["dropout"]), nn.Linear(h, 2))
        # Epoch zero is the unmodified retrieval for both branches.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, tokens, pooled, rho, edits, anchors):
        hidden = self.case(tokens) + self.neighborhood(pooled)[:, None]
        signed = SETTINGS["bound"] * self.head(hidden).tanh() * rho[..., None]
        result = anchors + (signed[..., None] * edits).sum(1)
        if anchors.shape[2] > 1:
            result = result.clamp_min(0.)
            result = result / result.sum(2, keepdim=True)
        return result


def _targets(part, anchors):
    y = np.asarray(part["target"]).reshape(-1)
    if len(y) != len(anchors) or not np.isfinite(y).all():
        raise ValueError("Invalid targets")
    c = anchors.shape[2]
    if c > 1:
        if not np.all((y == y.astype(int)) & (y >= 0) & (y < c)):
            raise ValueError("Invalid class indices")
        y = np.eye(c)[y.astype(int)]
    return torch.as_tensor(y.reshape(len(y), 1, c), dtype=torch.float64)


def _loss(pred, target):
    return (pred - target).square().sum(2).mean(0)


def fit(ctx, val, seed):
    """Use the original split seed. Only OOF training labels enter gradients."""
    if "val" in ctx or "test" in ctx:
        raise ValueError("Pass validation separately and withhold test")
    train = ctx["train"]
    fold = sg.folds(train["target"], ctx["task_type"], seed, SETTINGS["folds"])
    cdh.check_training(ctx, fold)
    data = _features(ctx, train)
    stats = _stats(data)
    tr = _normalize(data, stats)
    del data
    va = _normalize(_features(ctx, val), stats)
    y, v = _targets(train, tr[-1]), _targets(val, va[-1])
    batch = max(SETTINGS["min_batch"], int(np.ceil(len(y) / SETTINGS["max_batches"])))
    heads = {name: dict(history=[]) for name in HEADS}
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        model = _Scorer(stats)
        optimizer = torch.optim.AdamW(model.parameters(), lr=SETTINGS["lr"],
                                      weight_decay=SETTINGS["decay"])
        for epoch in range(SETTINGS["epochs"] + 1):
            if epoch:
                model.train()
                for rows in torch.randperm(len(y)).split(batch):
                    optimizer.zero_grad(set_to_none=True)
                    loss = _loss(model(*(a[rows] for a in tr)), y[rows]).mean()
                    loss.backward()
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                values = _loss(model(*va), v).tolist()
            for name, value in zip(HEADS, values):
                if not np.isfinite(value):
                    raise ValueError("Nonfinite validation loss")
                h = heads[name]
                h["history"].append(value)
                if not epoch or value < h["history"][h["best_epoch"]] - 1.e-10:
                    h.update(best_epoch=epoch, weights=deepcopy(model.state_dict()))
            if epoch - max(h["best_epoch"] for h in heads.values()) >= SETTINGS["patience"]:
                break
    return dict(task_type=ctx["task_type"], stats=stats, heads=heads, seed=int(seed))


@torch.no_grad()
def predict(state, ctx, part):
    """Replay fixed heads without reading any query targets."""
    if state["task_type"] != ctx["task_type"]:
        raise ValueError("Task type differs from training")
    batch = _normalize(_features(ctx, part), state["stats"])
    with torch.random.fork_rng(devices=[]):
        model = _Scorer(state["stats"]).eval()
    outputs = {}
    for j, name in enumerate(HEADS):
        model.load_state_dict(state["heads"][name]["weights"])
        pred = model(*batch)[:, j].contiguous().numpy()
        if not np.isfinite(pred).all():
            raise ValueError("Nonfinite prediction")
        outputs[name] = pred
    return outputs
