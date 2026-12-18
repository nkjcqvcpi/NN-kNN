"""An independent adapter learned from out-of-fold case differences, with no query-only output."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

SETTINGS = dict(width=64, rank=2, max_steps=220, patience=40, lr=.004, decay=.01,
                strata=64, edges=8, batch=2048, clip=6., aggregate=.5, scale_floor=.01,
                mix_cap=.5, mix_ridge=.10)


class PairEncoder(nn.Module):
    """Output coordinates for each solution channel, including a skew-symmetric interaction."""

    def __init__(self, d, c, rank):
        super().__init__()
        width = SETTINGS["width"]
        self.shape = (c, 1 + 2 * rank)
        self.layers = nn.Sequential(nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, c * (1 + rank * 2)))

    def forward(self, x):
        return self.layers(x.clamp(-SETTINGS["clip"], SETTINGS["clip"])).reshape(len(x), *self.shape)


def difference(q, i):
    """Linear in the anchor coordinates, so averaging anchors first is exact."""
    result = q[..., 0] - i[..., 0]
    if q.shape[-1] > 1:
        qu, qv = q[..., 1:].chunk(2, -1)
        iu, iv = i[..., 1:].chunk(2, -1)
        result = result + (qu * iv - qv * iu).sum(-1)
    return result


def sample_graph(weights, gen):
    """Systematic sampling covers the entire attention range, without a top-k cutoff."""
    if (weights.ndim != 2 or not torch.isfinite(weights).all() or (weights < 0).any()
            or (weights.sum(1) <= 0).any()):
        raise ValueError("Invalid attention distribution")
    k = SETTINGS["strata"]
    cdf = weights.cumsum(1, dtype=torch.float64)
    cut = (torch.arange(k, dtype=torch.float64) + torch.rand(len(weights), 1, generator=gen,
                                                             dtype=torch.float64)) / k
    return torch.searchsorted(cdf, cut * cdf[:, -1:], right=True).clamp_max(weights.shape[1] - 1)


def projected(p, cls):
    if not cls:
        return p
    p = p.clamp_min(0.)
    s = p.sum(-1, keepdim=True)
    return torch.where(s > 0, p / s.clamp_min(1e-12), torch.full_like(p, 1. / p.shape[1]))


def aggregate(q, nodes, weights, vote, cls):
    center = (weights @ nodes.flatten(1)).view_as(q)
    return projected(vote + difference(q, center), cls)


def fit(x, y, ids, fold, xv, yv, iv, pv, cls, rank, seed):
    if ids.shape != (len(x), SETTINGS["strata"]) or (ids < 0).any() or (ids >= len(x)).any():
        raise ValueError("Invalid OOF case IDs")
    if (fold[ids] == fold[:, None]).any() or len(fold.unique()) != 3:
        raise ValueError("Expected out-of-fold retrieval")
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 1)
    net = PairEncoder(x.shape[1], y.shape[1], rank)
    opt = torch.optim.AdamW(net.parameters(), lr=SETTINGS["lr"], weight_decay=SETTINGS["decay"])
    n, k = ids.shape
    best, epoch, state = np.inf, 0, None
    history = []
    for step in range(1, SETTINGS["max_steps"] + 1):
        batch = min(n, SETTINGS["batch"])
        q = torch.randperm(n, generator=gen)[:batch]
        col = torch.randint(k, (batch, SETTINGS["edges"]), generator=gen)
        i = ids[q[:, None], col]
        nodes = net(x)
        residual = difference(nodes[q, None], nodes[i]) - (y[q, None] - y[i])
        loss = residual.square().mean() + SETTINGS["aggregate"] * residual.mean(1).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step % 5 == 0:
            # Checkpoint on a fixed validation graph. Final validation and test use exact weights.
            with torch.no_grad():
                delta = difference(net(xv), net(x)[iv].mean(1))
                risk = float((projected(pv + delta, cls) - yv).square().mean())
            history.append([step, float(loss.detach()), risk])
            if risk < best:
                best, epoch, state = risk, step, copy.deepcopy(net.state_dict())
            if step - epoch >= SETTINGS["patience"]:
                break
    if state is None:
        raise ValueError("No finite checkpoint")
    return dict(weights=state, rank=rank, epoch=epoch, history=history)


def restore(state, d, c):
    net = PairEncoder(d, c, state["rank"])
    net.load_state_dict(state["weights"])
    return net.eval()


def mixing(start, proposal, target):
    """Regularized validation Brier or MSE line search, keeping at least half of start."""
    s, z, t = (np.asarray(v, dtype=np.float64) for v in (start, proposal, target))
    r, d = t - s, z - s
    ridge = SETTINGS["mix_ridge"] * np.sum(r * r)
    return float(np.clip(np.sum(r * d) / max(1.e-12, np.sum(d * d) + ridge), 0., SETTINGS["mix_cap"]))
