"""The IJCAI-25 NN-kNN network ("P25") with one switch per difference to the current all-case core ``ac``
(family ``nnknn_p25``, study p25_gap_20261215_r760).

Exploratory, our choice, not a PI decision (configs/t1/p25_gap_20261215/DECLARATION.md). Opt-in: only
``tools/t1_p25_gap.py`` imports this module; no existing family, tool or Table 1 code path changes. The shared core
files (model/nnknn_model.py, model/common/core.py) and ``model/t1/allcase_fix.py`` are imported, never edited.

Classification only: the authors' notebook (upstream commit fd957e9, ``nnknn.ipynb``) has no NN-kNN regression
read-out (its ``RegressionNet`` is a plain MLP), and every task of the study is a classification task.

Common to both ends (P25 and ac are the same here):
  * per-feature squared differences weighted by glocal weights ``W = lrelu(G) @ lrelu(F)`` (slope 0.001; ``S``
    patterns ``F`` [S, D] start at ones when S = 1, else U[0, 1] (``torch.rand`` is drawn in both cases, as in the
    notebook and ``GlocalFeatureWeight``); the per-case mixing ``G`` [N, S] starts at 1/S);
  * distance ``d = sqrt(relu(sum_j W_nj (q_j - c_nj)^2))`` (``allcase_fix.weighted_distance``, elementwise);
  * score ``z = b - d`` with a learned per-case bias ``b`` starting at a common value ``B``;
  * Adam with weight decay 1e-5, per-case parameters (b, G, case weights) and patterns F in two groups at the same
    learning rate, gradient clipping at total norm 0.5; prediction = argmax of the class sums.

The switches (``P25_END`` and ``AC_END`` give the two ends of each):
  * ``act``: ``sigmoid`` = the notebook's scaled sigmoid ``a_n = sigmoid(8 / A * z_n - 4)`` per case, no
    normalisation across cases, ``A`` = the initial bias value B (fixed, the notebook's global ``case_default_bias``);
    ``softmax`` = ac's ``a = softmax(z / tau)`` over the eligible cases (post-mask renormalisation as
    ``AllCaseFix.retrieve``);
  * ``case_weight``: ``on`` = a learned per-case weight (init 1) multiplies ``a_n``; ``off`` = no such parameter;
  * ``loss``: ``ce_sums`` = ``CrossEntropyLoss`` on the raw class sums ``s_c = sum_n a_n cw_n [y_n = c]`` as logits;
    ``mass_nll`` = ac's floored class-mass NLL (``classification_class_mass_loss`` of ``s / sum(s)``);
  * ``loo``: ``off`` = a training query sees its own case; ``on`` = its own case is excluded by case id;
  * ``scale``: ``raw`` = the inputs as given; ``standard`` = StandardScaler fitted on the case-base rows (applied
    by the data layer of tools/t1_p25_gap.py, recorded in the spec);
  * ``bias_init``: ``knn_raw`` = B = mean over cases of the UNWEIGHTED distance to the k-th nearest non-self case
    (the notebook's ``find_default_bias_knn`` with every case sampled, k a grid value), in the coordinates the model
    sees; ``ac`` = ac's rule (``allcase_fix.knn_mean_bias`` / ``core.kth_neighbor_learned_distance``): the mean
    5th-nearest non-self LEARNED distance under the initial weights W. Either value is also ``A`` (sigmoid slope).
"""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.nnknn_model import classification_class_mass_loss, normalize_cases
from model.t1.allcase_fix import weighted_distance

FAMILY = "nnknn_p25"
SWITCHES = {
    "act": ("sigmoid", "softmax"),
    "case_weight": ("on", "off"),
    "loss": ("ce_sums", "mass_nll"),
    "loo": ("off", "on"),
    "scale": ("raw", "standard"),
    "bias_init": ("knn_raw", "ac"),
}
P25_END = {k: v[0] for k, v in SWITCHES.items()}
AC_END = {k: v[1] for k, v in SWITCHES.items()}
LEAKY_SLOPE = 0.001  # GlocalFeatureWeight, notebook and maintained model
AC_BIAS_K = 5  # CoreConfig.bias_init_k of every ac candidate
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 0.5
LOSS_TOL = 1e-9  # ac's improvement tolerance on the validation loss
MIN_SLOPE_REF = 1e-8


def check_spec(spec: dict) -> dict:
    """The six switches, each at one of its two ends."""
    if set(spec) != set(SWITCHES):
        raise ValueError(f"spec must name exactly the switches {sorted(SWITCHES)}, got {sorted(spec)}")
    for k, v in spec.items():
        if v not in SWITCHES[k]:
            raise ValueError(f"switch {k} must be one of {SWITCHES[k]}, got {v!r}")
    return dict(spec)


# ----------------------------------------------------------------------------- bias initialisers


@torch.no_grad()
def knn_raw_bias(cases: torch.Tensor, k: int) -> float:
    """The notebook's ``find_default_bias_knn`` with every case in the comparison set: mean over cases of the
    Euclidean (unweighted) distance to the k-th nearest other case (``torch.cdist``, self masked by index)."""
    if k < 1:
        raise ValueError("k must be positive")
    X = cases.reshape(cases.shape[0], -1).float()
    D = torch.cdist(X, X)
    D.fill_diagonal_(float("inf"))
    kk = min(k, X.shape[0] - 1)
    r = torch.topk(D, kk, dim=1, largest=False).values[:, -1]
    r = r[torch.isfinite(r)]
    return float(r.mean().item()) if r.numel() else 0.0


@torch.no_grad()
def ac_bias(cases: torch.Tensor, W: torch.Tensor, k: int = AC_BIAS_K, rows: int = 256) -> float:
    """ac's knn_mean warm start: mean k-th nearest non-self learned distance under the weights ``W`` [N, D]
    (identity, not equality of inputs, defines the self pair)."""
    n = cases.shape[0]
    D = torch.cat([weighted_distance(part, cases, W) for part in cases.split(rows)])
    D.fill_diagonal_(float("inf"))
    kk = min(k, n - 1)
    r = torch.topk(D, kk, dim=1, largest=False).values[:, -1]
    r = r[torch.isfinite(r)]
    return float(r.mean().item()) if r.numel() else 0.0


# ----------------------------------------------------------------------------- the network


class P25Net(nn.Module):
    """One case per training row (in order). ``spec`` = the six switches; ``S``, ``k`` (knn_raw only), ``tau``
    (softmax only), ``seed`` = construction RNG (``torch.manual_seed(seed)`` then ``torch.rand(S, D)`` for F, as
    ``core.build_model`` with a raw representation)."""

    def __init__(self, cases: torch.Tensor, y: torch.Tensor, num_classes: int, spec: dict, *, S: int, k: int = 5,
                 tau: float = 1.0, seed: int = 0) -> None:
        super().__init__()
        self.spec = check_spec(spec)
        torch.manual_seed(int(seed))
        np.random.seed(int(seed))
        cases = cases.float()
        n, d = cases.shape
        self.S, self.k, self.tau, self.num_classes = int(S), int(k), float(tau), int(num_classes)
        f0 = torch.rand((self.S, d))
        if self.S == 1:
            f0 = torch.ones((self.S, d))
        self.feature_weights = nn.Parameter(f0.to(cases.device))  # F [S, D], the "glocal" group
        self.glocal_weights = nn.Parameter(torch.softmax(torch.ones(n, self.S, device=cases.device), dim=-1))  # G
        self.biases = nn.Parameter(torch.zeros(n, device=cases.device))
        self.case_weights = nn.Parameter(torch.ones(n, device=cases.device)) if self.spec["case_weight"] == "on" else None
        self.register_buffer("cases", cases)
        self.register_buffer("labels", F.one_hot(y.long().view(-1), self.num_classes).float().to(cases.device))
        self.register_buffer("case_ids", torch.arange(n, device=cases.device))
        if self.spec["bias_init"] == "knn_raw":
            init = knn_raw_bias(cases, self.k)
        else:
            init = ac_bias(cases, self.weights())
        with torch.no_grad():
            self.biases.fill_(float(init))
        self.bias_init_value = float(init)
        self.register_buffer("slope_ref", torch.tensor(max(float(init), MIN_SLOPE_REF)))

    # -- pieces

    def weights(self) -> torch.Tensor:
        """[N, D] ``lrelu(G) @ lrelu(F)`` (GlocalFeatureWeight.forward, same operations in the same order)."""
        pos_f = F.leaky_relu(self.feature_weights, negative_slope=LEAKY_SLOPE)
        pos_g = F.leaky_relu(self.glocal_weights, negative_slope=LEAKY_SLOPE)
        return torch.matmul(pos_g, pos_f)

    def case_parameters(self) -> list:
        return [p for p in (self.biases, self.glocal_weights, self.case_weights) if p is not None]

    def forward_parts(self, X: torch.Tensor, query_ids: torch.Tensor | None = None) -> dict:
        """``distances`` d, ``scores`` z = b - d, ``activations`` (after the case weight), ``sums`` [B, C],
        ``excluded`` (None or [B, N])."""
        d = weighted_distance(X.float(), self.cases, self.weights())
        z = self.biases.unsqueeze(0) - d
        excluded = None
        if query_ids is not None and self.spec["loo"] == "on":
            q = torch.as_tensor(query_ids, device=d.device).view(-1)
            if q.numel() != X.shape[0]:
                raise ValueError("query_ids must have one id per query")
            excluded = q[:, None] == self.case_ids[None, :]
        if self.spec["act"] == "sigmoid":
            a = torch.sigmoid((8.0 / self.slope_ref) * z - 4.0)
            if excluded is not None:
                a = a.masked_fill(excluded, 0.0)
        else:
            zm = z if excluded is None else z.masked_fill(excluded, float("-inf"))
            a = normalize_cases(zm, normalizer="softmax", tau=self.tau, dim=1)
            if excluded is not None:  # AllCaseFix.retrieve's post-mask renormalisation
                a = a.masked_fill(excluded, 0.0)
                denom = a.sum(dim=1, keepdim=True)
                all_zero = denom <= 0
                if all_zero.any():
                    allowed = (~excluded).float()
                    a = torch.where(all_zero, allowed / allowed.sum(dim=1, keepdim=True).clamp_min(1.0), a)
                    denom = a.sum(dim=1, keepdim=True)
                a = a / denom.clamp_min(1e-12)
        if self.case_weights is not None:
            a = a * self.case_weights.unsqueeze(0)
        sums = torch.matmul(a, self.labels)
        return dict(distances=d, scores=z, activations=a, sums=sums, excluded=excluded)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Class sums [B, C] of query rows (no exclusion: queries are not cases)."""
        return self.forward_parts(X)["sums"]

    def loss(self, sums: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if self.spec["loss"] == "ce_sums":
            return F.cross_entropy(sums, y.long())
        p = sums / sums.sum(dim=1, keepdim=True).clamp_min(1e-12)  # AllCaseFix.aggregate, then the floored NLL
        return classification_class_mass_loss(p, y)


def make_optimizer(model: P25Net, lr: float) -> torch.optim.Optimizer:
    """The notebook's and ac's Adam: per-case parameters and the patterns F at one learning rate, weight decay 1e-5."""
    return torch.optim.Adam([{"params": model.case_parameters(), "lr": float(lr), "name": "case"},
                             {"params": [model.feature_weights], "lr": float(lr), "name": "glocal"}],
                            weight_decay=WEIGHT_DECAY)


# ----------------------------------------------------------------------------- selection rules


class Rule:
    """One within-run selection rule: the best epoch by ``metric`` of ``stream`` (``max`` with strict improvement,
    the notebook's accuracy rule ``epoch == 0 or best < acc``; ``min`` with improvement below ``best - 1e-9``, ac's
    loss rule), stopping when it has not improved for more than ``patience`` epochs (``bad > patience``)."""

    def __init__(self, name: str, stream: str, metric: str, mode: str, patience: int) -> None:
        if mode not in ("max", "min"):
            raise ValueError(mode)
        self.name, self.stream, self.metric, self.mode, self.patience = name, stream, metric, mode, int(patience)
        self.best = -math.inf if mode == "max" else math.inf
        self.epoch, self.bad, self.stopped, self.state = 0, 0, False, None

    def improves(self, value: float) -> bool:
        if value is None or not math.isfinite(float(value)):
            return False
        return float(value) > self.best if self.mode == "max" else float(value) < self.best - LOSS_TOL

    def update(self, epoch: int, value: float, state_fn=None) -> bool:
        """Feed one epoch; returns whether it is the new best (and keeps ``state_fn()`` then)."""
        if self.stopped:
            return False
        if self.improves(value):
            self.best, self.epoch, self.bad = float(value), int(epoch), 0
            if state_fn is not None:
                self.state = state_fn()
            return True
        self.bad += 1
        if self.bad > self.patience:
            self.stopped = True
        return False


NB_PATIENCE = 100  # the authors' recorded Zebra 10-fold run (saved notebook output: cfg patience 100)
RULES = {  # name -> (stream, metric, mode, patience); patience None = the run's patience (40: paper text and ac)
    "test_acc": ("test", "acc", "max", None),  # the paper's selection: best epoch by test-fold accuracy
    "test_acc_p100": ("test", "acc", "max", NB_PATIENCE),  # the same with the notebook run's patience
    "val_acc": ("val", "acc", "max", None),  # the same rule on a validation part (honest)
    "val_acc_p100": ("val", "acc", "max", NB_PATIENCE),
    "val_loss": ("val", "loss", "min", None),  # ac's early stopping: the arm's own loss on the validation rows
}


def rule_patience(name: str, patience: int) -> int:
    """The patience of rule ``name`` in a run whose patience is ``patience``."""
    fixed = RULES[name][3]
    return int(patience) if fixed is None else int(fixed)


def select_on_curve(values, mode: str, patience: int) -> dict:
    """The rule applied to a recorded curve ``values`` (epochs 1..n): selected epoch, its value and the epoch at
    which the rule would have stopped (None: never within the curve)."""
    r = Rule("curve", "-", "-", mode, patience)
    stop = None
    for e, v in enumerate(values, start=1):
        r.update(e, v)
        if r.stopped:
            stop = e
            break
    return dict(epoch=r.epoch, value=r.best, stop_epoch=stop)


# ----------------------------------------------------------------------------- training


@torch.no_grad()
def evaluate(model: P25Net, X: torch.Tensor, y: torch.Tensor, rows: int = 512) -> dict:
    """Accuracy and the arm's own loss (no exclusion) in eval mode."""
    was = model.training
    model.eval()
    sums = torch.cat([model(X[s:s + rows]) for s in range(0, X.shape[0], rows)]) if X.shape[0] else None
    model.train(was)
    if sums is None:
        return dict(acc=None, loss=None)
    acc = float((sums.argmax(1) == y.long()).float().mean().item())
    return dict(acc=acc, loss=float(model.loss(sums, y).item()))


def _cpu_state(model: nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train(model: P25Net, X: torch.Tensor, y: torch.Tensor, *, lr: float, batch_size: int, epochs: int, patience: int,
          seed: int, streams: dict, rules: tuple) -> dict:
    """Train on the case-base rows ``X`` (training queries are the cases themselves, ids = row index) and track
    every rule of ``rules`` (names in ``RULES``) over the evaluation ``streams`` (``{"val": (X, y), "test": (X,
    y)}``; a missing stream is not evaluated). ``patience`` applies to the rules without a fixed patience in
    ``RULES``; the ``_p100`` rules keep 100. Training runs until every rule has stopped or the epoch budget is
    spent, so each rule selects exactly what a run stopped by that rule alone would select. Returns the history, per
    rule its best epoch, value and CPU state, and the epochs run."""
    for name in rules:
        if RULES[name][0] not in streams:
            raise ValueError(f"rule {name} needs the {RULES[name][0]} stream")
    opt = make_optimizer(model, lr)
    g = torch.Generator().manual_seed(int(seed))
    trackers = {name: Rule(name, *RULES[name][:3], rule_patience(name, patience)) for name in rules}
    history, n, ep = [], X.shape[0], 0
    for ep in range(1, int(epochs) + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot, nb = 0.0, 0
        for s in range(0, n, int(batch_size)):
            b = perm[s:s + int(batch_size)].to(X.device)
            parts = model.forward_parts(X[b], query_ids=b)
            loss = model.loss(parts["sums"], y[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            opt.step()
            tot += float(loss.item())
            nb += 1
        row = {"epoch": ep, "train_loss": tot / max(nb, 1)}
        for name, (Xs, ys) in streams.items():
            m = evaluate(model, Xs, ys)
            row[f"{name}_acc"], row[f"{name}_loss"] = m["acc"], m["loss"]
        history.append(row)
        for r in trackers.values():
            r.update(ep, row[f"{r.stream}_{r.metric}"], lambda: _cpu_state(model))
        if all(r.stopped for r in trackers.values()):
            break
    return dict(history=history, epochs_run=ep,
                rules={name: dict(epoch=r.epoch, value=r.best, stopped=r.stopped, state=r.state)
                       for name, r in trackers.items()})


def load_state(model: P25Net, state: dict) -> P25Net:
    model.load_state_dict({k: v.to(model.cases.device) for k, v in state.items()})
    return model


def clone(model: P25Net) -> P25Net:
    return copy.deepcopy(model)


# ----------------------------------------------------------------------------- pattern diagnostics


@torch.no_grad()
def patterns(model: P25Net, groups: dict[str, Any] | None = None) -> dict:
    """The learned patterns ``lrelu(F)`` [S, D], each row's share per feature, the dominant pattern of each case
    (argmax of ``lrelu(G)`` row) counted per case group, and the mean per-feature share of the effective weights W
    per group (``groups``: name -> boolean mask over the cases; default one group ``all``)."""
    f_eff = F.leaky_relu(model.feature_weights, negative_slope=LEAKY_SLOPE).detach().cpu()
    g_eff = F.leaky_relu(model.glocal_weights, negative_slope=LEAKY_SLOPE).detach().cpu()
    W = model.weights().detach().cpu()
    n = W.shape[0]
    groups = {"all": np.ones(n, dtype=bool)} if groups is None else groups
    dominant = g_eff.argmax(1).numpy()
    rowsum = f_eff.clamp_min(0).sum(1, keepdim=True).clamp_min(1e-12)
    wsum = W.clamp_min(0).sum(1, keepdim=True).clamp_min(1e-12)
    w_share = (W.clamp_min(0) / wsum).numpy()
    out = dict(F_eff=f_eff.tolist(), F_share=(f_eff.clamp_min(0) / rowsum).tolist(), groups={})
    for name, mask in groups.items():
        mask = np.asarray(mask, dtype=bool)
        out["groups"][name] = dict(
            n_cases=int(mask.sum()),
            dominant_pattern_counts=[int(((dominant == s) & mask).sum()) for s in range(model.S)],
            mean_W_share=(w_share[mask].mean(0).tolist() if mask.any() else None))
    return out
