"""Per-set votes over the audited all-case core (round 9, priority 4, plan
``reports/2026-12-16-replan-after-heuzi-findings.md``; Heuzi's findings of 2026-12-15, section 8 = F8). Exploratory, our
choice, not a PI decision.

Two families, both the AC-Audit settings ``nnknn_aa_all_i`` (``audit_ablate.ALL`` with ``loo='id'``: positive normalised
patterns, softmax over every eligible case, the log-space class loss, the centred bias penalty, the audited locality
penalty on regression, ID-only leave-one-out), the same parameters and the same parameter checks:

* ``nnknn_aa_vote`` -- average after retrieval. Each weight set votes on its own.
* ``nnknn_aa_umix`` -- uniform mixture before retrieval (control): every case uses the mean pattern, one retrieval.

Opt-in: only a grid config whose ``families`` name one of these reaches this module. The families are not entries of
``audit_ablate.FAMILIES`` (that table and every recorded ``nnknn_aa_*`` unit stay as they are). The shared core files
(model/nnknn_model.py, model/common/core.py) are used, never edited.

Notation. Queries q (encoded by the shared raw or MLP encoder), cases c_n (n = 1..N, the training rows in order),
per-case biases b_n, temperature tau, the S raw patterns F_s [D] (``glocal_weightor.feature_weights``) and the
per-case mixing coefficients G [N, S] (``glocal_weights``). Positive normalised patterns
(``allcase_fix.effective_weights``, ``glocal_fix``):

    P_s = softplus(F_s) / mean_d softplus(F_s)                                      (mean one, every entry > 0)

``nnknn_aa_all_i`` mixes before retrieval with case-specific proportions, W_n = sum_s softmax(G_n)_s P_s.

``nnknn_aa_umix``: G is frozen at its initial value. ``build_model`` starts every row of G at the same constant, so
softmax(G_n) = (1/S, ..., 1/S) and W_n = (1/S) sum_s P_s for every case, for the whole fit. Everything else is
``AuditFix`` unchanged (one distance, one softmax, one prediction).

``nnknn_aa_vote``: for each set s separately

    d_s(q, n)   = sqrt(relu(sum_d P_s[d] (q_d - c_nd)^2))
    z_s(q, n)   = b_n - d_s(q, n)                                        (the case bias b is shared by all sets)
    E_s(q, n)   = [ID(q) = ID(n)]  (training queries)  or  [d_s(q, n) < 1e-8] (only if distance exclusion is asked)
    a_s(q, n)   = softmax_n over the cases not in E_s of z_s(q, n) / tau, 0 on E_s     (AuditFix.retrieve's softmax,
                  -inf fill and post-mask renormalisation, per set)

and the model's attention and prediction are the means over sets:

    a(q, n) = (1/S) sum_s a_s(q, n)
    classification: p(q) = sum_n a(q, n) onehot(y_n) = (1/S) sum_s p_s(q)  (each p_s sums to one, so p does too)
    regression:     f(q) = sum_n a(q, n) y_n         = (1/S) sum_s f_s(q)

Training loss, on the averaged prediction.

* Classification, the audited log-space form: with log a_s = log_softmax over the eligible cases of z_s / tau,

      log a(q, n) = logsumexp_s log a_s(q, n) - log S
      L_task      = mean over kept queries of  -logsumexp_{n eligible, y_n = y_q} log a(q, n)  = -log P(y_q | q)

  ``retrieve`` returns ``scores = tau * log a`` (so that softmax(scores / tau) = a exactly, as for every other family),
  and the unchanged ``AuditFix.task_loss`` / ``allcase_fix.log_space_class_loss`` evaluates the line above on them. A
  query is kept when some case of its class is eligible in at least one set (with ID-only exclusion the eligible set is
  the same in every set, so this is the ``nnknn_aa_all_i`` rule). Entries excluded in a set enter its log-attention as
  -1e30 (exp gives exactly 0) instead of -inf, so no NaN reaches the gradient; entries excluded in every set are masked
  again inside the loss.
* Regression: L_task = mean_q (f(q) - y_q)^2, the MSE of the averaged prediction (``AuditFix.task_loss`` on ``a``).
* Centred bias penalty: unchanged, lambda_b mean_n (b_n - mean b)^2.
* Audited locality penalty (regression): defined per set and averaged,
  L_loc = (1/S) sum_s mean_q sum_{k in topK(a_s)} a~_s,k relu(|y_k - y_q| - 0.1 sigma_y)^2, where a~_s is a_s
  renormalised within its own top-K (``audit_ablate.post_topk`` / ``audited_locality`` per set). The early-stopping
  criterion is MSE + lambda_loc L_loc on the validation rows, as in ``audit_ablate.validation``.
* G is unused by the vote and frozen (``requires_grad`` false), so it is not in Adam's ``case`` group
  (``core.make_optimizer`` keeps only parameters that require a gradient) and no weight decay moves it.

Bias warm start (``allcase_fix.knn_mean_bias``): computed in ``build`` with the initial mixture, which is the uniform
one (G starts uniform), i.e. the mean pattern (1/S) sum_s P_s for every family here and for ``nnknn_aa_all_i``. So
all three families start from the same parameters for the same seed and S.

S = 1: softmax over one coefficient is exactly 1, so W = P_1 for ``nnknn_aa_all_i`` and ``nnknn_aa_umix`` and the vote
has one set; the three give the same predictions and losses. They agree up to float rounding, not bit for bit:
(i) the vote sums the D squared differences as a matrix product, ``AuditFix`` as an elementwise sum; (ii) the vote's
scores are tau * log_softmax(z / tau), which the loss divides by tau again; (iii) the vote drops pattern-gradient
contributions below 1e-30 (``flush_subnormal``). ``nnknn_aa_all_i`` keeps G trainable; at
S = 1 its gradient is exactly zero, and Adam's weight decay moves G without changing softmax(G) = 1.

Memory. The squared differences (q - c)^2 [B, N, D] do not depend on the set; the vote computes them once and gets all S
squared distances with one matrix product [S, D] x [D, B N] -> [S, B N]. Autograd keeps the [B, N, D] difference and
its square once (as ``AuditFix`` does); the per-set tensors are [S, B, N]. So the vote costs about the same peak memory
as one retrieval of ``nnknn_aa_all_i`` plus S [B, N] tensors (a handful of them: distances, scores, attentions,
log-attentions), not S times [B, N, D]. The backward pass of that product sets gradient entries below 1e-30 in
magnitude to 0 (``flush_subnormal``): at low temperature many are subnormal or close to it, which slows the CPU matrix
product about tenfold, and their contribution is negligible. The forward pass is unchanged. Exact input duplicates
still get distance exactly 0 (all squared differences are 0); every other squared distance is a sum of non-negative
products, so it is non-negative exactly.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from model.common.core import CoreConfig, build_model
from model.t1 import allcase_fix as acf
from model.t1 import audit_ablate as aa

FLUSH_GRAD = 1e-30  # backward only: smaller gradient entries of the squared distances are dropped (flush_subnormal)
MASKED_LOG = -1e30  # log-attention of an excluded (set, query, case) entry: exp gives exactly 0, no -inf in the graph
SWITCHES = dict(aa.ALL, loo="id")  # the nnknn_aa_all_i settings
FAMILIES = {
    "nnknn_aa_vote": dict(mode="vote", switches=SWITCHES, tasks="all",
                          role="F8: each glocal weight set retrieves and predicts alone; the predictions are averaged"),
    "nnknn_aa_umix": dict(mode="umix", switches=SWITCHES, tasks="all",
                          role="F8 control: the uniform mixture of the weight sets for every case, one retrieval"),
}


def flush_subnormal(grad: torch.Tensor) -> torch.Tensor:
    """The gradient of the squared distances with entries of magnitude below ``FLUSH_GRAD`` (1e-30) set to 0. At low
    temperature many attention gradients underflow towards subnormal numbers, and they (and their products with the
    squared differences) make the CPU matrix product of the backward pass about ten times slower. Each dropped entry
    changes the pattern and encoder gradients by less than 1e-30 times a squared difference."""
    return grad.masked_fill(grad.abs() < FLUSH_GRAD, 0.0)


def family_switches(family: str) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown audit vote family {family!r}")
    return aa.check_switches(FAMILIES[family]["switches"])


def patterns(base) -> torch.Tensor:
    """[S, D] positive normalised patterns P_s (``allcase_fix.effective_weights``'s ``glocal_fix`` operations)."""
    p = F.softplus(base.glocal_weightor.feature_weights)
    return p / p.mean(dim=-1, keepdim=True)


def check_uniform_mixing(base) -> None:
    """G must hold one constant per row (``build_model``'s start), so softmax(G) is uniform."""
    G = base.glocal_weights
    if not bool((G == G[:, :1]).all()):
        raise ValueError("the mixing coefficients G are not uniform: this module freezes G at its uniform start")


class UniformMixFix(aa.AuditFix):
    """``nnknn_aa_umix``: ``AuditFix`` with G frozen at its uniform start (W_n = mean_s P_s for every case)."""

    def __init__(self, spec: dict, base) -> None:
        super().__init__(spec, base)
        check_uniform_mixing(base)
        base.glocal_weights.requires_grad_(False)


class VoteFix(aa.AuditFix):
    """``nnknn_aa_vote``: one retrieval per weight set, attentions (and so predictions) averaged over the sets. G is
    frozen and unused. ``retrieve`` returns the mean attention as ``weights`` and the per-set tensors as
    ``set_weights``, ``set_support``, ``set_distances`` [S, B, N]."""

    def __init__(self, spec: dict, base) -> None:
        super().__init__(spec, base)
        if self.topk_mask or spec.get("normalizer", "softmax") != "softmax" or self.weighting != "glocal_fix":
            raise ValueError("the vote is defined for the softmax, no-mask, glocal_fix settings of nnknn_aa_all_i only")
        base.glocal_weights.requires_grad_(False)

    def effective(self, n: int) -> torch.Tensor:
        """[n, D] the mean pattern (1/S) sum_s P_s for every case (what ``allcase_fix.diagnostics`` reports as W)."""
        return patterns(self.base).mean(0, keepdim=True).expand(int(n), -1)

    def retrieve(self, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
        base = self.base
        n = base.case_count()
        idx = torch.arange(n, device=X.device)
        q = acf.query_features(base, X)
        c = base._extract_features(idx)
        P = patterns(base)  # [S, D]
        S, B = P.shape[0], q.shape[0]
        el = (q.unsqueeze(1).expand(-1, n, -1) - c.unsqueeze(0).expand(B, -1, -1)) ** 2  # [B, N, D], shared
        d2 = torch.matmul(P, el.reshape(B * n, -1).t()).view(S, B, n)  # [S, B, N] squared distances
        if d2.requires_grad:
            d2.register_hook(flush_subnormal)
        d = torch.sqrt(torch.relu(d2))
        excluded = (d < aa.LOO_DISTANCE) if distance_exclusion else None
        if query_case_ids is not None:
            qids = torch.as_tensor(query_case_ids, device=d.device).view(-1)
            if qids.numel() != B:
                raise ValueError("query_case_ids must have one ID per query")
            self_mask = (qids[:, None] == base.case_ids[idx][None, :]).unsqueeze(0).expand(S, -1, -1)
            excluded = self_mask if excluded is None else (excluded | self_mask)
        z = base.biases[idx].view(1, 1, -1) - d  # [S, B, N]
        tau = base.tau
        # the log-space classification loss reads only the scores, so on classification the attentions (used for the
        # prediction and the true-mass counts) are built without gradient tracking: same values, less time and memory
        track = torch.is_grad_enabled() and not (base.task_type == "classification"
                                                 and self.spec.get("loss") == "log_space")
        with torch.set_grad_enabled(track):
            zm = z if excluded is None else z.masked_fill(excluded, float("-inf"))
            w = aa.normalize(zm.reshape(S * B, n), "softmax", tau).reshape(S, B, n)
            if excluded is not None:  # AllCaseFix.retrieve's post-mask renormalisation, per set
                w = w.masked_fill(excluded, 0.0)
                denom = w.sum(dim=-1, keepdim=True)
                all_zero = denom <= 0
                if all_zero.any():
                    allowed = (~excluded).to(w.dtype)
                    w = torch.where(all_zero, allowed / allowed.sum(dim=-1, keepdim=True).clamp_min(1.0), w)
                    denom = w.sum(dim=-1, keepdim=True)
                w = w / denom.clamp_min(1e-12)
        zl = z if excluded is None else z.masked_fill(excluded, MASKED_LOG)
        log_a = torch.logsumexp(torch.log_softmax(zl / max(float(tau), 1e-8), dim=-1), dim=0) - math.log(S)
        excluded_all = None if excluded is None else excluded.all(0)
        set_support = torch.ones_like(d, dtype=torch.bool) if excluded is None else ~excluded
        support = set_support.any(0)
        return dict(scores=tau * log_a, distances=d.mean(0), weights=w.mean(0), excluded=excluded_all,
                    support=support, set_weights=w, set_support=set_support, set_distances=d, query_features=q,
                    case_features=c, case_indices=idx)

    def locality(self, r: dict, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(lambda times the locality term, the term): ``AuditFix.locality`` on each set's own attention, averaged."""
        parts = [super(VoteFix, self).locality(dict(weights=ws, support=ss), y)
                 for ws, ss in zip(r["set_weights"], r["set_support"])]
        return torch.stack([p[0] for p in parts]).mean(), torch.stack([p[1] for p in parts]).mean()


CLASSES = {"vote": VoteFix, "umix": UniformMixFix}


def model_class(family: str):
    return CLASSES[FAMILIES[family]["mode"]]


def build(X_train: torch.Tensor, y_train: torch.Tensor, cc: CoreConfig, classes, spec: dict) -> aa.AuditFix:
    """``audit_ablate.build`` (same RNG use, the knn_mean warm start with the initial, uniform mixture), then the
    family's class (G frozen)."""
    built = aa.build(X_train, y_train, cc, classes, spec)
    return model_class(spec["family"])(spec, built.base)


def fit(family: str, params: dict, data: dict, seed: int, epochs: int, patience: int,
        core_settings: Callable[[dict], dict]):
    """``audit_ablate.fit`` for the two families here: the same parameter checks (``nnknn_aa_all_i``'s keys and
    lambdas), CoreConfig, spec, ``audit_ablate.train`` loop and info; the spec also records ``vote_mode`` and
    ``vote_sets``."""
    task = data["task"]
    sw = family_switches(family)
    core_params, audit = aa.check_parameters(family, params, task, sw)
    data = dict(data, y_train=aa.check_target(data["y_train"]), y_val=aa.check_target(data["y_val"]))
    cc = CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience, **core_settings(core_params))
    spec = aa.make_spec(family, sw, params, audit, cc, data, seed)
    spec.update(vote_mode=FAMILIES[family]["mode"], vote_sets=int(cc.glocal_fw_set_num), mixing_frozen=True)
    model = build(data["X_train"], data["y_train"], cc, data["classes"], spec)
    opt, record = aa.train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc)
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=opt.state_dict(),
                audit=dict(parameters=dict(audit), phase=None, role=FAMILIES[family]["role"],
                           module="audit_vote"), **record)
    return model, info


@torch.no_grad()
def predict(model: aa.AuditFix, X: torch.Tensor) -> np.ndarray:
    """Probabilities [n, C] or values [n, 1]: ``allcase_fix.predict`` through the family's ``retrieve``."""
    return acf.predict(model, X)


@torch.no_grad()
def retrieval(model: aa.AuditFix, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
    """Frozen retrieval for a reuse stage: ``allcase_fix.retrieval`` (for the vote: the mean attention, the mean
    distance over sets and scores = tau log(mean attention))."""
    return acf.retrieval(model, X, query_case_ids=query_case_ids, distance_exclusion=distance_exclusion)


@torch.no_grad()
def diagnostics(model: aa.AuditFix, X: torch.Tensor, y: torch.Tensor) -> dict:
    """``audit_ablate.diagnostics`` (same keys) plus ``vote_mode``, ``vote_sets``, the mean pairwise cosine of the
    patterns P_s, and for the vote the error of every set alone on ``X`` (classification error or MSE). For the vote,
    the ``w_*`` keys describe the mean pattern, ``test_top1_not_nearest_share`` uses the mean distance over sets, the
    regression ``test_topk_excess`` / ``test_locality_audited`` the mean attention."""
    y = aa.check_target(y)
    out = aa.diagnostics(model, X, y)
    base = model.base
    P = patterns(base).double()
    S = P.shape[0]
    Pn = P / P.norm(dim=1, keepdim=True)
    cos = Pn @ Pn.t()
    out.update(vote_mode=model.spec.get("vote_mode"), vote_sets=S,
               vote_pattern_cosine_mean=float(cos[~torch.eye(S, dtype=torch.bool)].mean()) if S > 1 else 1.0)
    if isinstance(model, VoteFix):
        was = base.training
        base.eval()
        step = acf.eval_rows(base.case_count(), max(base.feature_dim, base.cases.shape[1]))
        err = torch.zeros(S, dtype=torch.float64)
        for s in range(0, X.shape[0], step):
            r = model.retrieve(X[s:s + step])
            yb = y[s:s + step]
            for k in range(S):
                p = model.aggregate(r["set_weights"][k])
                if base.task_type == "classification":
                    err[k] += float((p.argmax(1) != yb.long()).sum())
                else:
                    err[k] += float(((p.view(-1) - yb.float()) ** 2).sum())
        base.train(was)
        out["vote_set_test_error"] = (err / max(int(X.shape[0]), 1)).tolist()
    return out


def from_state(state: dict) -> aa.AuditFix:
    """Rebuild a trained model from a trial unit's ``model`` state (``{model_state, info}``)."""
    info, weights = state["info"], state["model_state"]
    spec = info["spec"]
    core = dict(info["core"])
    core["mlp_dims"] = tuple(core["mlp_dims"])
    cc = dataclasses.replace(CoreConfig(**core), bias_init="manual")
    labels = weights["base.labels"]
    y = labels.argmax(1) if spec["task"] == "classification" else labels.reshape(-1)
    base = build_model(weights["base.cases"], y, cc, spec["classes"])
    base.case_default_bias = float(info["case_default_bias"])
    model = model_class(spec["family"])(spec, base)  # checks the fresh G is uniform, freezes it
    model.load_state_dict(weights)
    check_uniform_mixing(base)
    base._invalidate_case_cache()
    model.eval()
    return model
