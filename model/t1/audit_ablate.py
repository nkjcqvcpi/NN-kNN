"""Audit ablation of the all-case NN-kNN core: every point of the 2026-12-03 mathematics audit as an opt-in switch
(study ``audit_ablate_20261208_r760``, pilot ``audit_ablate_pilot_20261208_r760``; families ``nnknn_aa_*``).

Exploratory, our choice, not a PI decision (configs/t1/audit_ablate_20261208/DECLARATION.md). Opt-in: only a grid
config whose ``families`` name one of these families reaches this module; every other family, every finished unit and
every Table 1 code path are unchanged and never import it. The shared core files (model/nnknn_model.py,
model/common/core.py) are used, never edited. The F pipeline (model/t1/sync.py) keeps its own ID-only leave-one-out.

``AuditFix`` subclasses ``allcase_fix.AllCaseFix`` (the same base model, distance, aggregation, prediction, reload and
reuse-stage retrieval) and adds these switches (``info['spec']`` records every one and whether it is active):

==============  ===============================================  ===============  =================
switch          values                                           control (ac)     audited (ALL)
==============  ===============================================  ===============  =================
normalizer      softmax, entmax15_exact, entmax15_core           softmax          softmax
pre_topk        0 (off) or K (the candidate's ``top_k``)         0                0
weighting       leaky, relu, glocal_fix, glocal_fix_scale        leaky            glocal_fix
pattern_init    independent, identical                           independent      independent
loo             id, id_or_distance, distance (training only)     id               id_or_distance
loss            class_mass_floor, log_space (classification)     class_mass_floor log_space
bias_penalty    none, plain, centred (+ ``lambda_case_bias``)    none             centred
locality        off, legacy, audited (regression, + ``lambda_expdist``)  off     audited
==============  ===============================================  ===============  =================

* ``retrieve`` takes its exclusion from its explicit arguments only (never from ``spec['loo']`` or the module mode):
  z = b - d; excluded cases filled with -inf (softmax) or -1e9 (entmax), as ``NN_KNN_Model.retrieve``; the optional
  pre-normalisation top-K mask (``NN_KNN_Model.retrieve``'s ``pre_topk_mask`` branch); the normaliser; the post-mask
  renormalisation of ``AllCaseFix.retrieve``. It also returns ``support``: not excluded, inside the top-K when the mask
  is on, and with p > 0 for entmax.
* ``entmax15_exact`` keeps the core forward (``normalize_cases(..., 'entmax15')``, which evaluates canonical
  entmax-1.5 at 2 z / T) and replaces its autograd backward (which differentiates through frozen bisection decisions)
  by the exact Jacobian ``diag(s) - s s^T / sum(s)``, ``s = sqrt(p)``, times the input scale 2 / T.
  ``entmax15_core`` is the retired implementation as it was (phase 3 only).
* ``loo`` acts in ``train`` only: ``id`` passes the query ids, ``id_or_distance`` the ids and the 1e-8 distance
  exclusion, ``distance`` only the distance exclusion.
* ``log_space`` uses ``excluded = ~support`` and is refused with any entmax normaliser.
* ``locality`` (regression): ``audited`` L = mean_b sum_k w~_k relu(|y_k - y| - 0.1 sigma_y)^2 over the top-K of the
  post-mask attention renormalised within K (all-zero rows uniform); ``legacy`` = the unchanged
  ``reg_locality_reg_loss`` (lambda_base 1, lambda_expdist = lambda, the rest 0), which is the audited term divided by
  sigma_y^2. sigma_y = 1.4826 MAD(y_train), clamped at 1e-6 (``mad_zero`` flags MAD == 0). lambda is fixed from epoch 1.
  The early-stopping criterion is MSE + lambda L on the validation rows; the plain MSE is recorded next to it.
* ``bias_penalty``: plain lambda mean(b^2), centred lambda mean((b - mean b)^2); it stays out of the validation
  criterion. Adam weight decay (1e-5) is unchanged in every arm.
* ``pattern_init='identical'`` sets F[1:] = F[0] right after ``allcase_fix.build`` (S > 1 only) and recomputes the
  knn_mean bias warm start with those patterns.
* ``glocal_fix_scale`` (phase 3) is glocal_fix times a learned per-case scale exp(2 rho_n), rho = 0 at the start
  (gradient audit next-sweep item 3); rho is an extra parameter of ``AuditFix`` in its own Adam group ``case_scale``.

Every family switches on one documented change relative to the control (``nnknn_ac`` of allcase_fix, reused) or to
ALL; see ``FAMILIES``. Temperatures and lambdas come from the configs (the grid); this module never selects them.
Phase 3 (2026-12-09) adds the fair-test families ac_lb, acg_lb, acg_t, entx_t, msk_t, all_t, all_fin (budget and
selection live in their configs); phase 3c (2026-12-10) adds entx_tw (entx_t on a wider tau grid). Only
``nnknn_aa_all_fin`` (``zero_lambda``) accepts lambda = 0: the penalty or the locality term is then inactive
(``bias_penalty_active`` / ``locality_active`` false), so 0 is a selectable grid value.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.common.core import CoreConfig, build_model, make_optimizer
from model.nnknn_model import classification_class_mass_loss, normalize_cases, reg_locality_reg_loss
from model.t1 import allcase_fix as acf

LOO_DISTANCE = acf.LOO_DISTANCE  # 1e-8
EPS_SIGMA_MULTIPLIER = 0.1  # locality tolerance 0.1 sigma_y (audit)
LOCALITY_ALPHA = 2.0  # squared excess (audit)
TINY_TRUE_MASS = 1e-6  # 0 < P_t < 1e-6: the only queries where the floored and log-space losses differ
SINGLE_CASE_NEFF = 1.5  # a "single-case" neighbourhood: effective neighbour count 1 / sum w^2 below 1.5
NORMALIZERS = ("softmax", "entmax15_exact", "entmax15_core")
WEIGHTINGS = ("leaky", "relu", "glocal_fix", "glocal_fix_scale")
PATTERN_INITS = ("independent", "identical")
LOOS = ("id", "id_or_distance", "distance")
LOSSES = ("class_mass_floor", "log_space")
BIAS_PENALTIES = ("none", "plain", "centred")
LOCALITIES = ("off", "legacy", "audited")
TOPK = "K"  # pre_topk switch value: the candidate's own ``top_k``

CONTROL = dict(normalizer="softmax", pre_topk=0, weighting="leaky", pattern_init="independent", loo="id",
               loss="class_mass_floor", bias_penalty="none", locality="off")
ALL = dict(normalizer="softmax", pre_topk=0, weighting="glocal_fix", pattern_init="independent", loo="id_or_distance",
           loss="log_space", bias_penalty="centred", locality="audited")
ACG = dict(CONTROL, weighting="glocal_fix")


def _family(phase: int, base: dict, tasks: str, role: str, **change) -> dict:
    return dict(phase=phase, switches=dict(base, **change), tasks=tasks, role=role)


# Every family: phase, switches, the tasks it applies to (all | classification | regression), its role.
FAMILIES = {
    # phase 1 (configs from the pilot grid)
    "nnknn_aa_idd": _family(1, CONTROL, "all", "add-one P5: C + loo id_or_distance", loo="id_or_distance"),
    "nnknn_aa_dloo": _family(1, CONTROL, "all", "reverse P5 (vs idd): C + loo distance only", loo="distance"),
    "nnknn_aa_entx": _family(1, CONTROL, "all", "reverse P1: C + entmax15_exact (floored loss)",
                             normalizer="entmax15_exact"),
    "nnknn_aa_msk": _family(1, CONTROL, "all", "reverse P2: C + pre-top-k mask K", pre_topk=TOPK),
    "nnknn_aa_gid": _family(1, ACG, "all", "reverse P4b (vs acg): acg + identical patterns (S > 1 only)",
                            pattern_init="identical"),
    "nnknn_aa_bc": _family(1, CONTROL, "all", "add-one P8: C + centred bias penalty", bias_penalty="centred"),
    "nnknn_aa_la": _family(1, CONTROL, "regression", "add-one P6: C + audited locality", locality="audited"),
    # phase 2 (configs from the phase-1 selections)
    "nnknn_aa_bp": _family(2, CONTROL, "all", "form P8 (bp vs bc): C + plain bias penalty", bias_penalty="plain"),
    "nnknn_aa_ll": _family(2, CONTROL, "regression", "form P6 (ll vs la): C + legacy locality", locality="legacy"),
    "nnknn_aa_all": _family(2, ALL, "all", "ALL: every audited choice"),
    "nnknn_aa_all_g": _family(2, ALL, "all", "leave-one-out P4a: ALL with leaky weighting", weighting="leaky"),
    "nnknn_aa_all_tac": _family(2, ALL, "all", "leave-one-out P11: ALL at tau_ac (the config's tau)"),
    "nnknn_aa_all_i": _family(2, ALL, "all", "leave-one-out P5: ALL with loo id", loo="id"),
    "nnknn_aa_all_b": _family(2, ALL, "regression", "leave-one-out P8: ALL without the bias penalty",
                              bias_penalty="none"),
    "nnknn_aa_all_c": _family(2, ALL, "regression", "leave-one-out P6: ALL without locality", locality="off"),
    "nnknn_aa_all_m": _family(2, ALL, "all", "leave-one-out of P2: ALL + pre-top-k mask K", pre_topk=TOPK),
    # phase 3 (optional, run only if asked)
    "nnknn_aa_ent": _family(3, CONTROL, "all", "retired implementation as it was, not an Entmax comparison: "
                            "C + entmax15_core", normalizer="entmax15_core"),
    "nnknn_aa_all_x": _family(3, ALL, "all", "ALL + entmax15_exact (log-space is refused with entmax, so the "
                              "floored class-mass loss)", normalizer="entmax15_exact", loss="class_mass_floor"),
    "nnknn_aa_mskl": _family(3, CONTROL, "classification", "C + mask K + log-space", pre_topk=TOPK, loss="log_space"),
    "nnknn_aa_all_l": _family(3, ALL, "classification", "ALL with the floored loss", loss="class_mass_floor"),
    "nnknn_aa_cid": _family(3, CONTROL, "all", "C + identical patterns (S > 1 only)", pattern_init="identical"),
    "nnknn_aa_all_id": _family(3, ALL, "all", "ALL + identical patterns (S > 1 only)", pattern_init="identical"),
    "nnknn_aa_gsm": _family(3, ACG, "all", "scale-matched acg (the config sets tau = sqrt(2) tau_ac on S4)"),
    "nnknn_aa_gsc": _family(3, ACG, "all", "glocal_fix with a per-case scale exp(2 rho)",
                            weighting="glocal_fix_scale"),
    "nnknn_aa_all_lb": _family(3, ALL, "all", "ALL at the longer budget (the config sets 600/60)"),
    # phase 3, fair test of the audited choices (DECLARATION section 8, 2026-12-09): the remaining phase-3 families
    # above stay declared and unrun
    "nnknn_aa_ac_lb": _family(3, CONTROL, "all", "C at the longer budget (the config sets 600/60)"),
    "nnknn_aa_acg_lb": _family(3, ACG, "all", "acg at the longer budget (the config sets 600/60)"),
    "nnknn_aa_acg_t": _family(3, ACG, "all", "acg with tau re-selected on the dev seeds ({0.5,1,2,4} x tau_ac)"),
    "nnknn_aa_entx_t": _family(3, CONTROL, "all", "reverse P1 with tau re-selected: C + entmax15_exact",
                               normalizer="entmax15_exact"),
    "nnknn_aa_msk_t": _family(3, CONTROL, "all", "reverse P2 with K and tau re-selected: C + pre-top-k mask K",
                              pre_topk=TOPK),
    # phase 3c (DECLARATION section 8, 2026-12-10): entx_t picked the upper grid edge 4x on 22 of 29 tasks
    "nnknn_aa_entx_tw": _family(3, CONTROL, "all", "reverse P1 with tau re-selected on a wider grid ({2,4,8,16,32} x "
                                "tau_ac): C + entmax15_exact", normalizer="entmax15_exact"),
    "nnknn_aa_all_t": _family(3, ALL, "all", "ALL with tau re-selected at the phase-2 lambdas (600/60)"),
    "nnknn_aa_all_fin": dict(_family(3, ALL, "all", "final ALL: tau of all_t, lambda_b and lambda_loc re-selected "
                                     "inside ALL with 0 selectable (600/60)"), zero_lambda=True),
}
PHASES = {p: tuple(f for f, v in FAMILIES.items() if v["phase"] == p) for p in (1, 2, 3)}


# ----------------------------------------------------------------------------- switches and parameters


def check_switches(sw: dict) -> dict:
    """The switch values, validated (``pre_topk`` is 0, ``'K'`` or a positive int)."""
    out = {k: sw[k] for k in CONTROL}
    for key, allowed in (("normalizer", NORMALIZERS), ("weighting", WEIGHTINGS), ("pattern_init", PATTERN_INITS),
                         ("loo", LOOS), ("loss", LOSSES), ("bias_penalty", BIAS_PENALTIES),
                         ("locality", LOCALITIES)):
        if out[key] not in allowed:
            raise ValueError(f"unknown {key} {out[key]!r}; expected one of {allowed}")
    k = out["pre_topk"]
    if not (k == TOPK or (isinstance(k, (int, np.integer)) and not isinstance(k, bool) and k >= 0)):
        raise ValueError(f"pre_topk must be 0, {TOPK!r} or a positive int, got {k!r}")
    if out["loss"] == "log_space" and out["normalizer"] != "softmax":
        raise ValueError("the log-space class loss is refused with an entmax normaliser (use class_mass_floor)")
    return out


def family_switches(family: str) -> dict:
    if family not in FAMILIES:
        raise ValueError(f"unknown audit ablation family {family!r}")
    return check_switches(FAMILIES[family]["switches"])


def required_keys(switches: dict, task: str) -> frozenset:
    """The candidate's exact parameter keys: the all-case grid's six, ``lambda_case_bias`` when a bias penalty is on,
    ``lambda_expdist`` when locality is on and the task is regression (on classification locality is inert)."""
    keys = set(acf.BASE_PARAMETERS)
    if switches["bias_penalty"] != "none":
        keys.add("lambda_case_bias")
    if switches["locality"] != "off" and task == "regression":
        keys.add("lambda_expdist")
    return frozenset(keys)


def check_parameters(family: str, params: dict, task: str, switches: dict | None = None) -> tuple[dict, dict]:
    """(CoreConfig parameters, audit-only parameters). Refuses missing or extra keys, a non-positive lambda and a
    family run on a task type it does not apply to."""
    sw = check_switches(switches) if switches is not None else family_switches(family)
    if switches is None:
        tasks = FAMILIES[family]["tasks"]
        if tasks != "all" and tasks != task:
            raise ValueError(f"{family} applies to {tasks} tasks only (on {task} it is inert or equals another arm)")
    want = required_keys(sw, task)
    if set(params) != want:
        raise ValueError(f"{family} parameters on {task} must be exactly {sorted(want)}, got {sorted(params)}")
    core = {k: v for k, v in params.items() if k != "lambda_expdist"}
    acf.check_parameters(acf.CONTROL, {k: core[k] for k in acf.BASE_PARAMETERS})
    zero_ok = bool(FAMILIES.get(family, {}).get("zero_lambda"))  # only the declared phase-3 selection family
    for key in ("lambda_case_bias", "lambda_expdist"):
        if key in params and not (math.isfinite(float(params[key])) and
                                  (float(params[key]) >= 0 if zero_ok else float(params[key]) > 0)):
            raise ValueError(f"{key} must be finite and positive (0 is not in the grid; use the family without it)"
                             if not zero_ok else f"{key} must be finite and >= 0")
    if sw["pre_topk"] != 0 and int(params["top_k"]) < 1:
        raise ValueError("the pre-top-k mask needs K > 0")
    audit = {"lambda_expdist": float(params["lambda_expdist"])} if "lambda_expdist" in params else {}
    return core, audit


def check_target(y: torch.Tensor) -> torch.Tensor:
    """One value per row ([N] or [N, 1]), flattened to [N]; anything else raises (audit P9)."""
    if y.dim() == 1:
        return y
    if y.dim() == 2 and y.shape[1] == 1:
        return y.reshape(-1)
    raise ValueError(f"targets must hold one value per row ([N] or [N, 1]), got shape {tuple(y.shape)}")


def robust_scale(y: torch.Tensor) -> tuple[float, bool]:
    """(sigma_y, mad_zero): 1.4826 MAD of the training targets clamped at 1e-6 (``train_model``'s rule)."""
    yt = y.double().reshape(-1)
    mad = float((yt - yt.median()).abs().median())
    return max(1.4826 * mad, 1e-6), mad == 0.0


# ----------------------------------------------------------------------------- normalisers and locality


class Entmax15Exact(torch.autograd.Function):
    """The core's entmax-1.5 forward (``normalize_cases(z, 'entmax15', tau)`` = canonical entmax-1.5 at u = 2 z / T)
    with the exact backward: dp/dz = (2 / T) (diag(s) - s s^T / sum(s)), s = sqrt(p) (zero off the support)."""

    @staticmethod
    def forward(ctx, z, tau):
        with torch.no_grad():
            p = normalize_cases(z, normalizer="entmax15", tau=tau, dim=-1)
        ctx.save_for_backward(p)
        ctx.scale = 2.0 / max(float(tau), 1e-8)
        return p

    @staticmethod
    def backward(ctx, grad_p):
        (p,) = ctx.saved_tensors
        s = p.clamp_min(0).sqrt()
        gs = grad_p * s
        g = gs - s * gs.sum(-1, keepdim=True) / s.sum(-1, keepdim=True).clamp_min(1e-30)
        return g * ctx.scale, None


def normalize(z: torch.Tensor, normalizer: str, tau: float) -> torch.Tensor:
    if normalizer == "softmax":
        return normalize_cases(z, normalizer="softmax", tau=tau, dim=1)
    if normalizer == "entmax15_core":
        return normalize_cases(z, normalizer="entmax15", tau=tau, dim=1)
    if normalizer == "entmax15_exact":
        return Entmax15Exact.apply(z, tau)
    raise ValueError(f"unknown normalizer {normalizer!r}")


def post_topk(w: torch.Tensor, support: torch.Tensor, k: int):
    """(indices [B, K], weights renormalised within K [B, K], valid [B, K]): the K highest-attention cases of the full
    post-mask attention ``w``, never a case outside ``support`` (a row with fewer than K supported cases gets
    ``valid`` false and weight 0 on the rest); all-zero rows become uniform over their valid entries
    (``NN_KNN_Model.forward``'s top-K output)."""
    k = min(int(k), w.shape[1])
    rank = w.detach().masked_fill(~support, -1.0)
    _, idx = torch.topk(rank, k, dim=1)
    valid = support.gather(1, idx)
    wk = w.gather(1, idx) * valid.to(w.dtype)
    eps = torch.finfo(wk.dtype).eps
    s = wk.sum(1, keepdim=True)
    uniform = valid.to(w.dtype) / valid.sum(1, keepdim=True).clamp_min(1).to(w.dtype)
    return idx, torch.where(s <= eps, uniform, wk / s.clamp_min(eps)), valid


def audited_locality(wk: torch.Tensor, y_cases: torch.Tensor, y: torch.Tensor, sigma_y: float,
                     eps_multiplier: float = EPS_SIGMA_MULTIPLIER) -> torch.Tensor:
    """mean_b sum_k w~_k relu(|y_k - y| - eps sigma_y)^2, in target units."""
    excess = torch.relu((y_cases - y.reshape(-1, 1).to(y_cases.dtype)).abs() - eps_multiplier * sigma_y)
    return (wk * excess ** LOCALITY_ALPHA).sum(1).mean()


def legacy_locality(wk: torch.Tensor, y_cases: torch.Tensor, y: torch.Tensor, sigma_y: float, lam: float) -> torch.Tensor:
    """lambda times the unchanged ``reg_locality_reg_loss`` expdist term (lambda_base 1 on a zero base loss, every
    other coefficient 0): the audited term divided by sigma_y^2 (apart from its eps clamp on w)."""
    cfg = dict(lambda_base=1.0, lambda_kl=0.0, lambda_expdist=float(lam), lambda_cover=0.0, lambda_pair=0.0,
               lambda_ent=0.0, lambda_balance=0.0, lambda_case_bias=0.0, locality_alpha=LOCALITY_ALPHA)
    sigma = torch.tensor([[float(sigma_y)]], dtype=wk.dtype, device=wk.device)
    total, _ = reg_locality_reg_loss(wk.sum() * 0.0, y.reshape(-1), y_cases, wk, sigma, cfg, EPS_SIGMA_MULTIPLIER)
    return total


# ----------------------------------------------------------------------------- the model


class AuditFix(acf.AllCaseFix):
    """``AllCaseFix`` with the audit switches (``spec``). ``state_dict`` and ``info['spec']``/``info['core']`` are
    everything prediction needs (``from_state``)."""

    def __init__(self, spec: dict, base: nn.Module) -> None:
        super().__init__(spec, base)
        if self.weighting == "glocal_fix_scale":
            self.case_log_scale = nn.Parameter(torch.zeros(base.cases.shape[0], device=base.cases.device))

    @property
    def topk_mask(self) -> int:
        return int(self.spec.get("pre_topk", 0))

    def extra_parameters(self) -> list:
        return [self.case_log_scale] if self.weighting == "glocal_fix_scale" else []

    def weights(self) -> torch.Tensor:
        return self.effective(self.base.case_count())

    def effective(self, n: int) -> torch.Tensor:
        if self.weighting == "glocal_fix_scale":
            W = acf.effective_weights(self.base, "glocal_fix", n)
            return torch.exp(2.0 * self.case_log_scale[:n]).unsqueeze(1) * W
        return acf.effective_weights(self.base, self.weighting, n)

    def retrieve(self, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
        """AllCaseFix.retrieve with the normaliser and pre-top-k switches; adds ``support`` [B, N]. Exclusion comes
        from the arguments only (never from ``spec['loo']`` or ``self.training``)."""
        base = self.base
        n = base.case_count()
        idx = torch.arange(n, device=X.device)
        q = acf.query_features(base, X)
        c = base._extract_features(idx)
        if self.spec.get("fast_distance", False):
            d = acf.fast_distance(q, c, self.effective(n))
        elif self.spec.get("matrix_distance", False):
            from model.t1.audit_radius import matrix_distance
            d = matrix_distance(q, c, self.effective(n))
        else:
            d = acf.weighted_distance(q, c, self.effective(n))
        excluded = (d < LOO_DISTANCE) if distance_exclusion else None
        if query_case_ids is not None:
            qids = torch.as_tensor(query_case_ids, device=d.device).view(-1)
            if qids.numel() != X.shape[0]:
                raise ValueError("query_case_ids must have one ID per query")
            self_mask = qids[:, None] == base.case_ids[idx][None, :]
            excluded = self_mask if excluded is None else (excluded | self_mask)
        z = base.biases[idx].unsqueeze(0) - d
        normalizer = self.spec.get("normalizer", "softmax")
        fill = float("-inf") if normalizer == "softmax" else -1e9
        zm = z if excluded is None else z.masked_fill(excluded, fill)
        support = torch.ones_like(d, dtype=torch.bool) if excluded is None else ~excluded
        if self.topk_mask:
            k = min(self.topk_mask, n)
            top_vals, top_idx = torch.topk(zm, k=k, dim=1)
            zm = torch.full_like(zm, fill).scatter(1, top_idx, top_vals)
            inside = torch.zeros_like(support).scatter(1, top_idx, True)
            support = support & inside
        w = normalize(zm, normalizer, base.tau)
        if excluded is not None:  # AllCaseFix.retrieve's post-mask renormalisation, unchanged
            w = w.masked_fill(excluded, 0.0)
            denom = w.sum(dim=1, keepdim=True)
            all_zero = denom <= 0
            if self.spec.get("fast_distance") or all_zero.any():
                allowed = (~excluded).float()
                w = torch.where(all_zero, allowed / allowed.sum(dim=1, keepdim=True).clamp_min(1.0), w)
                denom = w.sum(dim=1, keepdim=True)
            w = w / denom.clamp_min(1e-12)
        if normalizer != "softmax":
            support = support & (w > 0)
        return dict(scores=z, distances=d, weights=w, excluded=excluded, support=support, query_features=q,
                    case_features=c, case_indices=idx)

    # -- losses

    def task_loss(self, r: dict, y: torch.Tensor, *, matmul: bool = False) -> tuple[torch.Tensor, int]:
        base = self.base
        y = check_target(y)
        if base.task_type != "classification":
            pred = self.aggregate(r["weights"], matmul=matmul)
            return torch.mean((pred.view(-1) - y.float()) ** 2), 0
        if self.spec["loss"] == "class_mass_floor":
            return classification_class_mass_loss(self.aggregate(r["weights"], matmul=matmul), y), 0
        if self.spec["normalizer"] != "softmax":
            raise ValueError("the log-space class loss is refused with an entmax normaliser")
        excluded = r["excluded"] if not self.topk_mask else ~r["support"]
        return acf.log_space_class_loss(r["scores"], excluded, acf.case_labels(base, r["scores"].shape[1]), y,
                                        base.tau)

    def bias_penalty(self, lam: float) -> torch.Tensor:
        b = self.base.biases[: self.base.case_count()]
        if self.spec["bias_penalty"] == "centred":
            return lam * ((b - b.mean()) ** 2).mean()
        if self.spec["bias_penalty"] == "plain":
            return lam * (b ** 2).mean()
        raise ValueError("bias_penalty is none")

    def case_values(self, n: int) -> torch.Tensor:
        return self.base.labels[:n].reshape(-1).float()

    def locality(self, r: dict, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(lambda times the locality term, the term without lambda) on one retrieval ``r``; regression only."""
        lam, sigma = float(self.spec["lambda_expdist"]), float(self.spec["sigma_y"])
        idx, wk, _ = post_topk(r["weights"], r["support"], int(self.spec["top_k"]))
        y_cases = self.case_values(r["weights"].shape[1])[idx]
        y = check_target(y).float()
        if self.spec["locality"] == "audited":
            L = audited_locality(wk, y_cases, y, sigma)
            return lam * L, L
        term = legacy_locality(wk, y_cases, y, sigma, lam)
        return term, term / lam


def explanation_topk(model: AuditFix, X: torch.Tensor, k: int | None = None, *, query_case_ids=None,
                     distance_exclusion: bool = False) -> dict:
    """Post-attention top-K for explanations (audit P3): the K highest-attention cases of the full attention vector
    that produced the prediction; ``indices`` is -1 where a row has fewer than K eligible cases."""
    with torch.no_grad():
        r = model.retrieve(X, query_case_ids=query_case_ids, distance_exclusion=distance_exclusion)
        idx, wk, valid = post_topk(r["weights"], r["support"], int(k or model.spec["top_k"]))
    return dict(indices=idx.masked_fill(~valid, -1), weights=wk, valid=valid, attention=r["weights"],
                support=r["support"])


# ----------------------------------------------------------------------------- build, train, predict


def build(X_train: torch.Tensor, y_train: torch.Tensor, cc: CoreConfig, classes, spec: dict) -> AuditFix:
    """``allcase_fix.build`` (same RNG use; the knn_mean warm start with the family's weights); with
    ``pattern_init='identical'`` F[1:] = F[0] and the warm start is recomputed with those patterns."""
    init_weighting = "glocal_fix" if spec["weighting"] == "glocal_fix_scale" else spec["weighting"]
    built = acf.build(X_train, y_train, cc, classes, dict(spec, weighting=init_weighting))
    base = built.base
    if spec["pattern_init"] == "identical":
        fw = base.glocal_weightor.feature_weights
        if fw.shape[0] < 2:
            raise ValueError("pattern_init='identical' needs S > 1 patterns (with S = 1 it is the same model)")
        with torch.no_grad():
            fw[1:] = fw[0]
            init_bias = acf.knn_mean_bias(base, init_weighting, cc.bias_init_k, fast=spec.get("fast_distance", False))
            base.biases.fill_(init_bias)
        base._invalidate_case_cache()
        base.case_default_bias = init_bias
        base.t1_bias_init = {"rule": cc.bias_init, "k": cc.bias_init_k, "value": init_bias,
                             "after": "identical patterns"}
    return AuditFix(spec, base)


def _norm(tensors) -> float:
    sq = [float((t.detach().double() ** 2).sum()) for t in tensors if t is not None]
    return math.sqrt(sum(sq)) if sq else 0.0


def parameter_groups(model: AuditFix, opt: torch.optim.Optimizer) -> dict:
    """name -> trainable parameters: the optimizer groups (case, glocal, feature, case_scale), ``bias`` (the per-case
    biases alone, the pilot's case-bias group) and ``all``."""
    groups = {g.get("name", str(i)): [p for p in g["params"] if p.requires_grad] for i, g in enumerate(opt.param_groups)}
    groups = {k: v for k, v in groups.items() if v}
    groups["bias"] = [model.base.biases] if model.base.biases.requires_grad else []
    groups["all"] = [p for g in opt.param_groups for p in g["params"] if p.requires_grad]
    return groups


def split_gradients(loss: torch.Tensor | None, params: list) -> list:
    """d loss / d p for every p (zeros where unused), keeping the graph for the training step."""
    if loss is None or not loss.requires_grad:
        return [torch.zeros_like(p) for p in params]
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads)]


def group_norms(groups: dict, grads: dict) -> dict:
    return {name: _norm([grads[id(p)] for p in ps]) for name, ps in groups.items()}


@torch.no_grad()
def true_mass_counts(model: AuditFix, r: dict, y: torch.Tensor) -> tuple[int, int]:
    """(zero, tiny): queries whose support holds no case of their class (P_t = 0 exactly, no task gradient under
    either loss), and queries with a case of their class in the support but P_t < 1e-6 (where the floored and the
    log-space losses differ; an underflowed P_t = 0 with support counts here too)."""
    n = r["weights"].shape[1]
    same = acf.case_labels(model.base, n)[None, :] == check_target(y).long()[:, None]
    has = (same & r["support"]).any(1)
    p_t = (r["weights"] * same).sum(1)
    return int((~has).sum()), int((has & (p_t < TINY_TRUE_MASS)).sum())


@torch.no_grad()
def validation(model: AuditFix, X: torch.Tensor, y: torch.Tensor) -> dict:
    """The early-stopping criterion: ``allcase_fix.validation_loss`` (the family's own task loss, no exclusion, eval
    mode) plus lambda times the locality term when locality is active; ``val_mse_plain`` for regression."""
    if model.spec.get("fast_distance") and model.spec.get("locality_active"):
        base = model.base
        was = base.training
        base.eval()
        step = acf.eval_rows(base.case_count(), base.feature_dim, fast_distance=True)
        predictions, terms = [], []
        try:
            for s in range(0, len(X), step):
                xb = X[s:s + step]
                r = model.retrieve(xb)
                predictions.append(model.aggregate(r["weights"], matmul=True, normalise=False))
                _, term = model.locality(r, y[s:s + step])
                terms.append(term.double() * len(xb))
                del r
        finally:
            base.train(was)
        mse = float((torch.cat(predictions).view(-1) - y.float().view(-1)).square().mean())
        locality = float(torch.stack(terms).sum() / len(X))
        return dict(val_task=mse, val_queries_left_out=0, val_mse_plain=mse, val_locality=locality,
                    val_criterion=mse + float(model.spec["lambda_expdist"]) * locality)
    base_val, skipped = acf.validation_loss(model, X, y)
    out = dict(val_task=base_val, val_queries_left_out=skipped, val_locality=None, val_criterion=base_val)
    if model.base.task_type != "classification":
        out["val_mse_plain"] = base_val
    if model.spec.get("locality_active"):
        base = model.base
        was = base.training
        base.eval()
        step = min(512, acf.eval_rows(base.case_count(), base.feature_dim))
        total = 0.0
        for s in range(0, X.shape[0], step):
            _, L = model.locality(model.retrieve(X[s:s + step]), y[s:s + step])
            total += float(L) * X[s:s + step].shape[0]
        base.train(was)
        L = total / max(X.shape[0], 1)
        out["val_locality"] = L
        out["val_criterion"] = base_val + float(model.spec["lambda_expdist"]) * L
    return out


def train(model: AuditFix, X: torch.Tensor, y: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor,
          cc: CoreConfig, *, optimizer_state=None, order_seed=None, keep_initial=False, on_validation=None,
          even_batches=False):
    """``allcase_fix.train`` (same optimizer groups, Adam weight decay, batch order, clipping, early stopping and
    best-state restore) with the audit switches and the per-epoch history of the design.

    For a continuation, restore Adam's moments, keep the rates specified by cc and optionally make the
    input weights eligible at epoch zero. The observer receives only validation values, never test labels.
    """
    base = model.base
    opt = make_optimizer(base, cc)
    extras = model.extra_parameters()
    if extras:
        opt.add_param_group({"params": extras, "lr": cc.lr_case, "name": "case_scale"})
    if optimizer_state is not None:
        rates = [(g["name"], g["lr"]) for g in opt.param_groups]
        if [k for k, _ in rates] != [g["name"] for g in optimizer_state["param_groups"]]:
            raise ValueError("Optimizer groups differ from the checkpoint")
        opt.load_state_dict(copy.deepcopy(optimizer_state))
        for group, (_, lr) in zip(opt.param_groups, rates):
            group["lr"] = lr
    clip_params = list(base.parameters()) + extras
    groups = parameter_groups(model, opt)
    params_all = groups["all"]
    g = torch.Generator().manual_seed(cc.seed if order_seed is None else order_seed)
    loo = model.spec["loo"]
    use_ids, use_distance = loo in ("id", "id_or_distance"), loo in ("id_or_distance", "distance")
    lam_b = float(model.spec.get("lambda_case_bias", 0.0)) if model.spec.get("bias_penalty_active") else 0.0
    lam_l = model.spec.get("locality_active", False)
    classification = base.task_type == "classification"
    best, best_opt, bad, history, ep = (math.inf, None, -1), None, 0, [], 0
    if keep_initial:
        initial = validation(model, X_val, y_val)
        if on_validation is not None:
            on_validation(0, initial, model, opt)
        best = (initial["val_criterion"], copy.deepcopy(model.state_dict()), 0)
        best_opt = copy.deepcopy(opt.state_dict())
    n = X.size(0)
    for ep in range(1, cc.epochs + 1):
        base.train()
        perm = torch.randperm(n, generator=g)
        tot = tot_task = tot_loc = 0.0
        nb = skipped = dist_excluded = self_retained = empty = zero_mass = tiny_mass = clipped = 0
        pre_sum: dict = {}
        pre_max: dict = {}
        task_norms = reg_norms = None
        batches = (perm.tensor_split(math.ceil(n / cc.batch_size)) if even_batches
                   else perm.split(cc.batch_size))
        for b in batches:
            r = model.retrieve(X[b], query_case_ids=b if use_ids else None, distance_exclusion=use_distance)
            task, sk = model.task_loss(r, y[b])
            skipped += sk
            with torch.no_grad():
                self_mask = b.to(base.case_ids.device)[:, None] == base.case_ids[: base.case_count()][None, :]
                if use_distance:
                    dist_excluded += int(((r["distances"] < LOO_DISTANCE) & ~self_mask).sum().item())
                kept = self_mask if r["excluded"] is None else (self_mask & ~r["excluded"])
                self_retained += int(kept.sum().item())
                empty += int((~r["support"].any(1)).sum().item())
                if classification:
                    zm, tm = true_mass_counts(model, r, y[b])
                    zero_mass += zm
                    tiny_mass += tm
            reg = None
            if lam_b:
                reg = model.bias_penalty(lam_b)
            if lam_l:
                term, L = model.locality(r, y[b])
                tot_loc += float(L.detach())
                reg = term if reg is None else reg + term
            if task_norms is None:  # first batch of the epoch: task and regulariser gradients separately
                gt = split_gradients(task, params_all)
                gr = split_gradients(reg, params_all)
                task_norms = group_norms(groups, {id(p): v for p, v in zip(params_all, gt)})
                reg_norms = group_norms(groups, {id(p): v for p, v in zip(params_all, gr)})
            loss = task if reg is None else task + reg
            opt.zero_grad()
            loss.backward()
            for name, ps in groups.items():
                v = _norm([p.grad for p in ps])
                pre_sum[name] = pre_sum.get(name, 0.0) + v
                pre_max[name] = max(pre_max.get(name, 0.0), v)
            total_norm = torch.nn.utils.clip_grad_norm_(clip_params, max_norm=cc.grad_clip)
            clipped += int(float(total_norm) > cc.grad_clip)
            opt.step()
            tot += float(loss.item())
            tot_task += float(task.item())
            nb += 1
        val = validation(model, X_val, y_val)
        if on_validation is not None:
            on_validation(ep, val, model, opt)
        criterion = val["val_criterion"]
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1), "train_task_loss": tot_task / max(nb, 1),
               "val_loss": criterion, **val, "n_cases": base.case_count(),
               "train_queries_left_out": skipped, "train_distance_excluded_pairs": dist_excluded,
               "train_self_retained_pairs": self_retained, "empty_rows": empty,
               "train_locality": tot_loc / max(nb, 1) if lam_l else None,
               "grad_task_norm": task_norms, "grad_reg_norm": reg_norms,
               "grad_preclip_norm_mean": {k: v / max(nb, 1) for k, v in pre_sum.items()},
               "grad_preclip_norm_max": pre_max, "clip_fraction": clipped / max(nb, 1), "batches": nb}
        if classification:
            rec.update(train_zero_true_mass=zero_mass / max(n, 1), train_tiny_true_mass=tiny_mass / max(n, 1),
                       train_zero_true_mass_count=zero_mass, train_tiny_true_mass_count=tiny_mass)
        history.append(rec)
        if criterion < best[0] - 1e-9:
            best, best_opt, bad = (criterion, copy.deepcopy(model.state_dict()), ep), copy.deepcopy(opt.state_dict()), 0
        else:
            bad += 1
            if bad > cc.patience:
                break
    if best[1] is not None:
        model.load_state_dict(best[1])
        base._invalidate_case_cache()
        opt.load_state_dict(best_opt)
    return opt, dict(best_epoch=best[2], best_val=best[0], epochs_run=ep, history=history)


def make_spec(family: str, switches: dict, params: dict, audit: dict, cc: CoreConfig, data: dict, seed: int) -> dict:
    task = data["task"]
    sw = dict(switches)
    if sw["pre_topk"] == TOPK:
        sw["pre_topk"] = int(params["top_k"])
    spec = dict(family=family, task=task, classes=data["classes"], seed=int(seed),
                n_features=int(data["X_train"].shape[1]), **sw, top_k=int(params["top_k"]),
                lambda_case_bias=float(cc.lambda_case_bias),
                bias_penalty_active=sw["bias_penalty"] != "none" and bool(cc.lambda_case_bias),
                lambda_expdist=float(audit.get("lambda_expdist", 0.0)),
                locality_active=(sw["locality"] != "off" and task == "regression"
                                 and float(audit.get("lambda_expdist", 0.0)) > 0),  # lambda 0: only all_fin
                loss_active=task == "classification" and sw["loss"] != "class_mass_floor",
                pre_topk_active=bool(sw["pre_topk"]),
                pattern_init_active=sw["pattern_init"] == "identical", loo_active=sw["loo"] != "id",
                normalizer_active=sw["normalizer"] != "softmax", weighting_active=sw["weighting"] != "leaky",
                sigma_y=None, mad_zero=None)
    if task == "regression":
        spec["sigma_y"], spec["mad_zero"] = robust_scale(data["y_train"])
    return spec


def fit(family: str, params: dict, data: dict, seed: int, epochs: int, patience: int,
        core_settings: Callable[[dict], dict], switches: dict | None = None):
    """Fit one candidate on the grid's train/validation dict (validation rows are only scored). ``core_settings`` is
    the grid's ``nnknn_core_settings`` (``lambda_case_bias`` passes through it; ``lambda_expdist`` is audit-only).
    ``switches`` overrides the family's (tests, and reproducing allcase_fix specs). Returns the model and its info."""
    task = data["task"]
    sw = check_switches(switches) if switches is not None else family_switches(family)
    core_params, audit = check_parameters(family, params, task, sw if switches is not None else None)
    data = dict(data, y_train=check_target(data["y_train"]), y_val=check_target(data["y_val"]))
    cc = CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience, **core_settings(core_params))
    spec = make_spec(family, sw, params, audit, cc, data, seed)
    model = build(data["X_train"], data["y_train"], cc, data["classes"], spec)
    opt, record = train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc)
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=opt.state_dict(),
                audit=dict(parameters=dict(audit), phase=FAMILIES.get(family, {}).get("phase"),
                           role=FAMILIES.get(family, {}).get("role")), **record)
    return model, info


@torch.no_grad()
def predict(model: AuditFix, X: torch.Tensor) -> np.ndarray:
    """The grid's prediction: probabilities [n, C] or values [n, 1] (``allcase_fix.predict`` through
    ``AuditFix.retrieve``: the mask and the normaliser apply at prediction too)."""
    return acf.predict(model, X)


@torch.no_grad()
def retrieval(model: AuditFix, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
    """Frozen retrieval for a reuse stage (pair random forest): ``allcase_fix.retrieval``."""
    return acf.retrieval(model, X, query_case_ids=query_case_ids, distance_exclusion=distance_exclusion)


@torch.no_grad()
def diagnostics(model: AuditFix, X: torch.Tensor, y: torch.Tensor) -> dict:
    """``allcase_fix.diagnostics`` plus, on the query rows ``X`` (the test stream): zero and tiny true-class mass
    shares, single-case (neff < 1.5) and empty rows, the per-class median neff, the share of queries whose top-1 case
    is not their nearest supported case, the bias std / tau, the support-restricted log-space NLL, and (regression)
    sigma_y, the MAD flag and the top-K excess in target units (mean_b sum_k w~ relu(|y_k - y| - 0.1 sigma_y)) with
    the audited locality value."""
    y = check_target(y)
    out = acf.diagnostics(model, X, y)
    base = model.base
    was = base.training
    base.eval()
    n = base.case_count()
    step = acf.eval_rows(n, max(base.feature_dim, base.cases.shape[1]))
    classification = base.task_type == "classification"
    zero = tiny = single = empty = not_nearest = 0
    neff_all, ls_tot, ls_m, excess, loc = [], 0.0, 0, [], []
    sigma = model.spec.get("sigma_y")
    if not classification and sigma is None:
        sigma, _ = robust_scale(base.labels[:n])
    for s in range(0, X.shape[0], step):
        xb, yb = X[s:s + step], y[s:s + step]
        r = model.retrieve(xb)
        w, d, sup = r["weights"], r["distances"], r["support"]
        neff = 1.0 / (w ** 2).sum(1)
        neff_all.append(neff)
        single += int((neff < SINGLE_CASE_NEFF).sum())
        empty += int((~sup.any(1)).sum())
        rows = torch.arange(xb.shape[0])
        top = w.argmax(1)
        nearest = d.masked_fill(~sup, float("inf")).min(1).values
        not_nearest += int((d[rows, top] > nearest).sum())
        if classification:
            zm, tm = true_mass_counts(model, r, yb)
            zero += zm
            tiny += tm
            ex = r["excluded"] if not model.topk_mask else ~sup
            if model.spec.get("normalizer", "softmax") == "softmax":
                loss, sk = acf.log_space_class_loss(r["scores"], ex, acf.case_labels(base, n), yb, base.tau)
                m = xb.shape[0] - sk
                ls_tot += float(loss) * m
                ls_m += m
        else:
            idx, wk, _ = post_topk(w, sup, int(model.spec.get("top_k", 10)))
            yc = model.case_values(n)[idx]
            gap = torch.relu((yc - yb.float().reshape(-1, 1)).abs() - EPS_SIGMA_MULTIPLIER * sigma)
            excess.append((wk * gap).sum(1))
            loc.append((wk * gap ** 2).sum(1))
    base.train(was)
    nq = max(int(X.shape[0]), 1)
    b = base.biases[:n]
    neff_cat = torch.cat(neff_all) if neff_all else torch.zeros(0)
    out.update(audit_spec={k: model.spec.get(k) for k in list(CONTROL) + ["top_k", "lambda_case_bias",
                                                                          "lambda_expdist", "bias_penalty_active",
                                                                          "locality_active"]},
               test_single_case_rows=single, test_single_case_share=single / nq, test_empty_rows=empty,
               test_top1_not_nearest_share=not_nearest / nq,
               bias_std_over_tau=float(b.std() / base.tau) if n > 1 else 0.0)
    if classification:
        cls = y.long()
        out.update(test_zero_true_mass_share=zero / nq, test_tiny_true_mass_share=tiny / nq,
                   test_neff_median_per_class={int(c): float(neff_cat[cls == c].median())
                                               for c in torch.unique(cls).tolist()},
                   test_nll_logspace_support=(ls_tot / ls_m) if ls_m else float("nan"))
    else:
        out.update(sigma_y=float(sigma), mad_zero=model.spec.get("mad_zero"),
                   test_topk_excess=float(torch.cat(excess).mean()) if excess else float("nan"),
                   test_locality_audited=float(torch.cat(loc).mean()) if loc else float("nan"))
    return out


def from_state(state: dict) -> AuditFix:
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
    model = AuditFix(spec, base)
    model.load_state_dict(weights)
    base._invalidate_case_cache()
    model.eval()
    return model
