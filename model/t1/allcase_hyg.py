"""The all-case ac core with training-loop hygiene only (family ``nnknn_ac_hyg``, Stage 1 arm S1-4) and with
duplicate-excluding leave-one-out (family ``nnknn_acd``, Stage 1 arm S1-7) of the 2026-12-13 SOTA-gap plan (study
sota_gap_20261213_r760).

Exploratory, our choice, not a PI decision (configs/t1/sota_gap_20261213/DECLARATION.md, plan
reports/2026-12-13-nnknn-vs-sota-diagnosis.md section 4.2). Opt-in: only a config or a Stage 1 job naming one of these
families reaches this module; every other family, every finished unit and every Table 1 code path are unchanged.
model/nnknn_model.py, model/common/core.py and model/t1/allcase_fix.py are used, never edited.

``nnknn_ac_hyg``: the model is ``allcase_fix.AllCaseFix`` with the ``nnknn_ac`` switches (leaky glocal weighting,
floored class-mass NLL, leave-one-out by id); what changes is the training loop, through four switches in the
candidate's parameters:

* ``stop_metric``: early stopping and best-state restore on the validation ``loss`` (the ac criterion,
  ``allcase_fix.validation_loss``) or on the validation ``error`` (error rate / RMSE, ties broken by the loss);
* ``case_bias``: the per-case biases are learned (ac) or frozen at the warm-start value (a constant shift of every
  score, which the softmax ignores: the same as no bias);
* ``learn_tau``: the temperature is the fixed ``tau`` (ac) or a learned log-scale parameter initialised at ``tau``
  (own Adam group at ``lr_case``, no weight decay; ``base.tau`` follows it after every step, so prediction and the
  explanation tools read the learned value);
* ``clip``: ``total_0.5`` (ac: one total-norm clip at 0.5 over every parameter), ``group_1.0`` (each optimizer group
  clipped to norm 1.0 on its own, so the per-case parameters no longer set the encoder's scale) or ``none``.

With ``stop_metric='loss'``, ``case_bias`` true, ``learn_tau`` false and ``clip='total_0.5'`` the loop is
``allcase_fix.train`` step for step (tested). The search space (wider tau, lr_case and S ranges than the ac grid) and
the 100-configuration random search live in tools/t1_sota_stage1.py.

``nnknn_acd``: ``allcase_fix.build`` and ``allcase_fix.train`` unchanged with the ac switches except ``loo =
'id_or_distance'`` (a stored case at learned distance below 1e-8 from a training query is also left out of that
query's neighbourhood: exact duplicates no longer reward a sharp kernel). The mechanism is ``allcase_fix``'s own
(``LOO_DISTANCE``); the same switch set is ``nnknn_aa_idd`` of the audit ablation (model/t1/audit_ablate.py), which ran
on the evaluation seeds with each task's fixed ac candidate. ``nnknn_acd`` is the Stage 1 arm on the development seeds
with the ac grid re-selected (no new code path: this module only names it).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from model.common.core import CoreConfig, build_model, make_optimizer
from model.t1 import allcase_fix as acf

FAMILY = "nnknn_ac_hyg"
ACD = "nnknn_acd"
FAMILIES = (FAMILY, ACD)
CLIPS = ("total_0.5", "group_1.0", "none")
STOP_METRICS = ("loss", "error")
HYGIENE_KEYS = ("learn_tau", "case_bias", "clip", "stop_metric")
AC_HYGIENE = dict(learn_tau=False, case_bias=True, clip="total_0.5", stop_metric="loss")  # the ac loop
GROUP_CLIP = 1.0
TOTAL_CLIP = 0.5  # CoreConfig.grad_clip of every T1 grid candidate
SWITCHES = {FAMILY: dict(acf.SWITCHES[acf.CONTROL]), ACD: dict(acf.SWITCHES[acf.CONTROL], loo="id_or_distance")}


# ----------------------------------------------------------------------------- parameters


def check_parameters(family: str, params: dict) -> tuple[dict, dict]:
    """(core parameters: the all-case grid's six keys, hygiene: the four switches). ``nnknn_acd`` takes the six keys
    only (its hygiene is the ac loop)."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    keys = set(acf.BASE_PARAMETERS) | (set(HYGIENE_KEYS) if family == FAMILY else set())
    if set(params) != keys:
        raise ValueError(f"{family} parameters must be exactly {sorted(keys)}, got {sorted(params)}")
    core = acf.check_parameters(acf.CONTROL, {k: params[k] for k in acf.BASE_PARAMETERS})
    if family == ACD:
        return core, dict(AC_HYGIENE)
    hyg = {k: params[k] for k in HYGIENE_KEYS}
    for k in ("learn_tau", "case_bias"):
        if not isinstance(hyg[k], bool):
            raise ValueError(f"{k} must be true or false")
    if hyg["clip"] not in CLIPS:
        raise ValueError(f"clip must be one of {CLIPS}")
    if hyg["stop_metric"] not in STOP_METRICS:
        raise ValueError(f"stop_metric must be one of {STOP_METRICS}")
    return core, hyg


# ----------------------------------------------------------------------------- the model


class HygFix(acf.AllCaseFix):
    """``AllCaseFix`` (same base model, distance, aggregation and reuse-stage retrieval) with an optional learned
    temperature ``log_tau``."""

    def __init__(self, spec: dict, base: nn.Module) -> None:
        super().__init__(spec, base)
        if spec.get("learn_tau"):
            self.log_tau = nn.Parameter(torch.tensor(math.log(float(base.tau)), dtype=torch.float32))

    def learned_tau(self) -> bool:
        return bool(self.spec.get("learn_tau"))

    def sync_tau(self) -> None:
        """``base.tau`` = the learned temperature (prediction, diagnostics and the explanation tools read it)."""
        if self.learned_tau():
            self.base.tau = float(self.log_tau.detach().exp())

    def retrieve(self, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
        if not self.learned_tau():
            return super().retrieve(X, query_case_ids=query_case_ids, distance_exclusion=distance_exclusion)
        # AllCaseFix.retrieve with the temperature as a tensor (gradient to log_tau); same masks and renormalisation
        base = self.base
        n = base.case_count()
        idx = torch.arange(n, device=X.device)
        q = acf.query_features(base, X)
        c = base._extract_features(idx)
        d = acf.weighted_distance(q, c, acf.effective_weights(base, self.weighting, n))
        excluded = (d < acf.LOO_DISTANCE) if distance_exclusion else None
        if query_case_ids is not None:
            qids = torch.as_tensor(query_case_ids, device=d.device).view(-1)
            if qids.numel() != X.shape[0]:
                raise ValueError("query_case_ids must have one ID per query")
            self_mask = qids[:, None] == base.case_ids[idx][None, :]
            excluded = self_mask if excluded is None else (excluded | self_mask)
        z = base.biases[idx].unsqueeze(0) - d
        s = z / self.log_tau.exp().clamp_min(1e-8)   # scaled before masking: no inf * 0 in log_tau's gradient
        s = s if excluded is None else s.masked_fill(excluded, float("-inf"))
        w = torch.softmax(s - s.max(dim=1, keepdim=True).values, dim=1)
        if excluded is not None:
            w = w.masked_fill(excluded, 0.0)
            denom = w.sum(dim=1, keepdim=True)
            all_zero = denom <= 0
            if all_zero.any():
                allowed = (~excluded).float()
                w = torch.where(all_zero, allowed / allowed.sum(dim=1, keepdim=True).clamp_min(1.0), w)
                denom = w.sum(dim=1, keepdim=True)
            w = w / denom.clamp_min(1e-12)
        return dict(scores=z, distances=d, weights=w, excluded=excluded, query_features=q, case_features=c,
                    case_indices=idx)


def build(X_train: torch.Tensor, y_train: torch.Tensor, cc: CoreConfig, classes, spec: dict) -> HygFix:
    """``allcase_fix.build`` (same RNG use, the knn_mean warm start); ``case_bias`` false freezes the biases."""
    built = acf.build(X_train, y_train, cc, classes, spec)
    model = HygFix(spec, built.base)
    if not spec["case_bias"]:
        model.base.biases.requires_grad_(False)
    return model


# ----------------------------------------------------------------------------- training


@torch.no_grad()
def validation(model: acf.AllCaseFix, X: torch.Tensor, y: torch.Tensor) -> dict:
    """``loss`` (the ac criterion ``allcase_fix.validation_loss``) and ``error`` (error rate / RMSE of
    ``allcase_fix.predict``)."""
    loss, _ = acf.validation_loss(model, X, y)
    pred = acf.predict_tensor(model, X)
    if model.base.task_type == "classification":
        err = float((pred.argmax(1) != y.long().view(-1)).double().mean())
    else:
        err = math.sqrt(float(((pred.double().view(-1) - y.double().view(-1)) ** 2).mean()))
    return dict(loss=float(loss), error=err)


def criterion_key(v: dict, metric: str) -> tuple:
    return (v["loss"],) if metric == "loss" else (v["error"], v["loss"])


def improved(new: tuple, best: tuple) -> bool:
    """``allcase_fix.train``'s rule on the loss (``val < best - 1e-9``); lexicographic for (error, loss)."""
    if len(new) == 1:
        return new[0] < best[0] - 1e-9
    if new[0] < best[0] - 1e-12:
        return True
    return abs(new[0] - best[0]) <= 1e-12 and new[1] < best[1] - 1e-9


def train(model: HygFix, X: torch.Tensor, y: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor, cc: CoreConfig,
          log_step=None):
    """``allcase_fix.train`` (optimizer groups, Adam weight decay, batch order, identity leave-one-out, bias penalty
    term, early stopping, best-state restore) with the hygiene switches of ``model.spec``. ``log_step(epoch, values)``
    (optional) receives each epoch's numbers."""
    base = model.base
    spec = model.spec
    opt = make_optimizer(base, cc)
    extras = [model.log_tau] if model.learned_tau() else []
    if extras:
        opt.add_param_group({"params": extras, "lr": cc.lr_case, "weight_decay": 0.0, "name": "tau"})
    clip_params = list(base.parameters()) + extras
    g = torch.Generator().manual_seed(cc.seed)
    distance_loo = spec["loo"] == "id_or_distance"
    metric = spec["stop_metric"]
    best_key = (math.inf,) if metric == "loss" else (math.inf, math.inf)
    best, best_opt, best_ep, best_val, bad, history, ep = None, None, -1, None, 0, [], 0
    n = X.size(0)
    for ep in range(1, cc.epochs + 1):
        base.train()
        perm = torch.randperm(n, generator=g)
        tot, nb, skipped, clipped = 0.0, 0, 0, 0
        for s in range(0, n, cc.batch_size):
            b = perm[s:s + cc.batch_size]
            r = model.retrieve(X[b], query_case_ids=b, distance_exclusion=distance_loo)
            loss, sk = model.task_loss(r, y[b])
            skipped += sk
            if cc.lambda_case_bias:
                loss = loss + model.bias_penalty(cc.lambda_case_bias)
            opt.zero_grad()
            loss.backward()
            if spec["clip"] == "total_0.5":
                norm = torch.nn.utils.clip_grad_norm_(clip_params, max_norm=cc.grad_clip)
                clipped += int(float(norm) > cc.grad_clip)
            elif spec["clip"] == "group_1.0":
                for group in opt.param_groups:
                    ps = [p for p in group["params"] if p.grad is not None]
                    if ps:
                        norm = torch.nn.utils.clip_grad_norm_(ps, max_norm=GROUP_CLIP)
                        clipped += int(float(norm) > GROUP_CLIP)
            opt.step()
            model.sync_tau()
            tot += float(loss.item())
            nb += 1
        val = validation(model, X_val, y_val)
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": val["loss"], "val_error": val["error"],
               "tau": float(base.tau), "n_cases": base.case_count(), "train_queries_left_out": skipped,
               "clipped_steps": clipped, "batches": nb}
        history.append(rec)
        if log_step is not None:
            log_step(ep, {k: v for k, v in rec.items() if k != "epoch"})
        key = criterion_key(val, metric)
        if improved(key, best_key):
            best_key, best_ep, best_val, bad = key, ep, val, 0
            best, best_opt = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
        else:
            bad += 1
            if bad > cc.patience:
                break
    if best is not None:
        model.load_state_dict(best)
        base._invalidate_case_cache()
        opt.load_state_dict(best_opt)
        model.sync_tau()
    return opt, dict(best_epoch=best_ep, best_val=best_val["loss"] if best_val else math.inf, best_scores=best_val,
                     stop_metric=metric, epochs_run=ep, history=history)


def make_spec(family: str, hyg: dict, cc: CoreConfig, data: dict, seed: int) -> dict:
    return dict(family=family, task=data["task"], classes=data["classes"], seed=int(seed),
                n_features=int(data["X_train"].shape[1]), **SWITCHES[family], **hyg,
                lambda_case_bias=float(cc.lambda_case_bias), bias_penalty_active=bool(cc.lambda_case_bias))


def fit(family: str, params: dict, data: dict, seed: int, epochs: int, patience: int,
        core_settings: Callable[[dict], dict], log_step=None):
    """Fit one candidate on the grid's train/validation dict. ``core_settings`` is the grid's ``nnknn_core_settings``
    (batch 64, lr_glocal = lr_case, lr_feature = lr_case / 10). ``nnknn_acd``: ``allcase_fix.build`` +
    ``allcase_fix.train`` with its switches. Returns the model and its info."""
    core, hyg = check_parameters(family, params)
    torch.manual_seed(seed)
    np.random.seed(seed)
    cc = CoreConfig(task_type=data["task"], seed=seed, epochs=epochs, patience=patience, **core_settings(core))
    spec = make_spec(family, hyg, cc, data, seed)
    if family == ACD:
        model = acf.build(data["X_train"], data["y_train"], cc, data["classes"], spec)
        opt, record = acf.train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc)
        if log_step is not None:
            for rec in record["history"]:
                log_step(rec["epoch"], {k: v for k, v in rec.items() if k != "epoch"})
    else:
        model = build(data["X_train"], data["y_train"], cc, data["classes"], spec)
        opt, record = train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc, log_step)
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=opt.state_dict(), **record)
    return model, info


@torch.no_grad()
def predict(model: acf.AllCaseFix, X: torch.Tensor) -> np.ndarray:
    """The grid's prediction: probabilities [n, C] or values [n, 1] (``allcase_fix.predict``)."""
    return acf.predict(model, X)


@torch.no_grad()
def retrieval(model: acf.AllCaseFix, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
    """Frozen retrieval for a reuse stage (pair random forest): ``allcase_fix.retrieval``."""
    return acf.retrieval(model, X, query_case_ids=query_case_ids, distance_exclusion=distance_exclusion)


def from_state(state: dict) -> acf.AllCaseFix:
    """Rebuild a trained model from a unit's ``model`` state (``{model_state, info}``): an ``AllCaseFix`` for
    ``nnknn_acd``, a ``HygFix`` (learned temperature restored into ``base.tau``) for ``nnknn_ac_hyg``."""
    info, weights = state["info"], state["model_state"]
    spec = info["spec"]
    core = dict(info["core"])
    core["mlp_dims"] = tuple(core["mlp_dims"])
    cc = dataclasses.replace(CoreConfig(**core), bias_init="manual")
    labels = weights["base.labels"]
    y = labels.argmax(1) if spec["task"] == "classification" else labels.reshape(-1)
    base = build_model(weights["base.cases"], y, cc, spec["classes"])
    base.case_default_bias = float(info["case_default_bias"])
    model = HygFix(spec, base) if spec["family"] == FAMILY else acf.AllCaseFix(spec, base)
    model.load_state_dict(weights)
    base._invalidate_case_cache()
    if isinstance(model, HygFix):
        model.sync_tau()
    model.eval()
    return model
