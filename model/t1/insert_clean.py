"""Clean case insertion on the all-case NN-kNN (pure functions; no I/O except an optional recorded run).

Exploratory, our choice, not a PI decision (configs/t1/insert_clean_20261207_r760/DECLARATION.md). Driver:
tools/t1_insert_clean.py. The model is ``model.t1.allcase_fix.AllCaseFix`` with the control family ``nnknn_ac``
(leaky glocal weights, floored class-mass NLL / MSE, identity leave-one-out, plain bias penalty): the all-case
winner trained exactly as study allcase_fix_20261206_r760 trains it, but on 70% of the training rows.

* ``split_core``: the training rows split 70/30, stratified for classification when every class can be split,
  ``train_test_split(random_state=seed + CORE_SALT)``; both index lists sorted (training-row order kept).
* ``train``: ``allcase_fix.train`` with resume checkpoints (same operations in the same order; without a run it is
  that function bit for bit, tested).
* ``new_case_params`` / ``with_inserted``: the 30% rows appended as new cases without retraining; the new case's bias
  and glocal mixing row by rule ``mean`` (mean over stored cases of its class; regression: all cases) or ``nearest``
  (mean over the stored cases tied at the minimum learned distance, tie = within 1e-12; a copy of the nearest case when
  it is unique), as tools/t1_paper_extras.py does on the recorded units, here through ``AllCaseFix.retrieve``.
* ``without_cases``: random removal control (``compact_cases`` on a copy: softmax over the kept cases only).
* ``Retriever`` / ``extend_context``: the pair random-forest adapter inputs (model/t1/allcase_pair_adapter.py) for an
  AllCaseFix model, and for an enlarged or reduced case base with the core's feature scaling and class prior.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import numpy as np
import torch
import torch.nn as nn

from model.common.core import CoreConfig, make_optimizer
from model.t1 import allcase_fix as acf

FAMILY = "nnknn_ac"
CORE_FRAC = 0.7
CORE_SALT = 20261207
REMOVE_SALT = 20261208
REMOVE_FRACTION = 1 / 3
REMOVE_REPEATS = 5
RULES = ("mean", "nearest")
TIE_TOL = 1e-12
IDENTITY_TOL = 1e-6  # enlarged model: scores of the stored cases vs the core's


# ----------------------------------------------------------------------------- split


def _stratifiable(labels: np.ndarray, test_size: float) -> bool:
    _, counts = np.unique(labels, return_counts=True)
    n, k = len(labels), len(counts)
    n_test = int(np.ceil(test_size * n))
    return bool(counts.min() >= 2 and n_test >= k and n - n_test >= k)


def split_core(y_train, task_type: str, seed: int, core_frac: float = CORE_FRAC):
    """(core indices, insert indices, stratified) of the training rows: ``core_frac`` for the core, the rest
    inserted later; deterministic from the seed."""
    from sklearn.model_selection import train_test_split
    y = np.asarray(y_train.cpu() if isinstance(y_train, torch.Tensor) else y_train)
    n = len(y)
    if not 0.0 < core_frac < 1.0 or n < 4:
        raise ValueError(f"cannot split {n} training rows {core_frac:.2f}/{1 - core_frac:.2f}")
    strat = y.astype(np.int64) if task_type == "classification" and _stratifiable(y, 1.0 - core_frac) else None
    core, ins = train_test_split(np.arange(n), train_size=core_frac, random_state=int(seed) + CORE_SALT,
                                 stratify=strat)
    return np.sort(core), np.sort(ins), strat is not None


# ----------------------------------------------------------------------------- training


def train(model: acf.AllCaseFix, X, y, X_val, y_val, cc: CoreConfig, run=None):
    """``allcase_fix.train`` (same optimizer, batch order, losses, clipping, early stopping, best state restored) with
    resume checkpoints through ``run`` (a tracking Run, or None). The checkpoint holds the model and optimizer states,
    the best state, the patience counter, the history and the RNG (shuffle generator and torch's global generator)."""
    base = model.base
    opt = make_optimizer(base, cc)
    g = torch.Generator().manual_seed(cc.seed)
    distance_loo = model.spec["loo"] == "id_or_distance"
    best, best_opt, bad, history = (math.inf, None, -1), None, 0, []
    start, stopped = 1, False
    resumed = run.load_resume() if run is not None else None
    if resumed is not None:
        st = resumed.state
        base.load_state_dict(st["model"])
        base._invalidate_case_cache()
        opt.load_state_dict(st["optimizer"])
        best = (st["best_val"], st["best_state"], st["best_epoch"])
        best_opt, bad, history = st["best_opt"], st["bad"], list(st["history"])
        start, stopped = st["epoch"] + 1, st["stopped"]
        resumed.restore_rng({"shuffle": g})
    ep = start - 1
    n = X.size(0)
    for ep in range(start, cc.epochs + 1) if not stopped else ():
        base.train()
        perm = torch.randperm(n, generator=g)
        tot, nb, skipped, dist_excluded = 0.0, 0, 0, 0
        for s in range(0, n, cc.batch_size):
            b = perm[s:s + cc.batch_size]
            r = model.retrieve(X[b], query_case_ids=b, distance_exclusion=distance_loo)
            loss, sk = model.task_loss(r, y[b])
            skipped += sk
            if distance_loo:
                self_mask = b[:, None] == base.case_ids[: base.case_count()][None, :]
                dist_excluded += int(((r["distances"] < acf.LOO_DISTANCE) & ~self_mask).sum().item())
            if cc.lambda_case_bias:
                loss = loss + model.bias_penalty(cc.lambda_case_bias)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), max_norm=cc.grad_clip)
            opt.step()
            tot += float(loss.item())
            nb += 1
        val, val_skipped = acf.validation_loss(model, X_val, y_val)
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": val, "n_cases": base.case_count(),
               "train_queries_left_out": skipped, "val_queries_left_out": val_skipped,
               "train_distance_excluded_pairs": dist_excluded}
        history.append(rec)
        if val < best[0] - 1e-9:
            best, best_opt, bad = (val, copy.deepcopy(base.state_dict()), ep), copy.deepcopy(opt.state_dict()), 0
        else:
            bad += 1
        stopped = bad > cc.patience
        if run is not None:
            run.log_step(ep, {"train_loss": rec["train_loss"], "val_loss": val})
            if stopped or ep == cc.epochs or run.checkpoint_due(ep):
                run.save_resume(dict(model=base.state_dict(), optimizer=opt.state_dict(), best_val=best[0],
                                     best_state=best[1], best_epoch=best[2], best_opt=best_opt, bad=bad,
                                     history=history, epoch=ep, stopped=stopped),
                                step=ep, generators={"shuffle": g})
        if stopped:
            break
    if best[1] is not None:
        base.load_state_dict(best[1])
        base._invalidate_case_cache()
        opt.load_state_dict(best_opt)
    return opt, dict(best_epoch=best[2], best_val=best[0], epochs_run=ep, history=history)


def fit_core(params: dict, data: dict, seed: int, epochs: int, patience: int, core_settings, run=None):
    """``allcase_fix.fit`` for family ``nnknn_ac`` with the resumable ``train`` (the grid's ``fit_candidate`` seeds
    torch and numpy with the trial seed first; so does this)."""
    params = acf.check_parameters(FAMILY, params)
    torch.manual_seed(seed)
    np.random.seed(seed)
    task = data["task"]
    cc = CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience, **core_settings(params))
    spec = dict(family=FAMILY, task=task, classes=data["classes"], seed=int(seed),
                n_features=int(data["X_train"].shape[1]), **acf.SWITCHES[FAMILY],
                lambda_case_bias=float(cc.lambda_case_bias), bias_penalty_active=bool(cc.lambda_case_bias))
    model = acf.build(data["X_train"], data["y_train"], cc, data["classes"], spec)
    opt, record = train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc, run=run)
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=opt.state_dict(), **record)
    return model, info


# ----------------------------------------------------------------------------- scoring


@torch.no_grad()
def predict(model: acf.AllCaseFix, X) -> np.ndarray:
    """The grid's prediction (``allcase_fix.predict``): class probabilities [n, C] or values [n, 1], float64."""
    return np.asarray(acf.predict(model, X), dtype=np.float64)


def score(out: np.ndarray, y, task_type: str) -> dict:
    """err = wrong / n (classification) or standardized RMSE (regression); classification also the log loss of the
    grid (probabilities clipped at 1e-12, renormalised)."""
    yt = np.asarray(y.cpu() if isinstance(y, torch.Tensor) else y)
    if task_type == "classification":
        wrong = int((out.argmax(1) != yt.astype(np.int64)).sum())
        p = np.clip(out, 1e-12, None)
        p = p / p.sum(1, keepdims=True)
        nll = float(-np.log(p[np.arange(len(yt)), yt.astype(np.int64)]).mean())
        return {"err": wrong / len(yt), "wrong": wrong, "nll": nll, "n": int(len(yt))}
    rmse = float(np.sqrt(np.mean((out.reshape(-1) - yt.reshape(-1).astype(np.float64)) ** 2)))
    return {"err": rmse, "n": int(len(yt))}


# ----------------------------------------------------------------------------- insertion


@torch.no_grad()
def nearest_stored(model: acf.AllCaseFix, X) -> tuple[list[torch.Tensor], torch.Tensor]:
    """(tied set, minimum distance) per row of X under the model's learned distance (``retrieve``, eval mode, no
    exclusion): every stored-case index with distance <= the row minimum + ``TIE_TOL``."""
    base = model.base
    was = base.training
    base.eval()
    step = acf.eval_rows(base.case_count(), base.feature_dim)
    sets, dist = [], []
    for s in range(0, len(X), step):
        d = model.retrieve(X[s:s + step])["distances"]
        dmin = d.min(1).values
        tied = d <= dmin[:, None] + TIE_TOL
        sets += [row.nonzero().view(-1) for row in tied]
        dist.append(dmin)
    base.train(was)
    return sets, (torch.cat(dist) if dist else torch.empty(0))


@torch.no_grad()
def new_case_params(model: acf.AllCaseFix, X_new, y_new, rule: str) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """(bias [k], glocal row [k, S], info) of the new cases under ``rule`` (``mean`` or ``nearest``)."""
    base = model.base
    n = base.case_count()
    b = base.biases[:n].detach()
    G = base.glocal_weights[:n].detach()
    k = len(X_new)
    cls = base.task_type == "classification"
    nan = float("nan")
    info: dict = {}
    if rule == "mean":
        if cls:
            stored = base.labels[:n].argmax(1)
            yk = y_new.long().view(-1)
            bias, g, fb = torch.empty(k, dtype=b.dtype), torch.empty(k, G.shape[1], dtype=G.dtype), 0
            for c in yk.unique():
                tgt, sel = yk == c, stored == c
                if sel.any():
                    bias[tgt], g[tgt] = b[sel].mean(), G[sel].mean(0)
                else:
                    bias[tgt], g[tgt] = b.mean(), G.mean(0)
                    fb += int(tgt.sum())
            info["fallback_cases"] = fb
        else:
            bias, g = b.mean().expand(k).clone(), G.mean(0).expand(k, -1).clone()
    elif rule == "nearest":
        sets, dist = nearest_stored(model, X_new)
        bias = torch.stack([b[t].mean() for t in sets]) if k else torch.empty(0, dtype=b.dtype)
        g = torch.stack([G[t].mean(0) for t in sets]) if k else torch.empty(0, G.shape[1], dtype=G.dtype)
        sizes = np.array([len(t) for t in sets])
        info.update(dist_median=float(dist.double().median()) if k else nan,
                    tied_row_share=float((sizes > 1).mean()) if k else nan,
                    zero_dist_row_share=float((dist == 0).double().mean()) if k else nan,
                    max_ties=int(sizes.max()) if k else 0, mean_ties=float(sizes.mean()) if k else nan)
        if cls:
            stored = base.labels[:n].argmax(1)
            yk = y_new.long().view(-1)
            info["same_label_share"] = (float(np.mean([float((stored[t] == yk[j]).double().mean())
                                                       for j, t in enumerate(sets)])) if k else nan)
    else:
        raise ValueError(f"unknown insertion rule {rule!r}")
    return bias, g, info


@torch.no_grad()
def with_inserted(model: acf.AllCaseFix, X_new, y_new, bias, glocal) -> acf.AllCaseFix:
    """A copy whose case base holds the model's cases plus the new rows (appended slots, ids n..n+k-1) with the given
    biases and glocal rows; every learned parameter is unchanged and nothing is trained."""
    base = model.base
    n = base.case_count()
    if n != base.case_capacity():
        raise ValueError("expected a full case buffer")
    k = len(X_new)
    m = copy.deepcopy(base)
    if base.task_type == "classification":
        lab = torch.nn.functional.one_hot(y_new.long().view(-1), num_classes=base.labels.shape[1])
    else:
        lab = y_new.view(-1, 1)
    m._buffers["cases"] = torch.cat([base.cases, X_new.to(base.cases.dtype)])
    m._buffers["labels"] = torch.cat([base.labels, lab.to(base.labels.dtype)])
    m.biases = nn.Parameter(torch.cat([base.biases.detach(), bias.to(base.biases.dtype)]), requires_grad=False)
    m.negative_weights = nn.Parameter(torch.cat([base.negative_weights.detach(),
                                                 torch.ones(k, dtype=base.negative_weights.dtype)]),
                                      requires_grad=False)
    m.glocal_weights = nn.Parameter(torch.cat([base.glocal_weights.detach(), glocal.to(base.glocal_weights.dtype)]),
                                    requires_grad=False)
    nxt = int(base.next_case_id.item())
    m._buffers["case_ids"] = torch.cat([base.case_ids, torch.arange(nxt, nxt + k, dtype=base.case_ids.dtype)])
    m.next_case_id.fill_(nxt + k)
    m.set_active_case_count(n + k)
    m._invalidate_case_cache()
    return acf.AllCaseFix(model.spec, m).eval()


@torch.no_grad()
def without_cases(model: acf.AllCaseFix, keep: np.ndarray) -> acf.AllCaseFix:
    """A copy whose case base holds only the cases where ``keep`` is True (``compact_cases``)."""
    m = copy.deepcopy(model.base)
    m.compact_cases(torch.as_tensor(np.flatnonzero(keep)))
    m._invalidate_case_cache()
    return acf.AllCaseFix(model.spec, m).eval()


def removal_count(n: int, fraction: float = REMOVE_FRACTION) -> int:
    """floor(fraction * n), never more than n // 3."""
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError(f"remove fraction must lie in [0, 1], got {fraction!r}")
    return int(min(math.floor(float(fraction) * n + 1e-9), n // 3))


def removal_masks(n: int, m: int, seed: int, repeats: int = REMOVE_REPEATS) -> list[np.ndarray]:
    """Keep masks with ``m`` cases removed, ``default_rng([seed, REMOVE_SALT, repeat])``."""
    out = []
    for r in range(repeats):
        drop = np.random.default_rng([int(seed), REMOVE_SALT, r]).choice(n, m, replace=False)
        mask = np.ones(n, dtype=bool)
        mask[drop] = False
        out.append(mask)
    return out


@torch.no_grad()
def stored_scores_diff(core: acf.AllCaseFix, enlarged: acf.AllCaseFix, X) -> float:
    """max |scores of the stored cases in the enlarged model - the core's scores| on the rows X (nothing of the stored
    cases may change by the insertion)."""
    n = core.case_count()
    a = core.retrieve(X)["scores"]
    b = enlarged.retrieve(X)["scores"][:, :n]
    return float((a - b).abs().max()) if len(X) else 0.0


# ----------------------------------------------------------------------------- pair random-forest adapter inputs


class Retriever:
    """``allcase_pair_adapter.build_context``'s model interface for an AllCaseFix model (``retrieve(x,
    exclude_identical=False, query_case_ids=ids)``, ``cases``, ``labels``, ``case_ids``) over its active cases."""

    def __init__(self, model: acf.AllCaseFix):
        self.model = model
        n = model.case_count()
        self.cases = model.base.cases[:n]
        self.labels = model.base.labels[:n]
        self.case_ids = model.base.case_ids[:n]

    def eval(self):
        self.model.eval()
        return self

    def requires_grad_(self, flag: bool = True):
        self.model.requires_grad_(flag)
        return self

    def retrieve(self, x, exclude_identical: bool = False, query_case_ids=None):
        if exclude_identical:
            raise ValueError("all-case retrieval excludes by case id only")
        return self.model.retrieve(x, query_case_ids=query_case_ids)


@torch.no_grad()
def extend_context(context: dict, model: acf.AllCaseFix, X, y=None, *, batch_size: int = 128) -> dict:
    """The adapter context of ``context`` (built on the core) with the case base of ``model`` (the core with cases
    inserted or removed) and a ``test`` part of the rows X: ``case_z`` / ``case_targets`` of the model's active cases
    with the CORE's feature mean and std, the core's class prior and K. The forest is applied unchanged."""
    model.eval()
    kind = context["task_type"]
    K = int(min(context["K"], model.case_count() - 1))
    base = model.base
    n = base.case_count()
    labels_all = base.labels[:n].float()
    parts, raw_case = [], None
    for start in range(0, len(X), batch_size):
        r = model.retrieve(X[start:start + batch_size])
        if raw_case is None:
            raw_case = r["case_features"].cpu().numpy()
        w = r["weights"]
        p0_all = w @ labels_all
        if kind == "classification":
            p0_all = p0_all / p0_all.sum(1, keepdim=True).clamp_min(1e-12)
        wk, ik = w.topk(K, dim=1)
        parts.append(dict(query_z=r["query_features"].cpu().numpy(), indices=r["case_indices"][ik].cpu().numpy(),
                          w_raw=wk.double().cpu().numpy(), total=w.double().sum(1).cpu().numpy(),
                          p0_all=p0_all.double().cpu().numpy()))
    part = {k: np.concatenate([b[k] for b in parts]) for k in parts[0]}
    top = part["w_raw"].sum(1)
    if not np.all(top > 0):
        raise ValueError("a query has no positive retrieval weight in its top K")
    part["weights"] = part["w_raw"] / top[:, None]
    part["mass"] = top / part["total"]
    if y is not None:
        part["target"] = (y.cpu() if isinstance(y, torch.Tensor) else torch.as_tensor(y)).numpy()
    mean, std = context["feature_mean"], context["feature_std"]
    if context.get("feature_space") == "common_input":
        # OOF adapters share preprocessed input coordinates across independently
        # trained encoders. Retrieve with the model but bypass its embedding here.
        raw_case = base.cases[:n].cpu().numpy()
        part["query_z"] = X.cpu().numpy()
    targets = labels_all.cpu().numpy().astype(np.float64)
    part["query_z"] = ((part["query_z"] - mean) / std).astype(np.float32)
    part["p0"] = (part["weights"][..., None] * targets[part["indices"]]).sum(1)
    out = {k: v for k, v in context.items() if k not in ("train", "val", "test")}
    out.update(K=K, case_z=((raw_case - mean) / std).astype(np.float32), case_targets=targets.astype(np.float32),
               test=part)
    return out
