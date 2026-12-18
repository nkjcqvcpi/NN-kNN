"""All-case NN-kNN retrieval with and without the fixes of the 2026-12-03 mathematics audit (``tools/t1_grid_search.py``
families ``nnknn_ac``, ``nnknn_acg``, ``nnknn_acl``, ``nnknn_acr``, ``nnknn_acf``, ``nnknn_acft``).

Exploratory, our choice, not a PI decision (configs/t1/allcase_fix_20261206/DECLARATION.md). Opt-in: only a grid config
whose ``families`` name one of these families reaches this module; every other family and every Table 1 code path are
unchanged and never import it. The shared core files (model/nnknn_model.py, model/common/core.py) are used, never edited.

Every family is ONE code path (``AllCaseFix``) over the grid's all-case ``nnknn`` candidate (``CoreConfig`` through
``nnknn_core_settings``, ``pre_topk_mask`` false: softmax over every eligible case), with four switches:

* ``weighting`` -- the effective per-case feature weights ``W`` [N, D] over the shared patterns ``F`` [S, D]
  (``glocal_weightor.feature_weights``) and the per-case mixing ``G`` [N, S] (``glocal_weights``):
  ``leaky``: ``leaky_relu(G, 0.001) @ leaky_relu(F, 0.001)`` (the maintained GlocalFeatureWeight; entries can be negative);
  ``relu``: ``relu(G) @ relu(F)`` (the minimal clamp at zero);
  ``glocal_fix``: ``softmax(G, -1) @ (softplus(F) / mean_d softplus(F))`` (audit decision of 2026-12-04: positive,
  mean-one patterns mixed with simplex proportions, so every case's weights are non-negative with mean one);
* ``loss`` (classification only) -- ``class_mass_floor``: the maintained floored class-mass NLL
  (``classification_class_mass_loss``); ``log_space``: ``-logsumexp(log_softmax(scores / tau)[same class])`` over the
  eligible cases, averaged over the queries that have an eligible case of their own class (the others carry no
  gradient under either loss and are left out and counted); regression is MSE under both;
* ``loo`` (training queries only) -- ``id``: the query's own case is excluded by its stable id (as
  ``core.train_retrieval``); ``id_or_distance``: also every case at learned distance below ``1e-8``;
* ``bias_penalty`` -- ``plain``: ``lambda * mean(b ** 2)`` (as ``core.train_retrieval``); ``centred``:
  ``lambda * mean((b - mean b) ** 2)``; ``lambda`` is ``CoreConfig.lambda_case_bias`` (0 in every T1 grid candidate,
  so either penalty is inert there; ``info['spec']['bias_penalty_active']`` records it).

Families: ``nnknn_ac`` = leaky/class_mass_floor/id/plain (the control: standard all-case training, the same function as
``build_model`` + ``train_retrieval``), ``nnknn_acg`` = glocal_fix only, ``nnknn_acl`` = log_space only (classification
only: on regression it equals the control and is refused), ``nnknn_acr`` = relu only, ``nnknn_acf`` = every fix,
``nnknn_acft`` = ``nnknn_acf`` (its temperature is re-selected by the grid; the code path is the same).

The distance is the model's own elementwise form ``sqrt(relu(sum_d W_nd (q_d - c_nd) ** 2))`` (``NN_KNN_Model.retrieve``),
batched over queries; no matrix expansion, so non-negative weights give exactly non-negative squared distances and an
exact input duplicate is at distance exactly 0.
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
from model.common.geometry import active_case_features
from model.nnknn_model import classification_class_mass_loss, normalize_cases

FAMILIES = ("nnknn_ac", "nnknn_acg", "nnknn_acl", "nnknn_acr", "nnknn_acf", "nnknn_acft")
CONTROL = "nnknn_ac"
BASE_PARAMETERS = frozenset({"pre_topk_mask", "representation", "top_k", "lr_case", "glocal_fw_set_num", "tau"})
SWITCHES = {
    "nnknn_ac": dict(weighting="leaky", loss="class_mass_floor", loo="id", bias_penalty="plain"),
    "nnknn_acg": dict(weighting="glocal_fix", loss="class_mass_floor", loo="id", bias_penalty="plain"),
    "nnknn_acl": dict(weighting="leaky", loss="log_space", loo="id", bias_penalty="plain"),
    "nnknn_acr": dict(weighting="relu", loss="class_mass_floor", loo="id", bias_penalty="plain"),
    "nnknn_acf": dict(weighting="glocal_fix", loss="log_space", loo="id_or_distance", bias_penalty="centred"),
    "nnknn_acft": dict(weighting="glocal_fix", loss="log_space", loo="id_or_distance", bias_penalty="centred"),
}
CLASSIFICATION_ONLY = frozenset({"nnknn_acl"})
LEAKY_SLOPE = 0.001  # GlocalFeatureWeight
LOO_DISTANCE = 1e-8  # audit: exclude a stored case whose learned distance is below 1e-8 (NN_KNN_Model.retrieve's eps)
COLLAPSE_DISTANCE = 1e-8  # diagnostics: a "collapsed" (query, case) pair
EVAL_ROWS = 512  # query rows per evaluation chunk (core.evaluate's batch), fewer on wide case bases
ELEMENT_BUDGET = 1 << 25  # [rows, cases, dims] elements per evaluation chunk (128 MB in float32)


def check_parameters(family: str, params: dict) -> dict:
    """The candidate's parameters: exactly the all-case grid's six keys, ``pre_topk_mask`` false."""
    if family not in SWITCHES:
        raise ValueError(f"unknown all-case fix family {family!r}")
    if set(params) != BASE_PARAMETERS:
        raise ValueError(f"{family} parameters must be exactly {sorted(BASE_PARAMETERS)}, got {sorted(params)}")
    if params["pre_topk_mask"] is not False:
        raise ValueError(f"{family} is all-case retrieval: pre_topk_mask must be false")
    if not float(params["tau"]) > 0:
        raise ValueError("tau must be positive")
    return dict(params)


def check_core(base) -> None:
    """The configuration this module implements (the grid's all-case nnknn: CoreConfig.to_model_kwargs)."""
    cfg = base.config
    if (cfg.get("case_score_mode") != "bias_minus_distance" or base.case_normalizer != "softmax"
            or not base.normalize_over_cases or cfg.get("pre_topk_mask", False)
            or base.feature_distance_metric is not None or base.glocal_weightor is None
            or base.momentum_encoder is not None or getattr(base, "mcb_normalize_embeddings", False)
            or base.nn_cdh is not None or getattr(base, "classification_adapter", None) is not None
            or base.sampling_cases_flag or base.top_k_mode):
        raise ValueError("allcase_fix implements the grid's all-case nnknn core only (bias_minus_distance, softmax "
                         "over every case, glocal weighting, no MCB, no adapter, no case sampling)")


# ----------------------------------------------------------------------------- weights and distance


def effective_weights(base, weighting: str, n: int | None = None) -> torch.Tensor:
    """[n, D] effective feature weights of the first ``n`` case slots (default: the active cases)."""
    n = base.case_count() if n is None else int(n)
    raw_f = base.glocal_weightor.feature_weights  # [S, D]
    raw_g = base.glocal_weights[torch.arange(n, device=raw_f.device)]  # [n, S], indexed as NN_KNN_Model.retrieve
    if weighting == "leaky":  # GlocalFeatureWeight.forward, same operations in the same order
        pos_f = F.leaky_relu(raw_f, negative_slope=LEAKY_SLOPE)
        pos_g = F.leaky_relu(raw_g, negative_slope=LEAKY_SLOPE)
        return torch.matmul(pos_g, pos_f)
    if weighting == "relu":
        return torch.matmul(torch.relu(raw_g), torch.relu(raw_f))
    if weighting == "glocal_fix":
        patterns = F.softplus(raw_f)
        patterns = patterns / patterns.mean(dim=-1, keepdim=True)
        return torch.matmul(torch.softmax(raw_g, dim=-1), patterns)
    raise ValueError(f"unknown weighting {weighting!r}")


def weighted_distance(q: torch.Tensor, c: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """[B, N] ``sqrt(relu(sum_d W_nd (q_bd - c_nd) ** 2))``: NN_KNN_Model.retrieve's elementwise form."""
    B, N = q.shape[0], c.shape[0]
    el = (q.unsqueeze(1).expand(-1, N, -1) - c.unsqueeze(0).expand(B, -1, -1)) ** 2
    el = el * W.unsqueeze(0)
    return torch.sqrt(torch.relu(torch.sum(el, dim=-1)))


def fast_distance(q: torch.Tensor, c: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Recompute every ambiguous pair by subtraction, even in large duplicate clusters."""
    from model.t1.audit_radius import matrix_distance
    return matrix_distance(q, c, W)


def eval_rows(n_cases: int, dims: int, *, fast_distance: bool = False) -> int:
    if fast_distance:
        # Limit the number of query-case pairs, independent of feature width.
        return max(1, min(1024, (1 << 22) // max(1, n_cases)))
    return max(1, min(EVAL_ROWS, ELEMENT_BUDGET // max(1, n_cases * dims)))


def query_features(base, X: torch.Tensor) -> torch.Tensor:
    return X if base.feature_extractor is None else base.feature_extractor(X)


def case_labels(base, n: int) -> torch.Tensor:
    """Class index of every case (classification) from the one-hot label buffer."""
    return base.labels[:n].argmax(1)


@torch.no_grad()
def knn_mean_bias(base, weighting: str, k: int, *, fast: bool = False) -> float:
    """``core.kth_neighbor_learned_distance`` (mean k-th nearest non-self learned distance, identity excludes the
    self pair) with the family's own weights, row chunks within ``ELEMENT_BUDGET``; for ``leaky`` the same value
    as ``build_model``'s (the same row-wise operations)."""
    if k < 1:
        raise ValueError("k must be positive")
    feats = active_case_features(base)
    n = feats.shape[0]
    if n < 2:
        return 0.0
    W = effective_weights(base, weighting, n)
    step = eval_rows(n, feats.shape[1], fast_distance=fast)
    distance = fast_distance if fast else weighted_distance
    kk = min(k, n - 1)
    # Reduce each block to one radius per case before moving to the next.
    r = feats.new_empty(n)
    for start in range(0, n, step):
        part = feats[start:start + step]
        D = distance(part, feats, W)
        D[:, start:start + len(part)].fill_diagonal_(float("inf"))
        r[start:start + step] = torch.topk(D, kk, dim=1, largest=False).values[:, -1]
        del D
    r = r[torch.isfinite(r)]
    return float(r.mean().item()) if r.numel() else 0.0


# ----------------------------------------------------------------------------- the model


class AllCaseFix(nn.Module):
    """A plain all-case NN_KNN_Model (``base``: its cases are the training rows in order) and the family's switches
    (``spec``). ``state_dict`` and ``info['spec']``/``info['core']`` are everything prediction needs (``from_state``)."""

    def __init__(self, spec: dict, base: nn.Module) -> None:
        super().__init__()
        self.spec = dict(spec)
        self.base = base
        check_core(base)

    @property
    def weighting(self) -> str:
        return self.spec["weighting"]

    def case_count(self) -> int:
        return self.base.case_count()

    def weights(self) -> torch.Tensor:
        return effective_weights(self.base, self.weighting)

    def retrieve(self, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
        """The retrieval step over every active case (training rows in order): ``scores`` z = b - d, ``distances``,
        ``weights`` (softmax over the eligible cases at temperature tau, post-mask renormalised exactly as
        NN_KNN_Model.retrieve), ``excluded`` (None or [B, N]), ``query_features``, ``case_features``."""
        base = self.base
        n = base.case_count()
        idx = torch.arange(n, device=X.device)
        q = query_features(base, X)
        c = base._extract_features(idx)
        d = weighted_distance(q, c, effective_weights(base, self.weighting, n))
        excluded = (d < LOO_DISTANCE) if distance_exclusion else None
        if query_case_ids is not None:
            qids = torch.as_tensor(query_case_ids, device=d.device).view(-1)
            if qids.numel() != X.shape[0]:
                raise ValueError("query_case_ids must have one ID per query")
            self_mask = qids[:, None] == base.case_ids[idx][None, :]
            excluded = self_mask if excluded is None else (excluded | self_mask)
        z = base.biases[idx].unsqueeze(0) - d
        zm = z if excluded is None else z.masked_fill(excluded, float("-inf"))
        w = normalize_cases(zm, normalizer="softmax", tau=base.tau, dim=1)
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

    def aggregate(self, w: torch.Tensor, *, matmul: bool = False, normalise: bool = True) -> torch.Tensor:
        """Class mass (normalised unless ``normalise`` is false) [B, C] or weighted value [B, 1] of weights ``w``
        [B, N] over the first N cases: NN_KNN_Model.forward's form (``matmul=False``) or core.evaluate's
        (``matmul=True``; regression differs by float rounding only)."""
        base = self.base
        n = w.shape[1]
        labels = base.labels[torch.arange(n, device=w.device)]
        if base.task_type == "classification":
            p = torch.matmul(w, labels.to(w.dtype))
            return p / p.sum(dim=1, keepdim=True).clamp_min(1e-12) if normalise else p
        labels = labels.view(-1, 1)
        if matmul:
            return w @ labels.float()
        return (w.unsqueeze(2) * labels.unsqueeze(0).expand(w.shape[0], -1, 1)).sum(dim=1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Prediction on query rows (no exclusion: queries are not cases)."""
        return self.aggregate(self.retrieve(X)["weights"])

    # -- losses

    def task_loss(self, r: dict, y: torch.Tensor, *, matmul: bool = False) -> tuple[torch.Tensor, int]:
        """(loss, number of queries left out): the family's loss on one retrieval ``r``."""
        base = self.base
        if base.task_type != "classification":
            pred = self.aggregate(r["weights"], matmul=matmul)
            return torch.mean((pred.view(-1) - y.float().view(-1)) ** 2), 0
        if self.spec["loss"] == "class_mass_floor":
            return classification_class_mass_loss(self.aggregate(r["weights"], matmul=matmul), y), 0
        return log_space_class_loss(r["scores"], r["excluded"], case_labels(base, r["scores"].shape[1]), y, base.tau)

    def bias_penalty(self, lam: float) -> torch.Tensor:
        b = self.base.biases[: self.base.case_count()]
        if self.spec["bias_penalty"] == "centred":
            return lam * ((b - b.mean()) ** 2).mean()
        return lam * (b ** 2).mean()


def log_space_class_loss(scores: torch.Tensor, excluded: torch.Tensor | None, labels: torch.Tensor, y: torch.Tensor,
                         tau: float) -> tuple[torch.Tensor, int]:
    """Mean over the queries with an eligible case of their own class of ``-logsumexp(log_attention[same class])``,
    ``log_attention = log_softmax(scores / tau)`` over the eligible cases (the audit's classification loss); the
    other queries are left out (returned count). No query left: a zero loss connected to the graph."""
    same = labels[None, :] == y.long()[:, None]
    eligible_same = same if excluded is None else (same & ~excluded)
    rows = eligible_same.any(1)
    skipped = int((~rows).sum().item())
    if not bool(rows.any()):
        return scores.sum() * 0.0, skipped
    s = scores[rows] / max(float(tau), 1e-8)
    if excluded is not None:
        s = s.masked_fill(excluded[rows], float("-inf"))
    log_att = torch.log_softmax(s, dim=1)
    nll = -torch.logsumexp(log_att.masked_fill(~same[rows], float("-inf")), dim=1)
    return nll.mean(), skipped


# ----------------------------------------------------------------------------- build, train, predict


def build(X_train: torch.Tensor, y_train: torch.Tensor, cc: CoreConfig, classes, spec: dict) -> AllCaseFix:
    """``build_model`` (same RNG use) with the knn_mean bias warm start computed by ``knn_mean_bias`` with the
    family's own weights (memory-bounded; for the control the value build_model would compute)."""
    if cc.bias_init != "knn_mean":
        raise ValueError("allcase_fix uses the grid's knn_mean bias warm start")
    base = build_model(X_train, y_train, dataclasses.replace(cc, bias_init="manual"), classes)
    init_bias = knn_mean_bias(base, spec["weighting"], cc.bias_init_k, fast=spec.get("fast_distance", False))
    with torch.no_grad():
        base.biases.fill_(init_bias)
    base.case_default_bias = init_bias
    base.t1_bias_init = {"rule": cc.bias_init, "k": cc.bias_init_k, "value": init_bias}
    return AllCaseFix(spec, base)


@torch.no_grad()
def validation_loss(model: AllCaseFix, X: torch.Tensor, y: torch.Tensor) -> tuple[float, int]:
    """Early-stopping criterion: the family's own loss on the validation rows (no exclusion), in eval mode and
    ``core.evaluate``'s chunks and aggregation (control: exactly ``evaluate(...)['loss_pre']``)."""
    base = model.base
    was = base.training
    base.eval()
    n, dims = base.case_count(), base.feature_dim
    step = eval_rows(n, dims, fast_distance=model.spec.get("fast_distance", False))
    if base.task_type == "classification" and model.spec["loss"] == "log_space":
        total, kept, skipped = 0.0, 0, 0
        for s in range(0, X.shape[0], step):
            r = model.retrieve(X[s:s + step])
            loss, sk = model.task_loss(r, y[s:s + step])
            m = (X[s:s + step].shape[0] - sk)
            total += float(loss) * m
            kept += m
            skipped += sk
        out = total / kept if kept else float("inf")
    else:
        preds = torch.cat([model.aggregate(model.retrieve(X[s:s + step])["weights"], matmul=True, normalise=False)
                           for s in range(0, X.shape[0], step)])
        if base.task_type == "classification":
            p = preds / preds.sum(1, keepdim=True).clamp_min(1e-12)
            out = float(classification_class_mass_loss(p, y).item())
        else:
            out = float(torch.mean((preds.view(-1) - y.float().view(-1)) ** 2).item())
        skipped = 0
    base.train(was)
    return out, skipped


def train(model: AllCaseFix, X: torch.Tensor, y: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor,
          cc: CoreConfig):
    """``core.train_retrieval`` (no checkpoint hook, no resume, best state restored) through ``AllCaseFix``: the same
    optimizer groups, batch order, identity LOO, bias penalty term, gradient clipping and early stopping on the
    validation criterion, with the family's switches."""
    base = model.base
    opt = make_optimizer(base, cc)
    g = torch.Generator().manual_seed(cc.seed)
    distance_loo = model.spec["loo"] == "id_or_distance"
    best, best_opt, bad, history, ep = (math.inf, None, -1), None, 0, [], 0
    n = X.size(0)
    for ep in range(1, cc.epochs + 1):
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
                dist_excluded += int(((r["distances"] < LOO_DISTANCE) & ~self_mask).sum().item())
            if cc.lambda_case_bias:
                loss = loss + model.bias_penalty(cc.lambda_case_bias)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base.parameters(), max_norm=cc.grad_clip)
            opt.step()
            tot += float(loss.item())
            nb += 1
        val, val_skipped = validation_loss(model, X_val, y_val)
        rec = {"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": val, "n_cases": base.case_count(),
               "train_queries_left_out": skipped, "val_queries_left_out": val_skipped,
               "train_distance_excluded_pairs": dist_excluded}
        history.append(rec)
        if val < best[0] - 1e-9:
            best, best_opt, bad = (val, copy.deepcopy(base.state_dict()), ep), copy.deepcopy(opt.state_dict()), 0
        else:
            bad += 1
            if bad > cc.patience:
                break
    if best[1] is not None:
        base.load_state_dict(best[1])
        base._invalidate_case_cache()
        opt.load_state_dict(best_opt)
    return opt, dict(best_epoch=best[2], best_val=best[0], epochs_run=ep, history=history)


def fit(family: str, params: dict, data: dict, seed: int, epochs: int, patience: int,
        core_settings: Callable[[dict], dict]):
    """Fit one candidate on the grid's train/validation dict (validation rows are only scored). ``core_settings`` is
    the grid's ``nnknn_core_settings``. Returns the model and its info (``core``, ``spec``, training record)."""
    params = check_parameters(family, params)
    task = data["task"]
    if family in CLASSIFICATION_ONLY and task != "classification":
        raise ValueError(f"{family}: the log-space class loss changes classification only; on a {task} task the "
                         "family equals nnknn_ac and is not run")
    cc = CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience, **core_settings(params))
    spec = dict(family=family, task=task, classes=data["classes"], seed=int(seed),
                n_features=int(data["X_train"].shape[1]), **SWITCHES[family],
                lambda_case_bias=float(cc.lambda_case_bias), bias_penalty_active=bool(cc.lambda_case_bias))
    model = build(data["X_train"], data["y_train"], cc, data["classes"], spec)
    opt, record = train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc)
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=opt.state_dict(), **record)
    return model, info


@torch.no_grad()
def predict_tensor(model: AllCaseFix, X: torch.Tensor) -> torch.Tensor:
    base = model.base
    was = base.training
    base.eval()
    step = eval_rows(base.case_count(), base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
    out = torch.cat([model(X[s:s + step]) for s in range(0, X.shape[0], step)])
    base.train(was)
    return out


@torch.no_grad()
def predict(model: AllCaseFix, X: torch.Tensor) -> np.ndarray:
    """The grid's prediction: probabilities [n, C] or values [n, 1]."""
    return predict_tensor(model, X).detach().cpu().numpy()


@torch.no_grad()
def retrieval(model: AllCaseFix, X: torch.Tensor, *, query_case_ids=None, distance_exclusion: bool = False) -> dict:
    """Frozen retrieval for a reuse stage on top of a recorded unit (pair random-forest adapter, case-based CDH):
    ``weights`` [B, N] over the training cases in order (``aggregate(weights)`` is the unit's prediction),
    ``distances``, ``scores``, ``query_features`` [B, D'], ``case_features`` [N, D'], ``case_indices``. Training rows
    as queries: pass ``query_case_ids`` (their row index) for leave-one-out."""
    base = model.base
    was = base.training
    base.eval()
    step = eval_rows(base.case_count(), base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
    parts = []
    for s in range(0, X.shape[0], step):
        ids = None if query_case_ids is None else torch.as_tensor(query_case_ids).view(-1)[s:s + step]
        parts.append(model.retrieve(X[s:s + step], query_case_ids=ids, distance_exclusion=distance_exclusion))
    base.train(was)
    out = {k: torch.cat([p[k] for p in parts]) for k in ("weights", "distances", "scores", "query_features")}
    out.update(case_features=parts[0]["case_features"], case_indices=parts[0]["case_indices"])
    return out


@torch.no_grad()
def diagnostics(model: AllCaseFix, X: torch.Tensor, y: torch.Tensor) -> dict:
    """Recorded with every evaluation unit (``trial['allcase_fix_diagnostics']``): the effective weights (share of
    negative entries, share of cases with one, share of exactly zero entries, share of cases whose whole row is <= 0,
    i.e. at distance 0 from every query; most negative entry / mean entry), and on the query rows ``X`` (the
    test stream): the share of queries whose top-1 case (highest attention) is at learned distance < 1e-8 without
    being an exact input duplicate of the query, the share of collapsed pairs among the non-duplicate (query, case)
    pairs, the median effective neighbour count 1 / sum w^2, and the NLL (classification: the grid's log loss of the
    renormalised class mass clipped at 1e-12; also its log-space value over the queries with a case of their class)."""
    base = model.base
    was = base.training
    base.eval()
    n = base.case_count()
    W = model.weights()
    cases = base.cases[:n]
    step = eval_rows(n, max(base.feature_dim, cases.shape[1]))
    top1_collapsed = dup_pairs = collapsed_pairs = top1_dup = 0
    neff, probs, logspace = [], [], []
    for s in range(0, X.shape[0], step):
        xb = X[s:s + step]
        r = model.retrieve(xb)
        d, w = r["distances"], r["weights"]
        dup = (xb.unsqueeze(1) == cases.unsqueeze(0)).all(-1)  # [B, N] exact input duplicates
        coll = d < COLLAPSE_DISTANCE
        top = w.argmax(1)
        rows = torch.arange(xb.shape[0])
        top_dup = dup[rows, top]
        top1_collapsed += int((coll[rows, top] & ~top_dup).sum())
        top1_dup += int(top_dup.sum())
        dup_pairs += int(dup.sum())
        collapsed_pairs += int((coll & ~dup).sum())
        neff.append(1.0 / (w ** 2).sum(1))
        if base.task_type == "classification":
            probs.append(model.aggregate(w))
            loss, _ = log_space_class_loss(r["scores"], None, case_labels(base, n), y[s:s + step], base.tau)
            m = xb.shape[0] - int((~(case_labels(base, n)[None, :] == y[s:s + step].long()[:, None]).any(1)).sum())
            logspace.append((float(loss) * m, m))
    base.train(was)
    nq = int(X.shape[0])
    out = dict(weighting=model.weighting, n_cases=n, n_queries=nq, w_entries=int(W.numel()),
               w_neg_entry_share=float((W < 0).float().mean()), w_cases_any_neg_share=float((W < 0).any(1).float().mean()),
               w_zero_entry_share=float((W == 0).float().mean()),
               w_cases_all_nonpositive_share=float((W <= 0).all(1).float().mean()),
               w_min_over_mean=float(W.min() / W.mean()) if float(W.mean()) != 0 else float("nan"),
               w_row_mean_min=float(W.mean(1).min()), w_row_mean_max=float(W.mean(1).max()),
               test_top1_collapsed=top1_collapsed, test_top1_collapsed_share=top1_collapsed / max(nq, 1),
               test_top1_duplicate=top1_dup, test_pairs_duplicate=dup_pairs,
               test_pairs_collapsed_nondup=collapsed_pairs,
               test_pairs_collapsed_nondup_share=collapsed_pairs / max(nq * n - dup_pairs, 1),
               test_neff_median=float(torch.cat(neff).median()) if neff else float("nan"))
    if base.task_type == "classification":
        p = torch.cat(probs).double().clamp_min(1e-12)
        p = p / p.sum(1, keepdim=True)
        out["test_nll"] = float(-torch.log(p[torch.arange(nq), y.long()]).mean())
        tot, m = sum(a for a, _ in logspace), sum(b for _, b in logspace)
        out["test_nll_logspace"] = tot / m if m else float("nan")
        out["test_nll_logspace_queries"] = m
    else:
        out["test_nll"] = None  # no predictive variance: regression has no NLL here
    return out


def from_state(state: dict) -> AllCaseFix:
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
    model = AllCaseFix(spec, base)
    model.load_state_dict(weights)
    base._invalidate_case_cache()
    model.eval()
    return model
