"""Retrieved-pairs forest adapter on dense all-case NN-kNN retrieval (pure functions, no I/O).

Heuzi's ar3 ``local_pair_random_forest`` (``tools/t1_pair_random_forest.py``) assumes masked top-k retrieval, where
the top-k neighbours hold all of the retrieval mass. All-case retrieval (``pre_topk_mask: false``) is a softmax over
every training case, so ``build_context`` keeps the K heaviest cases per query and two ways to apply the per-case
corrections (exploratory, our choice, not a PI decision; configs/t1/handoff_20261126/p5-pair-rf/DECLARATION.md):

* ``res`` (residual): ``final = p0_all + sum_{i in topK} w_i (a_i - s_i)``. ``p0_all`` is the recorded all-case
  retrieval prediction and ``w_i`` the raw all-case weights; cases outside the top K keep their own solution, so a
  forest that changes nothing reproduces retrieval exactly.
* ``ren`` (renormalised): Heuzi's rule unchanged on the top K with renormalised weights
  (``predict_pairs``): ``final = sum_{topK} w~_i a_i``. It also changes the base retrieval when the top K hold
  little of the mass.

Regression: ``a_i - s_i`` is the antisymmetric difference ``delta_i``. Classification: ``a_i`` is Heuzi's per-case
distribution (mass ``s`` on the case's class, ``1 - s`` spread over the other classes by the training prior) and
``s_i`` the case's one-hot label. Training pairs, forest fitting, pair prediction and metrics are Heuzi's functions,
reused unchanged.
"""
from __future__ import annotations

import numpy as np
import torch

from model.t1.pairwise_adaptation import classification_from_affinity, forest_pair_predict

MODES = ("res", "ren")  # tie order of the selection: res before ren


def per_case_distribution(affinity, anchor_targets, prior):
    """The per-case class distributions of ``classification_from_affinity`` (its L63-65), before they are averaged."""
    s = np.asarray(affinity, dtype=np.float64)
    target = np.asarray(anchor_targets, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    anchor_prior = (target * prior).sum(-1)
    per_case = (1 - s)[..., None] * prior / (1 - anchor_prior)[..., None]
    return per_case * (1 - target) + s[..., None] * target


def build_context(model, data, K, *, batch_size=128):
    """Frozen retrieval context of ``model`` on ``data`` with the K heaviest cases per query.

    Per split: ``query_z`` (train-standardised query representation), ``indices`` (top-K case indices),
    ``w_raw`` (their raw all-case weights), ``total`` (sum of all weights of the query), ``weights``
    (``w_raw`` renormalised: what ``retrieved_pairs``/``predict_pairs`` expect), ``mass`` (top-K share of the
    weight), ``p0_all`` (all-case retrieval prediction, as ``model.common.core.evaluate`` computes it), ``p0``
    (top-K renormalised retrieval, the ``ren`` base) and ``target``. Training queries are leave-one-out
    (``query_case_ids`` = row index): no positive-weight self pair.
    """
    model.eval()
    model.requires_grad_(False)
    kind = data.task_type
    n = len(data.y_train)
    if hasattr(model, "case_ids") and not torch.equal(model.case_ids.cpu(), torch.arange(n)):
        raise AssertionError("expected stable training row case IDs")
    if not torch.equal(model.cases.cpu(), data.X_train.cpu()):
        raise AssertionError("training cases are not aligned with data")
    K = int(min(K, n - 1))
    if K < 1:
        raise ValueError("K must be at least 1")
    labels_all = model.labels.float()
    context = dict(task_type=kind, K=K)
    raw_case = None
    for split in ("train", "val", "test"):
        X = getattr(data, "X_" + split)
        parts = []
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                x = X[start:start + batch_size]
                ids = torch.arange(start, start + len(x)) if split == "train" else None
                r = model.retrieve(x, exclude_identical=False, query_case_ids=ids)
                if raw_case is None:
                    if not torch.equal(r["case_indices"].cpu(), torch.arange(n)):
                        raise AssertionError("case order differs from training rows")
                    raw_case = r["case_features"].cpu().numpy()
                    context["case_targets"] = labels_all[r["case_indices"]].cpu().numpy()
                w = r["weights"]
                labels = labels_all[r["case_indices"]]
                p0_all = w @ labels
                if kind == "classification":
                    p0_all = p0_all / p0_all.sum(1, keepdim=True).clamp_min(1e-12)
                wk, ik = w.topk(K, dim=1)
                idx = r["case_indices"][ik]
                if ids is not None:
                    if ((idx == ids[:, None]) & (wk > 0)).any():
                        raise AssertionError("training self-case not excluded")
                    if (w[torch.arange(len(x)), ids] != 0).any():
                        raise AssertionError("training self-case has positive weight")
                parts.append(dict(query_z=r["query_features"].cpu().numpy(), indices=idx.cpu().numpy(),
                    w_raw=wk.double().cpu().numpy(), total=w.double().sum(1).cpu().numpy(),
                    p0_all=p0_all.double().cpu().numpy()))
        part = {k: np.concatenate([b[k] for b in parts]) for k in parts[0]}
        top = part["w_raw"].sum(1)
        if not np.all(top > 0):
            raise ValueError("a query has no positive retrieval weight in its top K")
        part["weights"] = part["w_raw"] / top[:, None]
        part["mass"] = top / part["total"]
        part["target"] = getattr(data, "y_" + split).cpu().numpy()
        context[split] = part
    mean, std = raw_case.astype(np.float64).mean(0), raw_case.astype(np.float64).std(0)
    std = np.where(std < 1e-6, 1., std)
    context["case_z"] = ((raw_case - mean) / std).astype(np.float32)
    context["feature_mean"], context["feature_std"] = mean, std
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    if kind == "classification":
        context["prior"] = targets.mean(0)
        if np.any(context["prior"] <= 0) or np.any(context["prior"] >= 1):
            raise ValueError("every class must occur in the training cases (and not alone)")
        if not np.array_equal(targets.argmax(1), context["train"]["target"]):
            raise AssertionError("case labels differ from training labels")
    else:
        context["prior"] = None
        if not np.array_equal(targets.reshape(-1).astype(np.float32), context["train"]["target"].reshape(-1)):
            raise AssertionError("case labels differ from training targets")
    for split in ("train", "val", "test"):
        part = context[split]
        part["query_z"] = ((part["query_z"] - mean) / std).astype(np.float32)
        part["p0"] = (part["weights"][..., None] * targets[part["indices"]]).sum(1)
    return context


def predict_modes(model, context, part, *, batch_size=256):
    """``{"res": ..., "ren": ...}`` of a fitted pair forest; one forest pass serves both modes.

    ``ren`` equals ``pairwise_adaptation.predict_pairs(model, context, part, family="pair_trees")`` exactly.
    """
    z = np.asarray(context["case_z"], dtype=np.float32)
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    kind = context["task_type"]
    out = {m: [] for m in MODES}
    for start in range(0, len(part["query_z"]), batch_size):
        sl = slice(start, start + batch_size)
        i, w = part["indices"][sl], np.asarray(part["weights"][sl], dtype=np.float64)
        q = np.asarray(part["query_z"][sl], dtype=np.float32)
        a = np.broadcast_to(q[:, None, :], (*i.shape, q.shape[-1])).reshape(-1, q.shape[-1]).copy()
        b = z[i].reshape(a.shape)
        values = forest_pair_predict(model, a, b, kind).reshape(i.shape)
        w_raw = np.asarray(part["w_raw"][sl], dtype=np.float64)
        p0_all = np.asarray(part["p0_all"][sl], dtype=np.float64)
        if kind == "classification":
            ren = classification_from_affinity(values, targets[i], w, context["prior"])
            dist = per_case_distribution(values, targets[i], context["prior"])
            share = w_raw / np.asarray(part["total"][sl], dtype=np.float64)[:, None]
            res = np.maximum(p0_all + (share[..., None] * (dist - targets[i])).sum(1), 0.)
            res = res / res.sum(1, keepdims=True).clip(1e-12)
        else:
            ren = np.asarray(part["p0"][sl], dtype=np.float64) + (w * values).sum(1, keepdims=True)
            res = p0_all + (w_raw * values).sum(1, keepdims=True)
        for name, value in (("res", res), ("ren", ren)):
            if not np.isfinite(value).all():
                raise ValueError("non-finite pair prediction")
            out[name].append(value)
    return {m: np.concatenate(v) for m, v in out.items()}


def selection_key(row):
    """Validation-only choice over (leaf candidate, mode): error, then task loss, then candidate id, then res < ren."""
    return (row["val_error"], row["val_task_loss"], row["candidate"], MODES.index(row["mode"]))
