"""Gated adaptation on top of the all-case retrieved-pairs forest adapter (pure functions, no I/O).

Exploratory, our choice, not a PI decision (configs/t1/handoff_20261126/p6-pair-gate/DECLARATION.md). The design is
the collaborator's "Three gating variants" / "Preferred prediction rule" / "Gate inputs and training proposal" of
reports/ADAPTATION_HANDOFF_2026-11-27.md; the deviations are listed in the declaration.

Prediction rule (per query, K retrieved cases, gate ``g_i`` in {0, 1})::

    final = base + sum_i g_i * c_i ,   c_i = coef_i * (a_i - s_i)

which is ``sum_i w_i [(1 - g_i) s_i + g_i a_i]`` written around the retrieval prediction ``base``. With the modes of
model/t1/allcase_pair_adapter.py: ``res`` has ``base = p0_all`` (all-case retrieval) and ``coef`` the raw all-case
weights (classification: divided by the query's total weight); ``ren`` has ``base = p0`` (renormalised top-K
retrieval) and ``coef`` the renormalised weights. A closed gate keeps the case's original solution and its weight; all
closed is the mode's base (retrieval only in ``res`` mode, the truncated top-K base in ``ren`` mode; the driver
records retrieval only as a separate ``retrieval`` row), all open the ungated forest prediction (asserted).

Classification: ``a_i`` is Heuzi's per-case distribution, ``s_i`` the one-hot label; the combined vector is clamped at
zero and renormalised exactly as ``predict_modes`` does (a no-op up to rounding: base + any subset of corrections is a
distribution). Loss: squared error (regression, train-standardised units) or cross-entropy of the final class vector.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import torch
from torch import nn

from model.t1.allcase_pair_adapter import per_case_distribution
from model.t1.pairwise_adaptation import forest_pair_predict, pair_features

N_FOLDS = 5
VARIANTS = ("ungated", "closed", "query_gate", "pair_gate", "agree_gate", "oracle_query", "oracle_pair")
LEARNED = ("query_gate", "pair_gate")
ORACLES = ("oracle_query", "oracle_pair")
RETRIEVAL = "retrieval"  # non-gated reference row: the all-case retrieval-only prediction p0_all
AGREE_THRESHOLDS = (0., .5, .6, .7, .8, .9, 1.)
GATE = dict(hidden=(32, 16), lr=1e-3, epochs=300, batch_queries=256, hard_threshold=.5)
EPS = 1e-8          # a correction / prediction change larger than this is "non-negligible" (as metrics' 1e-8)
LOSS_EPS = 1e-10    # loss differences at or below this are ties
IDENTITY_ATOL = 1e-9


# ----------------------------------------------------------------------------- cross-fitting


def assign_folds(n, n_folds=N_FOLDS, seed=0):
    """Fold of every training row, assigned before any pair is built: a seeded permutation dealt round-robin."""
    if n < n_folds:
        raise ValueError("fewer training rows than folds")
    folds = np.empty(n, dtype=np.int64)
    folds[np.random.default_rng(seed).permutation(n)] = np.arange(n) % n_folds
    return folds


def folds_digest(folds):
    return hashlib.sha256(json.dumps(list(map(int, folds))).encode()).hexdigest()


def restricted_part(context, W, rows, allowed, K):
    """Retrieval of training queries ``rows`` whose anchors may only be the cases in ``allowed`` (bool, n cases).

    ``W`` holds the recorded all-case (leave-one-out) weights of every training query over every case (float32, as
    ``build_context`` sees them). The K heaviest allowed cases are kept and renormalised as the tool does for its
    top K; ``total`` stays the context's recorded all-case total and ``p0_all`` the full LOO retrieval prediction (the retrieval model
    is never refit), ``p0`` is the renormalised base over the kept cases. Training query ids are kept in ``query_ids``.
    """
    rows = np.asarray(rows, dtype=np.int64)
    allowed = np.asarray(allowed, dtype=bool)
    if K > int(allowed.sum()) - 1:
        raise ValueError("fewer allowed anchors than K")
    w = torch.from_numpy(np.ascontiguousarray(W[rows], dtype=np.float32))
    masked = w.clone()
    masked[:, torch.from_numpy(~allowed)] = -1.
    masked[torch.arange(len(rows)), torch.from_numpy(rows)] = -1.  # never the query itself
    wk, ik = masked.topk(K, dim=1)
    if (wk < 0).any():
        raise AssertionError("a restricted query selected a forbidden anchor")
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    w_raw = wk.double().numpy()
    top = w_raw.sum(1)
    if not np.all(top > 0):
        raise ValueError("a query has no positive retrieval weight among its allowed anchors")
    train = context["train"]
    part = dict(query_ids=rows, query_z=np.asarray(train["query_z"])[rows], indices=ik.numpy().astype(np.int64),
                w_raw=w_raw, total=np.asarray(train["total"], dtype=np.float64)[rows], p0_all=np.asarray(train["p0_all"])[rows],
                target=np.asarray(train["target"])[rows])
    part["weights"] = w_raw / top[:, None]
    part["mass"] = top / part["total"]
    part["p0"] = (part["weights"][..., None] * targets[part["indices"]]).sum(1)
    return part


def fold_parts(context, W, folds, k, K):
    """(forest-training part, held-out part) of fold ``k``: the forest part's queries and anchors are both outside
    fold k; the held-out queries (fold k) retrieve their anchors only outside fold k."""
    outside = folds != k
    return (restricted_part(context, W, np.flatnonzero(outside), outside, K),
            restricted_part(context, W, np.flatnonzero(~outside), outside, K))


def part_pairs(context, part):
    """``alternative_adaptation.retrieved_pairs`` for a part whose queries are training rows ``part["query_ids"]``
    (same formula; ``query_index`` holds training row ids, so the self check is on ids)."""
    qid = np.asarray(part["query_ids"])
    n, k = part["indices"].shape
    local, ci = np.repeat(np.arange(n), k), part["indices"].reshape(-1)
    weight = np.asarray(part["weights"], dtype=np.float64).reshape(-1)
    keep = weight > 0
    local, ci, weight = local[keep], ci[keep], weight[keep]
    qi = qid[local]
    if np.any(qi == ci) or not np.allclose(np.bincount(local, weights=weight, minlength=n), 1., atol=1e-6):
        raise ValueError("retrieved pairs violate self-exclusion or equal query mass")
    targets = context["case_targets"]
    target = ((targets[qi].argmax(1) == targets[ci].argmax(1)).astype(np.float32)[:, None]
              if context["task_type"] == "classification" else targets[qi] - targets[ci])
    return dict(a=np.asarray(part["query_z"])[local], b=context["case_z"][ci], target=target.astype(np.float32),
                weight=(weight / weight.mean()).astype(np.float32), query_index=qi, case_index=ci)


def full_part(context):
    """The tool's own training part with ``query_ids`` (row index)."""
    return dict(context["train"], query_ids=np.arange(len(context["train"]["target"])))


# ----------------------------------------------------------------------------- forest proposals


def _positive_column(classes):
    classes = np.asarray(classes)
    return int(np.flatnonzero(classes == 1)[0]) if 1 in classes else None


def _tree_values(tree, x_ab, x_ba, kind, column):
    if kind == "classification":
        if column is None:
            return np.zeros(len(x_ab))
        return .5 * (tree.predict_proba(x_ab)[:, column] + tree.predict_proba(x_ba)[:, column])
    return .5 * (tree.predict(x_ab) - tree.predict(x_ba))


def leaf_tables(forest, train_pairs, n_cases):
    """Per tree: (training pair rows, distinct query-role examples) reaching every node, from the rows the forest was
    fitted on (both directions; the query role of a reversed row is its case)."""
    x = np.concatenate((pair_features(train_pairs["a"], train_pairs["b"]),
                        pair_features(train_pairs["b"], train_pairs["a"]))).astype(np.float32)
    role = np.concatenate((train_pairs["query_index"], train_pairs["case_index"])).astype(np.int64)
    out = []
    for tree in forest.estimators_:
        leaves = tree.apply(x).astype(np.int64)
        size = tree.tree_.node_count
        rows = np.bincount(leaves, minlength=size).astype(np.float64)
        uniq = np.unique(leaves * n_cases + role)
        distinct = np.bincount(uniq // n_cases, minlength=size).astype(np.float64)
        out.append((rows, distinct))
    return out


def proposals(forest, context, part, train_pairs, *, batch_size=256):
    """Cached forest proposals of every (query, retrieved case) pair of ``part``.

    ``values``: the forest's pair output exactly as ``predict_modes`` uses it (regression delta, classification
    same-class affinity); ``tree_std``: std over trees of the per-tree output; ``agree``: fraction of trees on the
    forest's side (regression: sign of the mean delta; classification: affinity >= 0.5, our interpretation);
    ``support_rows`` / ``support_distinct``: mean over trees and both directions of the training pair rows / distinct
    query-role examples in the reached leaf; ``distance``: query-to-case Euclidean distance in the frozen,
    train-standardised representation (the forest's input space).
    """
    kind = context["task_type"]
    z = np.asarray(context["case_z"], dtype=np.float32)
    tables = leaf_tables(forest, train_pairs, len(z))
    column = _positive_column(forest.classes_) if kind == "classification" else None
    keys = ("values", "tree_std", "agree", "support_rows", "support_distinct", "distance")
    out = {k: [] for k in keys}
    for start in range(0, len(part["query_z"]), batch_size):
        sl = slice(start, start + batch_size)
        i = part["indices"][sl]
        q = np.asarray(part["query_z"][sl], dtype=np.float32)
        a = np.broadcast_to(q[:, None, :], (*i.shape, q.shape[-1])).reshape(-1, q.shape[-1]).copy()
        b = z[i].reshape(a.shape)
        values = forest_pair_predict(forest, a, b, kind)
        x_ab, x_ba = pair_features(a, b).astype(np.float32), pair_features(b, a).astype(np.float32)
        per_tree = np.stack([_tree_values(t, x_ab, x_ba, kind, column) for t in forest.estimators_])
        if kind == "classification":
            agree = ((per_tree >= .5) == (values >= .5)[None]).mean(0)
        else:
            agree = (np.sign(per_tree) == np.sign(values)[None]).mean(0)
        rows = np.zeros(len(a))
        distinct = np.zeros(len(a))
        for tree, (r, d) in zip(forest.estimators_, tables):
            for x in (x_ab, x_ba):
                leaf = tree.apply(x)
                rows += r[leaf]
                distinct += d[leaf]
        n_sum = 2 * len(forest.estimators_)
        for k, v in (("values", values), ("tree_std", per_tree.std(0)), ("agree", agree),
                     ("support_rows", rows / n_sum), ("support_distinct", distinct / n_sum),
                     ("distance", np.linalg.norm(a.astype(np.float64) - b, axis=1))):
            out[k].append(np.asarray(v, dtype=np.float64).reshape(i.shape))
    return {k: np.concatenate(v) for k, v in out.items()}


def decompose(context, part, values, mode):
    """dict(base (n, C), c / s / a (n, K, C), coef (n, K)) with ``final = combine(base, c, g)``."""
    kind = context["task_type"]
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    s = targets[part["indices"]]
    values = np.asarray(values, dtype=np.float64)
    if mode == "res":
        base = np.asarray(part["p0_all"], dtype=np.float64)
        coef = np.asarray(part["w_raw"], dtype=np.float64)
        if kind == "classification":
            coef = coef / np.asarray(part["total"], dtype=np.float64)[:, None]
    elif mode == "ren":
        base = np.asarray(part["p0"], dtype=np.float64)
        coef = np.asarray(part["weights"], dtype=np.float64)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    if kind == "classification":
        a = per_case_distribution(values, s, context["prior"])
    else:
        a = s + values[..., None]
    return dict(base=base, c=coef[..., None] * (a - s), s=s, a=a, coef=coef)


def combine(base, c, gate, kind):
    """``base + sum_i g_i c_i``; ``gate`` (n, K) per pair or (n,) per query (applied to every pair of the query)."""
    gate = np.asarray(gate, dtype=np.float64)
    if gate.ndim == 1:
        gate = np.broadcast_to(gate[:, None], c.shape[:2])
    out = base + (gate[..., None] * c).sum(1)
    if kind == "classification":
        out = np.maximum(out, 0.)
        out = out / out.sum(1, keepdims=True).clip(1e-12)
    return out


def check_identities(base, c, ungated, kind, *, atol=IDENTITY_ATOL):
    """All gates open reproduces the ungated forest prediction, all closed the retrieval base."""
    n, k = c.shape[:2]
    opened = combine(base, c, np.ones((n, k)), kind)
    closed = combine(base, c, np.zeros((n, k)), kind)
    if not np.allclose(opened, ungated, atol=atol, rtol=0):
        raise AssertionError(f"all-open gate differs from the ungated forest by {np.abs(opened - ungated).max():.3e}")
    ref = base if kind == "regression" else base / base.sum(1, keepdims=True).clip(1e-12)
    if not np.allclose(closed, ref, atol=atol, rtol=0):
        raise AssertionError("all-closed gate differs from retrieval")
    return float(np.abs(opened - ungated).max())


# ----------------------------------------------------------------------------- losses


def query_loss(pred, target, kind):
    """Per-query loss of final predictions (n, C): squared error or cross-entropy."""
    pred = np.asarray(pred, dtype=np.float64)
    if kind == "classification":
        t = np.asarray(target).astype(int)
        return -np.log(np.clip(pred[np.arange(len(t)), t], 1e-12, 1.))
    return np.square(pred[:, 0] - np.asarray(target, dtype=np.float64).reshape(-1))


def torch_loss(pred, target, kind):
    """Loss of predictions ``pred`` (..., C) for targets broadcast over the leading query axis."""
    if kind == "classification":
        idx = target.long().view(-1, *([1] * (pred.dim() - 2)), 1).expand(*pred.shape[:-1], 1)
        return -torch.log(pred.gather(-1, idx).squeeze(-1).clamp(1e-12, 1.))
    return (pred[..., 0] - target.view(-1, *([1] * (pred.dim() - 2)))).square()


def local_expectation_surrogate(p, z, base, c, target, kind):
    """Sum over cases of (1 - p_i) sg(C_off_i) + p_i sg(C_on_i), mean over queries, and the sampled loss.

    ``p``, ``z``: (B, S) probabilities and sampled decisions; ``base`` (B, C); ``c`` (B, S, C). ``C_off_i`` / ``C_on_i``
    are the final-query losses with case i off / on while the other sampled decisions are held fixed.
    """
    with torch.no_grad():
        total = base + (z[..., None] * c).sum(1)
        off = total[:, None, :] - z[..., None] * c
        on = off + c
        c_off, c_on = torch_loss(off, target, kind), torch_loss(on, target, kind)
        sampled = torch_loss(total, target, kind)
    surrogate = ((1 - p) * c_off + p * c_on).sum(1).mean()
    return surrogate, sampled.mean()


# ----------------------------------------------------------------------------- gate inputs


def neighbourhood(context, part, prop):
    """The four query statistics shared by every case of the query: nearest distance, weighted mean distance,
    activation concentration (sum of squared renormalised top-K weights) and target disagreement among the
    retrieved cases (regression: weighted std of case targets; classification: 1 - weighted majority share)."""
    w = np.asarray(part["weights"], dtype=np.float64)
    d = prop["distance"]
    s = np.asarray(context["case_targets"], dtype=np.float64)[part["indices"]]
    if context["task_type"] == "classification":
        disagreement = 1. - (w[..., None] * s).sum(1).max(1)
    else:
        mean = (w * s[..., 0]).sum(1)
        disagreement = np.sqrt(np.maximum((w * np.square(s[..., 0] - mean[:, None])).sum(1), 0.))
    return np.stack((d.min(1), (w * d).sum(1), np.square(w).sum(1), disagreement), 1)


PAIR_FEATURES = {
    "regression": ("distance", "weight", "delta", "tree_std", "sign_agreement", "log_support_rows",
                   "log_support_distinct", "nb_nearest", "nb_wmean_distance", "nb_concentration", "nb_disagreement"),
    "classification": ("distance", "weight", "max_abs_change", "own_class_change", "tree_std", "side_agreement",
                       "log_support_rows", "log_support_distinct", "nb_nearest", "nb_wmean_distance",
                       "nb_concentration", "nb_disagreement")}
QUERY_FEATURES = {
    "regression": ("nb_nearest", "nb_wmean_distance", "nb_concentration", "nb_disagreement", "agg_correction",
                   "agg_tree_std"),
    "classification": ("nb_nearest", "nb_wmean_distance", "nb_concentration", "nb_disagreement",
                       "agg_max_abs_change", "agg_change_on_base_class", "agg_tree_std")}


def gate_features(context, part, prop, dec):
    """(pair features (n, K, F), query features (n, F')): inference inputs only (no query target).
    The pair's weight is ``coef``, the weight its correction is applied with."""
    kind = context["task_type"]
    base, c, s, a, coef = (dec[k] for k in ("base", "c", "s", "a", "coef"))
    w = np.asarray(part["weights"], dtype=np.float64)
    nb = neighbourhood(context, part, prop)
    k = c.shape[1]
    nb_pair = np.broadcast_to(nb[:, None, :], (len(nb), k, nb.shape[1]))
    change = a - s
    support = (np.log1p(prop["support_rows"]), np.log1p(prop["support_distinct"]))
    if kind == "classification":
        own = (change * s).sum(-1)
        pair = np.stack((prop["distance"], coef, np.abs(change).max(-1), own, prop["tree_std"], prop["agree"],
                         *support), -1)
        agg = c.sum(1)
        base_class = base.argmax(1)
        query = np.column_stack((nb, np.abs(agg).max(1), agg[np.arange(len(agg)), base_class],
                                 (w * prop["tree_std"]).sum(1)))
    else:
        pair = np.stack((prop["distance"], coef, change[..., 0], prop["tree_std"], prop["agree"], *support), -1)
        query = np.column_stack((nb, c.sum(1)[:, 0], (w * prop["tree_std"]).sum(1)))
    return np.concatenate((pair, nb_pair), -1), query


def standardiser(x):
    flat = np.asarray(x, dtype=np.float64).reshape(-1, x.shape[-1])
    mean, std = flat.mean(0), flat.std(0)
    return mean, np.where(std < 1e-8, 1., std)


# ----------------------------------------------------------------------------- learned gate


class GateMLP(nn.Module):
    """Shared gate: one logit per slot (a retrieved pair, or the whole query)."""

    def __init__(self, n_features, hidden=GATE["hidden"]):
        super().__init__()
        layers, width = [], n_features
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU()]
            width = h
        self.net = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


def _tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64)


def hard_gates(model, x, mean, std, threshold=GATE["hard_threshold"]):
    with torch.no_grad():
        p = model(_tensor((x - mean) / std)).numpy()
    return (p > threshold).astype(np.float64), p


def train_gate(train, val, kind, *, seed, hidden=GATE["hidden"], lr=GATE["lr"], epochs=GATE["epochs"],
               batch_queries=GATE["batch_queries"], log=None):
    """Fit one shared gate with the local-expectation surrogate; the checkpoint is the epoch with the lowest
    deterministic hard-gated (p > 0.5) VALIDATION loss (ties: earliest epoch).

    ``train`` / ``val``: dicts with ``x`` (n, S, F) inputs, ``base`` (n, C), ``c`` (n, S, C) and ``target`` (n,).
    S = K for the pair gate, S = 1 (the aggregated correction) for the query gate. Only these two splits are seen.
    """
    mean, std = standardiser(train["x"])
    g = torch.Generator().manual_seed(int(seed))
    torch.manual_seed(int(seed))
    model = GateMLP(train["x"].shape[-1], hidden).double()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    x, base, c = _tensor((train["x"] - mean) / std), _tensor(train["base"]), _tensor(train["c"])
    y = torch.as_tensor(np.asarray(train["target"], dtype=np.float64).reshape(-1))
    n = len(x)

    def hard_loss(split):
        gate, p = hard_gates(model, split["x"], mean, std)
        pred = combine(split["base"], split["c"], gate, kind)
        return float(query_loss(pred, split["target"], kind).mean()), float(gate.mean())

    history, best = [], None
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(n, generator=g)
        surrogates, sampled = [], []
        for start in range(0, n, batch_queries):
            idx = order[start:start + batch_queries]
            p = model(x[idx])
            z = torch.bernoulli(p.detach(), generator=g)
            surrogate, sampled_loss = local_expectation_surrogate(p, z, base[idx], c[idx], y[idx], kind)
            opt.zero_grad()
            surrogate.backward()
            opt.step()
            surrogates.append(float(surrogate.detach()) * len(idx))
            sampled.append(float(sampled_loss) * len(idx))
        model.eval()
        train_hard, train_open = hard_loss(train)
        val_hard, val_open = hard_loss(val)
        rec = dict(epoch=epoch, surrogate=sum(surrogates) / n, sampled_loss=sum(sampled) / n,
                   train_hard_loss=train_hard, train_open_rate=train_open, val_hard_loss=val_hard,
                   val_open_rate=val_open)
        history.append(rec)
        if log is not None:
            log(epoch, rec)
        if best is None or val_hard < best["val_hard_loss"]:
            best = dict(epoch=epoch, val_hard_loss=val_hard,
                        state={k: v.detach().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best["state"])
    model.eval()
    return model, dict(mean=mean, std=std, selected_epoch=best["epoch"], val_hard_loss=best["val_hard_loss"],
                       history=history)


# ----------------------------------------------------------------------------- non-learned gates


def agree_gates(agree, threshold):
    return (np.asarray(agree) >= threshold).astype(np.float64)


def choose_agree_threshold(val, kind, thresholds=AGREE_THRESHOLDS):
    """Threshold of ``agree_gate`` on VALIDATION only: lowest task loss, then error, then the lower threshold."""
    options = []
    for t in thresholds:
        pred = combine(val["base"], val["c"], agree_gates(val["agree"], t), kind)
        options.append(dict(threshold=float(t), val_task_loss=float(query_loss(pred, val["target"], kind).mean()),
                            val_error=error_of(pred, val["target"], kind)))
    chosen = min(options, key=lambda o: (o["val_task_loss"], o["val_error"], o["threshold"]))
    return chosen, options


def oracle_query_gates(base, c, target, kind):
    """Upper bound (uses the target): open the query iff its full correction lowers its loss."""
    closed = query_loss(combine(base, c, np.zeros(len(base)), kind), target, kind)
    opened = query_loss(combine(base, c, np.ones(len(base)), kind), target, kind)
    return (opened < closed - LOSS_EPS).astype(np.float64)


def _greedy(base, c, target, kind, start):
    gate = np.array(start, dtype=np.float64)
    current = query_loss(combine(base, c, gate, kind), target, kind)
    n, k = gate.shape
    for _ in range(2 * k + 1):
        trial = np.empty((n, k))
        for i in range(k):
            flipped = gate.copy()
            flipped[:, i] = 1 - flipped[:, i]
            trial[:, i] = query_loss(combine(base, c, flipped, kind), target, kind)
        j = trial.argmin(1)
        better = trial[np.arange(n), j] < current - LOSS_EPS
        if not better.any():
            break
        rows = np.flatnonzero(better)
        gate[rows, j[rows]] = 1 - gate[rows, j[rows]]
        current = np.where(better, trial[np.arange(n), j], current)
    return gate, current


def oracle_pair_gates(base, c, target, kind):
    """Upper bound (uses the target): greedy best-improvement single-pair flips, started from all closed and from all
    open; per query the better of the two ends (ties: the all-closed start). Never worse than either reference."""
    n, k = c.shape[:2]
    g0, l0 = _greedy(base, c, target, kind, np.zeros((n, k)))
    g1, l1 = _greedy(base, c, target, kind, np.ones((n, k)))
    take = l1 < l0 - LOSS_EPS
    return np.where(take[:, None], g1, g0)


# ----------------------------------------------------------------------------- metrics


def error_of(pred, target, kind):
    pred = np.asarray(pred)
    if kind == "classification":
        return float((pred.argmax(1) != np.asarray(target).astype(int)).mean())
    return float(np.sqrt(query_loss(pred, target, kind).mean()))


def prediction_metrics(pred, target, kind):
    """Error, task loss, n and (classification) wrong count / log loss of a plain prediction."""
    t = np.asarray(target)
    out = dict(test_error=error_of(pred, t, kind), test_task_loss=float(query_loss(pred, t, kind).mean()), n=len(t))
    if kind == "classification":
        out["wrong"] = int((np.asarray(pred).argmax(1) != t.astype(int)).sum())
        out["test_log_loss"] = out["test_task_loss"]
    else:
        out["test_rmse"] = out["test_error"]
    return out


def variant_metrics(pred, gate, dec, ungated, target, kind):
    """Per-unit diagnostics of one gated prediction (test split). ``gate`` per pair (n, K) or per query (n,);
    ``dec`` from ``decompose``. Direction: a query's applied change (non-negligible: > EPS) is wrong when it does
    not move the prediction toward the target (regression: change * (y - base) <= 0; classification: it does not
    raise the true class's probability); a pair's when its correction does not move the case's own solution toward
    the query target (same rule on a_i - s_i)."""
    base, c, s, a = (dec[k] for k in ("base", "c", "s", "a"))
    gate = np.asarray(gate, dtype=np.float64)
    pair_gate = np.broadcast_to(gate[:, None], c.shape[:2]) if gate.ndim == 1 else gate
    t = np.asarray(target)
    n = len(t)
    base_ref = base if kind == "regression" else base / base.sum(1, keepdims=True).clip(1e-12)
    loss_v, loss_b, loss_u = (query_loss(p, t, kind) for p in (pred, base_ref, ungated))
    change = pred - base_ref
    applied = np.abs(change).max(1) > EPS
    if kind == "classification":
        ti = t.astype(int)
        toward = change[np.arange(n), ti]
        pair_toward = (a - s)[np.arange(n)[:, None], np.arange(c.shape[1])[None], ti[:, None]]
    else:
        toward = change[:, 0] * (t.reshape(-1) - base_ref[:, 0])
        pair_toward = (a - s)[..., 0] * (t.reshape(-1)[:, None] - s[..., 0])
    wrong = applied & (toward <= 0)
    pair_applied = (pair_gate > .5) & (np.abs(c).max(-1) > EPS)
    pair_wrong = pair_applied & (pair_toward <= 0)
    d = loss_v - loss_b
    du = loss_u - loss_b
    helpful_u, harmful_u = du < -LOSS_EPS, du > LOSS_EPS
    discarded = helpful_u & (loss_v > loss_u + LOSS_EPS)
    prevented = harmful_u & (loss_v < loss_u - LOSS_EPS)
    out = dict(test_error=error_of(pred, t, kind), test_task_loss=float(loss_v.mean()), n=n,
        open_rate=float(pair_gate.mean()), applied_rate=float(applied.mean()),
        wrong_direction_all=float(wrong.sum() / n),
        wrong_direction_applied=float(wrong.sum() / applied.sum()) if applied.any() else None,
        pair_wrong_direction=float(pair_wrong.sum() / pair_applied.sum()) if pair_applied.any() else None,
        n_applied=int(applied.sum()), n_wrong_direction=int(wrong.sum()), n_pair_applied=int(pair_applied.sum()),
        helpful_loss_total=float(np.maximum(-d, 0).sum()), harmful_loss_total=float(np.maximum(d, 0).sum()),
        largest_harm=float(max(d.max(), 0.)), discarded_helpful=int(discarded.sum()),
        discarded_helpful_loss=float((loss_v - loss_u)[discarded].sum()), prevented_harmful=int(prevented.sum()),
        prevented_harmful_loss=float((loss_u - loss_v)[prevented].sum()), ungated_helpful=int(helpful_u.sum()),
        ungated_harmful=int(harmful_u.sum()))
    if kind == "classification":
        out["wrong"] = int((np.asarray(pred).argmax(1) != t.astype(int)).sum())
        out["test_log_loss"] = out["test_task_loss"]
    else:
        out["test_rmse"] = out["test_error"]
    return out
