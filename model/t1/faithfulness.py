"""Explanation faithfulness of the retrieval prediction by case deletion (F1, night 2026-11-30).

Exploratory, our choice, not a PI decision. Pure numpy on an ``ActivationEngine`` (``model.t1.baselines``): no model
is trained or changed. The explanation of a query is its ranked list of cases; the test asks whether the cases the
model ranks first are the ones its prediction depends on (ERASER-style comprehensiveness and sufficiency, DeYoung et
al. 2020; AOPC, Samek et al. 2017), against rankings that ignore the learned weights.

Per query q the engine holds the learned scores z_c(q) = (b_c - d_c(q)) / tau of every active case c. The retrieval
prediction is softmax over the scores (all-case), or over the k highest scores when the model uses the pre-top-k mask,
followed by the activation-weighted vote of the case labels: exactly what ``model.retrieve`` computes (checked by the
engine to ``ENGINE_TOLERANCE``). Deleting cases sets their scores to -inf for that query only (a per-query case mask);
under the pre-top-k mask the next cases enter the top k, as ``retrieve(case_mask=...)`` would do.

Rankings (most important first, ties by slot index):

* ``act``: score order (descending z), equal to the activation order and still defined beyond the k shown cases;
* ``learned_dist``: ascending learned distance d = b - tau * z (the learned metric without the bias);
* ``euclid``: ascending Euclidean distance in the model's input space;
* ``random``: ``n_random`` seeded uniform permutations per query.

Metrics for every m (cases removed or kept):

* comprehensiveness (remove the first m): classification p_yhat(full) - p_yhat(removed) and the flip rate of the
  argmax; regression |yhat(removed) - yhat(full)| and the change of the squared error, in standardized target units;
* sufficiency (keep only the first m, renormalized): the same differences, and the rate at which the kept-m
  prediction has the full prediction's argmax (classification);
* AOPC: the plain mean over the m values of the grid that fit (m < number of cases), without an m = 0 term, so it
  weighs the uneven grid {1, 2, 5, 10, 20, 50} toward large m; ``_aopc_*_lek`` is the same mean over the m <= k only
  (k = the model's top_k, the number of cases the model shows);
* explanation size: the number of cases (by activation) that hold 50% and 90% of the activation mass;
* hard twin agreement: the top-m majority vote (classification; ties to the class ranked first) or top-m mean
  (regression) against the model's own prediction, m = 1, 3, 5 and the model's top_k (Kenny and Keane style twin).
"""

from __future__ import annotations

import numpy as np

MS = (1, 2, 5, 10, 20, 50)
TWIN_MS = (1, 3, 5)
MASS_FRACTIONS = (0.5, 0.9)
RANKINGS = ("act", "learned_dist", "euclid", "random")
ROW_CHUNK = 512


# --------------------------------------------------------------------------- per-row deletion


def _members(Zm, Zs, topk):
    """Pre-top-k members of each row: ``torch.topk`` over the model's own float32 scores ``Zs`` (with the same
    deletions) when the engine has them, as ``model.retrieve(case_mask=...)`` selects; otherwise (hand-written
    engines) the (score descending, slot ascending) order."""
    if Zs is not None:
        import torch
        return torch.topk(torch.from_numpy(np.ascontiguousarray(Zs)), topk, dim=1).indices.numpy()
    return np.argsort(-Zm, axis=1, kind="stable")[:, :topk]


def _softmax_vote(Zm, Y, topk, Zs=None):
    """Prediction of the rows of ``Zm`` (scores with -inf for excluded cases) under the engine's rule."""
    r, n = Zm.shape
    C = Y.shape[1]
    if topk is not None and topk < n:
        idx = _members(Zm, Zs, topk)
        zk = np.take_along_axis(Zm, idx, 1)
    else:
        idx, zk = None, Zm
    fin = np.isfinite(zk)
    top = np.max(np.where(fin, zk, -np.inf), axis=1)
    has = np.isfinite(top)
    top = np.where(has, top, 0.0)
    e = np.where(fin, np.exp(zk - top[:, None]), 0.0)
    den = e.sum(1, keepdims=True)
    w = np.divide(e, den, out=np.zeros_like(e), where=den > 0)
    P = w @ Y if idx is None else np.einsum("rk,rkc->rc", w, Y[idx])
    if (~has).any():  # no eligible case: the engine's empty prediction
        P[~has] = 1.0 / C if C > 1 else 0.0
    return P


def _delete(Z, remove, keep, fill):
    if remove is not None:
        Zm = Z.copy()
        np.put_along_axis(Zm, remove, fill, 1)
        return Zm
    if keep is not None:
        Zm = np.full_like(Z, fill)
        np.put_along_axis(Zm, keep, np.take_along_axis(Z, keep, 1), 1)
        return Zm
    return Z


def masked_rows_predict(engine, rows=None, remove_idx=None, keep_idx=None):
    """Retrieval prediction of query ``rows`` with a per-row case deletion.

    ``remove_idx`` [r, m]: slots whose scores become -inf for that row; ``keep_idx`` [r, m]: the only slots left
    (renormalized). Neither: the full prediction (equal to ``engine.predict`` on the full mask). Then the engine's own
    rule: the pre-top-k mask when ``engine.topk`` is set (members picked as the model picks them, see ``_members``),
    all-case softmax otherwise, and the vote ``@ engine.Y``.
    """
    if remove_idx is not None and keep_idx is not None:
        raise ValueError("give remove_idx or keep_idx, not both")
    rows = np.arange(engine.nq) if rows is None else np.asarray(rows)
    zsel = getattr(engine, "Z_select", None) if engine.topk is not None else None
    out = []
    for s in range(0, len(rows), ROW_CHUNK):
        sl = slice(s, s + ROW_CHUNK)
        rem = None if remove_idx is None else np.asarray(remove_idx[sl])
        kep = None if keep_idx is None else np.asarray(keep_idx[sl])
        Zm = _delete(engine.Z[rows[sl]], rem, kep, -np.inf)
        Zs = None if zsel is None else _delete(zsel[rows[sl]], rem, kep, np.float32(-np.inf))
        out.append(_softmax_vote(Zm, engine.Y, engine.topk, Zs))
    return np.concatenate(out) if out else np.zeros((0, engine.Y.shape[1]))


# --------------------------------------------------------------------------- rankings


def score_order(S, descending=True):
    """Per-row slot order of ``S`` (descending or ascending), ties by slot index (stable sort)."""
    S = np.asarray(S, dtype=float)
    return np.argsort(-S if descending else S, axis=1, kind="stable")


def random_orders(nq, n, n_random, seed, width):
    """``n_random`` arrays [nq, width]: the first ``width`` slots of independent uniform permutations per query."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_random):
        U = rng.random((nq, n))
        part = np.argpartition(U, width - 1, axis=1)[:, :width] if width < n else np.broadcast_to(np.arange(n), (nq, n))
        u = np.take_along_axis(U, part, 1)
        out.append(np.take_along_axis(part, np.argsort(u, axis=1, kind="stable"), 1))
    return out


def euclidean_distances(Xq, Xc, chunk=1024):
    """||x_q - x_c|| [nq, n] in float64, chunked over queries."""
    Xq = np.asarray(Xq, dtype=np.float64).reshape(len(Xq), -1)
    Xc = np.asarray(Xc, dtype=np.float64).reshape(len(Xc), -1)
    cn = (Xc ** 2).sum(1)
    out = np.empty((len(Xq), len(Xc)))
    for s in range(0, len(Xq), chunk):
        q = Xq[s:s + chunk]
        d2 = (q ** 2).sum(1)[:, None] + cn[None, :] - 2.0 * q @ Xc.T
        out[s:s + chunk] = np.sqrt(np.maximum(d2, 0.0))
    return out


# --------------------------------------------------------------------------- metrics


def full_weights(engine, rows=None):
    """Dense normalized activations [r, n] on the full memory (zero outside the pre-top-k mask)."""
    rows = np.arange(engine.nq) if rows is None else np.asarray(rows)
    W = np.zeros((len(rows), engine.n))
    full = np.ones(engine.n, dtype=bool)
    for s in range(0, len(rows), ROW_CHUNK):
        members, w = engine.weights(full, rows[s:s + ROW_CHUNK])
        ok = members >= 0
        rr = np.broadcast_to(np.arange(len(members))[:, None], members.shape)
        W[s + rr[ok], members[ok]] = w[ok]
    return W


def explanation_size(W, fractions=MASS_FRACTIONS):
    """Per row: the smallest number of cases (by activation) whose mass reaches each fraction."""
    ws = -np.sort(-np.asarray(W, dtype=float), axis=1)
    cs = np.cumsum(ws, axis=1)
    tot = cs[:, -1:] if cs.shape[1] else np.ones((len(ws), 1))
    return {f: np.minimum((cs < f * tot - 1e-12).sum(1) + 1, ws.shape[1]) for f in fractions}


def twin_prediction(engine, order, m):
    """Hard top-m twin: majority label of the first m cases of ``order`` (ties to the class ranked first), or the
    mean target of those cases (regression)."""
    top = np.asarray(order)[:, :m]
    lab = engine.case_label[top]
    if engine.task != "classification":
        return lab.mean(1)
    C = engine.Y.shape[1]
    r = len(top)
    counts = np.zeros((r, C), dtype=int)
    first = np.full((r, C), m, dtype=int)
    for j in range(m - 1, -1, -1):
        np.add.at(counts, (np.arange(r), lab[:, j]), 1)
        first[np.arange(r), lab[:, j]] = j
    best = counts == counts.max(1, keepdims=True)
    return np.where(best, first, m + 1).argmin(1)


def _change(task, P0, Pm, y):
    """(main difference, second, third) per row: classification p drop of the full argmax class, flip, wrong;
    regression |delta yhat|, delta squared error, |delta yhat| again (placeholder for symmetry)."""
    if task == "classification":
        c0 = P0.argmax(1)
        rr = np.arange(len(c0))
        return P0[rr, c0] - Pm[rr, c0], (Pm.argmax(1) != c0).astype(float), (Pm.argmax(1) == y).astype(float)
    f0, fm = P0[:, 0], Pm[:, 0]
    return np.abs(fm - f0), (fm - y) ** 2 - (f0 - y) ** 2, None


def deletion_metrics(engine, orders, ms=MS, *, random_orders_list=None, k=None):
    """Comprehensiveness and sufficiency of every ranking at every m, as a flat dict of means over queries.

    ``orders``: {name: [nq, >= max m] slot order}; ``random_orders_list``: list of such arrays, averaged as
    ``random`` (its sd over draws is kept as ``random_*_drawsd``). An m that is not below the number of cases is
    skipped (NaN). Keys: ``<ranking>_comp_m<m>``, ``_flip_m`` / ``_dse_m`` (comprehensiveness),
    ``_suff_m``, ``_suffagree_m`` / ``_suffdse_m`` (sufficiency), ``_acc_m`` (classification accuracy after removal),
    and ``_aopc_comp``, ``_aopc_suff`` (mean over the m that fit), ``_aopc_comp_lek``, ``_aopc_suff_lek`` (mean over the
    m that fit and are <= ``k``; NaN when ``k`` is None or no such m).
    """
    k_shown = k  # the loops below reuse the name k
    P0 = masked_rows_predict(engine)
    y = engine.y
    cls = engine.task == "classification"
    out = {}

    def one(order, m):
        comp, second, acc = _change(engine.task, P0, masked_rows_predict(engine, remove_idx=order[:, :m]), y)
        suff, suff2, _ = _change(engine.task, P0, masked_rows_predict(engine, keep_idx=order[:, :m]), y)
        vals = {"comp": comp.mean(), "suff": suff.mean()}
        if cls:
            vals.update(flip=second.mean(), acc=acc.mean(), suffagree=1.0 - suff2.mean())
        else:
            vals.update(dse=second.mean(), suffdse=suff2.mean())
        return vals

    named = dict(orders)
    if random_orders_list:
        named["random"] = random_orders_list
    for name, order in named.items():
        comp_m, suff_m, lek = [], [], []
        for m in ms:
            if m >= engine.n:
                vals = None
            elif name == "random":
                draws = [one(o, m) for o in order]
                vals = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
                out[f"random_comp_m{m}_drawsd"] = float(np.std([d["comp"] for d in draws]))
            else:
                vals = {k: float(v) for k, v in one(order, m).items()}
            keys = ("comp", "suff", "flip", "acc", "suffagree") if cls else ("comp", "suff", "dse", "suffdse")
            for k in keys:
                out[f"{name}_{k}_m{m}"] = float("nan") if vals is None else vals[k]
            if vals is not None:
                comp_m.append(vals["comp"])
                suff_m.append(vals["suff"])
                lek.append(k_shown is not None and m <= k_shown)
        lek = np.asarray(lek, dtype=bool)
        out[f"{name}_aopc_comp"] = float(np.mean(comp_m)) if comp_m else float("nan")
        out[f"{name}_aopc_suff"] = float(np.mean(suff_m)) if suff_m else float("nan")
        out[f"{name}_aopc_comp_lek"] = float(np.mean(np.asarray(comp_m)[lek])) if lek.any() else float("nan")
        out[f"{name}_aopc_suff_lek"] = float(np.mean(np.asarray(suff_m)[lek])) if lek.any() else float("nan")
    return out


def unit_faithfulness(engine, *, learned_dist, euclid_dist, ms=MS, n_random=10, seed=0, twin_ms=TWIN_MS):
    """Every F1 number of one model on the engine's queries (one dict of floats).

    ``learned_dist`` and ``euclid_dist``: [nq, n] distances (lower = more similar) for the two comparator rankings.
    """
    P0 = masked_rows_predict(engine)
    Pe = engine.predict(np.ones(engine.n, dtype=bool))
    out = {"n_cases": int(engine.n), "n_queries": int(engine.nq),
           "topk": -1 if engine.topk is None else int(engine.topk), "model_top_k": int(engine.top_k),
           "engine_check_max_abs_diff": float(engine.check_max_abs_diff),
           "deletion_base_max_abs_diff": float(np.max(np.abs(P0 - Pe))) if len(P0) else 0.0}
    if engine.task == "classification":
        out["acc_full"] = float((P0.argmax(1) == engine.y).mean())
    else:
        out["rmse_full"] = float(np.sqrt(np.mean((P0[:, 0] - engine.y) ** 2)))
    width = min(max(ms), engine.n)
    k = int(engine.topk if engine.topk is not None else engine.top_k)
    orders = {"act": score_order(engine.Z, True)[:, :max(width, max(twin_ms), k)],
              "learned_dist": score_order(learned_dist, False)[:, :width],
              "euclid": score_order(euclid_dist, False)[:, :width]}
    rnd = random_orders(engine.nq, engine.n, n_random, seed, width) if n_random else None
    out.update(deletion_metrics(engine, orders, ms, random_orders_list=rnd, k=k))
    W = full_weights(engine)
    for f, v in explanation_size(W).items():
        tag = int(round(f * 100))
        out[f"mass{tag}_median"] = float(np.median(v))
        out[f"mass{tag}_mean"] = float(np.mean(v))
    out["top1_mass_median"] = float(np.median(W.max(1))) if len(W) else float("nan")
    for label, m in [(str(t), t) for t in twin_ms] + [("k", k)]:
        if m > engine.n:
            continue
        twin = twin_prediction(engine, orders["act"], m)
        if engine.task == "classification":
            out[f"twin_agree_m{label}"] = float((twin == P0.argmax(1)).mean())
        else:
            out[f"twin_absdiff_m{label}"] = float(np.mean(np.abs(twin - P0[:, 0])))
    out["twin_k"] = k
    return out
