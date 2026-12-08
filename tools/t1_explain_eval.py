"""Interpretability evidence for the FINAL prediction (all-case retrieval + pair random-forest adapter) on RECORDED units.

Exploratory, our choice, not a PI decision (configs/t1/explain_eval_20261208/DECLARATION.md). Read only: nothing is
trained, fitted or written under runs/. For every task and evaluation seed 50-52 it reads, from the run root:

  ac    the control core (study allcase_fix_20261206_r760, family nnknn_ac, evaluation trial unit) and the pair
        random-forest adapter fitted on it (study insert_clean_20261207_r760, insclean_v1 units ctx_full, full_l0/l1,
        full_eval);
  acft  the audit-fixed core (same study, family nnknn_acft) and its adapter (study fix_pairrf_20261207_r760,
        insclean_v1 units ctx_acft, acft_l0/l1, acft_eval);

rebuilds the task's split (``tools/t1_insert_clean.load_data``; checked against the recorded split digest of both
trials), reproduces each core's recorded test metric (``tools/t1_fix_pairrf.model_loader``) and each adapter's
recorded test predictions (``allcase_pair_adapter.predict_modes`` on the recorded context and the selected forest),
checks (fatal) that this tool's own float64 path reproduces both (retrieval within 1e-5 of the model's predictions,
retrieval + pair-RF within 1e-4 of the recorded adapter predictions; relative to max(1, max |yhat|) for regression;
the deletion study's no-deletion predictions on the query subset as well), and then measures, without retraining:

  (1) trunc     top-k truncation: retrieval with only the k highest-attention cases (attention renormalised over
                them), k in 1, 2, 3, 5, 10, 20, 50, 100, all; and the same with the adapter on top (its anchors are the
                top min(k, K) of the kept cases, K = 10). Test error per k on the WHOLE test split; mass50 / mass90.
  (2) deletion  for each test query (seeded subset of 2000 when larger: default_rng([seed, 20261130]) as the F1
                faithfulness study) remove the top-m / m random (10 draws, model/t1/faithfulness.random_orders) / the m
                lowest-attention / the m nearest cases by learned distance, m in 1, 5, 10; the softmax renormalises over the remaining cases and the
                adapter's K anchors are re-chosen among them (as ``insert_clean.extend_context`` does for a reduced case
                base, with the forest unchanged). Change: classification p_c0(full) - p_c0(deleted), c0 = the
                pipeline's own full-case predicted class (F1's comprehensiveness, signed), and the flip rate;
                regression |yhat(deleted) - yhat(full)| (train-standardised units).
  (3) stability on the deletion subset: Jaccard@1/5/10 of the top attention cases and the Spearman correlation of the
                attention scores between ac and acft of the same seed (same queries, same case base); across seeds
                per core on the test rows common to both seeds' test splits (by dataset row), raw (dataset-row ids of
                each seed's own top-k) and restricted to the cases in both training sets.
  (4) bias      score = bias - distance: share of test queries whose top-1 attention case is not a nearest case by
                learned distance (tie 1e-12, ``insert_clean.TIE_TOL``), with and without ties in the nearest set,
                and the bias / distance margins of the top-1 case over the attention-best nearest case.
  (5) geometry  per core: share of negative effective weight entries; the learned case-case distance D (row = case as
                query, column = stored case with its own effective weights, the convention of
                model.common.geometry.case_case_distance used by tools/t1_small_checks.py kcenter, computed with the
                family's own weights through allcase_fix) and its asymmetry max / median |D - D^T| relative to the
                median off-diagonal D; share of clipped (negative squared) and zero distances between distinct cases;
                triangle-inequality violations on 200000 seeded triples.

    python tools/t1_explain_eval.py run --tasks classification__iris regression__yacht [--seeds 50 51 52]
    python tools/t1_explain_eval.py report          # reads units/*.json, writes report.md, csv, summary.json
    python tools/t1_explain_eval.py jobs --groups 8 --out-dir <dir>   # jobs_1.jsonl (task groups), jobs_2.jsonl (report)

One output file per task: ``results/t1/explain_eval_20261208/units/<task>.json`` (written atomically after all of its
seeds and cores; a task whose file exists with the same settings is never recomputed; another settings set is refused
unless --force). Unknown task names stop before anything is read; a missing recorded unit or a failed reproduction
check leaves no file for that task, the other tasks continue, and the exit status is 2.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("NNKNN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model.t1 import records  # noqa: E402
from model.t1 import allcase_fix as acf  # noqa: E402
from model.t1 import allcase_pair_adapter as adapter  # noqa: E402
from tools import t1_insert_clean as itc  # noqa: E402
from tools import t1_fix_pairrf as fx  # noqa: E402

TOOL_VERSION = 1
STUDY = "explain_eval_20261208"
STATUS = "exploratory, our choice, not a PI decision"
DECLARATION = "configs/t1/explain_eval_20261208/DECLARATION.md"
OUT = records.RESULTS / "t1" / STUDY
TASKS, SEEDS = itc.TASKS, itc.SEEDS
CORES = ("ac", "acft")
ADAPTER = {"ac": dict(study=fx.INS_STUDY, arm=fx.AC_ARM, name="full"),
           "acft": dict(study=fx.DEFAULT_STUDY, arm=fx.FIX_ARM, name="acft")}
KS = (1, 2, 3, 5, 10, 20, 50, 100)  # plus "all"
MS = (1, 5, 10)
COMPS = ("random", "bottom", "nearest")  # deletion comparators of the top-m attention cases
JK = (1, 5, 10)
MAX_QUERIES = 2000
QUERY_SALT = 20261130  # tools/t1_faithfulness.py QUERY_SALT: the same query subset rule
STAB_SALT = 20261208
TRI_SALT = 20261209
N_RANDOM = 10
N_TRIPLES = 200_000
REL = (0.01, 0.05)
TIE_FAITH = 0.005  # tools/t1_faithfulness.py TIE (|mean d| at or below: tie)
REG_TIE = 1e-9
NEAR_TIE = 1e-12  # model/t1/insert_clean.TIE_TOL
REPRO_PRED = 1e-5  # recomputed adapter predictions vs the eval unit's float32 test predictions
PATH_RET_TOL = 1e-5  # this tool's float64 retrieval path vs the model's own predict (relative for regression)
PATH_RF_TOL = 1e-4  # this tool's float64 retrieval + pair-RF path vs the recorded adapter predictions (idem)
CELLS = 4_000_000  # elements of one [rows, cases, classes] block


def settings(seeds) -> dict:
    return dict(tool_version=TOOL_VERSION, seeds=[int(s) for s in seeds], ks=list(KS), ms=list(MS), jk=list(JK),
                max_queries=MAX_QUERIES, query_salt=QUERY_SALT, stab_salt=STAB_SALT, n_random=N_RANDOM,
                n_triples=N_TRIPLES, comparators=list(COMPS), adapters={c: dict(v) for c, v in ADAPTER.items()}, source=fx.SOURCE_STUDY)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ============================================================================ pure parts (no I/O)


@torch.no_grad()
def retrieval_blocks(model: acf.AllCaseFix, X: torch.Tensor):
    """(slice, scores z = b - d, distances d) as float64 numpy per block of query rows (the model's own retrieval, no
    exclusion, eval mode, ``allcase_fix.eval_rows`` blocks)."""
    base = model.base
    was = base.training
    base.eval()
    step = acf.eval_rows(base.case_count(), base.feature_dim)
    try:
        for s in range(0, X.shape[0], step):
            r = model.retrieve(X[s:s + step])
            yield slice(s, min(s + step, X.shape[0])), r["scores"].double().numpy(), r["distances"].double().numpy()
    finally:
        base.train(was)


def core_arrays(model: acf.AllCaseFix) -> dict:
    """Case labels Y [N, C] (one-hot) or [N, 1], biases b [N], 1 / tau."""
    base = model.base
    n = base.case_count()
    Y = base.labels[:n].double().numpy()
    if base.task_type != "classification":
        Y = Y.reshape(n, 1)
    return dict(Y=Y, b=base.biases[:n].detach().double().numpy(), inv_tau=1.0 / max(float(base.tau), 1e-8),
                kind=base.task_type, n=n)


def rf_from_values(kind, mode, values, anchor_y, share, p0_all, prior):
    """The adapter's final prediction from per-anchor forest values (``allcase_pair_adapter.predict_modes`` without
    the forest call): ``share`` = anchor attention under the case base in use (w_raw / total), ``p0_all`` that case
    base's retrieval prediction; ``ren`` renormalises ``share`` over the anchors."""
    values = np.asarray(values, dtype=np.float64)
    share = np.asarray(share, dtype=np.float64)
    wn = share / share.sum(1, keepdims=True)
    if kind == "classification":
        if mode == "ren":
            from model.t1.pairwise_adaptation import classification_from_affinity
            return classification_from_affinity(values, anchor_y, wn, prior)
        dist = adapter.per_case_distribution(values, anchor_y, prior)
        res = np.maximum(p0_all + (share[..., None] * (dist - anchor_y)).sum(1), 0.0)
        return res / res.sum(1, keepdims=True).clip(1e-12)
    if mode == "ren":
        return (wn[..., None] * anchor_y).sum(1) + (wn * values).sum(1, keepdims=True)
    return p0_all + (share * values).sum(1, keepdims=True)


def pair_values(forest, kind, query_z, case_z, idx):
    """Forest values [Q, A] of the (query, case) pairs ``idx`` [Q, A] (``forest_pair_predict``, both directions)."""
    from model.t1.pairwise_adaptation import forest_pair_predict
    idx = np.asarray(idx)
    if idx.size == 0:
        return np.zeros(idx.shape)
    q = np.asarray(query_z, dtype=np.float32)
    a = np.broadcast_to(q[:, None, :], (*idx.shape, q.shape[-1])).reshape(-1, q.shape[-1]).copy()
    b = np.asarray(case_z, dtype=np.float32)[idx].reshape(a.shape)
    return np.asarray(forest_pair_predict(forest, a, b, kind), dtype=np.float64).reshape(idx.shape)


def order_of(s):
    """Attention order per row: score descending, ties by case index (stable)."""
    return np.argsort(-s, axis=1, kind="stable")


def wrong_or_sq(pred, y, kind):
    if kind == "classification":
        return int((pred.argmax(1) != y.astype(np.int64)).sum())
    return float(((pred.reshape(-1) - y.reshape(-1)) ** 2).sum())


def err_cell(acc, n, kind):
    if kind == "classification":
        return dict(err=acc / n, wrong=int(acc), n=int(n))
    return dict(err=math.sqrt(acc / n), wrong=None, n=int(n))


def truncation(model, X, y, adp=None, ks=KS):
    """(1) on the whole query set ``X``: retrieval-only (and, with ``adp`` = dict(forest, context, mode), the adapter)
    test error per k, the mass50 / mass90 explanation sizes, and the float64 path's full-case predictions."""
    A = core_arrays(model)
    Y, kind, n = A["Y"], A["kind"], A["n"]
    C = Y.shape[1]
    y = np.asarray(y)
    ks = [k for k in ks if k < n]
    acc_ret = {k: 0.0 for k in ks}
    acc_rf = {k: 0.0 for k in ks}
    full_ret, full_rf, m50, m90 = [], [], [], []
    K = None if adp is None else int(adp["context"]["K"])
    ctx = None if adp is None else adp["context"]
    for sl, z, _ in retrieval_blocks(model, X):
        s = z * A["inv_tau"]
        order = order_of(s)
        ss = np.take_along_axis(s, order, 1)
        w = np.exp(ss - ss[:, :1])
        cw = np.cumsum(w, 1)
        frac = cw / cw[:, -1:]
        m50.append(np.minimum((frac < 0.5 - 1e-12).sum(1) + 1, n))
        m90.append(np.minimum((frac < 0.9 - 1e-12).sum(1) + 1, n))
        step = max(1, CELLS // max(1, n * C))
        for a in range(0, len(s), step):
            o, ww, cc = order[a:a + step], w[a:a + step], cw[a:a + step]
            Ys = Y[o]  # [B, N, C]
            cy = np.cumsum(ww[..., None] * Ys, 1)
            pall = cy[:, -1] / cc[:, -1:]
            full_ret.append(pall)
            yy = y[sl][a:a + step]
            if adp is not None:
                rows = np.arange(sl.start + a, sl.start + a + len(o))
                vals = pair_values(adp["forest"], kind, ctx["test"]["query_z"][rows], ctx["case_z"], o[:, :K])
                full_rf.append(rf_from_values(kind, adp["mode"], vals, Ys[:, :K], ww[:, :K] / cc[:, -1:], pall,
                                              ctx.get("prior")))
            for k in ks:
                pk = cy[:, k - 1] / cc[:, k - 1:k]
                acc_ret[k] += wrong_or_sq(pk, yy, kind)
                if adp is not None:
                    kk = min(k, K)
                    fk = rf_from_values(kind, adp["mode"], vals[:, :kk], Ys[:, :kk], ww[:, :kk] / cc[:, k - 1:k], pk,
                                        ctx.get("prior"))
                    acc_rf[k] += wrong_or_sq(fk, yy, kind)
    nq = len(y)
    out = dict(n_cases=n, n_queries=nq, ks=ks,
               ret={str(k): err_cell(acc_ret[k], nq, kind) for k in ks},
               full_ret=np.concatenate(full_ret) if full_ret else np.zeros((0, C)))
    m50, m90 = np.concatenate(m50), np.concatenate(m90)
    out.update(mass50_median=float(np.median(m50)), mass90_median=float(np.median(m90)),
               mass50_mean=float(m50.mean()), mass90_mean=float(m90.mean()))
    if adp is not None:
        out["rf"] = {str(k): err_cell(acc_rf[k], nq, kind) for k in ks}
        out["full_rf"] = np.concatenate(full_rf)
    return out


def removed_prediction(s, Y, kind, removed, order_l, vals_l, K, adp_mode=None, prior=None):
    """Retrieval (and adapter) prediction of query rows with the cases ``removed`` [Q, N] deleted for each row: the
    softmax over the remaining cases (scores ``s`` = z / tau) and, when ``vals_l`` is given, the first K remaining cases
    of the attention order ``order_l`` [Q, L] as anchors (their forest values ``vals_l``)."""
    sm = np.where(removed, -np.inf, s)
    mx = sm.max(1, keepdims=True)
    w = np.exp(sm - mx)
    S = w.sum(1, keepdims=True)
    p0 = (w @ Y) / S
    if vals_l is None:
        return p0, None
    keep = ~np.take_along_axis(removed, order_l, 1)
    rank = np.cumsum(keep, 1)
    sel = keep & (rank <= K)
    if not np.all(sel.sum(1) == K):
        raise ValueError("fewer than K remaining cases among the cached attention ranks")
    Q = len(s)
    idx = order_l[sel].reshape(Q, K)
    vals = vals_l[sel].reshape(Q, K)
    share = np.take_along_axis(w, idx, 1) / S
    return p0, rf_from_values(kind, adp_mode, vals, Y[idx], share, p0, prior)


def change(kind, full, var):
    """Per query: classification (p_c0(full) - p_c0(var), flip) with c0 = argmax full; regression (|var - full|, None)."""
    if kind == "classification":
        c0 = full.argmax(1)
        r = np.arange(len(c0))
        return full[r, c0] - var[r, c0], (var.argmax(1) != c0)
    return np.abs(var.reshape(-1) - full.reshape(-1)), None


def paired(d):
    d = np.asarray(d, dtype=np.float64)
    return dict(n=int(len(d)), mean=float(d.mean()) if len(d) else float("nan"),
                sd=float(d.std(ddof=1)) if len(d) > 1 else float("nan"), sum=float(d.sum()),
                sumsq=float((d ** 2).sum()), pos=int((d > 1e-12).sum()), zero=int((np.abs(d) <= 1e-12).sum()))


def deletion(s, Y, kind, seed, adp=None, query_rows=None, ms=MS, n_random=N_RANDOM, dist=None):
    """(2) on the score rows ``s`` [Q, N] (z / tau of the subset queries): per pipeline and m, the change after
    removing the top-m / random m (mean over draws) / bottom-m cases / (with ``dist`` [Q, N], the learned distances)
    the m nearest cases by learned distance (ties by case index), and the paired top-minus-comparator differences."""
    from model.t1.faithfulness import random_orders
    Q, n = s.shape
    order = order_of(s)
    mmax = max(ms)
    if n - mmax < 1:
        raise ValueError(f"cannot remove {mmax} of {n} cases")
    K = None if adp is None else int(adp["context"]["K"])
    if adp is not None and n - mmax < K:
        raise ValueError(f"fewer than K = {K} cases remain after removing {mmax}")
    L = None if adp is None else min(n, K + mmax)
    order_l = None if adp is None else order[:, :L]
    vals_l = None
    prior = None
    if adp is not None:
        ctx = adp["context"]
        prior = ctx.get("prior")
        vals_l = pair_values(adp["forest"], kind, ctx["test"]["query_z"][query_rows], ctx["case_z"], order_l)
    mode = None if adp is None else adp["mode"]

    def pred(removed):
        return removed_prediction(s, Y, kind, removed, order_l, vals_l, K, mode, prior)

    rows = np.arange(Q)[:, None]
    none = np.zeros((Q, n), dtype=bool)
    full = dict(zip(("ret", "rf"), pred(none)))
    pipes = ("ret",) if adp is None else ("ret", "rf")
    rnd = random_orders(Q, n, n_random, seed, mmax) if n_random else []
    out = {}
    for m in ms:
        sets = {"top": order[:, :m], "bottom": order[:, n - m:]}
        if dist is not None:
            sets["nearest"] = np.argsort(dist, axis=1, kind="stable")[:, :m]
        ch = {}
        for name, idx in sets.items():
            rem = none.copy()
            rem[rows, idx] = True
            for p, v in zip(("ret", "rf"), pred(rem)):
                if v is not None:
                    ch[(p, name)] = change(kind, full[p], v)
        acc = {p: [np.zeros(Q), np.zeros(Q)] for p in pipes}
        for o in rnd:
            rem = none.copy()
            rem[rows, o[:, :m]] = True
            for p, v in zip(("ret", "rf"), pred(rem)):
                if v is not None:
                    dlt, flip = change(kind, full[p], v)
                    acc[p][0] += dlt
                    if flip is not None:
                        acc[p][1] += flip
        for p in pipes:
            if rnd:
                ch[(p, "random")] = (acc[p][0] / len(rnd), acc[p][1] / len(rnd) if kind == "classification" else None)
            res = {}
            for name in ("top", *COMPS):
                if (p, name) not in ch:
                    continue
                dlt, flip = ch[(p, name)]
                res[f"{name}_mean"] = float(dlt.mean())
                if flip is not None:
                    res[f"{name}_flip"] = float(np.mean(flip))
            for comp in COMPS:
                if (p, comp) in ch:
                    res[f"d_{comp}"] = paired(ch[(p, "top")][0] - ch[(p, comp)][0])
            out[f"{p}_m{m}"] = res
    return out, full


def jaccard_rows(a, b):
    """Mean Jaccard over rows of two [Q, k] id arrays."""
    vals = [len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(a.tolist(), b.tolist())]
    return float(np.mean(vals)) if vals else float("nan")


def spearman_rows(a, b):
    """Per-row Spearman correlation (average ranks); NaN rows (constant) are dropped from the mean / median."""
    from scipy.stats import rankdata
    ra = rankdata(a, axis=1)
    rb = rankdata(b, axis=1)
    ra = ra - ra.mean(1, keepdims=True)
    rb = rb - rb.mean(1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    r = np.where(den > 0, (ra * rb).sum(1) / np.where(den > 0, den, 1.0), np.nan)
    r = r[np.isfinite(r)]
    return dict(mean=float(r.mean()) if len(r) else float("nan"),
                median=float(np.median(r)) if len(r) else float("nan"), n=int(len(r)))


def overlap(sa, sb, ids_a=None, ids_b=None, ks=JK):
    """Top-k Jaccard (case ids ``ids_*`` per score column, default the column index) and Spearman of two score
    matrices over the same query rows."""
    oa, ob = order_of(sa), order_of(sb)
    ia = np.arange(sa.shape[1]) if ids_a is None else np.asarray(ids_a)
    ib = np.arange(sb.shape[1]) if ids_b is None else np.asarray(ids_b)
    out = {f"jaccard{k}": jaccard_rows(ia[oa[:, :k]], ib[ob[:, :k]]) for k in ks if k <= min(sa.shape[1], sb.shape[1])}
    return out


def bias_decides(model, X) -> dict:
    """(4) over the query rows X: top-1 attention case vs the nearest case(s) by learned distance."""
    A = core_arrays(model)
    b = A["b"]
    n_q = 0
    strict = tied_any = 0
    db_nn, dd_nn, db_all, rank, rel_bias = [], [], [], [], []
    for _, z, d in retrieval_blocks(model, X):
        r = np.arange(len(z))
        top = z.argmax(1)
        dmin = d.min(1, keepdims=True)
        tied = d <= dmin + NEAR_TIE
        size = tied.sum(1)
        zn = np.where(tied, z, -np.inf)
        nn = zn.argmax(1)  # the nearest case attention would pick (best score among the tied nearest set)
        not_near = ~tied[r, top]
        strict += int(not_near.sum())
        tied_any += int((not_near | (size > 1)).sum())
        dB = b[top] - b[nn]
        dD = d[r, top] - d[r, nn]
        db_nn.append(dB[not_near])
        dd_nn.append(dD[not_near])
        db_all.append(dB)
        rank.append((d < d[r, top][:, None] - NEAR_TIE).sum(1) + 1)
        rel_bias.append(b[top] - b.mean())
        n_q += len(z)
    cat = lambda v: np.concatenate(v) if v else np.zeros(0)  # noqa: E731
    db_nn, dd_nn, db_all, rank, rel_bias = map(cat, (db_nn, dd_nn, db_all, rank, rel_bias))
    mean = lambda v: float(v.mean()) if len(v) else float("nan")  # noqa: E731
    return dict(n=n_q, not_nearest=strict, not_nearest_share=strict / n_q if n_q else float("nan"),
                bias_decides_incl_ties=tied_any, bias_decides_incl_ties_share=tied_any / n_q if n_q else float("nan"),
                bias_margin_mean=mean(db_nn), distance_margin_mean=mean(dd_nn), bias_margin_all_mean=mean(db_all),
                top1_distance_rank_median=float(np.median(rank)) if len(rank) else float("nan"),
                top1_distance_rank_mean=mean(rank), top1_bias_minus_mean_bias=mean(rel_bias),
                bias_sd=float(b.std()), bias_range=float(b.max() - b.min()))


@torch.no_grad()
def case_geometry(model, seed, n_triples=N_TRIPLES) -> dict:
    """(5): effective weight signs and the learned case-case distance's asymmetry / non-metric behaviour."""
    base = model.base
    n = base.case_count()
    W = model.weights().detach()
    c = base._extract_features(torch.arange(n))
    step = acf.eval_rows(n, c.shape[1])
    S = np.empty((n, n))
    for s in range(0, n, step):
        el = (c[s:s + step].unsqueeze(1) - c.unsqueeze(0)) ** 2
        S[s:s + step] = (el * W.unsqueeze(0)).sum(-1).double().numpy()
    D = np.sqrt(np.maximum(S, 0.0))
    off = ~np.eye(n, dtype=bool)
    raw = base.cases[:n].detach().numpy()
    _, inv = np.unique(raw, axis=0, return_inverse=True)
    dup = (inv.reshape(-1)[:, None] == inv.reshape(-1)[None, :]) & off
    nondup = off & ~dup
    med = float(np.median(D[off])) if n > 1 else float("nan")
    A = np.abs(D - D.T)[off]
    out = dict(n_cases=n, w_neg_entry_share=float((W < 0).double().mean()),
               w_cases_any_neg_share=float((W < 0).any(1).double().mean()), median_D=med,
               asym_max=float(A.max()) if A.size else float("nan"),
               asym_max_rel=float(A.max() / med) if A.size and med > 0 else float("nan"),
               asym_median_rel=float(np.median(A) / med) if A.size and med > 0 else float("nan"),
               asym_mean_rel=float(A.mean() / med) if A.size and med > 0 else float("nan"),
               clipped_share=float((S[nondup] < 0).mean()) if nondup.any() else float("nan"),
               zero_share=float((D[nondup] == 0).mean()) if nondup.any() else float("nan"),
               duplicate_pairs=int(dup.sum()))
    if n >= 3 and n_triples:
        rng = np.random.default_rng([int(seed), TRI_SALT])
        i, j, k = rng.integers(0, n, (3, n_triples))
        ok = (i != j) & (j != k) & (i != k)
        i, j, k = i[ok], j[ok], k[ok]
        tol = 1e-6 * max(med, 1e-12)
        out.update(triangle_triples=int(ok.sum()),
                   triangle_violation_share=float((D[i, k] > D[i, j] + D[j, k] + tol).mean()))
    return out


# ============================================================================ recorded units (I/O)


class Missing(Exception):
    pass


def load_core(core, stem, seed, data, root=None):
    """(unit, model, recorded test error) of a recorded core: the trial must be this family, candidate, seed and
    split, and the rebuilt model must reproduce its recorded test metric (``tools/t1_fix_pairrf`` checks)."""
    try:
        if core == "ac":
            unit, trial, cid = fx.ac_source(stem, seed, root)
            family = fx.CONTROL
        else:
            unit, trial, cid = fx.acft_source(stem, seed, root)
            family = fx.FIX
    except FileNotFoundError as exc:
        raise Missing(str(exc)) from exc
    rec = fx.check_trial(trial, data, family, cid, seed, stem)
    model = fx.model_loader(unit, rec, data, stem, seed, family)()
    return unit, model, rec


def load_adapter(core, stem, seed, core_unit, data, root=None):
    """The recorded adapter of a core: context, selected forest and mode, recorded final test predictions; checked
    to be built on this very core unit and to reproduce its recorded test predictions and error."""
    a = ADAPTER[core]
    ctx_unit = itc.try_unit(itc.ukey(a["study"], stem, f"ctx_{a['arm']}", seed), root)
    ev = itc.try_unit(itc.ukey(a["study"], stem, f"{a['arm']}_eval", seed), root)
    if ctx_unit is None or ev is None:
        raise Missing(f"{stem} s{seed} {core}: recorded adapter unit(s) missing in {a['study']} "
                      f"(ctx_{a['arm']}: {ctx_unit is not None}, {a['arm']}_eval: {ev is not None})")
    if not records.record(ctx_unit, "context")["available"]:
        raise Missing(f"{stem} s{seed} {core}: the adapter context is recorded as unavailable")
    if (ctx_unit.config.get("source") or {}).get(a["arm"]) != itc.identity(core_unit):
        raise AssertionError(f"{stem} s{seed} {core}: the adapter context was not built on the recorded core unit")
    if (ev.config.get("context") or {}).get("unit") != ctx_unit.info.run_id:
        raise AssertionError(f"{stem} s{seed} {core}: {a['arm']}_eval was not made from the recorded ctx_{a['arm']}")
    chosen = records.record(ev, "selection")["chosen"]
    cand = itc.try_unit(itc.ukey(a["study"], stem, f"{a['arm']}_{chosen['candidate']}", seed), root)
    if cand is None or records.record(cand, "row")["candidate"] != chosen["candidate"]:
        raise Missing(f"{stem} s{seed} {core}: selected candidate unit {a['arm']}_{chosen['candidate']} missing")
    forest = records.unpack(cand.load_state("model"))
    context = itc.numpy_state(ctx_unit.load_state("context"))
    row = next(r for r in records.record(ev, "rows") if r["case_base"] == a["name"])
    final = np.asarray(itc.numpy_state(ev.load_state("test_predictions"))[a["name"]], dtype=np.float64)
    y = data.y_test.numpy()
    part = context["test"]
    if part["target"].shape != y.shape or not np.array_equal(part["target"], y):
        raise AssertionError(f"{stem} s{seed} {core}: the adapter context's test targets differ from the split's")
    again = adapter.predict_modes(forest, context, part)[chosen["mode"]]
    diff = float(np.abs(again.reshape(len(y), -1) - final.reshape(len(y), -1)).max()) if len(y) else 0.0
    if diff > REPRO_PRED:
        raise AssertionError(f"{stem} s{seed} {core}: the selected forest gives test predictions {diff:.3g} away from "
                             "the recorded ones")
    got = err_cell(wrong_or_sq(final.reshape(len(y), -1), y, data.task_type), len(y), data.task_type)["err"]
    if abs(got - float(row["test_error"])) > 1e-6 * max(1.0, abs(float(row["test_error"]))):
        raise AssertionError(f"{stem} s{seed} {core}: recorded predictions score {got}, the unit recorded "
                             f"{row['test_error']}")
    return dict(context=context, forest=forest, mode=chosen["mode"], candidate=chosen["candidate"], final=final,
                row=row, repro_diff=diff, mass_topk_mean=float(np.mean(part["mass"])))


def query_subset(n_test, seed):
    rows = np.arange(n_test)
    if n_test > MAX_QUERIES:
        rows = np.sort(np.random.default_rng([int(seed), QUERY_SALT]).choice(n_test, MAX_QUERIES, replace=False))
    return rows


def scores_of(model, X):
    return scores_dists_of(model, X)[0]


def scores_dists_of(model, X):
    """(z / tau, learned distances d) [Q, N] of the query rows X."""
    A = core_arrays(model)
    blocks = list(retrieval_blocks(model, X))
    return (np.concatenate([z for _, z, _ in blocks]) * A["inv_tau"], np.concatenate([d for _, _, d in blocks]))


def path_check(what, got, ref, kind, tol):
    """Fatal gate on this tool's own float64 path: max |got - ref| must stay within ``tol`` (classification
    probabilities: absolute; regression: relative to max(1, max |ref|)). Returns the max difference."""
    got = np.asarray(got, dtype=np.float64).reshape(len(ref), -1)
    ref = np.asarray(ref, dtype=np.float64).reshape(len(ref), -1)
    if not len(ref):
        return 0.0
    diff = float(np.abs(got - ref).max())
    bound = tol if kind == "classification" else tol * max(1.0, float(np.abs(ref).max()))
    if not np.isfinite(diff) or diff > bound:
        raise AssertionError(f"{what}: this tool's path differs by {diff:.3g} (bound {bound:.3g})")
    return diff


def analyse_seed(stem, seed, root=None):
    """Everything of one (task, seed): per core (1), (2), (4), (5); within-seed stability; and what the cross-seed
    stability needs (models and data)."""
    data = itc.load_data(stem, seed)
    kind = data.task_type
    y = data.y_test.numpy()
    rows = query_subset(len(y), seed)
    Xq = data.X_test[torch.as_tensor(rows)]
    out, models, sub_scores = {}, {}, {}
    for core in CORES:
        t0 = time.perf_counter()
        unit, model, rec = load_core(core, stem, seed, data, root)
        adp = load_adapter(core, stem, seed, unit, data, root)
        models[core] = model
        A = core_arrays(model)
        tr = truncation(model, data.X_test, y, adp)
        model_pred = itc.ic.predict(model, data.X_test).reshape(len(y), -1)
        all_ret = err_cell(wrong_or_sq(model_pred, y, kind), len(y), kind)
        if abs(all_ret["err"] - rec["err"]) > (1e-9 if kind == "classification" else 1e-5 * max(1.0, rec["err"])):
            raise AssertionError(f"{stem} s{seed} {core}: all-case error {all_ret['err']} vs recorded {rec['err']}")
        all_rf = err_cell(wrong_or_sq(adp["final"].reshape(len(y), -1), y, kind), len(y), kind)
        fq = tr.pop("full_ret")
        fr = tr.pop("full_rf")
        # k = all on the same float64 path as the truncated k (a comparison of k with the recorded float32 predictions
        # would turn rounding into regression wins / losses); the recorded all-case errors are kept next to it
        tr["ret"]["all"] = err_cell(wrong_or_sq(fq, y, kind), len(y), kind)
        tr["rf"]["all"] = err_cell(wrong_or_sq(fr, y, kind), len(y), kind)
        tr["ret_all_recorded"], tr["rf_all_recorded"] = all_ret, all_rf
        # fatal: every number of (1), (2) and (4) comes from this path, so it must reproduce the model / recorded ones
        path_ret = path_check(f"{stem} s{seed} {core} retrieval", fq, model_pred, kind, PATH_RET_TOL)
        ret_argmax_diff = int((fq.argmax(1) != model_pred.argmax(1)).sum()) if kind == "classification" else None
        path_rf = path_check(f"{stem} s{seed} {core} retrieval + pair-RF", fr, adp["final"].reshape(len(y), -1), kind,
                             PATH_RF_TOL)
        argmax_diff = (int((fr.argmax(1) != adp["final"].reshape(len(y), -1).argmax(1)).sum())
                       if kind == "classification" else None)
        s_sub, d_sub = scores_dists_of(model, Xq)
        sub_scores[core] = s_sub
        dl, dfull = deletion(s_sub, A["Y"], kind, seed, adp, rows, dist=d_sub)
        del d_sub
        path_check(f"{stem} s{seed} {core} deletion retrieval (no case removed)", dfull["ret"], fq[rows], kind,
                   PATH_RET_TOL)
        path_check(f"{stem} s{seed} {core} deletion retrieval + pair-RF (no case removed)", dfull["rf"], fr[rows], kind,
                   PATH_RF_TOL)
        out[core] = dict(
            unit=unit.info.run_id, recorded_err=rec["err"], adapter_mode=adp["mode"], adapter_candidate=adp["candidate"],
            adapter_K=int(adp["context"]["K"]), adapter_topk_mass_mean=adp["mass_topk_mean"],
            adapter_repro_diff=adp["repro_diff"], path_ret_max_diff=path_ret, path_rf_max_diff=path_rf,
            path_rf_argmax_diff=argmax_diff, path_ret_argmax_diff=ret_argmax_diff, tau=1.0 / A["inv_tau"], trunc=tr, deletion=dl,
            deletion_queries=int(len(rows)), deletion_subset=bool(len(rows) < len(y)),
            bias=bias_decides(model, data.X_test), geometry=case_geometry(model, seed),
            seconds=time.perf_counter() - t0)
        print(f"[core] {stem} s{seed} {core}: err {rec['err']:.6f} rf {all_rf['err']:.6f} mode {adp['mode']} "
              f"mass90 {tr['mass90_median']:.1f} path diffs {path_ret:.2g}/{path_rf:.2g} "
              f"({out[core]['seconds']:.1f}s)", flush=True)
    sa, sb = sub_scores["ac"], sub_scores["acft"]
    within = overlap(sa, sb)
    within.update(spearman=spearman_rows(sa, sb), n_queries=int(len(rows)))
    return dict(cores=out, within=within), models, data


def cross_seed(models, datas, core, a, b):
    """(3) across seeds for one core: the test rows common to both seeds' test splits (dataset rows; a seeded subset
    of MAX_QUERIES when larger), raw and common-case top-k overlap and Spearman over the common cases."""
    da, db = datas[a], datas[b]
    ta = np.asarray(da.meta["split_indices"]["test"])
    tb = np.asarray(db.meta["split_indices"]["test"])
    common = np.intersect1d(ta, tb)
    identical = bool(len(ta) == len(tb) and np.array_equal(np.sort(ta), np.sort(tb)))
    res = dict(seeds=[a, b], n_common_queries=int(len(common)), test_identical=identical)
    if len(common) == 0:
        return dict(res, computable=False)
    if len(common) > MAX_QUERIES:
        common = np.sort(np.random.default_rng([STAB_SALT, int(a), int(b)]).choice(common, MAX_QUERIES, replace=False))
    pa = {r: i for i, r in enumerate(ta.tolist())}
    pb = {r: i for i, r in enumerate(tb.tolist())}
    qa = torch.as_tensor([pa[r] for r in common.tolist()])
    qb = torch.as_tensor([pb[r] for r in common.tolist()])
    sa = scores_of(models[(core, a)], da.X_test[qa])
    sb = scores_of(models[(core, b)], db.X_test[qb])
    tra = np.asarray(da.meta["split_indices"]["train"])
    trb = np.asarray(db.meta["split_indices"]["train"])
    raw = overlap(sa, sb, tra, trb)
    cc, ia, ib = np.intersect1d(tra, trb, return_indices=True)
    res.update(computable=True, n_queries_used=int(len(common)), n_common_cases=int(len(cc)),
               **{f"raw_{k}": v for k, v in raw.items()})
    if len(cc) >= 2:
        ca = overlap(sa[:, ia], sb[:, ib], cc, cc)
        res.update(**{f"common_{k}": v for k, v in ca.items()}, spearman_common=spearman_rows(sa[:, ia], sb[:, ib]))
    return res


def analyse_task(stem, seeds, root=None) -> dict:
    t0 = time.perf_counter()
    per_seed, models, datas = {}, {}, {}
    for seed in seeds:
        res, mods, data = analyse_seed(stem, int(seed), root)
        per_seed[str(seed)] = res
        datas[int(seed)] = data
        for c, m in mods.items():
            models[(c, int(seed))] = m
    cross = {c: [cross_seed(models, datas, c, a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:]]
             for c in CORES}
    return dict(task=stem, task_type=itc.task_type_of(stem), status=STATUS, settings=settings(seeds),
                seeds=per_seed, cross_seed=cross, seconds=time.perf_counter() - t0)


def unit_path(out: Path, stem: str) -> Path:
    return Path(out) / "units" / f"{stem}.json"


def cmd_run(a) -> int:
    out = Path(a.out)
    seeds = [int(s) for s in a.seeds]
    want = jsonable(settings(seeds))
    failures = []
    torch.set_num_threads(1)
    for stem in a.tasks:
        path = unit_path(out, stem)
        if path.is_file():
            have = json.loads(path.read_text()).get("settings")
            if have == want:
                print(f"[recorded] {path}", flush=True)
                continue
            if not a.force:
                failures.append(f"{stem}: {path} exists with other settings (use --force to replace it)")
                continue
        try:
            res = analyse_task(stem, seeds, a.runs)
        except Exception as exc:  # noqa: BLE001  any failure costs only this task (exit 2 at the end); the rest go on
            failures.append(f"{stem}: {type(exc).__name__}: {exc}")
            print(f"[error] {stem}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            import traceback
            traceback.print_exc()
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(jsonable(res), indent=1))
        os.replace(tmp, path)
        print(f"[done] {stem} ({res['seconds']:.1f}s) -> {path}", flush=True)
    if failures:
        print("FAILED:\n" + "\n".join(failures), file=sys.stderr)
        return 2
    return 0


# ============================================================================ report


def _f(x, d=4):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, f".{d}f")


def _pct(x):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{100 * x:.1f}%"


def _mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def klabels():
    return [str(k) for k in KS] + ["all"]


def trunc_cell(tr, pipe, k):
    """The error cell at grid k (a k at or above the case count is the all-case prediction)."""
    c = tr[pipe].get(k)
    return tr[pipe]["all"] if c is None else c


def explanation_size(units, core, pipe, seeds, rel):
    """Per task: first grid k whose error is within ``rel`` of the all-case error (classification: summed wrong counts
    <= floor((1 + rel) x summed all-case wrong counts); regression: seed-mean RMSE <= (1 + rel) x the all-case one),
    and the first k from which every larger grid k stays within (stable)."""
    out = {}
    for t, u in units.items():
        cls = u["task_type"] == "classification"
        trs = [u["seeds"][str(s)]["cores"][core]["trunc"] for s in seeds]

        def val(k):
            cells = [trunc_cell(tr, pipe, k) for tr in trs]
            return sum(c["wrong"] for c in cells) if cls else float(np.mean([c["err"] for c in cells]))
        base = val("all")
        lim = math.floor((1 + rel) * base + 1e-9) if cls else (1 + rel) * base + REG_TIE
        ok = [val(k) <= lim for k in klabels()]
        first = next(k for k, o in zip(klabels(), ok) if o)
        stable = next(k for i, k in enumerate(klabels()) if all(ok[i:]))
        out[t] = (first, stable)
    return out


def load_units(out: Path, tasks):
    units, missing = {}, []
    for t in tasks:
        p = unit_path(out, t)
        if p.is_file():
            units[t] = json.loads(p.read_text())
        else:
            missing.append(t)
    return units, missing


def cmd_report(a) -> int:
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import holm, wilcoxon
    out = Path(a.out)
    seeds = [int(s) for s in a.seeds]
    units, missing = load_units(out, a.tasks)
    want = jsonable(settings(seeds))
    stale = [t for t, u in units.items() if u.get("settings") != want]
    for t in stale:
        units.pop(t)
    tasks = [t for t in a.tasks if t in units]
    scopes = {k: [t for t in v if t in units] for k, v in fx.scopes_of(a.tasks).items()}
    kind_of = itc.task_type_of
    csv_rows = dict(trunc=[], trunc_cmp=[], size=[], faith=[], faith_cmp=[], within=[], cross=[], bias=[], geom=[],
                    modes=[])
    # ---------------- (1) truncation
    for core in CORES:
        for pipe in ("ret", "rf"):
            cells = {}
            for t in tasks:
                for s in seeds:
                    tr = units[t]["seeds"][str(s)]["cores"][core]["trunc"]
                    for k in klabels():
                        c = trunc_cell(tr, pipe, k)
                        cells.setdefault((f"k{k}", t), {})[s] = dict(test_error=c["err"], n=c["n"], wrong=c["wrong"])
                    c = tr[f"{pipe}_all_recorded"]
                    cells.setdefault((f"k{pipe}_all_recorded", t), {})[s] = dict(test_error=c["err"], n=c["n"],
                                                                                 wrong=c["wrong"])
            for t in tasks:
                for k in [*klabels(), f"{pipe}_all_recorded"]:
                    cs = cells[(f"k{k}", t)]
                    csv_rows["trunc"].append(dict(core=core, pipeline=pipe, task=t, k=k,
                                                  err_mean=float(np.mean([cs[s]["test_error"] for s in seeds])),
                                                  wrong_sum=(sum(cs[s]["wrong"] for s in seeds)
                                                             if kind_of(t) == "classification" else None)))
            for scope, st in scopes.items():
                fam = [dict(compare(cells, kind_of, f"k{k}", "kall", st, seeds), core=core, pipeline=pipe, scope=scope,
                            k=str(k)) for k in KS]
                adj = holm({i: c["p"] for i, c in enumerate(fam) if math.isfinite(c["p"])})
                for i, c in enumerate(fam):
                    c.update(p_holm=adj.get(i, float("nan")), holm_family_size=len(adj))
                    c.pop("per_task", None)
                csv_rows["trunc_cmp"] += fam
            for rel in REL:
                sz = explanation_size({t: units[t] for t in tasks}, core, pipe, seeds, rel)
                for t, (first, stable) in sz.items():
                    csv_rows["size"].append(dict(core=core, pipeline=pipe, task=t, rel=rel, first_k=first,
                                                 stable_k=stable))
    # ---------------- (2) deletion faithfulness
    for core in CORES:
        for pipe in ("ret", "rf"):
            for scope, st in scopes.items():
                fam = []
                for m in MS:
                    for comp in COMPS:
                        per = []
                        for t in st:
                            ds = [units[t]["seeds"][str(s)]["cores"][core]["deletion"][f"{pipe}_m{m}"] for s in seeds]
                            pd_ = [d[f"d_{comp}"] for d in ds]
                            n = sum(p["n"] for p in pd_)
                            mean_seed = float(np.mean([p["mean"] for p in pd_]))
                            mu = sum(p["sum"] for p in pd_) / n
                            var = (sum(p["sumsq"] for p in pd_) - n * mu ** 2) / (n - 1) if n > 1 else float("nan")
                            dz = (mu / math.sqrt(var) if var and var > 0
                                  else 0.0 if abs(mu) <= 1e-12 else float("nan"))
                            res = "tie" if abs(mean_seed) <= TIE_FAITH else ("win" if mean_seed > 0 else "loss")
                            strict = "tie" if abs(mean_seed) <= REG_TIE else ("win" if mean_seed > 0 else "loss")
                            row = dict(core=core, pipeline=pipe, m=m, comparator=comp, task=t, d_mean=mean_seed, d_z=dz,
                                       result=res, result_strict=strict, n_queries=n,
                                       pos_share=sum(p["pos"] for p in pd_) / n,
                                       top_mean=float(np.mean([d["top_mean"] for d in ds])),
                                       comp_mean=float(np.mean([d[f"{comp}_mean"] for d in ds])))
                            if kind_of(t) == "classification":
                                row.update(top_flip=float(np.mean([d["top_flip"] for d in ds])),
                                           comp_flip=float(np.mean([d[f"{comp}_flip"] for d in ds])))
                            per.append(row)
                            if scope == "all":
                                csv_rows["faith"].append(row)
                        # pooled statistic: mean d within one task type; over both types (scope all) the scale-free
                        # d_z (mixed scopes: classification probability drops and standardised |delta yhat| are other units)
                        key = "d_mean" if scope in ("classification", "regression") else "d_z"
                        stat, p, nz = wilcoxon([r[key] for r in per if r[key] is not None and math.isfinite(r[key])])
                        w = lambda k, key="result": sum(r[key] == k for r in per)  # noqa: E731
                        fam.append(dict(core=core, pipeline=pipe, scope=scope, m=m, comparator=comp, tasks=len(per),
                                        wtl=f"{w('win')}/{w('tie')}/{w('loss')}",
                                        wtl_strict=f"{w('win', 'result_strict')}/{w('tie', 'result_strict')}/"
                                                   f"{w('loss', 'result_strict')}",
                                        d_mean=_mean([r["d_mean"] for r in per]),
                                        d_z_median=float(np.median([r["d_z"] for r in per if math.isfinite(r["d_z"])]))
                                        if any(math.isfinite(r["d_z"]) for r in per) else None,
                                        pooled_stat=key, wilcoxon_stat=stat, n_nonzero=nz, p=p))
                adj = holm({i: c["p"] for i, c in enumerate(fam) if math.isfinite(c["p"])})
                for i, c in enumerate(fam):
                    c.update(p_holm=adj.get(i, float("nan")), holm_family_size=len(adj))
                csv_rows["faith_cmp"] += fam
    # ---------------- (3) stability, (4) bias, (5) geometry, modes
    for t in tasks:
        u = units[t]
        w = [u["seeds"][str(s)]["within"] for s in seeds]
        csv_rows["within"].append(dict(task=t, **{f"jaccard{k}": _mean([x.get(f"jaccard{k}") for x in w]) for k in JK},
                                       spearman_mean=_mean([x["spearman"]["mean"] for x in w]),
                                       spearman_median=_mean([x["spearman"]["median"] for x in w]),
                                       n_queries=sum(x["n_queries"] for x in w)))
        for core in CORES:
            xs = u["cross_seed"][core]
            ok = [x for x in xs if x.get("computable")]
            row = dict(task=t, core=core, pairs=len(xs), computable=len(ok),
                       test_identical=sum(bool(x["test_identical"]) for x in xs),
                       common_queries_mean=_mean([x["n_common_queries"] for x in xs]),
                       common_cases_mean=_mean([x.get("n_common_cases") for x in ok]))
            for k in JK:
                row[f"raw_jaccard{k}"] = _mean([x.get(f"raw_jaccard{k}") for x in ok])
                row[f"common_jaccard{k}"] = _mean([x.get(f"common_jaccard{k}") for x in ok])
            row["spearman_common"] = _mean([(x.get("spearman_common") or {}).get("mean") for x in ok])
            csv_rows["cross"].append(row)
            cs = [u["seeds"][str(s)]["cores"][core] for s in seeds]
            b = [c["bias"] for c in cs]
            csv_rows["bias"].append(dict(task=t, core=core, n=sum(x["n"] for x in b),
                                         not_nearest_share=sum(x["not_nearest"] for x in b) / sum(x["n"] for x in b),
                                         incl_ties_share=sum(x["bias_decides_incl_ties"] for x in b) / sum(x["n"] for x in b),
                                         bias_margin=_mean([x["bias_margin_mean"] for x in b]),
                                         distance_margin=_mean([x["distance_margin_mean"] for x in b]),
                                         rank_median=_mean([x["top1_distance_rank_median"] for x in b]),
                                         top1_rel_bias=_mean([x["top1_bias_minus_mean_bias"] for x in b]),
                                         bias_sd=_mean([x["bias_sd"] for x in b])))
            g = [c["geometry"] for c in cs]
            csv_rows["geom"].append(dict(task=t, core=core, n_cases=_mean([x["n_cases"] for x in g]),
                                         **{k: _mean([x.get(k) for x in g]) for k in
                                            ("w_neg_entry_share", "w_cases_any_neg_share", "asym_max_rel",
                                             "asym_median_rel", "asym_mean_rel", "clipped_share", "zero_share",
                                             "triangle_violation_share")}))
            csv_rows["modes"].append(dict(task=t, core=core, modes="/".join(c["adapter_mode"] for c in cs),
                                          topk_mass=_mean([c["adapter_topk_mass_mean"] for c in cs]),
                                          mass50=_mean([c["trunc"]["mass50_median"] for c in cs]),
                                          mass90=_mean([c["trunc"]["mass90_median"] for c in cs]),
                                          path_ret=max(c["path_ret_max_diff"] for c in cs),
                                          path_rf=max(c["path_rf_max_diff"] for c in cs),
                                          rf_argmax_diff=sum(c["path_rf_argmax_diff"] or 0 for c in cs),
                                          ret_argmax_diff=sum(c.get("path_ret_argmax_diff") or 0 for c in cs),
                                          all_ret_vs_recorded=max(abs(c["trunc"]["ret"]["all"]["err"]
                                                                      - c["trunc"]["ret_all_recorded"]["err"]) for c in cs),
                                          all_rf_vs_recorded=max(abs(c["trunc"]["rf"]["all"]["err"]
                                                                     - c["trunc"]["rf_all_recorded"]["err"]) for c in cs),
                                          deletion_subset=any(c["deletion_subset"] for c in cs)))
    # paired acft vs ac over tasks (reference, not corrected)
    paired_rows = []
    for name, src, key in (("not_nearest_share", "bias", "not_nearest_share"),
                           ("incl_ties_share", "bias", "incl_ties_share"),
                           ("asym_max_rel", "geom", "asym_max_rel"), ("asym_median_rel", "geom", "asym_median_rel"),
                           ("w_neg_entry_share", "geom", "w_neg_entry_share"),
                           ("triangle_violation_share", "geom", "triangle_violation_share")):
        by = {(r["task"], r["core"]): r[key] for r in csv_rows[src]}
        diffs = [by[(t, "acft")] - by[(t, "ac")] for t in tasks
                 if by.get((t, "acft")) is not None and by.get((t, "ac")) is not None]
        stat, p, nz = wilcoxon(diffs)
        paired_rows.append(dict(metric=name, tasks=len(diffs), acft_lower=sum(d < 0 for d in diffs),
                                equal=sum(d == 0 for d in diffs), acft_higher=sum(d > 0 for d in diffs),
                                mean_diff=_mean(diffs), p=p))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in csv_rows.items():
        itc.write_csv(out / f"{name}.csv", rows)
    itc.write_csv(out / "acft_vs_ac.csv", paired_rows)
    (out / "summary.json").write_text(json.dumps(jsonable(dict(
        study=STUDY, status=STATUS, tasks=tasks, missing=missing, stale=stale, settings=want,
        trunc_cmp=csv_rows["trunc_cmp"], faith_cmp=csv_rows["faith_cmp"], acft_vs_ac=paired_rows)), indent=1))
    (out / "report.md").write_text(report_md(tasks, missing, stale, seeds, csv_rows, paired_rows))
    print(f"[report] {len(tasks)} tasks, {len(missing)} missing, {len(stale)} stale -> {out}", file=sys.stderr)
    return 2 if missing or stale else 0


def report_md(tasks, missing, stale, seeds, R, paired_rows) -> str:
    md = [f"# {STUDY}: interpretability evidence for the final prediction (retrieval + pair-RF)", "",
          f"Status: {STATUS} ({DECLARATION}). Generated by `tools/t1_explain_eval.py report` from "
          "`units/<task>.json`, which `tools/t1_explain_eval.py run` computed from recorded units only (runs/); "
          "nothing was trained. Cores: `ac` = recorded nnknn_ac (control), `acft` = recorded nnknn_acft (audit-fixed), "
          f"both from {fx.SOURCE_STUDY}; adapters: ac = {fx.INS_STUDY} arm full, acft = {fx.DEFAULT_STUDY} (K = 10, "
          f"mode res / ren chosen on validation). Seeds {', '.join(map(str, seeds))}. Every core reproduced its recorded "
          "test metric and every adapter its recorded test predictions before use, and this tool's float64 path (the one every "
          "number below uses) reproduced both within 1e-5 (retrieval) / 1e-4 (with the adapter), relative for regression "
          "(fatal checks).", "",
          f"Tasks: {len(tasks)}; missing: {len(missing)}" + (f" ({', '.join(missing)})" if missing else "") +
          f"; stale (other settings): {len(stale)}" + (f" ({', '.join(stale)})" if stale else ""), ""]
    # what the final prediction depends on
    modes = R["modes"]
    md += ["## 0. What the final prediction depends on", "",
           "The adapter's anchors are the K = 10 highest-attention cases. Mode `res`: final = all-case retrieval "
           "p0_all (every stored case) + sum over the 10 anchors of attention x (adapted - stored solution); mode "
           "`ren`: final = the 10 anchors only, attention renormalised over them (cases outside the top 10 have no "
           "influence). Units per mode (task x seed):", "",
           "| core | res | ren | mean top-10 attention mass | median mass50 | median mass90 |", "|---|---:|---:|---:|---:|---:|"]
    for core in CORES:
        sub = [r for r in modes if r["core"] == core]
        ms = "/".join(r["modes"] for r in sub).split("/") if sub else []
        md.append(f"| {core} | {ms.count('res')} | {ms.count('ren')} | {_f(_mean([r['topk_mass'] for r in sub]), 3)} | "
                  f"{_f(float(np.median([r['mass50'] for r in sub])) if sub else None, 1)} | "
                  f"{_f(float(np.median([r['mass90'] for r in sub])) if sub else None, 1)} |")
    md += ["", "Numerical path check (this tool's float64 path vs the model's / recorded predictions, max over seeds): "
           f"retrieval {_f(max((r['path_ret'] for r in modes), default=float('nan')), 8)}, adapter "
           f"{_f(max((r['path_rf'] for r in modes), default=float('nan')), 8)}; classification queries whose argmax "
           f"differs: retrieval {sum(r['ret_argmax_diff'] for r in modes)}, adapter "
           f"{sum(r['rf_argmax_diff'] for r in modes)}; max |all-case error on this path - recorded error|: retrieval "
           f"{_f(max((r['all_ret_vs_recorded'] for r in modes), default=float('nan')), 8)}, adapter "
           f"{_f(max((r['all_rf_vs_recorded'] for r in modes), default=float('nan')), 8)}. The k = all reference of "
           "section 1 is this path's all-case prediction (so that float32 rounding is not counted as a regression "
           "win or loss); the recorded errors are in `trunc.csv` (`ret_all_recorded`, `rf_all_recorded`).", ""]
    # (1)
    md += ["## 1. Top-k truncation", "",
           "Retrieval with only the k highest-attention cases (attention renormalised over them); `rf` = the adapter on "
           "top (anchors = the top min(k, 10) kept cases; at k >= 10 `ren` is unchanged by construction). Error per k "
           "on the whole test split; pooled vs the all-case prediction: W/T/L (A = truncated better / tie / worse; "
           "classification exact on integer wrong counts, regression |d| <= 1e-9), GMR = geometric mean of err_k / "
           "err_all (0.5/n offset for classification), two-sided Wilcoxon over per-task mean log ratios, Holm over "
           "the 8 k of each (core, pipeline, scope). Cell: GMR (W/T/L), `*` = Holm p < 0.05 (all scopes and p values: "
           "`trunc_cmp.csv`).", "",
           "| core | pipeline | scope | tasks | " + " | ".join(f"k={k}" for k in KS) + " |",
           "|---|---|---|---:|" + "---|" * len(KS)]
    tc = {(c["core"], c["pipeline"], c["scope"], c["k"]): c for c in R["trunc_cmp"]}
    for core in CORES:
        for pipe in ("ret", "rf"):
            for scope in ("all", "classification", "regression"):
                cs = [tc.get((core, pipe, scope, str(k))) for k in KS]
                if not cs[0] or not cs[0]["tasks"]:
                    continue
                md.append(f"| {core} | {pipe} | {scope} | {cs[0]['tasks']} | " + " | ".join(
                    f"{_f(c['gmr'], 3)} ({c['wtl']}){'*' if c['p_holm'] is not None and c['p_holm'] < 0.05 else ''}"
                    for c in cs) + " |")
    md += ["", "Per task (3-seed mean error; classification error rate, regression RMSE):", "",
           "| task | core | ret k=1 | k=5 | k=10 | k=50 | all | rf k=1 | k=5 | k=10 | all |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    te = {(r["task"], r["core"], r["pipeline"], r["k"]): r["err_mean"] for r in R["trunc"]}
    for t in tasks:
        for core in CORES:
            md.append(f"| {t} | {core} | " + " | ".join(_f(te.get((t, core, "ret", k))) for k in ("1", "5", "10", "50",
                                                                                                  "all"))
                      + " | " + " | ".join(_f(te.get((t, core, "rf", k))) for k in ("1", "5", "10", "all")) + " |")
    md += ["", "### Explanation size: the smallest grid k within 1% / 5% of the all-case error", "",
           "first = first grid k within; stable = first k from which every larger grid k stays within. Classification "
           "on summed wrong counts over seeds (<= floor(1.01 x / 1.05 x all-case)); regression on the seed-mean RMSE. "
           "Measured on the test split as a description: no k is selected or tuned here.",
           "", "| task | core | ret 1% first / stable | ret 5% first / stable | rf 1% first / stable | rf 5% first / "
           "stable | median mass90 |", "|---|---|---|---|---|---|---:|"]
    size = {(r["task"], r["core"], r["pipeline"], r["rel"]): f"{r['first_k']} / {r['stable_k']}" for r in R["size"]}
    m90 = {(r["task"], r["core"]): r["mass90"] for r in modes}
    for t in tasks:
        for core in CORES:
            md.append(f"| {t} | {core} | " + " | ".join(size.get((t, core, p, rel), "-") for p in ("ret", "rf")
                                                        for rel in REL) + f" | {_f(m90.get((t, core)), 1)} |")
    md += ["", "Per-task errors per k: `trunc.csv`.", ""]
    # (2)
    md += ["## 2. Deletion faithfulness of the final prediction", "",
           "Per query (seeded subset of 2000 test queries when larger, the F1 rule), remove the top-m attention cases, "
           "m random cases (mean of 10 draws), the m lowest-attention cases or the m nearest cases by learned distance "
           "(F1's learned-distance comparator; ties to section 4: bias moves the top cases away from the nearest); softmax renormalised over the rest, "
           "anchors re-chosen among the rest, forest unchanged. Change: classification drop of p(predicted class) "
           "(F1's comprehensiveness, signed), regression |delta yhat| (standardised). d = change(top) - "
           "change(comparator), paired per query; per task the 3-seed mean of d (win d > 0.005, tie |d| <= 0.005, "
           "the F1 tie; strict: |d| <= 1e-9 in `faith_cmp.csv`) and the paired effect size d_z = mean / sd over the "
           "pooled queries; pooled: Wilcoxon over the per-task mean d (mixed scopes such as all: over the per-task d_z, since "
           "probability drops and standardised |delta yhat| are different units), Holm over the 9 tests of each (core, "
           "pipeline, scope). Retrieval-only top vs random / lowest-attention is close to automatic (the prediction is "
           "the attention-weighted mean itself, so removing the heaviest cases removes the most weight): read it as a "
           "sanity check; the informative rows are the adapter pipeline and top vs nearest. Cell: W/T/L, mean d, median d_z, Holm p (all scopes: `faith_cmp.csv`).", "",
           "| core | pipeline | scope | vs | tasks | " + " | ".join(f"m={m}" for m in MS) + " |",
           "|---|---|---|---|---:|" + "---|" * len(MS)]
    fc = {(c["core"], c["pipeline"], c["scope"], c["comparator"], c["m"]): c for c in R["faith_cmp"]}
    for core in CORES:
        for pipe in ("ret", "rf"):
            for scope in ("all", "classification", "regression"):
                for comp in COMPS:
                    cs = [fc.get((core, pipe, scope, comp, m)) for m in MS]
                    if not cs[0] or not cs[0]["tasks"]:
                        continue
                    md.append(f"| {core} | {pipe} | {scope} | {comp} | {cs[0]['tasks']} | " + " | ".join(
                        f"{c['wtl']}, {_f(c['d_mean'], 3)}, {_f(c['d_z_median'], 2)}, {_f(c['p_holm'], 3)}"
                        for c in cs) + " |")
    md += ["", "Per task, m = 5, top vs random: mean change top / random and the result (classification: drop of "
           "p(predicted class); regression: |delta yhat|):", "",
           "| task | ac ret | ac rf | acft ret | acft rf |", "|---|---|---|---|---|"]
    fr = {(r["task"], r["core"], r["pipeline"]): r for r in R["faith"] if r["m"] == 5 and r["comparator"] == "random"}
    for t in tasks:
        cells = []
        for core in CORES:
            for pipe in ("ret", "rf"):
                r = fr.get((t, core, pipe))
                cells.append("-" if r is None else f"{_f(r['top_mean'], 3)} / {_f(r['comp_mean'], 3)} {r['result']}")
        md.append(f"| {t} | " + " | ".join(cells) + " |")
    md += ["", "All per-task values: `faith.csv` (scope all).", ""]
    # (3)
    md += ["## 3. Stability of the top attention cases", "",
           "ac vs acft of the same seed (same queries, same case base; deletion subset): Jaccard@k of the top-k cases "
           "and Spearman of the attention scores over all cases (mean over queries, mean over seeds).", "",
           "| task | J@1 | J@5 | J@10 | Spearman mean | Spearman median |", "|---|---:|---:|---:|---:|---:|"]
    for r in R["within"]:
        md.append(f"| {r['task']} | {_f(r['jaccard1'], 3)} | {_f(r['jaccard5'], 3)} | {_f(r['jaccard10'], 3)} | "
                  f"{_f(r['spearman_mean'], 3)} | {_f(r['spearman_median'], 3)} |")
    md += ["", "Across seeds (pairs 50-51, 50-52, 51-52) per core, on the test rows common to both seeds' test splits "
           "(identified by dataset row; the splits differ by seed unless `test identical` counts the pair): raw = each "
           "seed's own top-k (dataset rows; cases of only one training set count as disagreement); common = top-k "
           "among the cases in both training sets; Spearman over the common cases.", "",
           "| task | core | pairs computable / test identical | common queries | common cases | raw J@1 / J@10 | "
           "common J@1 / J@10 | Spearman common |", "|---|---|---|---:|---:|---|---|---:|"]
    for r in R["cross"]:
        md.append(f"| {r['task']} | {r['core']} | {r['computable']}/{r['pairs']} / {r['test_identical']} | "
                  f"{_f(r['common_queries_mean'], 0)} | {_f(r['common_cases_mean'], 0)} | {_f(r['raw_jaccard1'], 3)} / "
                  f"{_f(r['raw_jaccard10'], 3)} | {_f(r['common_jaccard1'], 3)} / {_f(r['common_jaccard10'], 3)} | "
                  f"{_f(r['spearman_common'], 3)} |")
    # (4)
    md += ["", "## 4. What decides attention: bias vs distance for the top-1 case", "",
           "score = bias - distance. not nearest = the top-1 attention case is not in the nearest set (learned distance "
           "within 1e-12 of the minimum); incl. ties = not nearest, or the nearest set has more than one case (then "
           "the bias picks among them). Margins over the attention-best nearest case, mean over the not-nearest "
           "queries: bias gained, distance paid. All test queries, pooled over seeds.", "",
           "| task | core | not nearest | incl. ties | bias margin | distance margin | median distance rank of top-1 | "
           "top-1 bias - mean bias | bias sd |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in R["bias"]:
        md.append(f"| {r['task']} | {r['core']} | {_pct(r['not_nearest_share'])} | {_pct(r['incl_ties_share'])} | "
                  f"{_f(r['bias_margin'], 3)} | {_f(r['distance_margin'], 3)} | {_f(r['rank_median'], 1)} | "
                  f"{_f(r['top1_rel_bias'], 3)} | {_f(r['bias_sd'], 3)} |")
    # (5)
    md += ["", "## 5. Distance asymmetry and non-metric behaviour", "",
           "D[i, j] = learned distance of case i as query to stored case j (j's effective weights). Asymmetry relative "
           "to the median off-diagonal D; clipped = negative squared distance (relu to 0) between distinct "
           "non-duplicate cases; zero = distance exactly 0 between them; triangle = share of 200000 seeded triples "
           "with D[i,k] > D[i,j] + D[j,k]. Means over seeds.", "",
           "| task | core | neg. W entries | cases with neg. W | max abs(D - D^T) / med D | median abs(D - D^T) / med D | "
           "clipped | zero | triangle viol. |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in R["geom"]:
        md.append(f"| {r['task']} | {r['core']} | {_pct(r['w_neg_entry_share'])} | {_pct(r['w_cases_any_neg_share'])} | "
                  f"{_f(r['asym_max_rel'], 3)} | {_f(r['asym_median_rel'], 4)} | {_pct(r['clipped_share'])} | "
                  f"{_pct(r['zero_share'])} | {_pct(r['triangle_violation_share'])} |")
    md += ["", "### acft vs ac over tasks (paired; reference, not corrected)", "",
           "| metric | tasks | acft lower / equal / higher | mean (acft - ac) | Wilcoxon p |", "|---|---:|---|---:|---:|"]
    for r in paired_rows:
        md.append(f"| {r['metric']} | {r['tasks']} | {r['acft_lower']} / {r['equal']} / {r['acft_higher']} | "
                  f"{_f(r['mean_diff'], 4)} | {_f(r['p'])} |")
    return "\n".join(md) + "\n"


# ============================================================================ jobs

# seed-50 shapes (n_train, input dim, n_test): tools/t1_small_checks.SHAPES
# Calibration (accel, one thread, 2026-12-08, synthetic untrained cores and 64-tree depth-12 forests at the largest
# shapes; /srv/joker/tmp/nnknn-wave3/explain/bench): distance passes ~7e7 [query x case x dim] elements / s; sort +
# cumsum of the truncation ~2.5e-7 s per (query, case); deletion ~3.5e-6 s per (subset query, case) + 5 s; case-case
# geometry ~n^2 d / 8e7 + 3e-7 n^2 s. Measured per (core, seed): 363705 124 s, 363681 108 s, 363631 87 s, 363693 55 s,
# car 29 s.
EL_RATE = 7e7
LOAD_S = 35.0  # per (core, seed): data split share + 4 recorded units (event parse, state files) + context
R760_FACTOR = 0.4  # r760 vs accel per-thread time (earlier accel-based estimates ran 3-10x too high)


def task_cost(stem) -> tuple[float, float]:
    """(est seconds on r760, peak GB) of one task (3 seeds x 2 cores), from the seed-50 shapes
    (``tools/t1_small_checks.SHAPES``: n_train, input dim, n_test) and the representation (mlp: 16 dims)."""
    from tools.t1_small_checks import SHAPES
    n, dim, nt = SHAPES[stem]
    rep = itc.task_config(stem)["params"]["representation"]
    d = 16 if rep == "mlp" else dim
    q = min(nt, MAX_QUERIES)
    per = (3 * nt * n * d / EL_RATE + 2.5e-7 * nt * n + 3.5e-6 * 13 / 12 * q * n + 5 + n * n * d / 8e7 + 3e-7 * n * n
           + q * n * d / EL_RATE + 5 + LOAD_S)
    cross = 3 * 2 * (2 * q * n * d / EL_RATE + 5)
    sec = (6 * per + cross) * R760_FACTOR + 30
    gb = 1.5 + (8 * n * n * 6 + 8 * q * n * 10) / 1e9
    return sec, gb


def cmd_jobs(a) -> int:
    costs = {t: task_cost(t) for t in a.tasks}
    groups = [[] for _ in range(max(1, min(a.groups, len(costs))))]
    load = [0.0] * len(groups)
    for t in sorted(costs, key=lambda t: -costs[t][0]):  # longest first onto the lightest group
        i = int(np.argmin(load))
        groups[i].append(t)
        load[i] += costs[t][0]
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    logs = f"{a.logs}/{STUDY}"
    jobs1 = []
    for i, g in enumerate(groups):
        if not g:
            continue
        jobs1.append(dict(name=f"explain_eval_g{i + 1:02d}", cwd=a.cwd,
                          argv=[a.python, "tools/t1_explain_eval.py", "run", "--tasks", *sorted(g)],
                          log=f"{logs}/run_g{i + 1:02d}.log", est_seconds=int(math.ceil(1.5 * load[i] / 60) * 60),
                          mem_gb=max(3.0, float(math.ceil(max(costs[t][1] for t in g))))))
    jobs2 = [dict(name="explain_eval_report", cwd=a.cwd, argv=[a.python, "tools/t1_explain_eval.py", "report"],
                  log=f"{logs}/report.log", est_seconds=300, mem_gb=2.0)]
    for name, jobs in (("jobs_1.jsonl", jobs1), ("jobs_2.jsonl", jobs2)):
        with open(od / name, "w") as fh:
            for j in jobs:
                fh.write(json.dumps(j) + "\n")
    tot = sum(load) / 3600
    print(f"{len(jobs1)} run jobs -> {od / 'jobs_1.jsonl'} (then {od / 'jobs_2.jsonl'}); {tot:.2f} CPU h estimated "
          f"(r760), longest job {max(j['est_seconds'] for j in jobs1) / 3600:.2f} h, peak "
          f"{max(j['mem_gb'] for j in jobs1)} GB", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--tasks", nargs="+", default=list(TASKS), help="config stems or bare dataset names")
        p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
        p.add_argument("--out", default=str(OUT))
        if name == "run":
            p.add_argument("--runs", default=None, help="run root holding the recorded studies (default $NNKNN_RUNS)")
            p.add_argument("--force", action="store_true", help="replace a task file written with other settings")
    p = sub.add_parser("jobs")
    p.add_argument("--tasks", nargs="+", default=list(TASKS))
    p.add_argument("--groups", type=int, default=8)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--cwd", default="/mnt/largedata/NN-KNN/neural-cbr")
    p.add_argument("--python", default="/mnt/largedata/NN-KNN/.venv/bin/python")
    p.add_argument("--logs", default="/mnt/largedata/NN-KNN/logs")
    a = ap.parse_args(argv)
    a.tasks = list(dict.fromkeys(itc.resolve_task(t) for t in a.tasks))  # every name checked before anything is read
    if a.cmd == "run":
        if len(a.seeds) < 1:
            raise SystemExit("give at least one seed")
        if a.runs is not None or os.environ.get("NNKNN_RUNS"):
            from model.common.tracking import runs_root
            runs_root(a.runs)  # the run root must exist before anything is read
    return {"run": cmd_run, "report": cmd_report, "jobs": cmd_jobs}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
