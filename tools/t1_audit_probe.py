"""Audit probe: how often four failure modes of the NN-kNN core occur on RECORDED T1 units (nothing is trained).

    python tools/t1_audit_probe.py dump [--studies handoff_allcaseF_r760 revnoise_20261130_r760] [--tasks iris ...]
                                        [--seeds 50 51 52] [--arms allcaseF maskedF] [--mem-mb 1024]
                                        [--out results/t1/audit_probe_20261205]
    python tools/t1_audit_probe.py report [--out results/t1/audit_probe_20261205]

Exploratory, our choice, not a PI decision (configs/t1/audit_probe_20261205/DECLARATION.md). The four measurements
follow the mathematics audit of the NN-kNN core (main/reports/nnknn_math_gradient_audit_2026-12-03.md):

* M1 zero support (pre-top-k): P_true = 0 under the unit's own top K; their NLL share; accuracy on them; the same
  weights re-scored dense. Regression: effective number of neighbours 1 / sum w^2 and single-case neighbourhoods.
* M2 probability floor: the distribution of P_true (shares below 1e-8, 1e-6, 1e-4, 1e-2) and the share of the
  training-stream NLL held by queries at the floor (P_true < 1e-8); revnoise cores split by flipped / clean label.
* M3 glocal weights: effective per-case feature weights W = leaky(G) @ leaky(F) as the forward pass computes them;
  (query, case) pairs with negative squared distance before the clamp or distance < 1e-8 after it (collapsed), for
  distinct rows that are not exact input duplicates; queries whose top-1 case is such a pair.
* M4 exposure and bias: per stored case its exposure on the training stream (training queries giving it positive
  weight, total weight); unexposed cases (masked: no positive weight; all-case: total weight < 1e-6); their learned
  bias against the exposed ones, and the drift from the recorded initial bias.

``dump`` reads ONLY the run root (``$NNKNN_RUNS``, default NN-KNN/runs) and the committed configs; one job = one
(study, task, seed), written to ``<out>/units/<study>__<task>__s<seed>.jsonl`` with one line per unit (study, arm,
model). A job whose lines are all present with this ``PROBE_VERSION`` is skipped (resume = reuse); a runner can start
the jobs in parallel on another host. ``report`` reads those lines and writes ``units.csv``, ``per_task.csv``,
``pooled.csv`` and ``report.md`` in ``<out>``.

Units: study ``handoff_allcaseF_r760`` (p1): arms ``allcaseF`` and ``maskedF`` (experiments ``<arm>_20261126``),
models ``core`` (``_core__tuned`` state ``objects``) and ``F`` (``tuned__F`` checkpoint ``model_state``; diabets: the
declared reuse arm, i.e. the core), loaded exactly as ``tools/t1_faithfulness.py`` loads them. Study
``revnoise_20261130_*``: experiments ``revnoise_n10`` and ``revnoise_n20``, model ``core`` (stage ``_core`` state
``objects``), classification only; the flipped training rows are rebuilt with ``model.t1.label_noise`` from the
config's rate and salt and checked against the core's stored labels.

Before measuring, the rebuilt model must reproduce the unit's recorded test metric with ``core.evaluate`` (accuracy to
1e-6, standardized RMSE to 1e-5, as tools/t1_faithfulness.py) and the rebuilt split must equal the recorded
``task.split_indices``; otherwise the line has status ``skipped`` and no numbers.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
os.environ.setdefault("NNKNN_DEVICE", "cpu")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

PROBE_VERSION = 1
OUT = REPO / "results" / "t1" / "audit_probe_20261205"
P1_STUDY = "handoff_allcaseF_r760"
P1_ARMS = ("allcaseF", "maskedF")
REVNOISE_PREFIX = "revnoise_20261130"
REVNOISE_EXPS = {"revnoise_n10": "n10", "revnoise_n20": "n20"}
REVNOISE_CFG = REPO / "configs" / "t1" / "revnoise_20261130"
SEEDS = (50, 51, 52)
STREAMS = ("train", "val", "test")
LOSS_EPS = 1e-8  # classification_class_mass_loss floor
FLOOR_LEVELS = (1e-8, 1e-6, 1e-4, 1e-2)
COLLAPSE_D = 1e-8  # distance below this after the clamp = collapsed (the model's own identical threshold)
UNEXPOSED_W = 1e-6  # all-case: total training-stream weight below this = unexposed
LEAKY = 0.001
EMBARGO = ("sel_fresh", "held_out")


def _lvl(x: float) -> str:
    return f"{x:.0e}".replace("-0", "-")  # 1e-8, 1e-6, 1e-4, 1e-2


# --------------------------------------------------------------------------- measurements on one model


def effective_feature_weights(model) -> torch.Tensor:
    """W [n, D] = leaky(G[:n]) @ leaky(F), exactly the ``GlocalFeatureWeight.forward`` factors (float32)."""
    gw = model.glocal_weightor
    if gw is None:
        raise ValueError("the probe needs a glocal weightor (every T1 core has one)")
    n = model.case_count()
    with torch.no_grad():
        fw = F.leaky_relu(gw.feature_weights, negative_slope=LEAKY)
        g = F.leaky_relu(model.glocal_weights[:n], negative_slope=LEAKY)
        return torch.matmul(g, fw)


def glocal_stats(model) -> dict:
    """M3 part 1: sign statistics of the effective weights and of their factors."""
    W = effective_feature_weights(model).double()
    n = model.case_count()
    G = model.glocal_weights[:n].detach().double()
    Fw = model.glocal_weightor.feature_weights.detach().double()
    mean = float(W.mean())
    return {"m3_S": int(G.shape[1]), "m3_D": int(W.shape[1]),
            "m3_w_neg_entry_share": float((W < 0).double().mean()),
            "m3_cases_any_neg_share": float((W < 0).any(1).double().mean()),
            "m3_cases_all_neg_share": float((W < 0).all(1).double().mean()),
            "m3_w_min": float(W.min()), "m3_w_mean": mean,
            "m3_w_min_over_mean": float(W.min()) / mean if mean != 0 else float("nan"),
            "m3_G_neg_share": float((G < 0).double().mean()), "m3_F_neg_share": float((Fw < 0).double().mean())}


def row_groups(*arrays) -> list[np.ndarray]:
    """One integer per row so that two rows get the same integer iff their input vectors are exactly equal (over
    all given arrays together)."""
    mats = [np.asarray(a, dtype=np.float64).reshape(len(a), -1) for a in arrays]
    allm = np.concatenate(mats) if mats else np.zeros((0, 1))
    allm = np.where(allm == 0, 0.0, allm)  # -0.0 == 0.0 as the comparison does
    _, inv = np.unique(allm, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    out, s = [], 0
    for m in mats:
        out.append(inv[s:s + len(m)])
        s += len(m)
    return out


def batch_rows(n_cases: int, feat_dim: int, mem_bytes: int) -> int:
    """Queries per batch so that the [B, n, D] float32 temporaries of ``retrieve`` (about 3 alive) fit ``mem_bytes``."""
    return int(max(1, min(4096, mem_bytes // max(1, 3 * 4 * n_cases * max(1, feat_dim)))))


def _feat_dim(model) -> int:
    return int(model.glocal_weightor.feature_weights.shape[1])


def query_pass(model, X, y, qids, gid_q, gid_c, *, mem_bytes, exposure=None):
    """One query stream through ``model.retrieve`` exactly as recorded (eval mode, ``exclude_identical=False``,
    ``query_case_ids`` for the training stream). Returns per-query arrays and pair counts (see ``probe_model``)."""
    n = model.case_count()
    cls = model.task_type == "classification"
    masked = bool(model.config.get("pre_topk_mask", False))
    tau = max(float(model.tau), 1e-8)
    ids = model.active_case_ids()
    labels32 = model.labels[:n].float()
    b32 = model.biases[:n].detach()
    B = batch_rows(n, _feat_dim(model), mem_bytes)
    captured = {}

    def hook(_mod, _inp, out):
        captured["u"] = torch.sum(out, dim=-1)  # the model's own pre-clamp sum (same tensor, same op)

    h = model.glocal_weightor.register_forward_hook(hook)
    acc = {k: [] for k in ("Pt", "nll", "correct", "Pt_dense", "nll_dense", "correct_dense", "neff", "npos",
                           "pred")}
    pairs = dict(eligible=0, dup=0, nondup=0, neg_u=0, collapsed=0, collapsed_emb_equal=0, top1_collapsed=0,
                 top1_dup=0)
    worst_d = 0.0
    try:
        with torch.no_grad():
            if model.feature_extractor is not None or model.momentum_encoder is not None:
                cf = model._extract_features(torch.arange(n, device=model.cases.device))
            else:
                cf = model.cases[:n]
            for s in range(0, len(X), B):
                xb = X[s:s + B]
                qb = None if qids is None else qids[s:s + B]
                r = model.retrieve(xb, exclude_identical=False, query_case_ids=qb)
                if not torch.equal(r["case_indices"], torch.arange(n, device=r["case_indices"].device)):
                    raise ValueError("expected full active-case retrieval")
                u, d, w = captured.pop("u"), r["distances"], r["weights"]
                dd = (torch.sqrt(torch.relu(u)) - d).abs()
                worst_d = max(worst_d, float(dd.max()) if dd.numel() else 0.0)
                rr = torch.arange(len(xb))
                elig = torch.ones_like(d, dtype=torch.bool)
                if qb is not None:
                    elig = ids.view(1, -1) != qb.view(-1, 1)
                dup = torch.from_numpy(gid_q[s:s + B][:, None] == gid_c[None, :]) & elig
                nondup = elig & ~dup
                col = (d < COLLAPSE_D) & nondup
                pairs["eligible"] += int(elig.sum())
                pairs["dup"] += int(dup.sum())
                pairs["nondup"] += int(nondup.sum())
                pairs["neg_u"] += int(((u < 0) & nondup).sum())
                pairs["collapsed"] += int(col.sum())
                if col.any():
                    qf = model.feature_extractor(xb) if model.feature_extractor is not None else xb
                    if getattr(model, "mcb_normalize_embeddings", False) and model.feature_extractor is not None:
                        qf = F.normalize(qf, p=2, dim=-1)
                    _, inv = torch.unique(torch.cat([cf, qf]).double(), dim=0, return_inverse=True)
                    emb_eq = inv[n:].view(-1, 1) == inv[:n].view(1, -1)
                    pairs["collapsed_emb_equal"] += int((col & emb_eq).sum())
                top1 = w.argmax(1)
                pairs["top1_collapsed"] += int(col[rr, top1].sum())
                pairs["top1_dup"] += int(dup[rr, top1].sum())
                if exposure is not None:
                    exposure["count"] += (w > 0).sum(0).double()
                    exposure["total"] += w.double().sum(0)
                if cls:
                    yb = y[s:s + B].long()
                    Fm = w @ labels32  # as core.evaluate
                    p = Fm / Fm.sum(1, keepdim=True).clamp_min(1e-12)
                    pr = p.clamp_min(0.0) + LOSS_EPS  # classification_class_mass_loss, per query
                    pr = pr / pr.sum(1, keepdim=True).clamp_min(LOSS_EPS)
                    acc["Pt"].append(p[rr, yb].double())
                    acc["nll"].append(-pr[rr, yb].log().double())
                    acc["correct"].append(p.argmax(1) == yb)
                    if masked:  # the same scores, softmax over every eligible case (dense)
                        z = (b32.view(1, -1) - d).double().masked_fill(~elig, float("-inf")) / tau
                        wd = torch.softmax(z - z.max(1, keepdim=True).values, dim=1)
                        pd = wd @ labels32.double()
                        prd = pd.clamp_min(0.0) + LOSS_EPS
                        prd = prd / prd.sum(1, keepdim=True)
                        acc["Pt_dense"].append(pd[rr, yb])
                        acc["nll_dense"].append(-prd[rr, yb].log())
                        acc["correct_dense"].append(pd.argmax(1) == yb)
                else:
                    acc["pred"].append((w @ labels32).view(-1).double())
                wd64 = w.double()
                acc["neff"].append(1.0 / (wd64 ** 2).sum(1))
                acc["npos"].append((w > 0).sum(1))
    finally:
        h.remove()
    if worst_d > 1e-6:
        raise AssertionError(f"sqrt(relu(u)) differs from the model's distances by {worst_d:.3g}")
    out = {k: torch.cat(v).cpu().numpy() for k, v in acc.items() if v}
    out["pairs"] = pairs
    out["dist_check"] = worst_d
    return out


def _q(a, q):
    return float(np.quantile(a, q)) if len(a) else float("nan")


def stream_summary(res, *, cls, masked, n_cases, flipped=None) -> dict:
    """Flat numbers of one stream (prefix added by the caller). Counts are kept for count-weighted pooling."""
    o = {"nq": int(len(res["neff"]))}
    nq = o["nq"]
    pr = res["pairs"]
    o.update({f"pairs_{k}": int(v) for k, v in pr.items()})
    o["m3_neg_u_share"] = pr["neg_u"] / pr["nondup"] if pr["nondup"] else float("nan")
    o["m3_collapsed_share"] = pr["collapsed"] / pr["nondup"] if pr["nondup"] else float("nan")
    o["m3_top1_collapsed_share"] = pr["top1_collapsed"] / nq if nq else float("nan")
    o["dist_check"] = float(res["dist_check"])
    o["neff_mean"] = float(np.mean(res["neff"])) if nq else float("nan")
    o["neff_median"] = _q(res["neff"], 0.5)
    o["n_single"] = int((res["npos"] == 1).sum())
    o["single_share"] = o["n_single"] / nq if nq else float("nan")
    if not cls:
        return o
    Pt, nll, cor = res["Pt"], res["nll"], res["correct"]
    zero = Pt == 0
    o.update(n_zero=int(zero.sum()), zero_share=float(zero.mean()) if nq else float("nan"),
             acc=float(cor.mean()) if nq else float("nan"), nll=float(nll.mean()) if nq else float("nan"),
             nll_sum=float(nll.sum()), zero_nll_sum=float(nll[zero].sum()),
             zero_correct=int(cor[zero].sum()))
    o["zero_acc"] = o["zero_correct"] / o["n_zero"] if o["n_zero"] else float("nan")
    for lv in FLOOR_LEVELS:
        c = int((Pt < lv).sum())
        o[f"n_lt_{_lvl(lv)}"] = c
        o[f"lt_{_lvl(lv)}_share"] = c / nq if nq else float("nan")
    fl = Pt < FLOOR_LEVELS[0]
    o["floor_nll_sum"] = float(nll[fl].sum())
    o["floor_nll_share"] = o["floor_nll_sum"] / o["nll_sum"] if o["nll_sum"] > 0 else float("nan")
    for q in (0.01, 0.05, 0.5):
        o[f"Pt_q{int(q * 100):02d}"] = _q(Pt, q)
    if masked and "Pt_dense" in res:
        cd = res["correct_dense"]
        o.update(dense_acc=float(cd.mean()) if nq else float("nan"),
                 dense_nll=float(res["nll_dense"].mean()) if nq else float("nan"),
                 dense_n_correct=int(cd.sum()), dense_zero_correct=int(cd[zero].sum()),
                 dense_zero_Pt_mean=float(res["Pt_dense"][zero].mean()) if zero.any() else float("nan"))
        o["dense_zero_acc"] = o["dense_zero_correct"] / o["n_zero"] if o["n_zero"] else float("nan")
    if flipped is not None:
        for tag, m in (("flip", flipped), ("clean", ~flipped)):
            k = int(m.sum())
            o[f"{tag}_nq"] = k
            for lv in FLOOR_LEVELS:
                c = int((Pt[m] < lv).sum())
                o[f"{tag}_n_lt_{_lvl(lv)}"] = c
                o[f"{tag}_lt_{_lvl(lv)}_share"] = c / k if k else float("nan")
            o[f"{tag}_nll_sum"] = float(nll[m].sum())
            o[f"{tag}_floor_nll_sum"] = float(nll[m & fl].sum())
            o[f"{tag}_floor_nll_share"] = (o[f"{tag}_floor_nll_sum"] / o[f"{tag}_nll_sum"]
                                          if o[f"{tag}_nll_sum"] > 0 else float("nan"))
            o[f"{tag}_Pt_median"] = _q(Pt[m], 0.5)
        o["floor_flipped_share"] = (int((fl & flipped).sum()) / int(fl.sum())) if fl.any() else float("nan")
    return o


def exposure_summary(model, exposure, bias_init) -> dict:
    """M4 from the training-stream exposure accumulated by ``query_pass``."""
    n = model.case_count()
    cnt = exposure["count"].cpu().numpy()
    tot = exposure["total"].cpu().numpy()
    b = model.biases[:n].detach().double().cpu().numpy()
    G = model.glocal_weights[:n].detach().double().cpu().numpy()
    S = G.shape[1]
    masked = bool(model.config.get("pre_topk_mask", False))
    un_mask, un_all = cnt == 0, tot < UNEXPOSED_W
    unexposed = un_mask if masked else un_all
    o = {"m4_rule": "count==0" if masked else f"total<{UNEXPOSED_W:g}", "m4_n_cases": int(n),
         "m4_n_zero_count": int(un_mask.sum()), "m4_n_total_lt": int(un_all.sum()),
         "m4_n_unexposed": int(unexposed.sum()), "m4_unexposed_share": float(unexposed.mean()) if n else float("nan"),
         "m4_exposure_count_median": _q(cnt, 0.5), "m4_exposure_total_median": _q(tot, 0.5),
         "m4_bias_init": None if bias_init is None else float(bias_init)}
    for tag, m in (("unexp", unexposed), ("exp", ~unexposed)):
        k = int(m.sum())
        o[f"m4_{tag}_n"] = k
        o[f"m4_{tag}_bias_mean"] = float(b[m].mean()) if k else float("nan")
        for q in (0.1, 0.5, 0.9):
            o[f"m4_{tag}_bias_q{int(q * 100)}"] = _q(b[m], q)
        o[f"m4_{tag}_G_absdev_mean"] = float(np.abs(G[m] - 1.0 / S).mean()) if k else float("nan")
        if bias_init is not None:
            o[f"m4_{tag}_drift_mean"] = float((b[m] - bias_init).mean()) if k else float("nan")
            o[f"m4_{tag}_absdrift_mean"] = float(np.abs(b[m] - bias_init).mean()) if k else float("nan")
    return o


def probe_model(model, streams: dict, *, bias_init=None, flipped=None, mem_bytes=1 << 30) -> dict:
    """All four measurements of one model.

    ``streams``: {name: (X, y, query_case_ids or None)}; the stream named ``train`` must hold the stored cases as
    queries with their stable ids (leave-one-out by id, as ``core.train_retrieval``); exposure (M4) is accumulated on
    it. ``flipped``: bool per training row (revnoise), splits the train stream in M2.
    """
    model.eval()
    n = model.case_count()
    cls = model.task_type == "classification"
    masked = bool(model.config.get("pre_topk_mask", False))
    cases_np = model.cases[:n].detach().cpu().numpy()
    gids = row_groups(cases_np, *[s[0].detach().cpu().numpy() for s in streams.values()])
    gid_c = gids[0]
    out = {"n_cases": int(n), "masked": masked, "top_k": int(model.config.get("top_k", 0)),
           "tau": float(model.tau), **glocal_stats(model)}
    exposure = None
    for (name, (X, y, qids)), gid_q in zip(streams.items(), gids[1:]):
        ex = None
        if name == "train":
            exposure = {"count": torch.zeros(n, dtype=torch.float64), "total": torch.zeros(n, dtype=torch.float64)}
            ex = exposure
        res = query_pass(model, X, y, qids, gid_q, gid_c, mem_bytes=mem_bytes, exposure=ex)
        summ = stream_summary(res, cls=cls, masked=masked, n_cases=n, flipped=flipped if name == "train" else None)
        out.update({f"{name}_{k}": v for k, v in summ.items()})
        if not cls:
            out[f"{name}_rmse"] = float(np.sqrt(np.mean((res["pred"] - y.double().cpu().numpy().reshape(-1)) ** 2)))
    if exposure is not None:
        out.update(exposure_summary(model, exposure, bias_init))
    return out


# --------------------------------------------------------------------------- recorded units


def check_reproduction(got: float, recorded: float, cls: bool) -> tuple[bool, float]:
    """(ok, |diff|): the rebuilt model's test metric against the unit's recorded one, at the faithfulness tolerance."""
    from t1_faithfulness import ACC_TOL, RMSE_TOL
    diff = abs(float(got) - float(recorded))
    return bool(diff <= (ACC_TOL if cls else RMSE_TOL)), diff


def eval_metric(model, X, y, mem_bytes):
    """``core.evaluate`` (the code that produced the recorded row) in batches that fit ``mem_bytes``."""
    from model.common.core import evaluate
    e = evaluate(model, X, y, batch_size=batch_rows(model.case_count(), _feat_dim(model), mem_bytes))
    if model.task_type == "classification":
        return e["accuracy_pre"], e["loss_pre"]
    return e["rmse_pre"], e["loss_pre"]


def kind_of(study: str) -> str:
    if study.startswith(REVNOISE_PREFIX):
        return "revnoise"
    if study.startswith("handoff_allcaseF"):
        return "p1"
    raise ValueError(f"unknown study {study!r}: expected {P1_STUDY} or {REVNOISE_PREFIX}_*")


def p1_units(root: Path, study: str, task: str, seed: int, arms, mem_bytes):
    """Yield (meta, loader) per unit of one p1 (task, seed); loader() -> (model, data, streams, bias_init, recorded)."""
    import t1_faithfulness as tf
    from model.common.tracking import load_run
    from model.t1 import records
    import t1_run
    for arm in arms:
        base = root / "t1" / study / f"{arm}_20261126" / task
        try:
            tt, name, cfg_path = tf.task_of(task, arm)
        except FileNotFoundError:
            continue  # no such p1 task
        if not base.is_dir():
            for mname in ("core", "F"):
                yield ({"study": study, "arm": arm, "model": mname, "task": task, "task_type": tt, "dataset": name,
                        "seed": seed, "row_unit": None}, None)
            continue
        cache = {}

        def core_and_data(base=base, cfg_path=cfg_path, cache=cache):
            if not cache:
                cfg = t1_run.load_config(cfg_path)
                data = tf.data_for(cfg, seed)
                obj = records.unpack(load_run(base / "_core__tuned" / f"s{seed}", arrays=False).load_state("objects"))
                cache.update(data=data, core=obj["model"], cc=obj["cc"])
            return cache["data"], cache["core"], cache["cc"]

        f_unit = tf.REUSE_IS_F.get(task, "tuned__F")
        for mname, row_unit in (("core", "tuned__retrieval_only"), ("F", f_unit)):
            meta = {"study": study, "arm": arm, "model": mname, "task": task, "task_type": tt, "dataset": name,
                    "seed": seed, "row_unit": row_unit}

            def load(mname=mname, row_unit=row_unit, base=base, f_unit=f_unit, tt=tt):
                data, core, cc = core_and_data()
                unit = base / row_unit / f"s{seed}"
                rec = tf.unit_records(unit, ["row", "manifest", "state/checkpoint"])
                if rec["_status"] != "complete":
                    raise RuntimeError(f"{unit} is {rec['_status']}")
                info = {"split_check": tf.split_check(data, rec.get("manifest"))}
                row = rec["row"]
                if mname == "core" or f_unit != "tuned__F":
                    model, same = core, True
                else:
                    ck = tf.load_named_state(unit, rec, "checkpoint")
                    model = tf.f_model(core, cc, ck, data.num_classes)
                    same = tf.same_state(core, ck["model_state"])
                info["F_equals_core"] = bool(same) if mname == "F" else None
                metric = "test_accuracy_pre" if tt == "classification" else "test_rmse_pre"
                recorded = {"metric": float(row[metric]),
                            "test_nll": row.get("test_loss_pre") if tt == "classification" else None,
                            "val_nll": row.get("val_loss_pre") if tt == "classification" else None}
                bias_init = (getattr(core, "t1_bias_init", None) or {}).get("value", getattr(core, "case_default_bias", None))
                return model, data, None, bias_init, recorded, info
            yield meta, load


def revnoise_units(root: Path, study: str, task: str, seed: int, mem_bytes):
    import t1_faithfulness as tf
    from model.common.tracking import load_run
    from model.t1 import records
    from model.t1.label_noise import inject_label_noise
    import t1_run
    for exp, tag in REVNOISE_EXPS.items():
        cfg_path = REVNOISE_CFG / f"classification__{task}__{tag}.yaml"
        tree = root / "t1" / study / exp / task
        if not cfg_path.is_file():
            continue  # not a revnoise task (regression, or unknown)
        meta = {"study": study, "arm": exp, "model": "core", "task": task, "task_type": "classification",
                "dataset": task, "seed": seed, "row_unit": None}
        if not tree.is_dir():
            yield meta, None
            continue

        def load(cfg_path=cfg_path, tree=tree, meta=meta):
            cfg = t1_run.load_config(cfg_path)
            noise = cfg["datasets"][0]["label_noise"]
            clean = tf.data_for(cfg, seed)
            data = inject_label_noise(clean, float(noise["rate"]), int(seed), int(noise["salt"]))
            obj = records.unpack(load_run(tree / "_core" / f"s{seed}", arrays=False).load_state("objects"))
            model = obj["model"]
            n = model.case_count()
            stored = model.labels[:n].argmax(1).cpu().numpy()
            if not np.array_equal(stored, data.y_train.cpu().numpy().astype(np.int64)):
                raise AssertionError("the core's stored labels differ from the rebuilt noisy training labels")
            flipped = np.asarray(data.case_truth["corrupted"], dtype=bool)
            # the recorded M0 (= this core) test metric: the row of the first complete condition unit
            rec, row_unit = None, None
            for cond in sorted(p.name for p in tree.iterdir() if p.is_dir() and not p.name.startswith("_")):
                if any(w in cond for w in EMBARGO):
                    continue
                unit = tree / cond / f"s{seed}"
                if not unit.is_dir():
                    continue
                r = tf.unit_records(unit, ["row", "manifest"])
                if r["_status"] == "complete" and "row" in r:
                    rec, row_unit = r, cond
                    break
            if rec is None:
                raise RuntimeError(f"no complete condition unit under {tree} for s{seed}")
            meta["row_unit"] = row_unit
            info = {"split_check": tf.split_check(data, rec.get("manifest")), "F_equals_core": None,
                    "n_flipped": int(flipped.sum())}
            row = rec["row"]
            recorded = {"metric": float(row["test_M0_accuracy_pre"]), "test_nll": row.get("test_M0_loss_pre"),
                        "val_nll": None}
            bias_init = (getattr(model, "t1_bias_init", None) or {}).get("value", getattr(model, "case_default_bias", None))
            return model, data, flipped, bias_init, recorded, info
        yield meta, load


def measure_unit(model, data, flipped, bias_init, recorded, mem_bytes) -> dict:
    """Reproduction check, then the probe on train (LOO by id), validation and test."""
    n = model.case_count()
    cls = model.task_type == "classification"
    model.eval()
    if n != len(data.y_train) or not torch.equal(model.active_case_ids().cpu(), torch.arange(n)):
        raise ValueError("expected the full-memory model whose slots equal the training rows")
    if not torch.equal(model.cases[:n].cpu().float(), data.X_train.cpu().float()):
        raise ValueError("stored cases differ from the rebuilt training rows")
    got, loss = eval_metric(model, data.X_test, data.y_test, mem_bytes)
    ok, diff = check_reproduction(got, recorded["metric"], cls)
    line = {"recorded_metric": recorded["metric"], "rebuilt_metric": float(got), "repro_diff": diff,
            "rebuilt_test_loss": float(loss)}
    if not ok:
        line.update(status="skipped", reason=f"test metric {got!r} does not reproduce the recorded "
                                              f"{recorded['metric']!r}")
        return line
    streams = {"train": (model.cases[:n], data.y_train, model.active_case_ids()),
               "val": (data.X_val, data.y_val, None), "test": (data.X_test, data.y_test, None)}
    res = probe_model(model, streams, bias_init=bias_init, flipped=flipped, mem_bytes=mem_bytes)
    line.update(res)
    if cls:
        for s in ("val", "test"):
            ref = recorded.get(f"{s}_nll")
            line[f"{s}_nll_recorded"] = None if ref is None else float(ref)
        for s in STREAMS:
            ref = line.get(f"{s}_nll_recorded")
            src = "recorded" if ref is not None else "rebuilt"
            ref = ref if ref is not None else line[f"{s}_nll"]
            line[f"{s}_nll_ref_source"] = src
            nq = line[f"{s}_nq"]
            line[f"{s}_zero_nll_share"] = (line[f"{s}_zero_nll_sum"] / nq / ref) if nq and ref else float("nan")
        line["test_probe_acc_minus_evaluate"] = line["test_acc"] - float(got)
    else:
        line["test_probe_rmse_minus_evaluate"] = line["test_rmse"] - float(got)
    line["status"] = "ok"
    return line


def code_commit():
    from t1_faithfulness import code_commit as cc
    return cc()


def job_path(out: Path, study: str, task: str, seed: int) -> Path:
    return out / "units" / f"{study}__{task}__s{seed}.jsonl"


def run_job(root: Path, study: str, task: str, seed: int, arms, out: Path, mem_bytes: int) -> int:
    """All unit lines of one (study, task, seed). Lines already present with this PROBE_VERSION are kept."""
    torch.set_num_threads(1)
    kind = kind_of(study)
    dest = job_path(out, study, task, seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if dest.is_file():
        for ln in dest.read_text().splitlines():
            x = json.loads(ln)
            if x.get("probe_version") == PROBE_VERSION and x.get("status") in ("ok", "skipped"):
                done.add((x["arm"], x["model"]))
    units = p1_units(root, study, task, seed, arms, mem_bytes) if kind == "p1" else \
        revnoise_units(root, study, task, seed, mem_bytes)
    commit, new = code_commit(), 0
    for meta, load in units:
        if (meta["arm"], meta["model"]) in done:
            continue
        t0 = time.time()
        line = {**meta, "kind": kind, "probe_version": PROBE_VERSION, "commit": commit, "mem_mb": mem_bytes >> 20}
        if load is None:
            line.update(status="missing", reason="unit folder not in the run root")
            with dest.open("a") as fh:
                fh.write(json.dumps(line) + "\n")
            print(f"{study} {meta['arm']} {task} s{seed} {meta['model']}: missing", flush=True)
            continue
        try:
            model, data, flipped, bias_init, recorded, info = load()
            line.update(info)
            line["row_unit"] = meta["row_unit"]
            line.update(measure_unit(model, data, flipped, bias_init, recorded, mem_bytes))
            line.update(n_train=int(len(data.y_train)), n_val=int(len(data.y_val)), n_test=int(len(data.y_test)))
        except Exception as exc:  # noqa: BLE001
            line.update(status="error", error=repr(exc)[:500])
        line["seconds"] = round(time.time() - t0, 2)
        line["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
        with dest.open("a") as fh:
            fh.write(json.dumps(line, default=float) + "\n")
        new += 1
        print(f"{study} {meta['arm']} {task} s{seed} {meta['model']}: {line['status']} {line['seconds']}s "
              f"rss {line['peak_rss_mb']} MB", flush=True)
    return new


def list_tasks(root: Path, study: str, arms) -> list[str]:
    kind = kind_of(study)
    exps = [f"{a}_20261126" for a in arms] if kind == "p1" else list(REVNOISE_EXPS)
    names = set()
    for e in exps:
        d = root / "t1" / study / e
        if d.is_dir():
            names |= {p.name for p in d.iterdir() if p.is_dir() and not any(w in p.name for w in EMBARGO)}
    return sorted(names)


def cmd_dump(a):
    from model.common.tracking import runs_root
    root = Path(a.root) if a.root else runs_root()
    mem = int(a.mem_mb) << 20
    for study in a.studies:
        tasks = a.tasks or list_tasks(root, study, a.arms)
        for task in tasks:
            if any(w in task for w in EMBARGO):
                continue
            for seed in a.seeds:
                run_job(root, study, task, int(seed), a.arms, Path(a.out), mem)


# --------------------------------------------------------------------------- report

ID = ["study", "kind", "arm", "model", "task", "task_type", "seed"]


def load_lines(out: Path):
    import pandas as pd
    lines = []
    for p in sorted((out / "units").glob("*.jsonl")):
        lines += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not lines:
        raise SystemExit(f"no dump lines under {out / 'units'}")
    df = pd.DataFrame(lines)
    return df.drop_duplicates(["study", "arm", "task", "seed", "model"], keep="last")


def _f(x, nd=4):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return "-"
    except TypeError:
        return str(x)
    if isinstance(x, (int, np.integer)) or (isinstance(x, float) and x.is_integer() and abs(x) > 1):
        return str(int(x))
    return f"{x:.{nd}f}" if abs(x) >= 10 ** -nd or x == 0 else f"{x:.2e}"


def _md(df, cols, nd=4):
    head = "| " + " | ".join(cols) + " |"
    lines = [head, "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_f(r.get(c), nd) if not isinstance(r.get(c), str) else r.get(c)
                                       for c in cols) + " |")
    return lines


def pooled(ok, groups, num, den):
    """Count-weighted pooled ratio sum(num) / sum(den) per group (the 'X% of queries' reading)."""
    g = ok.groupby(groups)
    return (g[num].sum() / g[den].sum()).rename(f"{num}/{den}")


def cmd_report(a):
    import pandas as pd
    out = Path(a.out)
    df = load_lines(out)
    df.sort_values(ID).to_csv(out / "units.csv", index=False)
    ok = df[df.status == "ok"].copy()
    keys = ["study", "arm", "model", "task_type", "task"]
    num = [c for c in ok.columns if c not in ID + ["status", "error", "reason", "row_unit", "commit", "dataset",
                                                     "split_check", "m4_rule", "train_nll_ref_source",
                                                     "val_nll_ref_source", "test_nll_ref_source", "F_equals_core"]
           and pd.api.types.is_numeric_dtype(ok[c])]
    g = ok.groupby(keys)
    per = g[num].mean()
    per["n_seeds"] = g.size()
    per = per.reset_index()
    per.to_csv(out / "per_task.csv", index=False)
    grp = ["study", "arm", "model", "task_type"]
    # pooled, count-weighted shares
    pool_specs = []
    for s in STREAMS:
        pool_specs += [(f"{s}_n_zero", f"{s}_nq"), (f"{s}_zero_correct", f"{s}_n_zero"),
                       (f"{s}_dense_zero_correct", f"{s}_n_zero"), (f"{s}_n_single", f"{s}_nq"),
                       (f"{s}_pairs_neg_u", f"{s}_pairs_nondup"), (f"{s}_pairs_collapsed", f"{s}_pairs_nondup"),
                       (f"{s}_pairs_top1_collapsed", f"{s}_nq"), (f"{s}_floor_nll_sum", f"{s}_nll_sum")]
        pool_specs += [(f"{s}_n_lt_{_lvl(lv)}", f"{s}_nq") for lv in FLOOR_LEVELS]
    pool_specs += [("train_flip_n_lt_1e-8", "train_flip_nq"), ("train_clean_n_lt_1e-8", "train_clean_nq"),
                   ("train_flip_floor_nll_sum", "train_flip_nll_sum"), ("train_clean_floor_nll_sum", "train_clean_nll_sum"),
                   ("m4_n_unexposed", "m4_n_cases")]
    pcols = {}
    for nm, dn in pool_specs:
        if nm in ok and dn in ok:
            pcols[f"{nm}/{dn}"] = pooled(ok, grp, nm, dn)
    pool = pd.DataFrame(pcols)
    gg = ok.groupby(grp)
    pool["units"] = gg.size()
    pool["tasks"] = gg.task.nunique()
    for c in ("m3_w_neg_entry_share", "m3_cases_any_neg_share", "m3_w_min_over_mean", "m4_unexp_bias_mean",
              "m4_exp_bias_mean", "m4_unexp_drift_mean", "m4_exp_drift_mean", "train_neff_median",
              "test_neff_median", "test_zero_nll_share", "test_acc", "test_dense_acc", "test_nll", "test_dense_nll"):
        if c in ok:
            pool[f"mean_{c}"] = gg[c].mean()
    pool = pool.reset_index()
    pool.to_csv(out / "pooled.csv", index=False)

    md = ["# Audit probe on recorded T1 units (M1-M4)", "",
          "Exploratory, our choice, not a PI decision. Generated by `tools/t1_audit_probe.py report` from the dump lines "
          "in `units/` (read from runs/ only). No model was trained. Definitions: "
          "`configs/t1/audit_probe_20261205/DECLARATION.md`.", ""]
    # completeness
    md += ["## Completeness", ""]
    comp = df.groupby(["study", "arm", "model", "status"]).size().unstack(fill_value=0).reset_index()
    md += _md(comp, list(comp.columns), 0)
    md.append("")
    bad = df[df.status != "ok"]
    if len(bad):
        md += ["Lines not measured:", "", "| study | arm | task | seed | model | status | reason |", "|---|---|---|---|---|---|---|"]
        for _, r in bad.iterrows():
            why = r.get("reason") if isinstance(r.get("reason"), str) else r.get("error")
            md.append(f"| {r.study} | {r.arm} | {r.task} | {r.seed} | {r.model} | {r.status} | {str(why)[:200]} |")
        md.append("")
    if len(ok):
        md += [f"Checks over ok lines: max |rebuilt - recorded test metric| {ok.repro_diff.max():.2e}; "
               f"max |sqrt(relu(u)) - model distance| {max(ok[f'{s}_dist_check'].max() for s in STREAMS):.2e}; "
               f"split check {ok.split_check.value_counts(dropna=False).to_dict()}.", ""]
        if "F_equals_core" in ok:
            fe = ok[(ok.model == "F") & (ok.F_equals_core == True)]  # noqa: E712
            md += [f"F lines whose state equals the core (repeat the core rows): {len(fe)} of "
                   f"{int((ok.model == 'F').sum())}: " + (", ".join(f"{r.arm}/{r.task}/s{r.seed}" for _, r in fe.iterrows()) or "none") + ".", ""]
    if not len(ok):
        (out / "report.md").write_text("\n".join(md) + "\n")
        return
    cls = per[per.task_type == "classification"]
    reg = per[per.task_type == "regression"]
    pc = pool[pool.task_type == "classification"]
    prg = pool[pool.task_type == "regression"]
    # M1
    m1 = cls[cls.arm.str.startswith("masked")]
    md += ["## M1 zero support (pre-top-k, classification, masked units)", "",
           "Per task: 3-seed means. zero = share of queries with P_true = 0 under the unit's own top K; nll share = "
           "(sum of the floored NLL of those queries / n) / the stream NLL (recorded where the row has it, else rebuilt); "
           "acc0 = accuracy on those queries; dense = the same scores, softmax over every eligible case. "
           "dense = the masked unit's parameters scored without the top-k mask; a model that was never trained or "
           "selected; not comparable to the allcaseF arm.", ""]
    cols = ["model", "task", "train_zero_share", "train_zero_nll_share", "val_zero_share", "test_zero_share",
            "test_zero_nll_share",
            "test_zero_acc", "test_acc", "test_dense_acc", "test_nll", "test_dense_nll", "test_dense_zero_acc", "n_seeds"]
    md += _md(m1.sort_values(["model", "task"]), [c for c in cols if c in m1 or c in ("model", "task")])
    md += ["", "Pooled (count-weighted over all units of the group):", ""]
    pm = pc[pc.arm.str.startswith("masked")]
    cols = ["study", "arm", "model", "units", "train_n_zero/train_nq", "val_n_zero/val_nq", "test_n_zero/test_nq",
            "test_zero_correct/test_n_zero", "test_dense_zero_correct/test_n_zero", "mean_test_zero_nll_share",
            "mean_test_acc", "mean_test_dense_acc", "mean_test_nll", "mean_test_dense_nll"]
    md += _md(pm, [c for c in cols if c in pm])
    md.append("")
    m1r = reg[reg.arm.str.startswith("masked")]
    md += ["### M1 regression (masked units): effective neighbours", "",
           "neff = 1 / sum w^2 (median over queries, then 3-seed mean); single = share of queries with exactly one "
           "positive-weight case.", ""]
    cols = ["model", "task", "top_k", "train_neff_median", "test_neff_median", "train_single_share", "test_single_share", "n_seeds"]
    md += _md(m1r.sort_values(["model", "task"]), [c for c in cols if c in m1r or c in ("model", "task")])
    md += ["", "Pooled:", ""]
    pr_ = prg[prg.arm.str.startswith("masked")]
    md += _md(pr_, [c for c in ["study", "arm", "model", "units", "train_n_single/train_nq", "test_n_single/test_nq",
                                "mean_train_neff_median", "mean_test_neff_median"] if c in pr_])
    md.append("")
    # M2
    md += ["## M2 probability floor (classification, all units)", "",
           "Shares of queries with P_true below each level (the floor 1e-8 halves the gradient; below it the gradient is "
           "nearly zero), and the share of the training-stream NLL held by queries with P_true < 1e-8. 3-seed means.", ""]
    cols = ["study", "arm", "model", "task"] + [f"{s}_lt_{_lvl(lv)}_share" for s in ("train", "test") for lv in FLOOR_LEVELS] + \
        ["train_floor_nll_share", "n_seeds"]
    md += _md(cls.sort_values(["study", "arm", "model", "task"]), [c for c in cols if c in cls or c in ("study", "arm", "model", "task")])
    md += ["", "Pooled:", ""]
    cols = ["study", "arm", "model", "units"] + [f"{s}_n_lt_{_lvl(lv)}/{s}_nq" for s in STREAMS for lv in FLOOR_LEVELS] + \
        ["train_floor_nll_sum/train_nll_sum"]
    md += _md(pc, [c for c in cols if c in pc])
    md.append("")
    rn = cls[cls.study.str.startswith(REVNOISE_PREFIX)]
    if len(rn):
        md += ["### M2 revnoise: training stream by flipped vs clean label", ""]
        cols = ["arm", "task", "train_flip_nq", "train_flip_lt_1e-8_share", "train_clean_lt_1e-8_share",
                "train_flip_lt_1e-4_share", "train_clean_lt_1e-4_share", "train_flip_floor_nll_share",
                "train_clean_floor_nll_share", "train_floor_flipped_share", "train_flip_Pt_median",
                "train_clean_Pt_median", "n_seeds"]
        md += _md(rn.sort_values(["arm", "task"]), [c for c in cols if c in rn or c in ("arm", "task")])
        md += ["", "Pooled:", ""]
        prn = pc[pc.study.str.startswith(REVNOISE_PREFIX)]
        md += _md(prn, [c for c in ["study", "arm", "units", "train_flip_n_lt_1e-8/train_flip_nq",
                                    "train_clean_n_lt_1e-8/train_clean_nq",
                                    "train_flip_floor_nll_sum/train_flip_nll_sum",
                                    "train_clean_floor_nll_sum/train_clean_nll_sum"] if c in prn])
        md.append("")
    # M3
    md += ["## M3 glocal weights (all units)", "",
           "W = leaky(G) @ leaky(F) per case. neg = share of negative entries; cases = share of cases with at least one "
           "negative entry; min/mean = most negative entry over the mean entry. Pairs: (query, case) pairs of distinct, "
           "non-duplicate rows; u<0 = negative squared distance before the clamp; coll = distance < 1e-8 after it; "
           "top1 = share of queries whose top-1 case is a collapsed pair. 3-seed means.", ""]
    cols = ["study", "arm", "model", "task", "m3_S", "m3_w_neg_entry_share", "m3_cases_any_neg_share", "m3_w_min_over_mean",
            "train_m3_neg_u_share", "train_m3_collapsed_share", "test_m3_collapsed_share", "train_m3_top1_collapsed_share",
            "test_m3_top1_collapsed_share", "train_pairs_dup", "n_seeds"]
    md += _md(per.sort_values(["study", "arm", "model", "task"]), [c for c in cols if c in per or c in ("study", "arm", "model", "task")])
    md += ["", "Pooled:", ""]
    cols = ["study", "arm", "model", "task_type", "units", "mean_m3_w_neg_entry_share", "mean_m3_cases_any_neg_share"] + \
        [f"{s}_pairs_{k}/{s}_{d}" for s in STREAMS for k, d in (("neg_u", "pairs_nondup"), ("collapsed", "pairs_nondup"),
                                                                ("top1_collapsed", "nq"))]
    md += _md(pool, [c for c in cols if c in pool])
    md.append("")
    # M4
    md += ["## M4 exposure and bias (all units)", "",
           "Exposure on the training stream (leave-one-out by id). Unexposed: masked units no positive weight from any "
           "training query; all-case units total weight < 1e-6. Bias quantiles of unexposed vs exposed cases; drift = "
           "learned bias - recorded initial bias (`t1_bias_init.value` of the core). 3-seed means.", ""]
    cols = ["study", "arm", "model", "task", "m4_unexposed_share", "m4_unexp_n", "m4_unexp_bias_q50", "m4_exp_bias_q50",
            "m4_unexp_drift_mean", "m4_exp_drift_mean", "m4_unexp_G_absdev_mean", "m4_exp_G_absdev_mean", "n_seeds"]
    md += _md(per.sort_values(["study", "arm", "model", "task"]), [c for c in cols if c in per or c in ("study", "arm", "model", "task")])
    md += ["", "Pooled:", ""]
    md += _md(pool, [c for c in ["study", "arm", "model", "task_type", "units", "m4_n_unexposed/m4_n_cases",
                                 "mean_m4_unexp_bias_mean", "mean_m4_exp_bias_mean", "mean_m4_unexp_drift_mean",
                                 "mean_m4_exp_drift_mean"] if c in pool])
    md.append("")
    md += ["## Reading (numbers only)", ""] + reading(pool) + [""]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'units.csv'}, {out / 'per_task.csv'}, {out / 'pooled.csv'}, {out / 'report.md'}")


def _pct(x):
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.2f}%"


def reading(pool) -> list[str]:
    """Sentences that restate pooled numbers, nothing else."""
    out = []
    for _, r in pool.iterrows():
        tag = f"{r.study} {r.arm} {r.model} {r.task_type} ({int(r.units)} units)"
        if r.task_type == "classification":
            if str(r.arm).startswith("masked") and "test_n_zero/test_nq" in r:
                out.append(f"- {tag}: {_pct(r.get('test_n_zero/test_nq'))} of test queries and "
                           f"{_pct(r.get('train_n_zero/train_nq'))} of training (LOO) queries have zero support; on test "
                           f"they account for {_pct(r.get('mean_test_zero_nll_share'))} of the NLL (mean over units); "
                           f"{_pct(r.get('test_dense_zero_correct/test_n_zero'))} of them are correct when the same "
                           f"scores are re-scored dense (accuracy {_f(r.get('mean_test_acc'))} masked (as trained) vs "
                           f"{_f(r.get('mean_test_dense_acc'))} dense counterfactual).")
            out.append(f"- {tag}: P_true < 1e-8 on {_pct(r.get('train_n_lt_1e-8/train_nq'))} of training queries "
                       f"(they hold {_pct(r.get('train_floor_nll_sum/train_nll_sum'))} of the training NLL) and "
                       f"{_pct(r.get('test_n_lt_1e-8/test_nq'))} of test queries.")
            if "train_flip_n_lt_1e-8/train_flip_nq" in r and not (isinstance(r.get("train_flip_n_lt_1e-8/train_flip_nq"), float)
                                                                 and math.isnan(r.get("train_flip_n_lt_1e-8/train_flip_nq"))):
                out.append(f"- {tag}: P_true < 1e-8 on {_pct(r.get('train_flip_n_lt_1e-8/train_flip_nq'))} of flipped "
                           f"and {_pct(r.get('train_clean_n_lt_1e-8/train_clean_nq'))} of clean training rows.")
        elif str(r.arm).startswith("masked"):
            out.append(f"- {tag}: {_pct(r.get('test_n_single/test_nq'))} of test queries have a single positive-weight "
                       f"case; median effective neighbours {_f(r.get('mean_test_neff_median'), 2)} (mean over units).")
        out.append(f"- {tag}: {_pct(r.get('mean_m3_w_neg_entry_share'))} of effective weight entries are negative and "
                   f"{_pct(r.get('mean_m3_cases_any_neg_share'))} of cases have one; "
                   f"{_pct(r.get('test_pairs_collapsed/test_pairs_nondup'))} of non-duplicate test pairs are collapsed and "
                   f"{_pct(r.get('test_pairs_top1_collapsed/test_nq'))} of test queries have a collapsed top-1 case; "
                   f"{_pct(r.get('m4_n_unexposed/m4_n_cases'))} of stored cases are unexposed on the training stream.")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--root", default=None, help="run root (default $NNKNN_RUNS or NN-KNN/runs)")
    d.add_argument("--studies", nargs="+", default=[P1_STUDY, "revnoise_20261130_r760"])
    d.add_argument("--arms", nargs="+", default=list(P1_ARMS), choices=P1_ARMS, help="p1 arms (revnoise: both rates)")
    d.add_argument("--tasks", nargs="+", default=None, help="unit folder names (e.g. iris regression__wine)")
    d.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    d.add_argument("--mem-mb", type=int, default=1024, help="budget for the [B, n, D] temporaries of one batch")
    d.add_argument("--out", type=Path, default=OUT)
    r = sub.add_parser("report")
    r.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    cmd_dump(a) if a.cmd == "dump" else cmd_report(a)


if __name__ == "__main__":
    main()
