"""Per-task cause analysis of the T1 main table: why NN-kNN (all-case retrieval, and + pair random-forest adapter) wins
or loses against CatBoost, TabM, ModernNCA, RF and kNN on each of the 29 tasks. READ ONLY: nothing is trained under
runs/ and no recorded model is changed (the only fits are a profiling random forest per (task, seed) and the
1-NN / PCA statistics of the profile, all outside runs/).

Exploratory, our choice, not a PI decision. Every threshold, hypothesis and rule below is our choice.

    python tools/t1_per_task_analysis.py unit [--tasks ...] [--seeds 50 51 52] [--threads 4]
        per (task, seed): dataset profile + diagnostics of the recorded all-case core -> <out>/units/<task>__s<seed>.json
        (idempotent: a complete line of this tool version is never recomputed; --force recomputes)
    python tools/t1_per_task_analysis.py report [--units <paper_main_table units.jsonl>]
        outcomes (recorded units only), cross-task analysis, per-task cards -> <out>/*.csv, <out>/per_task_analysis.md
    python tools/t1_per_task_analysis.py jobs --out <jobs.jsonl>      # unit jobs; the report job -> <jobs>_report.jsonl

Output base: results/t1/per_task_analysis_20261208/ (``--out``). Run root ``--runs`` (default $NNKNN_RUNS). Task names
as tools/t1_small_checks.py: an unknown or ambiguous name stops the run before anything is read.

Sources (read only)
* tasks, splits, preprocessing: configs/t1/allcase_fix_20261206/<task>.yaml through tools/t1_insert_clean.load_data
  (model.t1.data.make_splits; the raw table through model.t1.data._load_raw, the same rows before preprocessing);
* paper model, retrieval core: study allcase_fix_20261206_r760, family nnknn_ac, evaluation trial units (the model
  state is rebuilt and must reproduce the recorded test error); its pair-RF adapter: study insert_clean_20261207_r760
  arm ``full``; the audit-fixed core nnknn_acft and its adapter: study fix_pairrf_20261207_r760 (both read as
  tools/t1_fix_pairrf.collect reads them; stored predictions must reproduce the units' errors);
* other methods: the main-table dump results/t1/paper_main_table/units.jsonl (every unit line is checked against
  runs/ first, tools/t1_small_checks.verify_dump; a stale or missing line stops the report), case-based CDH: study
  handoff_cbcdh_r760 (tools/t1_small_checks.cbcdh_cells).
* the report's own unit lines (<out>/units/*.json, derived by the ``unit`` subcommand) are checked against runs/
  before use: the core unit's run id and recorded test metrics must be unchanged (verify_unit_lines).

Rules: error = classification 1 - accuracy from integer wrong counts, regression RMSE of the train-standardised
target; per-task comparison A vs B as tools/t1_paper_main_table.compare (ties: classification exact on summed wrong
counts, regression |d| <= 1e-9; log ratio = seed mean of log((e_A + eps) / (e_B + eps)), eps = 0.5 / n_test for
classification, 0 for regression); pooled: W/T/L, GMR, Wilcoxon, Holm within a scope. Gap to B = that log ratio
(> 0: NN-kNN worse). Cross-task statistics run on 14 classification and 15 regression tasks: weak evidence.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("NNKNN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

TOOL_VERSION = 2  # 2: categorical counts unknown on array loaders, MLP weight concentration NaN, torch threads 1
STATUS = "exploratory, our choice, not a PI decision"
OUT = REPO / "results" / "t1" / "per_task_analysis_20261208"
MAIN_UNITS = REPO / "results" / "t1" / "paper_main_table" / "units.jsonl"
SEEDS = (50, 51, 52)
AC_STUDY = "allcase_fix_20261206_r760"
FIX_STUDY = "fix_pairrf_20261207_r760"
CBCDH_STUDY = "handoff_cbcdh_r760"
RF_TREES = 300
BOOT = 2000
BOOT_SEED = 20261208
CARD_FACTS = 3
UNEXPLAINED_SCORE = 0.15  # card rule: a top fact scoring below this leaves the task 'not explained by the profile'

METHODS = ("ac_rf", "ac_ret", "acft_rf", "acft_ret", "pairrf_F", "F", "cbcdh", "knn", "mlp", "catboost", "tabm", "rf",
           "linear", "modernnca", "tabpfn")
LABEL = {"ac_rf": "NN-kNN + pair-RF (paper model)", "ac_ret": "NN-kNN retrieval (all-case ac)",
         "acft_rf": "acft + pair-RF", "acft_ret": "acft retrieval", "pairrf_F": "F + pair-RF (main table)",
         "F": "NN-kNN F (main table)", "cbcdh": "F + case-based CDH", "knn": "kNN", "mlp": "MLP", "catboost": "CatBoost",
         "tabm": "TabM", "rf": "RF", "linear": "Linear", "modernnca": "ModernNCA", "tabpfn": "TabPFN"}
RANK_SET = ("ac_rf", "knn", "mlp", "catboost", "tabm", "rf", "linear", "modernnca")
RANK_SET_MAIN = ("pairrf_F", "knn", "mlp", "catboost", "tabm", "rf", "linear", "modernnca")  # main table R29_F=pairrf
OPPONENTS = ("catboost", "tabm", "modernnca", "rf", "knn")
TARGETS = ("catboost", "tabm", "rf")  # gaps analysed across tasks

# Variables of the cross-task analysis: name -> (label, kind, cause family). kind: profile | diagnostic.
VARS = {
    "n_train": ("training rows (case base)", "profile", "case_base"),
    "capped": ("capped at 3000 (1/0)", "profile", "case_base"),
    "cap_fraction": ("case base / training side before the cap", "profile", "case_base"),
    "n_over_d": ("n_train / dim after preprocessing", "profile", "case_base"),
    "d_raw": ("raw features", "profile", "geometry"),
    "d_pre": ("dim after preprocessing", "profile", "geometry"),
    "n_categorical": ("categorical columns (DataFrame loaders only)", "profile", "categorical"),
    "cat_card_max": ("max categorical cardinality (DataFrame loaders only)", "profile", "categorical"),
    "cat_card_mean": ("mean categorical cardinality (DataFrame loaders only)", "profile", "categorical"),
    "binary_share": ("share of binary / one-hot columns", "profile", "categorical"),
    "missing_share": ("missing-value share (raw)", "profile", "shape"),
    "test_dup_share": ("test rows with an exact duplicate in train", "profile", "duplicates"),
    "train_dup_share": ("extra copies among training rows", "profile", "duplicates"),
    "n_classes": ("classes", "profile", "noise"),
    "majority_share": ("majority-class share", "profile", "noise"),
    "loo1nn_disagree": ("1-NN leave-one-out label disagreement", "profile", "noise"),
    "y_skew": ("target skewness", "profile", "shape"),
    "y_kurt": ("target excess kurtosis", "profile", "shape"),
    "y_repeat_share": ("share of repeated target values", "profile", "noise"),
    "num_abs_skew_mean": ("mean |skew| of numeric features", "profile", "shape"),
    "num_heavy_share": ("numeric features with |skew| > 2", "profile", "shape"),
    "num_lowcard_share": ("numeric features with < 10 values (incl. encoded categoricals on array loaders)", "profile",
                          "categorical"),
    "pca90": ("PCA components for 90% variance", "profile", "geometry"),
    "pca90_frac": ("PCA-90 components / dim", "profile", "geometry"),
    "rf_top10_share": ("RF importance in the top 10% features", "profile", "relevance"),
    "rf_n90_frac": ("share of features carrying 90% RF importance", "profile", "relevance"),
    "rf_linear_ratio": ("RF / Linear test error (recorded; OUTCOME-DERIVED)", "profile", "interaction"),
    "tau": ("selected tau", "diagnostic", "training"),
    "mlp_embedding": ("MLP embedding (1/0)", "diagnostic", "geometry"),
    "hit_budget": ("epochs hit the budget (share of seeds)", "diagnostic", "training"),
    "best_epoch": ("best epoch", "diagnostic", "training"),
    "train_loo_err": ("train leave-one-out error", "diagnostic", "training"),
    "val_err": ("validation error", "diagnostic", "training"),
    "gen_gap": ("validation - train LOO error", "diagnostic", "training"),
    "w_neg_share": ("negative effective weight share", "diagnostic", "training"),
    "top1_collapsed_share": ("collapsed top-1 share", "diagnostic", "training"),
    "neff": ("effective neighbours (median)", "diagnostic", "training"),
    "mass50": ("cases holding 50% of attention (median)", "diagnostic", "training"),
    "mass90_frac": ("cases holding 90% of attention / case base", "diagnostic", "training"),
    "w_n90_frac": ("share of input features carrying 90% of mean weight (raw representation only)", "diagnostic",
                   "relevance"),
    "rho_w_rf": ("Spearman(NN-kNN mean weights, RF importance)", "diagnostic", "relevance"),
    "wrong_direction_rate": ("pair-RF wrong-direction rate (regression)", "diagnostic", "interaction"),
}
# Variables computed from the same recorded test errors as an outcome. Value: the opponents whose gap shares a term with
# it (arithmetic coupling: rf_linear_ratio = e_RF / e_Linear and gap_rf = log(e_NN / e_RF) share e_RF with opposite
# signs, so a task where RF does unusually well moves both and forces a negative correlation). Such a variable is
# dropped from every analysis of a coupled target (correlations, stumps, trees, hypotheses) and from the card facts
# (which could otherwise name a cause that is built into the arithmetic); elsewhere it is labelled outcome-derived.
OUTCOME_DERIVED = {"rf_linear_ratio": ("rf",)}


def coupled(var: str, target: str) -> bool:
    """True when ``var`` shares a recorded test error with the gap to ``target`` (an opponent name, e.g. 'rf')."""
    return target in OUTCOME_DERIVED.get(var, ())


FAMILY_TEXT = {
    "case_base": ("case-base size / cap", "the case base is small or capped relative to the data, so retrieval sees "
                  "fewer neighbours than the models that compress all rows",
                  "rerun the ac core with max_train 6000 or the full training side (development seeds 20-21 first)"),
    "categorical": ("categorical / discrete features", "one-hot or low-cardinality columns make squared distances coarse "
                    "while CatBoost's ordered target statistics encode them directly",
                    "rerun the ac core with CatBoost-style ordered target encoding (or ordinal codes) instead of one-hot"),
    "shape": ("skewed / heavy-tailed / missing inputs", "standardisation leaves heavy tails that dominate squared "
              "distances; trees are invariant to monotone transforms",
              "rerun with a quantile transform of numeric features (TabM / RTDL-style preprocessing) before the core"),
    "noise": ("label / target noise", "noisy or highly repeated labels favour models that average over many rows; "
              "a sharp retrieval copies the noise",
              "label-noise injection curve and a larger tau / kNN k sweep on development seeds"),
    "relevance": ("feature relevance concentration", "few features carry the signal; the learned weights do not isolate "
                  "them as sharply as tree splits do",
                  "feature-selection ablation (RF top-10% features only) and RF-importance-initialised glocal weights"),
    "interaction": ("interactions / non-additivity", "the target depends on feature interactions; a local average plus a "
                    "pair adapter captures them less well than boosted trees",
                    "deeper pair-RF leaves and the MLP embedding vs raw representation on this task"),
    "geometry": ("dimension / geometry", "the effective dimension is high for the case base, so distances concentrate",
                 "MLP embedding vs raw representation ablation and a PCA-whitened input"),
    "training": ("training / weight pathologies", "the core's fit (negative weights, collapsed neighbours, budget, "
                 "over-fitting) limits it more than the data do",
                 "acft (audit fixes) vs ac on this task, a longer epoch budget, tau re-selected on seeds 20-21"),
    "duplicates": ("exact duplicates", "exact duplicate rows let retrieval copy the answer (wins) or copy conflicting "
                   "labels (losses)", "the no-duplicate test subset of tools/t1_small_checks.py dedup"),
}
# Declared hypotheses (our choice, fixed before this tool's outputs were read; the main table itself was already public):
# name -> (statement, scope, predicate over the task row (None = unknown, the task is left out), outcome column,
# expected sign of the outcome inside the group relative to outside: +1 = worse for NN-kNN).
HYPOTHESES = {
    "H1_categorical": ("loses to CatBoost where most columns are categorical / one-hot (binary share >= 0.5)",
                       "all", lambda r: r.get("binary_share", math.nan) >= 0.5, "gap_catboost", +1),
    "H2_high_cardinality": ("loses to CatBoost where a categorical column has >= 10 levels (DataFrame-loaded tasks "
                            "only; unknown on array loaders)", "all",
                            lambda r: r.get("cat_card_max", math.nan) >= 10 if finite(r.get("cat_card_max")) else None,
                            "gap_catboost", +1),
    "H3_capped": ("loses on capped tasks (case base 3000 of a larger training side)", "all",
                  lambda r: r.get("capped", 0) >= 0.5, "gap_catboost", +1),
    "H3b_capped_tabm": ("capped tasks also lose to TabM", "all", lambda r: r.get("capped", 0) >= 0.5, "gap_tabm", +1),
    "H4_small_smooth_regression": ("wins on small-n smooth regression (n_train < 1000, RF / Linear error >= 0.9; "
                                   "the RF / Linear ratio is outcome-derived)",
                                   "regression", lambda r: r.get("n_train", math.inf) < 1000
                                   and r.get("rf_linear_ratio", 0) >= 0.9, "gap_catboost", -1),
    "H5_label_noise": ("loses to RF where 1-NN LOO disagreement >= 0.2 (classification)", "classification",
                       lambda r: r.get("loo1nn_disagree", 0) >= 0.2, "gap_rf", +1),
    "H6_heavy_tails": ("loses to trees where >= 25% of numeric features have |skew| > 2", "all",
                       lambda r: r.get("num_heavy_share", 0) >= 0.25, "gap_catboost", +1),
    "H7_concentrated_relevance": ("loses to RF where the top 10% features hold >= 50% of RF importance", "all",
                                  lambda r: r.get("rf_top10_share", 0) >= 0.5, "gap_rf", +1),
    "H8_interactions_adapter": ("the pair-RF adapter helps more where RF beats Linear clearly (ratio < 0.7; "
                                "outcome-derived)", "all",
                                lambda r: r.get("rf_linear_ratio", math.inf) < 0.7, "gain_adapter", -1),
    "H9_collapse": ("loses where >= 5% of test queries have a collapsed top-1 case", "all",
                    lambda r: r.get("top1_collapsed_share", 0) >= 0.05, "gap_catboost", +1),
    "H10_low_n_over_d": ("loses where n_train / dim < 20", "all", lambda r: r.get("n_over_d", math.inf) < 20,
                         "gap_catboost", +1),
    "H11_weights_disagree_rf": ("loses to RF where the learned weights rank features unlike RF (rho < 0.3, raw "
                                "representation only)", "all",
                                lambda r: r.get("mlp_embedding", 1) < 0.5 and r.get("rho_w_rf", math.inf) < 0.3,
                                "gap_rf", +1),
}


# ============================================================================ small helpers


def _sc():
    from tools import t1_small_checks as sc
    return sc


def resolve_tasks(args) -> list[str]:
    return _sc().resolve_tasks(args)


def task_type_of(task: str) -> str:
    return task.split("__", 1)[0]


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    _sc().write_csv(path, rows, fields)


def fmt(x, d=3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return format(float(x), f".{d}f")


def finite(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def _nanmean(vals):
    v = [float(x) for x in vals if finite(x)]
    return float(np.mean(v)) if v else float("nan")


# ============================================================================ profile (pure functions)


def raw_profile(X, categorical: list | None = None) -> dict:
    """Raw-table facts on the training rows: feature counts, categorical cardinality, missing share and the shape of
    the numeric features (|skew|, heavy tails |skew| > 2, < 10 distinct values). ``X`` a DataFrame (numeric columns as
    model.t1.data.make_splits: select_dtypes('number')) or an array. An array loader (the legacy numpy tasks) has
    already encoded its categorical columns (e.g. abalone's Sex as 3 indicator columns), which cannot be told apart from
    numeric ones here: n_numeric, n_categorical and the cardinalities are then NaN (unknown, cat_known 0), and
    num_lowcard_share / the skew statistics run over every column, encoded indicators included."""
    from scipy import stats
    import pandas as pd
    if isinstance(X, pd.DataFrame):
        numeric = X.select_dtypes(include="number").columns.tolist() if categorical is None else \
            [c for c in X.columns if c not in categorical]
        cats = [c for c in X.columns if c not in numeric]
        missing = float(X.isna().to_numpy().mean()) if X.size else 0.0
        num = X[numeric].to_numpy(dtype=np.float64, na_value=np.nan) if numeric else np.zeros((len(X), 0))
        card = [int(X[c].nunique(dropna=True)) for c in cats]
        known = True
    else:
        known = False
        num = np.asarray(X, dtype=np.float64)
        cats, card = [], []
        missing = float(np.isnan(num).mean()) if num.size else 0.0
    skews, lowcard, excluded = [], 0, 0
    for j in range(num.shape[1]):
        col = num[:, j]
        col = col[np.isfinite(col)]
        if len(np.unique(col)) < 10:
            lowcard += 1
        if len(col) < 3 or np.std(col) == 0:
            excluded += 1
            continue
        skews.append(float(stats.skew(col)))
    a = np.abs(np.asarray(skews))
    n_num = int(num.shape[1])
    nan = float("nan")
    return {"d_raw": n_num + len(cats), "cat_known": int(known), "n_numeric": n_num if known else nan,
            "n_categorical": len(cats) if known else nan,
            "cat_card_max": (int(max(card)) if card else 0) if known else nan,
            "cat_card_mean": (float(np.mean(card)) if card else 0.0) if known else nan,
            "missing_share": missing, "num_abs_skew_mean": float(a.mean()) if len(a) else float("nan"),
            "num_heavy_share": float((a > 2).mean()) if len(a) else float("nan"),
            "num_lowcard_share": lowcard / n_num if n_num else float("nan"), "num_skew_excluded": excluded}


def preprocessed_profile(X) -> dict:
    """Dimension after preprocessing, share of binary (<= 2 distinct values) columns, PCA components for 90%."""
    X = np.asarray(X, dtype=np.float64)
    d = X.shape[1]
    binary = sum(len(np.unique(X[:, j])) <= 2 for j in range(d))
    return {"d_pre": int(d), "binary_share": binary / d if d else float("nan"), "pca90": pca_components(X, 0.9),
            "pca90_frac": pca_components(X, 0.9) / d if d else float("nan")}


def pca_components(X, share: float = 0.9) -> int:
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    var = s ** 2
    if var.sum() <= 0:
        return 0
    cum = np.cumsum(var) / var.sum()
    return int(np.searchsorted(cum, share - 1e-12) + 1)


def loo_1nn_disagreement(X, y, chunk: int = 1024) -> float:
    """Share of training rows whose nearest OTHER training row (Euclidean on the preprocessed features; ties: the
    lowest index) carries another label. A label-noise / class-overlap proxy."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).reshape(-1)
    n = len(y)
    if n < 2:
        return float("nan")
    sq = (X ** 2).sum(1)
    nn = np.empty(n, dtype=np.int64)
    for s in range(0, n, chunk):
        d = sq[s:s + chunk, None] + sq[None, :] - 2.0 * X[s:s + chunk] @ X.T
        d[np.arange(d.shape[0]), np.arange(s, s + d.shape[0])] = np.inf
        nn[s:s + chunk] = np.argmin(np.maximum(d, 0.0), axis=1)
    return float((y[nn] != y).mean())


def target_profile(y, kind: str) -> dict:
    from scipy import stats
    y = np.asarray(y).reshape(-1)
    if kind == "classification":
        _, counts = np.unique(y, return_counts=True)
        return {"n_classes_train": int(len(counts)), "majority_share": float(counts.max() / counts.sum())}
    y = y.astype(np.float64)
    return {"y_skew": float(stats.skew(y)), "y_kurt": float(stats.kurtosis(y)),
            "y_repeat_share": float(1.0 - len(np.unique(y)) / len(y))}


def rf_importance(X, y, kind: str, seed: int, threads: int = 1, trees: int = RF_TREES) -> np.ndarray:
    """Impurity importances of a random forest with fixed seed (sklearn defaults otherwise) on the preprocessed
    training rows."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    cls = RandomForestClassifier if kind == "classification" else RandomForestRegressor
    f = cls(n_estimators=trees, random_state=int(seed), n_jobs=int(threads))
    f.fit(np.asarray(X, dtype=np.float32), np.asarray(y).reshape(-1))
    return np.asarray(f.feature_importances_, dtype=np.float64)


def concentration(v, top_frac: float = 0.1, mass: float = 0.9) -> dict:
    """Of a non-negative vector: share held by the top ceil(top_frac * d) entries, the number of entries needed for
    ``mass`` of the total, and that number / d."""
    v = np.clip(np.asarray(v, dtype=np.float64), 0.0, None)
    d = len(v)
    if d == 0 or v.sum() <= 0:
        return {"top_share": float("nan"), "n_mass": 0, "n_mass_frac": float("nan")}
    s = np.sort(v)[::-1]
    cum = np.cumsum(s) / s.sum()
    k = max(1, math.ceil(top_frac * d))
    n = int(np.searchsorted(cum, mass - 1e-12) + 1)
    return {"top_share": float(cum[k - 1]), "n_mass": n, "n_mass_frac": n / d}


def profile_split(data, raw_X, categorical, seed: int, threads: int, max_train=None) -> tuple[dict, np.ndarray]:
    """Profile of one (task, seed) split: (numbers, RF importances)."""
    sc = _sc()
    kind = data.task_type
    idx = data.meta["split_indices"]
    tr = np.asarray(idx["train"])
    raw_tr = raw_X.iloc[tr] if hasattr(raw_X, "iloc") else np.asarray(raw_X)[tr]
    n_rows = len(raw_X)
    Xtr, ytr = data.X_train.numpy(), data.y_train.numpy()
    n_train, n_val, n_test = len(ytr), len(data.y_val), len(data.y_test)
    precap = n_rows - n_val - n_test - len(idx.get("maintenance") or [])
    out = {"n_train": n_train, "n_val": n_val, "n_test": n_test, "n_rows": n_rows, "n_train_precap": int(precap),
           "capped": int(max_train is not None and precap > int(max_train)),
           "cap_fraction": n_train / precap if precap else float("nan")}
    out.update(raw_profile(raw_tr, categorical))
    out.update(preprocessed_profile(Xtr))
    out["n_over_d"] = n_train / out["d_pre"] if out["d_pre"] else float("nan")
    dup, _ = sc.dup_stats(Xtr, ytr, data.X_test.numpy(), data.y_test.numpy(), data.X_val.numpy())
    out["test_dup_share"] = dup["test_rows_dup_in_train_share"]
    out["train_dup_share"] = dup["train_extra_copies"] / n_train if n_train else float("nan")
    out["train_dup_label_conflict_groups"] = dup["train_dup_groups_label_conflict"]
    out.update(target_profile(ytr, kind))
    if kind == "classification":
        out["n_classes"] = int(data.num_classes)
        out["loo1nn_disagree"] = loo_1nn_disagreement(Xtr, ytr)
    imp = rf_importance(Xtr, ytr, kind, seed, threads)
    c = concentration(imp)
    out.update(rf_top10_share=c["top_share"], rf_n90=c["n_mass"], rf_n90_frac=c["n_mass_frac"])
    return out, imp


# ============================================================================ diagnostics of the recorded core


def mass_counts(w) -> tuple[np.ndarray, np.ndarray]:
    """Per row of attention weights: cases needed for 50% / 90% of the row's mass (tools/t1_paper_extras
    explanation_size's rule: weights sorted, smallest count reaching the share)."""
    import torch
    w = torch.as_tensor(w).double()
    ws = w.sort(1, descending=True).values
    cum = ws.cumsum(1) / ws.sum(1, keepdim=True)
    out = []
    for thr in (0.5, 0.9):
        out.append(((cum < thr - 1e-12).sum(1) + 1).clamp_max(w.shape[1]).numpy())
    return out[0], out[1]


def stream_stats(model, X, query_case_ids=None) -> dict:
    """Prediction (the unit's forward: aggregate of the all-case weights), and per query the 50% / 90% mass counts
    and 1 / sum w^2, in row chunks within allcase_fix's memory budget. ``query_case_ids``: training rows as queries,
    leave-one-out (their own case excluded)."""
    import torch
    from model.t1 import allcase_fix as acf
    base = model.base
    was = base.training
    base.eval()
    step = acf.eval_rows(base.case_count(), max(base.feature_dim, base.cases.shape[1]))
    preds, c50, c90, neff = [], [], [], []
    with torch.no_grad():
        for s in range(0, X.shape[0], step):
            ids = None if query_case_ids is None else torch.as_tensor(query_case_ids).view(-1)[s:s + step]
            w = model.retrieve(X[s:s + step], query_case_ids=ids)["weights"]
            preds.append(model.aggregate(w).double().numpy())
            a, b = mass_counts(w)
            c50.append(a)
            c90.append(b)
            neff.append((1.0 / (w.double() ** 2).sum(1)).numpy())
    base.train(was)
    return {"pred": np.concatenate(preds), "c50": np.concatenate(c50), "c90": np.concatenate(c90),
            "neff": np.concatenate(neff)}


def spearman(a, b) -> float:
    """Spearman rank correlation (average ranks for ties); NaN when fewer than 3 finite pairs or a constant side."""
    from scipy.stats import rankdata
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ra, rb = rankdata(a[m]), rankdata(b[m])
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def weight_profile(W, rf_imp, mlp: bool) -> dict:
    """Concentration of the mean effective weight over the distance dims (|mean over cases|), and its rank
    correlation with the RF importances. With an MLP embedding the dims are embedding units, not input features: the
    input-feature quantities (w_n90_frac, w_top10_share, rho_w_rf) are then NaN, so they never mix with the raw tasks
    in a cross-task statistic; the embedding-dim concentration is kept apart as w_emb_n90_frac / w_emb_top10_share."""
    W = np.asarray(W, dtype=np.float64)
    wbar = W.mean(0)
    c = concentration(np.abs(wbar))
    nan = float("nan")
    rho = nan if mlp or rf_imp is None or len(rf_imp) != len(wbar) else spearman(wbar, rf_imp)
    return {"w_dims": int(len(wbar)), "w_n90": c["n_mass"], "w_n90_frac": nan if mlp else c["n_mass_frac"],
            "w_top10_share": nan if mlp else c["top_share"], "w_emb_n90_frac": c["n_mass_frac"] if mlp else nan,
            "w_emb_top10_share": c["top_share"] if mlp else nan, "rho_w_rf": rho}


def score(pred, y, kind) -> float:
    from model.t1 import insert_clean as ic
    return float(ic.score(np.asarray(pred, dtype=np.float64), y, kind)["err"])


def _run_id(unit) -> str:
    info = getattr(unit, "info", None)
    return str(getattr(info, "run_id", "")) if info is not None else ""


def diagnose_split(task: str, seed: int, data, rf_imp, root=None) -> tuple[dict, list]:
    """Diagnostics of the recorded nnknn_ac evaluation unit of (task, seed): parameters, epochs, recorded audit
    diagnostics, train-LOO / validation / test error (the rebuilt model must reproduce the recorded test error),
    attention mass, weight concentration. Raises FileNotFoundError when the unit is missing and AssertionError when
    the recorded trial is not this split or the rebuilt core does not reproduce it. Run with torch threads 1, as the
    unit was recorded (the task's torch_threads) and as every precedent rebuild does."""
    from model.t1 import allcase_fix as acf
    from tools import t1_insert_clean as itc
    kind = data.task_type
    unit, trial = itc.full_source(task, seed, root)
    rec = itc.check_full_trial(trial, data, task, seed)
    state = unit.load_state("model")
    model = acf.from_state(state)
    info = state.get("info") or {}
    test = stream_stats(model, data.X_test)
    got = score(test["pred"], data.y_test, kind)
    tol = itc.REPRO_ACC if kind == "classification" else itc.REPRO_RMSE * max(1.0, abs(rec["err"]))
    if abs(got - rec["err"]) > tol:
        raise AssertionError(f"{task} s{seed}: the rebuilt core scores {got}, its unit recorded {rec['err']}")
    n = model.case_count()
    train = stream_stats(model, data.X_train, query_case_ids=np.arange(n))
    val = stream_stats(model, data.X_val)
    params = dict(trial.get("parameters") or {})
    diag = dict(trial.get("allcase_fix_diagnostics") or {})
    core = info.get("core") or {}
    mlp = model.base.feature_extractor is not None
    budget = core.get("epochs")
    out = {"unit": str(getattr(unit, "path", "")), "unit_run_id": _run_id(unit),
           "recorded_test_metrics": json.dumps(trial.get("test_metrics"), sort_keys=True, default=float),
           "tau": float(model.base.tau),
           "tau_param": params.get("tau"), "top_k_param": params.get("top_k"),
           "representation": params.get("representation"), "glocal_fw_set_num": params.get("glocal_fw_set_num"),
           "lr_case": params.get("lr_case"), "mlp_embedding": int(mlp), "n_cases": n,
           "epochs_run": info.get("epochs_run"), "best_epoch": info.get("best_epoch"), "epochs_budget": budget,
           "patience": core.get("patience"),
           "hit_budget": int(budget is not None and info.get("epochs_run") is not None
                             and int(info["epochs_run"]) >= int(budget)),
           "test_err": rec["err"], "test_err_rebuilt": got, "train_loo_err": score(train["pred"], data.y_train, kind),
           "val_err": score(val["pred"], data.y_val, kind),
           "w_neg_share": diag.get("w_neg_entry_share"), "w_cases_any_neg_share": diag.get("w_cases_any_neg_share"),
           "top1_collapsed_share": diag.get("test_top1_collapsed_share"), "neff": diag.get("test_neff_median"),
           "neff_rebuilt": float(np.sort(test["neff"])[(len(test["neff"]) - 1) // 2]),  # torch.median: the lower middle
           "mass50": float(np.median(test["c50"])),
           "mass90": float(np.median(test["c90"])), "mass90_frac": float(np.median(test["c90"])) / n,
           "training_seconds": trial.get("training_seconds")}
    out["gen_gap"] = out["val_err"] - out["train_loo_err"]
    W = model.weights().detach().numpy()
    wp = weight_profile(W, rf_imp, mlp)
    out.update(wp)
    return out, np.abs(np.asarray(W, dtype=np.float64).mean(0)).tolist()


# ============================================================================ unit subcommand


def unit_path(out: Path, task: str, seed: int) -> Path:
    return out / "units" / f"{task}__s{seed}.json"


def load_raw(task: str, seed: int):
    """The raw table (before preprocessing) as make_splits reads it, and its categorical columns."""
    from model.t1.data import _load_raw
    from tools import t1_insert_clean as itc
    ds = itc.task_config(task)["dataset"]
    X, _, _ = _load_raw(ds["name"], ds["task_type"], int(seed))
    if hasattr(X, "select_dtypes"):
        numeric = X.select_dtypes(include="number").columns.tolist()
        return X, [c for c in X.columns if c not in numeric]
    return X, []


def unit_line(task: str, seed: int, threads: int, root=None) -> dict:
    from tools import t1_insert_clean as itc
    t0 = time.perf_counter()
    data = itc.load_data(task, seed)
    raw, cats = load_raw(task, seed)
    max_train = itc.task_config(task)["splits"].get("max_train")
    prof, imp = profile_split(data, raw, cats, seed, threads, max_train)
    line = {"tool_version": TOOL_VERSION, "task": task, "task_type": task_type_of(task), "seed": int(seed),
            "profile": prof, "rf_importance": imp.tolist()}
    try:
        diag, wbar = diagnose_split(task, seed, data, imp, root)
        line.update(status="ok", diag=diag, w_mean_abs=wbar)
    except FileNotFoundError as exc:
        line.update(status="missing_unit", detail=str(exc))
    except AssertionError as exc:  # one non-reproducing unit is recorded and the job goes on with the next one
        line.update(status="repro_mismatch", detail=str(exc))
    line["seconds"] = time.perf_counter() - t0
    return line


def cmd_unit(a) -> int:
    import torch
    torch.set_num_threads(1)  # the rebuild must match the recorded units (torch threads 1); --threads is the RF's n_jobs
    out = Path(a.out)
    if not (_sc().runs_root(a.runs) / "t1").is_dir():
        raise SystemExit(f"{_sc().runs_root(a.runs) / 't1'} does not exist")
    bad = 0
    for task in a.tasks:
        for seed in a.seeds:
            path = unit_path(out, task, seed)
            if path.is_file() and not a.force:
                old = json.loads(path.read_text())
                if old.get("tool_version") == TOOL_VERSION and old.get("status") == "ok":
                    print(f"[done] {task} s{seed}", file=sys.stderr)
                    continue
            line = unit_line(task, seed, a.threads, a.runs)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(line, indent=1, default=float))
            tmp.replace(path)
            bad += line["status"] != "ok"
            d = line.get("diag") or {}
            print(f"[unit] {task} s{seed}: {line['status']} n_train {line['profile']['n_train']} d {line['profile']['d_pre']}"
                  f" train-LOO {fmt(d.get('train_loo_err'), 4)} val {fmt(d.get('val_err'), 4)} test "
                  f"{fmt(d.get('test_err'), 4)} ({line['seconds']:.1f}s)", file=sys.stderr, flush=True)
    if bad:
        print(f"{bad} unit(s) without a reproducible recorded core: see their json (status, detail)", file=sys.stderr)
        return 2
    return 0


# ============================================================================ report: outcomes


def outcome_cells(a, tasks: list[str], seeds, comp: list) -> tuple[dict, dict, list]:
    """Cells {(method, task): {seed: {err, raw, wrong, n}}} of every method, the tasks dict and the pair-RF rows."""
    from tools import t1_paper_main_table as tpm
    sc = _sc()
    root = sc.runs_root(a.runs)
    t1 = root / "t1"
    if not t1.is_dir():
        raise SystemExit(f"{t1} does not exist")
    units = Path(a.units)
    if not units.is_file():
        raise SystemExit(f"{units} is missing: run tools/t1_paper_main_table.py dump --include-masked --include-ro "
                         "--include-pairrf on the host whose run root holds the units")
    lines = tpm.load_lines(units)
    meta = next((x for x in lines if x.get("kind") == "meta"), {})
    if meta.get("run_root") and Path(meta["run_root"]).resolve() != root.resolve():
        comp.append({"part": "outcomes", "item": "dump run root", "status": "other_run_root",
                     "detail": f"dump from {meta['run_root']}, runs here {root}"})
    for b in sc.verify_dump(lines, t1):
        comp.append({"part": "outcomes", "item": b["rel"], "status": b["status"],
                     "detail": "rerun tools/t1_paper_main_table.py dump (cached lines are reused)"})
    if any(r["status"] != "ok" for r in comp):
        return {}, {}, []
    tdict = tpm.load_tasks()
    if sorted(tdict) != sorted(sc.task_registry()):
        raise ValueError("the prereg task list and the 29 task configs differ")
    cells, not_complete, _, _ = tpm.build(lines, tdict, seeds)
    for x in not_complete:
        if x["method"] in METHODS:
            comp.append({"part": "outcomes", "item": x["rel"], "status": "dump_unit_not_complete",
                         "detail": x["reason"]})
    cells = defaultdict(dict, {k: v for k, v in cells.items() if k[0] in METHODS})
    cb, cb_comp = sc.cbcdh_cells(a.cbcdh_study, sorted(tdict), seeds, sc.pairrf_f_lines(lines, seeds), a.runs)
    comp += [{**r, "part": "outcomes"} for r in cb_comp if r["status"] != "ok"]
    cells.update(cb)
    rows, missing = adapter_rows(a.fix_study, tasks, seeds, a.runs)
    for m in missing:
        comp.append({"part": "outcomes", "item": m, "status": "missing_unit", "detail": "pair-RF side / query flags"})
    for r in rows:
        n = int(r["n"])
        for pipe, err, wrong in (("ret", r["ret_error"], r["ret_wrong"]), ("rf", r["rf_error"], r["rf_wrong"])):
            m = f"{r['core']}_{pipe}"
            if r["task_type"] == "classification":
                c = {"err": int(wrong) / n, "raw": float(err), "wrong": int(wrong), "n": n}
            else:
                c = {"err": float(err), "raw": float(err), "wrong": None, "n": n}
            cells[m, r["task"]][int(r["seed"])] = c
    # every (task, seed): one n_test over all methods
    for t in tasks:
        for s in seeds:
            ns = {m: cells[m, t][s]["n"] for m in METHODS if s in cells.get((m, t), {}) and cells[m, t][s]["n"]}
            if len(set(ns.values())) > 1:
                comp.append({"part": "outcomes", "item": f"{t} s{s}", "status": "n_test_differs",
                             "detail": ", ".join(f"{m}={v}" for m, v in sorted(ns.items()))})
            for m in METHODS:
                if m == "tabpfn" and t in tpm.TABPFN_EXCLUDED:
                    continue
                if s not in cells.get((m, t), {}):
                    comp.append({"part": "outcomes", "item": f"{t} s{s} {m}", "status": "missing_cell", "detail": ""})
    return cells, tdict, rows


WD_EPS = 1e-8  # tools/t1_adaptation_diagnostics.EPS (copied: that module imports tools/t1_run.py)


def regression_categories(pre, post, target) -> np.ndarray:
    """Per-query category of tools/t1_adaptation_diagnostics.regression_diagnostics (same rules, same EPS): the
    wrong-direction definition of the pair-RF summaries. Copied so that this tool does not import tools/t1_run.py."""
    pre, post, target = (np.asarray(v, dtype=float).reshape(-1) for v in (pre, post, target))
    residual, correction = target - pre, post - pre
    active = abs(correction) > WD_EPS
    needed = abs(residual) > WD_EPS
    ratio = np.divide(correction, residual, out=np.full_like(residual, np.nan), where=needed)
    category = np.full(len(pre), "unchanged", dtype=object)
    category[active & ~needed] = "moved_from_exact"
    category[active & needed & (ratio < 0)] = "wrong_direction"
    category[active & needed & (ratio > 0) & (ratio < 1)] = "toward_target_short"
    category[active & needed & np.isclose(ratio, 1, atol=WD_EPS, rtol=0)] = "target_reached"
    category[active & needed & (ratio > 1 + WD_EPS) & (ratio < 2 - WD_EPS)] = "overshoot_still_helps"
    category[active & needed & np.isclose(ratio, 2, atol=WD_EPS, rtol=0)] = "overshoot_equal_error"
    category[active & needed & (ratio > 2 + WD_EPS)] = "overshoot_harms"
    return category


def adapter_rows(study: str, tasks, seeds, root=None) -> tuple[list[dict], list[str]]:
    """Retrieval and pair-RF errors of the ac core (insert_clean arm full) and the acft core (study ``study`` arm
    acft) per (task, seed), read as tools/t1_fix_pairrf.collect reads them (its ``side`` and ``check_pairing``):
    stored predictions must reproduce each eval unit's recorded errors; regression adds the wrong-direction rate =
    wrong / applied corrections (applied = not 'unchanged')."""
    import math as _m
    from tools import t1_fix_pairrf as fp
    from tools import t1_insert_clean as itc
    rows, missing = [], []
    for stem in tasks:
        kind = task_type_of(stem)
        for seed in seeds:
            sides = {"ac": fp.side(fp.INS_STUDY, stem, seed, fp.AC_ARM, root),
                     "acft": fp.side(study, stem, seed, fp.FIX_ARM, root)}
            flags = {c: itc.try_unit(itc.ukey(study, stem, f"qd_{c}", seed), root) for c in fp.CORES}
            fp.check_pairing(stem, seed, sides, flags)
            for c in fp.CORES:
                if sides[c] is None:
                    missing.append(f"{stem} s{seed} {c} adapter")
                    continue
                r, final, p0, target, _ = sides[c]
                n = len(target)
                out = dict(task=stem, task_type=kind, seed=int(seed), core=c, n=n, mode=r["selected_mode"],
                           leaf=r["selected_leaf"], ret_error=r["retrieval_error"], rf_error=r["test_error"],
                           ret_wrong=r["retrieval_wrong"], rf_wrong=r["wrong"])
                if kind == "classification":
                    t = target.astype(int)
                    chk = (int((p0.argmax(1) != t).sum()) - r["retrieval_wrong"], int((final.argmax(1) != t).sum())
                           - r["wrong"])
                    bad = any(chk)
                else:
                    y = target.reshape(-1).astype(np.float64)
                    pre, post = p0.reshape(-1), final.reshape(-1)
                    chk = (_m.sqrt(np.mean((pre - y) ** 2)) - r["retrieval_error"],
                           _m.sqrt(np.mean((post - y) ** 2)) - r["test_error"])
                    bad = any(abs(x) > fp.CHECK_TOL * max(1.0, r["test_error"]) for x in chk)
                    cat = regression_categories(pre, post, y)
                    applied = int((cat != "unchanged").sum())
                    wrong = int((cat == "wrong_direction").sum())
                    out.update(applied=applied, wrong_direction=wrong,
                               wrong_direction_rate=wrong / applied if applied else None)
                if bad:
                    raise AssertionError(f"{stem} s{seed} {c}: stored predictions do not reproduce the unit's errors {chk}")
                rows.append(out)
    return rows, missing


def seed_mean(cells, m, t, seeds):
    c = cells.get((m, t), {})
    return float(np.mean([c[s]["err"] for s in seeds])) if all(s in c for s in seeds) else float("nan")


def one_compare(cells, tdict, a_, b_, t, seeds) -> dict | None:
    from tools import t1_paper_main_table as tpm
    r = tpm.compare(cells, tdict, a_, b_, [t], seeds)
    return r["per_task"][0] if r["per_task"] else None


def task_ranks(cells, tdict, t, methods, seeds) -> dict:
    from scipy.stats import rankdata
    means = [seed_mean(cells, m, t, seeds) for m in methods]
    if not all(math.isfinite(x) for x in means):
        return {}
    r = rankdata([round(x, 12) for x in means])
    return dict(zip(methods, (float(v) for v in r)))


def outcome_rows(cells, tdict, tasks, seeds) -> list[dict]:
    rows = []
    for t in tasks:
        row = {"task": t, "task_type": tdict[t]["task_type"], "group": tdict[t]["group"]}
        for m in METHODS:
            row[f"err_{m}"] = seed_mean(cells, m, t, seeds)
        rk = task_ranks(cells, tdict, t, RANK_SET, seeds)
        row["rank_ac_rf"] = rk.get("ac_rf", float("nan"))
        row["rank_pairrf_F_main"] = task_ranks(cells, tdict, t, RANK_SET_MAIN, seeds).get("pairrf_F", float("nan"))
        others = {m: row[f"err_{m}"] for m in RANK_SET if m != "ac_rf" and math.isfinite(row[f"err_{m}"])}
        best = min(others, key=lambda m: (others[m], m)) if others else None
        row["best_other"] = best
        for b in dict.fromkeys(((best,) if best else ()) + OPPONENTS):
            c = one_compare(cells, tdict, "ac_rf", b, t, seeds)
            if c is None:
                continue
            row[f"res_{b}"] = c["result"]
            row[f"gap_{b}"] = c["log_ratio"]
            eb = row[f"err_{b}"]
            row[f"relgap_{b}"] = row["err_ac_rf"] / eb - 1.0 if eb > 0 else float("nan")
        if best and f"res_{best}" in row:
            row["res_best"], row["gap_best"] = row[f"res_{best}"], row[f"gap_{best}"]
        for b in OPPONENTS:  # retrieval only vs the same opponents
            c = one_compare(cells, tdict, "ac_ret", b, t, seeds)
            if c:
                row[f"ret_res_{b}"], row[f"ret_gap_{b}"] = c["result"], c["log_ratio"]
        for name, a_, b_ in (("gain_weights", "ac_ret", "knn"), ("gain_adapter", "ac_rf", "ac_ret"),
                             ("acft_vs_ac_rf", "acft_rf", "ac_rf"), ("ac_vs_F_rf", "ac_rf", "pairrf_F"),
                             ("rf_linear", "rf", "linear")):
            c = one_compare(cells, tdict, a_, b_, t, seeds)
            row[name] = c["log_ratio"] if c else float("nan")
            row[f"{name}_res"] = c["result"] if c else ""
        rows.append(row)
    return rows


def pooled_rows(cells, tdict, tasks, seeds) -> list[dict]:
    from tools import t1_paper_main_table as tpm
    out = []
    scopes = {"all": tasks, "classification": [t for t in tasks if task_type_of(t) == "classification"],
              "regression": [t for t in tasks if task_type_of(t) == "regression"]}
    for a_ in ("ac_rf", "ac_ret"):
        for scope, tl in scopes.items():
            fam = [tpm.compare(cells, tdict, a_, b, tl, seeds) for b in OPPONENTS + ("mlp", "linear")]
            adj = tpm.holm({i: r["p"] for i, r in enumerate(fam) if math.isfinite(r["p"])})
            for i, r in enumerate(fam):
                out.append({"A": a_, "scope": scope, **{k: v for k, v in r.items() if k != "per_task"},
                            "p_holm": adj.get(i, float("nan")), "holm_family_size": len(adj)})
    return out


def mean_ranks(cells, tdict, tasks, seeds) -> list[dict]:
    from tools import t1_paper_main_table as tpm
    sets = {"R29 ac+pair-RF": (list(RANK_SET), tasks), "R29 main (F+pair-RF)": (list(RANK_SET_MAIN), tasks)}
    for k in ("classification", "regression"):
        sets[f"R29 ac+pair-RF {k}"] = (list(RANK_SET), [t for t in tasks if task_type_of(t) == k])
    tpm.LABEL.update({m: LABEL[m] for m in METHODS if m not in tpm.LABEL})
    return tpm.ranks(cells, tdict, sets, seeds)


# ============================================================================ report: cross-task statistics (pure)


def bootstrap_spearman(x, y, n_boot: int = BOOT, seed: int = BOOT_SEED, level: float = 0.95) -> dict:
    """Spearman rho over tasks and a percentile bootstrap interval (tasks resampled with replacement; resamples with
    a constant side are skipped and counted)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    rho = spearman(x, y)
    out = {"n": int(len(x)), "rho": rho, "lo": float("nan"), "hi": float("nan"), "boot_used": 0}
    if len(x) < 4 or not math.isfinite(rho):
        return out
    from scipy.stats import rankdata
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    rx, ry = rankdata(x[idx], axis=1), rankdata(y[idx], axis=1)  # same ranks as spearman() row by row
    rx, ry = rx - rx.mean(1, keepdims=True), ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    ok = den > 0
    vals = ((rx * ry).sum(1)[ok] / den[ok]).tolist()
    if vals:
        q = (1 - level) / 2
        out.update(lo=float(np.quantile(vals, q)), hi=float(np.quantile(vals, 1 - q)), boot_used=len(vals))
    return out


def best_stump(x, y) -> dict:
    """Best single threshold separating y (1 = loss, 0 = win) on x: rule 'loss if x > t' or 'loss if x <= t';
    training accuracy; ties broken by the smaller threshold and the '>' direction."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int64)
    m = np.isfinite(x)
    x, y = x[m], y[m]
    best = {"acc": -1.0, "threshold": float("nan"), "direction": "", "n": int(len(x))}
    if len(x) == 0:
        return best
    u = np.unique(x)
    cuts = (u[:-1] + u[1:]) / 2 if len(u) > 1 else u
    for t in cuts:
        for direction in (">", "<="):
            pred = (x > t) if direction == ">" else (x <= t)
            acc = float((pred.astype(int) == y).mean())
            if acc > best["acc"] + 1e-12:
                best = {"acc": acc, "threshold": float(t), "direction": direction, "n": int(len(x))}
    return best


def loo_stump_accuracy(x, y) -> float:
    """Leave-one-out accuracy of best_stump (fit on the other tasks, predict the held-out one)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.int64)
    m = np.isfinite(x)
    x, y = x[m], y[m]
    if len(x) < 3:
        return float("nan")
    hits = 0
    for i in range(len(x)):
        keep = np.arange(len(x)) != i
        s = best_stump(x[keep], y[keep])
        pred = (x[i] > s["threshold"]) if s["direction"] == ">" else (x[i] <= s["threshold"])
        hits += int(int(pred) == y[i])
    return hits / len(x)


def loo_majority_accuracy(y) -> float:
    y = np.asarray(y, dtype=np.int64)
    hits = 0
    for i in range(len(y)):
        rest = np.delete(y, i)
        hits += int((1 if rest.mean() > 0.5 else 0) == y[i]) if len(rest) else 0
    return hits / len(y) if len(y) else float("nan")


def tree_rules(X, y, names, depth: int = 2) -> dict:
    """A depth-2 decision tree (median-imputed variables, min 2 tasks per leaf, fixed seed) on all variables: its
    rules and leave-one-out accuracy. In the leave-one-out loop the medians come from the training tasks only."""
    from sklearn.tree import DecisionTreeClassifier, export_text
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if len(y) < 4 or len(set(y.tolist())) < 2:
        return {"rules": "", "loo_acc": float("nan"), "n": int(len(y))}
    import warnings

    def impute(fit_rows, rows):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN column -> 0
            med = np.nanmedian(np.where(np.isfinite(fit_rows), fit_rows, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        return np.where(np.isfinite(rows), rows, med[None, :])

    mk = lambda: DecisionTreeClassifier(max_depth=depth, min_samples_leaf=2, random_state=0)  # noqa: E731
    hits = 0
    for i in range(len(y)):
        keep = np.arange(len(y)) != i
        if len(set(y[keep].tolist())) < 2:
            hits += int(y[keep][0] == y[i])
            continue
        hits += int(mk().fit(impute(X[keep], X[keep]), y[keep]).predict(impute(X[keep], X[i:i + 1]))[0] == y[i])
    full = mk().fit(impute(X, X), y)
    return {"rules": export_text(full, feature_names=list(names)), "loo_acc": hits / len(y), "n": int(len(y))}


def mann_whitney(a, b) -> float:
    from scipy.stats import mannwhitneyu
    a, b = [x for x in a if finite(x)], [x for x in b if finite(x)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def hypothesis_rows(task_rows: list[dict], hypotheses=HYPOTHESES) -> list[dict]:
    """Per declared hypothesis: tasks inside / outside the group, median outcome in each, W/T/L inside (when the
    outcome has a result column), Mann-Whitney p and its Holm adjustment over the whole family of hypotheses; verdict
    'consistent' only if the medians differ in the expected direction AND the Holm p < 0.05, 'direction only' if only
    the direction agrees (descriptive either way). A predicate returning None (unknown) leaves the task out. No
    declared hypothesis reads an outcome-derived variable against a coupled outcome (tested)."""
    from tools import t1_paper_main_table as tpm
    out = []
    for name, (text, scope, pred, col, sign) in hypotheses.items():
        rows = [r for r in task_rows if scope == "all" or r["task_type"] == scope]
        known = [(r, pred(r)) for r in rows]
        inside = [r for r, v in known if v is not None and v]
        outside = [r for r, v in known if v is not None and not v]
        vin, vout = [r.get(col) for r in inside], [r.get(col) for r in outside]
        mi, mo = (float(np.median([v for v in vs if finite(v)])) if any(finite(v) for v in vs) else float("nan")
                  for vs in (vin, vout))
        p = mann_whitney(vin, vout)
        res_col = col.replace("gap_", "res_") if col.startswith("gap_") else f"{col}_res"
        wtl_in = "/".join(str(sum(r.get(res_col) == k for r in inside)) for k in ("win", "tie", "loss"))
        direction = math.isfinite(mi) and math.isfinite(mo) and (mi - mo) * sign > 0
        out.append({"hypothesis": name, "statement": text, "scope": scope, "outcome": col, "expected": "+" if sign > 0
                    else "-", "n_in": len(inside), "n_out": len(outside), "n_unknown": len(rows) - len(inside) -
                    len(outside), "median_in": mi, "median_out": mo, "wtl_in": wtl_in, "p_mannwhitney": p,
                    "direction": direction, "tasks_in": ";".join(r["task"] for r in inside)})
    adj = tpm.holm({i: h["p_mannwhitney"] for i, h in enumerate(out) if finite(h["p_mannwhitney"])})
    for i, h in enumerate(out):
        ph = adj.get(i, float("nan"))
        h["p_holm"], h["holm_family_size"] = ph, len(adj)
        h["verdict"] = ("consistent" if h["direction"] and finite(ph) and ph < 0.05 else
                        "direction only" if h["direction"] else
                        "not supported" if math.isfinite(h["median_in"]) and math.isfinite(h["median_out"])
                        else "untestable")
    return out


def percentile_in(values: list, v) -> float:
    from scipy.stats import rankdata
    vals = [x for x in values if finite(x)]
    if not finite(v) or len(vals) < 2:
        return float("nan")
    r = rankdata(vals + [v])[-1]
    return float((r - 1) / len(vals))


def card_facts(row: dict, peers: list[dict], rho: dict, k: int = CARD_FACTS) -> list[dict]:
    """The facts a card names (declared rule, our choice): for each variable with a finite value and a finite
    within-type Spearman rho with the gap to CatBoost, harm = the task's percentile among its type if rho > 0 else 1 -
    percentile; score = |rho| x harm when the task loses to CatBoost, |rho| x (1 - harm) when it wins, |rho| x
    |2 percentile - 1| on a tie. The top ``k`` by score, at most one per cause family first. Outcome-derived
    variables (OUTCOME_DERIVED) are never named. The rho comes from the same tasks (circular, descriptive)."""
    res = row.get("res_catboost")
    cand = []
    for v, r in rho.items():
        x = row.get(v)
        if not finite(x) or not finite(r) or v not in VARS or v in OUTCOME_DERIVED:
            continue
        p = percentile_in([q.get(v) for q in peers if q is not row], x)
        if not math.isfinite(p):
            continue
        harm = p if r > 0 else 1 - p
        s = abs(r) * (harm if res == "loss" else (1 - harm) if res == "win" else abs(2 * p - 1))
        cand.append({"var": v, "value": float(x), "percentile": p, "rho": float(r), "score": float(s),
                     "family": VARS[v][2], "pushes": "toward losing" if harm >= 0.5 else "toward winning"})
    cand.sort(key=lambda c: (-c["score"], c["var"]))
    chosen, fams = [], set()
    for c in cand:
        if c["family"] not in fams:
            chosen.append(c)
            fams.add(c["family"])
        if len(chosen) == k:
            return chosen
    for c in cand:
        if c not in chosen:
            chosen.append(c)
        if len(chosen) == k:
            break
    return chosen


# ============================================================================ report


def load_units(out: Path, tasks, seeds, comp: list) -> list[dict]:
    lines = []
    for t in tasks:
        for s in seeds:
            p = unit_path(out, t, s)
            if not p.is_file():
                comp.append({"part": "units", "item": f"{t} s{s}", "status": "no_unit_line", "detail": str(p)})
                continue
            x = json.loads(p.read_text())
            if x.get("tool_version") != TOOL_VERSION:
                comp.append({"part": "units", "item": f"{t} s{s}", "status": "old_tool_version", "detail": str(p)})
                continue
            if x.get("status") != "ok":
                comp.append({"part": "units", "item": f"{t} s{s}", "status": x.get("status", "?"),
                             "detail": x.get("detail", "")})
                continue
            comp.append({"part": "units", "item": f"{t} s{s}", "status": "ok", "detail": ""})
            lines.append(x)
    return lines


def verify_unit_lines(lines: list[dict], root, comp: list) -> list[dict]:
    """The unit lines are this tool's own derived numbers; each must still describe the recorded core in runs/: the
    same unit (run id) and the same recorded test metrics (tools/t1_insert_clean.full_source, no arrays). A line whose
    core changed or vanished is dropped and marked stale in the completeness table (rerun ``unit --force``)."""
    from tools import t1_insert_clean as itc
    keep = []
    for x in lines:
        item = f"{x['task']} s{x['seed']}"
        try:
            unit, trial = itc.full_source(x["task"], x["seed"], root)
        except FileNotFoundError as exc:
            comp.append({"part": "unit_vs_runs", "item": item, "status": "core_missing", "detail": str(exc)})
            continue
        now = (_run_id(unit), json.dumps(trial.get("test_metrics"), sort_keys=True, default=float))
        was = (x["diag"].get("unit_run_id"), x["diag"].get("recorded_test_metrics"))
        if now != was:
            comp.append({"part": "unit_vs_runs", "item": item, "status": "stale_unit_line",
                         "detail": f"line {was} vs runs/ {now}"})
            continue
        comp.append({"part": "unit_vs_runs", "item": item, "status": "ok", "detail": ""})
        keep.append(x)
    return keep


def task_profile_rows(lines: list[dict], tasks) -> tuple[list[dict], list[dict]]:
    """(per-seed rows, per-task seed means) of the profile and diagnostic numbers."""
    per_seed, by_task = [], defaultdict(list)
    for x in lines:
        r = {"task": x["task"], "task_type": x["task_type"], "seed": x["seed"], **x["profile"],
             **{k: v for k, v in x["diag"].items() if not isinstance(v, (list, dict))}}
        per_seed.append(r)
        by_task[x["task"]].append(r)
    means = []
    for t in tasks:
        rs = by_task.get(t)
        if not rs:
            continue
        m = {"task": t, "task_type": task_type_of(t), "seeds": len(rs)}
        for k in rs[0]:
            if k in ("task", "task_type", "seed"):
                continue
            vals = [r.get(k) for r in rs]
            if all(isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) or v is None
                   for v in vals):
                m[k] = _nanmean(vals)
            else:
                m[k] = ";".join(sorted({str(v) for v in vals}))
        means.append(m)
    return per_seed, means


def wrong_direction(rows: list[dict]) -> dict:
    out = defaultdict(list)
    for r in rows:
        if r["core"] == "ac" and r.get("wrong_direction_rate") is not None:
            out[r["task"]].append(float(r["wrong_direction_rate"]))
    return {t: float(np.mean(v)) for t, v in out.items()}


def adapter_modes(rows: list[dict]) -> dict:
    out = defaultdict(list)
    for r in rows:
        if r["core"] == "ac":
            out[r["task"]].append(f"{r['mode']}/{r['leaf']}")
    return {t: ";".join(v) for t, v in out.items()}


def weight_rf_seed_rho(lines: list[dict]) -> dict:
    """Spearman of the RF importances between seeds (stability of the profiling forest), per task (mean over pairs)."""
    by = defaultdict(list)
    for x in lines:
        by[x["task"]].append(np.asarray(x["rf_importance"]))
    out = {}
    for t, v in by.items():
        rs = [spearman(v[i], v[j]) for i in range(len(v)) for j in range(i + 1, len(v)) if len(v[i]) == len(v[j])]
        out[t] = _nanmean(rs)
    return out


def correlation_rows(task_rows: list[dict]) -> list[dict]:
    out = []
    for scope in ("classification", "regression", "all"):
        rows = [r for r in task_rows if scope == "all" or r["task_type"] == scope]
        for pipe, prefix in (("ac_rf", "gap_"), ("ac_ret", "ret_gap_")):
            for tgt in TARGETS:
                y = [r.get(f"{prefix}{tgt}", float("nan")) for r in rows]
                for v, (label, kind, fam) in VARS.items():
                    if coupled(v, tgt):  # shares a recorded test error with this gap: not analysed against it
                        continue
                    x = [r.get(v, float("nan")) for r in rows]
                    b = bootstrap_spearman(x, y)
                    out.append({"scope": scope, "model": pipe, "target": f"gap_{tgt}", "variable": v, "label": label,
                                "kind": kind, "family": fam, "outcome_derived": int(v in OUTCOME_DERIVED), **b})
    return out


def separation_rows(task_rows: list[dict]) -> tuple[list[dict], list[dict]]:
    stumps, trees = [], []
    for scope in ("classification", "regression", "all"):
        rows = [r for r in task_rows if scope == "all" or r["task_type"] == scope]
        for tgt in TARGETS:
            names = [v for v in VARS if not coupled(v, tgt)]
            sub = [r for r in rows if r.get(f"res_{tgt}") in ("win", "loss")]
            y = np.array([1 if r[f"res_{tgt}"] == "loss" else 0 for r in sub], dtype=np.int64)
            if len(sub) < 4:
                continue
            base = loo_majority_accuracy(y)
            for v in names:
                x = np.array([r.get(v, float("nan")) if finite(r.get(v, float("nan"))) else float("nan") for r in sub])
                s = best_stump(x, y)
                stumps.append({"scope": scope, "target": tgt, "variable": v, "label": VARS[v][0], "n": s["n"],
                               "losses": int(y[np.isfinite(x)].sum()), "train_acc": s["acc"],
                               "loo_acc": loo_stump_accuracy(x, y), "loo_majority_acc": base,
                               "outcome_derived": int(v in OUTCOME_DERIVED),
                               "rule": f"loss if {v} {s['direction']} {s['threshold']:.4g}" if s["direction"] else ""})
            X = np.array([[r.get(v, float("nan")) if finite(r.get(v, float("nan"))) else float("nan") for v in names]
                          for r in sub])
            tr = tree_rules(X, y, names)
            trees.append({"scope": scope, "target": tgt, "n": tr["n"], "losses": int(y.sum()), "loo_acc": tr["loo_acc"],
                          "loo_majority_acc": base, "rules": tr["rules"]})
    stumps.sort(key=lambda r: (r["scope"], r["target"], -(r["loo_acc"] if finite(r["loo_acc"]) else -1),
                               -r["train_acc"], r["variable"]))
    return stumps, trees


def cards(task_rows: list[dict], corr: list[dict]) -> list[dict]:
    rho = defaultdict(dict)
    for c in corr:
        if c["model"] == "ac_rf" and c["target"] == "gap_catboost" and c["scope"] != "all":
            rho[c["scope"]][c["variable"]] = c["rho"]
    out = []
    for r in task_rows:
        peers = [q for q in task_rows if q["task_type"] == r["task_type"]]
        facts = card_facts(r, peers, rho[r["task_type"]])
        top = facts[0] if facts else None
        fam = top["family"] if top and top["score"] >= UNEXPLAINED_SCORE else "unexplained"
        out.append({"task": r["task"], "facts": facts, "cause": fam})
    return out


def _res(r, b):
    res, gap = r.get(f"res_{b}"), r.get(f"gap_{b}")
    if not res:
        return "-"
    return f"{res} ({'+' if finite(gap) and gap >= 0 else ''}{fmt(100 * (math.exp(gap) - 1) if finite(gap) else None, 1)}%)"


def card_md(r: dict, card: dict) -> list[str]:
    t = r["task"]
    kind = r["task_type"]
    head = (f"### {t} ({kind}, {r['group']})")
    prof = (f"n_train {fmt(r.get('n_train'), 0)}" + (f" (capped from {fmt(r.get('n_train_precap'), 0)})"
                                                    if r.get("capped", 0) >= 0.5 else "")
            + f", raw features {fmt(r.get('d_raw'), 0)} ("
            + (f"{fmt(r.get('n_categorical'), 0)} categorical, max cardinality {fmt(r.get('cat_card_max'), 0)}"
               if finite(r.get("n_categorical")) else "categorical columns unknown: array loader, already encoded")
            + f"; binary share {fmt(r.get('binary_share'), 2)}) -> {fmt(r.get('d_pre'), 0)} dims, n/d "
            f"{fmt(r.get('n_over_d'), 1)}"
            + (f", {fmt(r.get('n_classes'), 0)} classes, 1-NN LOO disagreement {fmt(r.get('loo1nn_disagree'))}"
               if kind == "classification" else f", target skew {fmt(r.get('y_skew'), 2)}")
            + f"; RF / Linear error {fmt(r.get('rf_linear_ratio'), 2)} (outcome-derived).")
    outc = (f"3-seed means: NN-kNN + pair-RF (ac core) {fmt(r.get('err_ac_rf'), 4)}, rank "
            f"{fmt(r.get('rank_ac_rf'), 1)} of {len(RANK_SET)} (main-table F + pair-RF rank "
            f"{fmt(r.get('rank_pairrf_F_main'), 1)}); vs CatBoost {_res(r, 'catboost')}, TabM {_res(r, 'tabm')}, ModernNCA "
            f"{_res(r, 'modernnca')}, RF {_res(r, 'rf')}, kNN {_res(r, 'knn')} (relative change of the error, + = "
            f"NN-kNN worse). Learned weights vs kNN (retrieval only): "
            f"{fmt(100 * (math.exp(r['gain_weights']) - 1) if finite(r.get('gain_weights')) else None, 1)}%; adapter "
            f"(pair-RF vs retrieval): {fmt(100 * (math.exp(r['gain_adapter']) - 1) if finite(r.get('gain_adapter')) else None, 1)}%.")
    diag = (f"tau {fmt(r.get('tau'), 2)}, {'MLP embedding' if r.get('mlp_embedding', 0) >= 0.5 else 'raw features'}"
            f", best epoch {fmt(r.get('best_epoch'), 0)} (budget hit on {fmt(r.get('hit_budget'), 2)} of seeds), "
            f"train-LOO / val / test error {fmt(r.get('train_loo_err'), 3)} / {fmt(r.get('val_err'), 3)} / "
            f"{fmt(r.get('test_err'), 3)}, negative weights {fmt(r.get('w_neg_share'), 3)}, collapsed top-1 "
            f"{fmt(r.get('top1_collapsed_share'), 3)}, neff {fmt(r.get('neff'), 1)}, mass50 / mass90 "
            f"{fmt(r.get('mass50'), 0)} / {fmt(r.get('mass90'), 0)} cases.")
    lines = [head, "", f"- Measured, profile: {prof}", f"- Measured, outcome: {outc}", f"- Measured, core: {diag}"]
    if card["facts"]:
        lines.append("- Most distinctive facts (card rule): " + "; ".join(
            f"{VARS[f['var']][0]} = {fmt(f['value'])} (percentile {fmt(f['percentile'], 2)} among {kind} tasks, "
            f"rho with the CatBoost gap {fmt(f['rho'], 2)}, pushes {f['pushes']})" for f in card["facts"]) + ".")
    if card["cause"] == "unexplained":
        lines.append("- Interpretation (hypothesis): no profile or core variable stands out for this outcome "
                     f"(top score < {UNEXPLAINED_SCORE}); the result is not explained by the measured facts.")
    else:
        name, why, exp = FAMILY_TEXT[card["cause"]]
        lines.append(f"- Interpretation (hypothesis, not established): {name}: {why}.")
        lines.append(f"- Would confirm: {exp}.")
    return lines + [""]


def report(a) -> int:
    sc = _sc()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tasks, seeds = list(a.tasks), tuple(int(s) for s in a.seeds)
    comp: list[dict] = []
    lines = load_units(out, tasks, seeds, comp)
    lines = verify_unit_lines(lines, a.runs, comp)
    if any(r["status"] != "ok" for r in comp) and not a.allow_missing:
        print("unit lines missing: run the unit subcommand first", file=sys.stderr)
        return sc.completeness(out, comp, False) or 2
    cells, tdict, pr_rows = outcome_cells(a, tasks, seeds, comp)
    bad = [r for r in comp if r["status"] != "ok"]
    if bad and not a.allow_missing:
        return sc.completeness(out, comp, False) or 2
    if not cells:
        return sc.completeness(out, comp, a.allow_missing) or 2
    complete_tasks = [t for t in tasks if sum(x["task"] == t for x in lines) == len(seeds)]
    per_seed, prof = task_profile_rows(lines, complete_tasks)
    write_csv(out / "profile_per_seed.csv", per_seed)
    outc = outcome_rows(cells, tdict, complete_tasks, seeds)
    seed_rows = [{"task": t, "seed": s, "method": m, **cells[m, t][s]} for t in complete_tasks for m in METHODS
                 for s in seeds if s in cells.get((m, t), {})]
    write_csv(out / "outcomes_per_seed.csv", seed_rows, ["task", "seed", "method", "err", "raw", "wrong", "n"])
    write_csv(out / "outcomes.csv", outc)
    wd, modes, rf_stab = wrong_direction(pr_rows), adapter_modes(pr_rows), weight_rf_seed_rho(lines)
    by_task = {r["task"]: r for r in prof}
    task_rows = []
    for o in outc:
        t = o["task"]
        r = {**by_task[t], **o}
        r["rf_linear_ratio"] = math.exp(o["rf_linear"]) if finite(o.get("rf_linear")) else float("nan")
        r["wrong_direction_rate"] = wd.get(t, float("nan"))
        r["adapter_modes"] = modes.get(t, "")
        r["rf_importance_seed_rho"] = rf_stab.get(t, float("nan"))
        task_rows.append(r)
    write_csv(out / "task_table.csv", task_rows)
    pooled = pooled_rows(cells, tdict, complete_tasks, seeds)
    write_csv(out / "pooled.csv", pooled)
    mr = mean_ranks(cells, tdict, complete_tasks, seeds)
    write_csv(out / "mean_ranks.csv", mr)
    corr = correlation_rows(task_rows)
    write_csv(out / "correlations.csv", corr)
    stumps, trees = separation_rows(task_rows)
    write_csv(out / "stumps.csv", stumps)
    write_csv(out / "trees.csv", trees)
    hyp = hypothesis_rows(task_rows)
    write_csv(out / "hypotheses.csv", hyp)
    cds = cards(task_rows, corr)
    write_csv(out / "cards.csv", [{"task": c["task"], "cause": c["cause"],
                                   **{f"fact{i + 1}": f"{f['var']}={f['value']:.4g} p{f['percentile']:.2f} "
                                      f"rho{f['rho']:.2f} s{f['score']:.2f}" for i, f in enumerate(c["facts"])}}
                                  for c in cds])
    md = render(a, task_rows, pooled, mr, corr, stumps, trees, hyp, cds, comp, seeds)
    (out / "per_task_analysis.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps({
        "tool_version": TOOL_VERSION, "git": sc.git_head(), "status": STATUS, "tasks": complete_tasks,
        "seeds": list(seeds), "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "causes": {c["task"]: c["cause"] for c in cds},
        "mean_ranks": {f"{r['rank_set']}|{r['method']}": r["mean_rank"] for r in mr}}, indent=1, default=float))
    print(f"wrote {out}/per_task_analysis.md ({len(complete_tasks)} tasks)", file=sys.stderr)
    return sc.completeness(out, comp, a.allow_missing)


def render(a, task_rows, pooled, mr, corr, stumps, trees, hyp, cds, comp, seeds) -> list[str]:
    sc = _sc()
    md = ["# Per-task cause analysis of the T1 main table", "",
          f"**{STATUS[0].upper() + STATUS[1:]}.** Generated by tools/t1_per_task_analysis.py (tool version {TOOL_VERSION}, git "
          f"{sc.git_head()[:12]}) at {time.strftime('%Y-%m-%dT%H:%M:%S%z')} from recorded units only (run root "
          f"{sc.runs_root(a.runs)}; main-table dump {a.units}, every line checked against runs/). Seeds "
          f"{', '.join(map(str, seeds))}; tasks {len(task_rows)}.", "",
          "Paper model = **NN-kNN + pair-RF**: the all-case core nnknn_ac (allcase_fix_20261206_r760) with the pair "
          "random-forest adapter of insert_clean_20261207_r760 (arm full). Retrieval only = that core's prediction. "
          "**Which model the cards explain:** every gap, rank, card and cause below is about this ac core + pair-RF "
          "(rank column 'rank (of 8)'). The published main-table mean rank 3.57 belongs to a different column, F + "
          "pair-RF (handoff F retrieval cores with the handoff_pairrf_r760 adapter); only 'main-table rank' "
          "reproduces it, and the ac rank is not expected to. Gap to B = seed mean log error ratio (> 0: NN-kNN "
          "worse); in prose as the relative change exp(gap) - 1.", "",
          "Caveats of the measures (read with the numbers): (a) RF / Linear error ratio is OUTCOME-DERIVED: it is "
          "built from the same recorded RF test error as the gap to RF, so it is left out of every analysis against "
          "RF and is never named as a card fact; against CatBoost / TabM it is only interpretively coupled and is "
          "marked. (b) Categorical counts and cardinalities are known only for DataFrame loaders (student_performance "
          "and the TabArena tasks); legacy array loaders arrive with categoricals already encoded (e.g. abalone's Sex "
          "as 3 indicator columns), so their counts are unknown ('-') and their < 10-values share includes encoded "
          "indicators; binary share catches one-hot columns on every task. (c) On MLP-representation tasks the "
          "learned weights live on 16 embedding units, not input features: input-feature weight concentration and "
          "rho(w, RF) are '-' there. (d) Train leave-one-out error leaves out the query's own id only (the core's "
          "loo='id'): on tasks with exact duplicate rows it is optimistic, and so is the generalisation gap; read it "
          "with the duplicate share. (e) RF importances are impurity based (biased towards continuous / "
          "high-cardinality columns); their stability over seeds is listed.", "",
          "How to read: lines marked **Measured** are numbers from units or from the profile computed on the same "
          "splits; lines marked **Interpretation** are hypotheses derived from them by a declared rule and are not "
          "established; cross-task correlations use 14 / 15 tasks (weak evidence, intervals are wide).", "",
          f"Completeness: {sum(r['status'] == 'ok' for r in comp)} ok / {len(comp)} items (completeness.csv).", ""]
    md += ["## 1. Pooled standing (A = NN-kNN + pair-RF and retrieval only; Holm within A x scope)", "",
           "| A | scope | B | tasks | W/T/L | GMR | p | p Holm |", "|---|---|---|---|---|---|---|---|"]
    for r in pooled:
        md.append(f"| {LABEL[r['A']]} | {r['scope']} | {LABEL[r['B']]} | {r['tasks_paired']} | {r['wtl']} | "
                  f"{fmt(r['gmr'], 4)} | {fmt(r['p'], 4)} | {fmt(r['p_holm'], 4)} |")
    md += ["", "Mean ranks (1 = best; the main-table set should reproduce the recorded 3.57 for F + pair-RF):", "",
           "| rank set | tasks | " + " | ".join(LABEL[m] for m in RANK_SET) + " | F + pair-RF (main) |",
           "|---|---|" + "---|" * (len(RANK_SET) + 1)]
    for name in dict.fromkeys(r["rank_set"] for r in mr):
        rr = {r["method"]: r for r in mr if r["rank_set"] == name}
        anyr = next(iter(rr.values()))
        md.append(f"| {name} | {anyr['tasks_used']}/{anyr['tasks_in_scope']} | "
                  + " | ".join(fmt(rr[m]["mean_rank"], 2) if m in rr else "" for m in RANK_SET)
                  + f" | {fmt(rr['pairrf_F']['mean_rank'], 2) if 'pairrf_F' in rr else ''} |")
    md += ["", "## 2. Measured: dataset profile (seed means; profile_per_seed.csv has every seed)", "",
           "| task | n_train (pre-cap) | n_val / n_test | raw d (cat) | max card | dims | binary | missing | test dup |"
           " n/d | classes / maj / 1-NN dis. or y skew / kurt / rep. | mean abs skew / heavy / <10 vals | PCA90 | RF top10% "
           "| RF/Linear (outcome-derived) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in task_rows:
        tgt = (f"{fmt(r.get('n_classes'), 0)} / {fmt(r.get('majority_share'), 2)} / {fmt(r.get('loo1nn_disagree'), 3)}"
               if r["task_type"] == "classification" else
               f"{fmt(r.get('y_skew'), 2)} / {fmt(r.get('y_kurt'), 2)} / {fmt(r.get('y_repeat_share'), 2)}")
        md.append(f"| {r['task']} | {fmt(r['n_train'], 0)} ({fmt(r['n_train_precap'], 0)}{', capped' if r['capped'] >= .5 else ''})"
                  f" | {fmt(r['n_val'], 0)} / {fmt(r['n_test'], 0)} | {fmt(r['d_raw'], 0)} ({fmt(r['n_categorical'], 0)}) |"
                  f" {fmt(r['cat_card_max'], 0)} | {fmt(r['d_pre'], 0)} | {fmt(r['binary_share'], 2)} | "
                  f"{fmt(r['missing_share'], 3)} | {fmt(r['test_dup_share'], 3)} | {fmt(r['n_over_d'], 1)} | {tgt} | "
                  f"{fmt(r['num_abs_skew_mean'], 2)} / {fmt(r['num_heavy_share'], 2)} / {fmt(r['num_lowcard_share'], 2)} |"
                  f" {fmt(r['pca90'], 1)} | {fmt(r['rf_top10_share'], 2)} | {fmt(r['rf_linear_ratio'], 2)} |")
    md += ["", "## 3. Measured: outcomes (3-seed mean test error; outcomes_per_seed.csv has every seed)", "",
           "| task | " + " | ".join(LABEL[m] for m in METHODS) + " | rank (of 8) | main-table rank | best other | vs "
           "CatBoost | vs TabM | vs ModernNCA | vs RF | vs kNN | weights vs kNN | adapter |",
           "|---|" + "---|" * (len(METHODS) + 10)]
    for r in task_rows:
        g = lambda k: fmt(100 * (math.exp(r[k]) - 1) if finite(r.get(k)) else None, 1) + "%"  # noqa: E731
        md.append(f"| {r['task']} | " + " | ".join(fmt(r[f'err_{m}'], 4) for m in METHODS) +
                  f" | {fmt(r['rank_ac_rf'], 1)} | {fmt(r['rank_pairrf_F_main'], 1)} | {LABEL.get(r['best_other'], '-')} "
                  f"{_res(r, r['best_other']) if r['best_other'] else ''} | " +
                  " | ".join(_res(r, b) for b in OPPONENTS) + f" | {g('gain_weights')} | {g('gain_adapter')} |")
    md += ["", "## 4. Measured: diagnostics of the recorded core (nnknn_ac, seed means)", "",
           "| task | tau | rep | epochs run / best (budget hit) | train-LOO / val / test err | gen gap | neg w | "
           "collapsed top-1 | neff | mass50 / mass90 | share of features for 90% weight (NN-kNN, raw only / RF) | "
           "rho(w, RF) | RF imp. seed rho "
           "| pair-RF modes | wrong dir. |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in task_rows:
        md.append(f"| {r['task']} | {fmt(r.get('tau'), 2)} | {'mlp' if r.get('mlp_embedding', 0) >= .5 else 'raw'} | "
                  f"{fmt(r.get('epochs_run'), 0)} / {fmt(r.get('best_epoch'), 0)} ({fmt(r.get('hit_budget'), 2)}) | "
                  f"{fmt(r.get('train_loo_err'), 3)} / {fmt(r.get('val_err'), 3)} / {fmt(r.get('test_err'), 3)} | "
                  f"{fmt(r.get('gen_gap'), 3)} | {fmt(r.get('w_neg_share'), 3)} | {fmt(r.get('top1_collapsed_share'), 3)}"
                  f" | {fmt(r.get('neff'), 1)} | {fmt(r.get('mass50'), 0)} / {fmt(r.get('mass90'), 0)} | "
                  f"{fmt(r.get('w_n90_frac'), 2)} / {fmt(r.get('rf_n90_frac'), 2)} | {fmt(r.get('rho_w_rf'), 2)} | "
                  f"{fmt(r.get('rf_importance_seed_rho'), 2)} | {r.get('adapter_modes', '')} | "
                  f"{fmt(r.get('wrong_direction_rate'), 3)} |")
    md += ["", "## 5. Cross-task Spearman correlations with the gap (NN-kNN + pair-RF; weak evidence, n = 14 / 15)", "",
           f"Percentile bootstrap 95% intervals over tasks ({BOOT} resamples, seed {BOOT_SEED}). Rows: the 8 variables "
           "with the largest |rho| per (scope, target); every variable and the retrieval-only gaps are in "
           "correlations.csv. A positive rho means larger values go with a larger NN-kNN deficit. Outcome-derived "
           "variables are absent from the analysis against the opponent whose error they contain.", "",
           "| scope | target | variable | rho | 95% interval | n |", "|---|---|---|---|---|---|"]
    for scope in ("classification", "regression"):
        for tgt in TARGETS:
            rows = [c for c in corr if c["scope"] == scope and c["model"] == "ac_rf" and c["target"] == f"gap_{tgt}"
                    and finite(c["rho"])]
            rows.sort(key=lambda c: -abs(c["rho"]))
            for c in rows[:8]:
                md.append(f"| {scope} | {tgt} | {c['label']} | {fmt(c['rho'], 2)} | [{fmt(c['lo'], 2)}, "
                          f"{fmt(c['hi'], 2)}] | {c['n']} |")
    md += ["", "## 6. What separates wins from losses (descriptive; selection on the same tasks)", "",
           "Single-threshold rules ranked by leave-one-out accuracy (top 5 per scope x opponent; all in stumps.csv), "
           "against the leave-one-out majority baseline; and a depth-2 tree on all variables (trees.csv).", "",
           "| scope | vs | rule | wins+losses | losses | train acc | LOO acc | LOO majority |",
           "|---|---|---|---|---|---|---|---|"]
    for scope in ("classification", "regression", "all"):
        for tgt in TARGETS:
            rows = [s for s in stumps if s["scope"] == scope and s["target"] == tgt and s["rule"]]
            for s in rows[:5]:
                md.append(f"| {scope} | {tgt} | {s['rule']} | {s['n']} | {s['losses']} | {fmt(s['train_acc'], 2)} | "
                          f"{fmt(s['loo_acc'], 2)} | {fmt(s['loo_majority_acc'], 2)} |")
    for tr in trees:
        if tr["scope"] == "all":
            continue
        md += ["", f"Depth-2 tree, {tr['scope']} vs {tr['target']} (n {tr['n']}, losses {tr['losses']}, LOO accuracy "
               f"{fmt(tr['loo_acc'], 2)} vs majority {fmt(tr['loo_majority_acc'], 2)}):", "", "```",
               tr["rules"].rstrip(), "```"]
    md += ["", "## 7. Declared hypotheses (thresholds fixed before reading this tool's outputs, after the main table "
           "was public; our choice)", "",
           "Verdict: 'consistent' = medians differ in the expected direction and the Holm-adjusted Mann-Whitney p "
           "(family = all hypotheses below) < 0.05; 'direction only' = the direction agrees, Holm p >= 0.05; neither "
           "establishes a cause. Tasks whose predicate is unknown (e.g. categorical cardinality on array loaders) are "
           "left out.", "",
           "| hypothesis | scope | outcome | in / out / unknown | median in | median out | W/T/L in | p | p Holm | verdict "
           "| tasks in |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in hyp:
        md.append(f"| {h['hypothesis']}: {h['statement']} | {h['scope']} | {h['outcome']} ({h['expected']}) | "
                  f"{h['n_in']} / {h['n_out']} / {h['n_unknown']} | {fmt(h['median_in'], 3)} | {fmt(h['median_out'], 3)}"
                  f" | {h['wtl_in']} | {fmt(h['p_mannwhitney'], 3)} | {fmt(h['p_holm'], 3)} | {h['verdict']} | "
                  f"{h['tasks_in'].replace(';', ', ')} |")
    md += ["", "## 8. Per-task cards", "",
           "Card rule (declared, our choice): the facts named are the variables on which the task is most extreme in "
           "the direction that, across the tasks of its type, goes with losing to CatBoost (for a loss) or winning "
           "(for a win), weighted by |rho|; one per cause family first. The rho is estimated on the same tasks, so the "
           "selection is descriptive, not a test.", ""]
    card_by = {c["task"]: c for c in cds}
    for r in task_rows:
        md += card_md(r, card_by[r["task"]])
    md += ["## 9. Tasks grouped by diagnosed cause (interpretation)", ""]
    groups = defaultdict(list)
    for r in task_rows:
        groups[card_by[r["task"]]["cause"]].append(r)
    for fam in list(FAMILY_TEXT) + ["unexplained"]:
        if fam not in groups:
            continue
        name = FAMILY_TEXT[fam][0] if fam in FAMILY_TEXT else "not explained by the measured facts"
        md.append(f"- **{name}** ({len(groups[fam])}): " + ", ".join(
            f"{r['task']} (vs CatBoost {r.get('res_catboost', '-')}, rank {fmt(r.get('rank_ac_rf'), 1)})"
            for r in groups[fam]))
    if any(f in groups for f in FAMILY_TEXT):
        md += ["", "Experiments that would confirm each group: " + "; ".join(
            f"{FAMILY_TEXT[f][0]}: {FAMILY_TEXT[f][2]}" for f in FAMILY_TEXT if f in groups) + "."]
    return md


# ============================================================================ jobs


def job_estimates(tasks, threads: int = 4) -> dict:
    """Seconds per task of the unit job (3 seeds), from the shapes of tools/t1_small_checks.SHAPES (n_train, d,
    n_test; d = dims after preprocessing). Per seed: data load (make_splits) 15 s + raw table 10 s + one unit load
    3 s (the upper sides of tools/t1_small_checks) + profiling forest (300 trees, about 2e-8 s per n log2 n x m
    split evaluations, m = sqrt(d) classification / d regression, over ``threads``) + three all-case passes (train
    LOO n^2 D', validation, test n_test n D' at ~3e8 elements / s on one thread; D' = 16 with the MLP embedding) +
    1-NN and PCA (n^2 d at 1e9 / s). Upper side, no extra margin; not calibrated on r760 (accel-derived estimates ran
    3-10x high there; the profile alone took 1-3.5 s per legacy (task, seed) on accel)."""
    sc = _sc()
    from tools import t1_insert_clean as itc
    out = {}
    for t in tasks:
        n, d, nt = sc.SHAPES[t]
        dd = 16 if itc.task_config(t)["params"]["representation"] == "mlp" else d
        nv = max(1, n // 3)
        m = math.sqrt(d) if task_type_of(t) == "classification" else d
        rf = RF_TREES * 2e-8 * n * math.log2(max(n, 2)) * m / max(1, threads)
        retrieval = (n * n + nv * n + nt * n) * dd / 3e8
        knn = n * n * d / 1e9
        out[t] = 3 * (15 + 10 + 3 + rf + retrieval + knn)
    return out


def cmd_jobs(a) -> int:
    sc = _sc()
    tasks = sc.task_registry()
    est = job_estimates(tasks, a.threads)
    parts = [[] for _ in range(a.parts)]
    load = [0.0] * a.parts
    for t in sorted(tasks, key=lambda t: -est[t]):  # longest first onto the lightest part
        i = int(np.argmin(load))
        parts[i].append(t)
        load[i] += est[t]
    jobs = []
    for i, tl in enumerate(parts):
        jobs.append({"name": f"pertask_unit_{i}", "cwd": a.cwd,
                     "argv": [a.python, "tools/t1_per_task_analysis.py", "unit", "--threads", str(a.threads),
                              "--tasks", *tl],
                     "log": f"{a.logs}/per_task_analysis_20261208/unit_{i}.log",
                     "est_seconds": int(math.ceil(load[i] / 10) * 10), "mem_gb": 3.0})
    # The supervisor's schema has no dependency key: the report job goes to its own file, to be submitted only after
    # every unit job has exited 0 (submitted early it stops loudly with 'unit lines missing', exit 2).
    report_job = {"name": "pertask_report", "cwd": a.cwd,
                  "argv": [a.python, "tools/t1_per_task_analysis.py", "report"],
                  "log": f"{a.logs}/per_task_analysis_20261208/report.log", "est_seconds": 1800, "mem_gb": 4.0}
    report_out = Path(a.report_out) if a.report_out else Path(a.out).with_name(Path(a.out).stem + "_report.jsonl")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for j in jobs:
            fh.write(json.dumps(j) + "\n")
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report_job) + "\n")
    total = (sum(j["est_seconds"] * a.threads for j in jobs) + report_job["est_seconds"]) / 3600
    print(f"{len(jobs)} unit jobs -> {a.out}; report job -> {report_out} (submit after the unit jobs); {total:.2f} CPU h "
          f"estimated (upper side, {a.threads} threads per unit job counted for its whole wall time); peak "
          f"{max(j['mem_gb'] for j in jobs + [report_job])} GB per job", file=sys.stderr)
    return 0


# ============================================================================ CLI


def main(argv=None) -> int:
    sc = _sc()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--runs", default=None, help="run root (default $NNKNN_RUNS / NN-KNN/runs)")
        p.add_argument("--out", default=str(OUT))
        p.add_argument("--tasks", nargs="+", default=None)
        p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
        p.add_argument("--allow-missing", action="store_true", help="exit 0 even when items are not ok")

    p = sub.add_parser("unit", help="profile + core diagnostics per (task, seed)")
    common(p)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("report", help="outcomes, cross-task analysis, cards")
    common(p)
    p.add_argument("--units", default=str(MAIN_UNITS))
    p.add_argument("--cbcdh-study", default=CBCDH_STUDY)
    p.add_argument("--fix-study", default=FIX_STUDY)
    p = sub.add_parser("jobs", help="supervisor job list")
    p.add_argument("--out", required=True)
    p.add_argument("--report-out", default=None, help="report job file (default <out stem>_report.jsonl)")
    p.add_argument("--parts", type=int, default=3)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--cwd", default="/mnt/largedata/NN-KNN/neural-cbr")
    p.add_argument("--python", default="/mnt/largedata/NN-KNN/.venv/bin/python")
    p.add_argument("--logs", default="/mnt/largedata/NN-KNN/logs")
    a = ap.parse_args(argv)
    if a.cmd != "jobs":
        a.tasks = resolve_tasks(a.tasks) if a.tasks else sc.task_registry()  # every name checked before any read
        if a.cmd == "report" and set(a.seeds) != set(SEEDS) and not a.allow_missing:
            raise SystemExit("report: the analysis is defined on seeds 50 51 52")
    fn = {"unit": cmd_unit, "report": report, "jobs": cmd_jobs}[a.cmd]
    try:
        return fn(a)
    except sc.Missing as exc:
        print(f"MISSING: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
