"""R0: mislabel detection by the revise flaggers and data-valuation detectors on recorded cores (no training).

    python tools/t1_revise_detect.py synthetic [--studies handoff_allcaseplan_r760 plan_full_r760] [--seeds 30 31 32]
                                               [--workers 2] [--out results/t1/revise_detect_20261130/synthetic]

Exploratory, our choice, not a PI decision (configs/t1/revise_detect_20261130/DECLARATION.md).

Reads only run units under the run root (``$NNKNN_RUNS``): the trained cores
``t1/<study>/revision_stress__classification/<set>/_core/s<seed>`` (named state ``objects``) of the 7 synthetic
revision-stress sets, and the recorded condition units ``<method>_b<b>/s<seed>`` for the cross-check. The data split
is rebuilt with ``make_splits`` from the core unit's own recorded config (its ``config`` record), which also gives
the revise methods and budgets; the model's labels must equal ``y_train`` (the corrupted labels).

Every training case gets a suspicion score (higher = flagged earlier); the order used for precision@b is
``np.lexsort((case_ids, key))`` with key = -suspicion, as ``model.t1.revise.flag_ranking``:

* ``bias_only`` / ``provenance_only`` / ``random``: exactly ``flag_ranking`` after the audit of ``run_revise`` (the
  random order is drawn with the run's own ``default_rng(seed)`` in the config's method order; its AUROC uses the
  rank as the score);
* ``self_confidence``: -p(given label) of the core's train-LOO retrieval prediction (own case excluded);
* ``knn_shapley``: -KNN-Shapley value (Jia et al. 2019) on the learned scores, K = the core's top_k, train-LOO;
* ``loo_value``: -(L(S without c) - L(S)), nll of the retrieval prediction over the train-LOO queries;
* ``knn_shapley_val`` / ``loo_value_val``: the same two with the clean validation split as the reference queries
  (Jia et al. use a clean validation set; recorded beside the train-LOO versions, our choice);
* ``knn_shapley_raw``: -KNN-Shapley on raw Euclidean distances in the model input space, K = 5, train-LOO;
* ``oracle``: the truth (sanity row).

Metrics per unit: AUROC, AP (sklearn), precision at b = 10, 30 and |corrupted|, recall at 30. Cross-check: the
precision at every recorded budget of provenance_only, bias_only, random and oracle must equal the recorded condition
unit's ``precision_at_budget``; a mismatch fails the run (exit 1). Output: ``units.csv`` (with the core's
``objects`` sha256) and ``tables.md``. The pooled table leaves out a set whose cores are byte-identical to an earlier
set's at every seed (``synthetic_shift`` = ``synthetic_reference``: the shift only moves test rows, which R0 never
reads) and names it; the header lists the sets pooled.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
os.environ.setdefault("NNKNN_DEVICE", "cpu")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per job, numpy BLAS too
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

STUDIES = ("handoff_allcaseplan_r760", "plan_full_r760")
ARM = {"handoff_allcaseplan_r760": "all-case", "plan_full_r760": "masked"}
EXPERIMENT = "revision_stress__classification"
SETS = ("synthetic_reference", "synthetic_overlap", "synthetic_noise", "synthetic_redundant",
        "synthetic_uncovered_rare", "synthetic_shift", "synthetic_combined")
SEEDS = (30, 31, 32)
OUT = REPO / "results" / "t1" / "revise_detect_20261130" / "synthetic"
DETECTORS = ("bias_only", "provenance_only", "self_confidence", "knn_shapley", "knn_shapley_val", "loo_value",
             "loo_value_val", "knn_shapley_raw", "random", "oracle")
RECORDED = ("provenance_only", "bias_only", "random", "oracle")
RAW_K = 5


# --------------------------------------------------------------------------- detectors (pure numpy)


def order_of(suspicion, case_ids):
    """Most suspicious first; ties by case id (``flag_ranking``'s ``np.lexsort((tie, key))`` with key = -suspicion)."""
    return np.lexsort((np.asarray(case_ids), -np.asarray(suspicion, dtype=float)))


def detection_metrics(truth, suspicion, order, budgets=(10, 30)):
    from sklearn.metrics import average_precision_score, roc_auc_score
    truth = np.asarray(truth, dtype=bool)
    nb = int(truth.sum())
    out = {"auroc": float(roc_auc_score(truth, suspicion)), "ap": float(average_precision_score(truth, suspicion))}
    for b in budgets:
        out[f"p_at_{b}"] = float(truth[order[:b]].mean()) if b else 0.0
    out["p_at_nbad"] = float(truth[order[:nb]].mean()) if nb else float("nan")
    out["recall_at_30"] = float(truth[order[:30]].sum() / max(nb, 1))
    return out


def self_confidence(engine):
    P = engine.predict(np.ones(engine.n, dtype=bool))
    return P[np.arange(engine.nq), engine.y]


def raw_engine(X, y, k=RAW_K):
    """Train-LOO engine over raw Euclidean distances (score -d; own case excluded) with a pre-top-k of ``k``."""
    from model.t1.baselines import ActivationEngine
    from model.t1.faithfulness import euclidean_distances
    D = euclidean_distances(X, X)
    np.fill_diagonal(D, np.inf)
    return ActivationEngine.from_arrays(-D, y, y, top_k=k, num_classes=int(np.max(y)) + 1)


def valuation_scores(train_engine, val_engine, X_train, y_train):
    """{detector: suspicion} of the data-valuation detectors (higher = more suspicious)."""
    from model.t1.baselines import knn_shapley
    full = np.ones(train_engine.n, dtype=bool)
    return {
        "self_confidence": -self_confidence(train_engine),
        "knn_shapley": -knn_shapley(train_engine),
        "knn_shapley_val": -knn_shapley(val_engine),
        "loo_value": -train_engine.removal_values(full, "nll")[0],
        "loo_value_val": -val_engine.removal_values(full, "nll")[0],
        "knn_shapley_raw": -knn_shapley(raw_engine(X_train, y_train)),
    }


# --------------------------------------------------------------------------- one recorded core


def one_unit(job):
    import torch
    from model.common.tracking import load_run
    from model.t1 import records
    from model.t1.baselines import ActivationEngine
    from model.t1.data import make_splits
    from model.t1.provenance import CaseStatisticsStore, active_cohorts, score_cases
    from model.t1.revise import flag_ranking
    import t1_run
    torch.set_num_threads(1)
    root, study, sset, seed = job
    t0 = time.time()
    base = Path(root) / "t1" / study / EXPERIMENT / sset
    core_unit = load_run(base / "_core" / f"s{seed}", arrays=False)
    cfg = records.unordered(core_unit.config)["config"]
    ds, sp = cfg["datasets"][0], cfg["splits"]
    data = make_splits(ds["name"], ds["task_type"], seed, test_frac=sp["test_frac"], val_frac=sp["val_frac"],
                       maint_frac=sp.get("maint_frac", 0.0), reg_cohort_bins=sp.get("reg_cohort_bins", 5),
                       max_train=ds.get("max_train", sp.get("max_train")), synthetic=ds.get("synthetic"),
                       **{k: sp[k] for k in ("split_mode", "shift_quantile") if k in sp})
    truth = np.asarray(data.case_truth["corrupted"]).astype(bool)
    model = records.unpack(core_unit.load_state("objects"))["model"]
    core_sha = core_unit._single["state/objects"]["file"]["sha256"]  # identical cores = the same detection data
    model.eval()
    n = model.case_count()
    if n != len(data.y_train) or not np.array_equal(model.labels[:n].argmax(1).cpu().numpy(), data.y_train.cpu().numpy()):
        raise AssertionError(f"{study} {sset} s{seed}: core labels differ from the rebuilt y_train")
    # the audit and scores of Runner.run_revise
    store = CaseStatisticsStore()
    t1_run.audit(model, data, cfg, store, 0)
    ids = model.active_case_ids().cpu().numpy()
    scores = score_cases(ids, active_cohorts(model), model.biases[:n].detach().cpu().numpy(), store,
                         t1_run.score_cfg_for(cfg))
    rv = cfg["revise"]
    rng = np.random.default_rng(seed)
    orders = {}
    for method in rv["methods"]:  # same rng stream as flagging_ablation
        orders[method] = flag_ranking(method, scores, rng, truth)
    susp = {"bias_only": -np.asarray(scores.B, dtype=float),
            "provenance_only": -np.where(scores.evidenced, scores.Q, 0.5).astype(float),
            "oracle": truth.astype(float)}
    for m in ("random",):
        if m in orders:
            rank = np.empty(n)
            rank[orders[m]] = np.arange(n)
            susp[m] = -rank
    train_eng = ActivationEngine(model, data.X_train, data.y_train, query_case_ids=torch.arange(n))
    val_eng = ActivationEngine(model, data.X_val, data.y_val)
    susp.update(valuation_scores(train_eng, val_eng, data.X_train.cpu().numpy().reshape(n, -1),
                                 data.y_train.cpu().numpy().astype(int)))
    for k, v in susp.items():
        if k not in orders:
            orders[k] = order_of(v, ids)
    # cross-check against the recorded condition units
    checks, mismatch = [], []
    for method in RECORDED:
        if method not in rv["methods"]:
            continue
        for b in rv["budgets"]:
            row = records.record(load_run(base / f"{method}_b{b}" / f"s{seed}", arrays=False), "row")
            mine = float(truth[orders[method][:b]].mean()) if b else 0.0
            checks.append(f"{method}_b{b}")
            if abs(mine - float(row["precision_at_budget"])) > 1e-12:
                mismatch.append(f"{method}_b{b}: recomputed {mine} recorded {row['precision_at_budget']}")
    out = []
    for det in DETECTORS:
        if det not in susp:
            continue
        out.append({"study": study, "arm": ARM.get(study, study), "set": sset, "seed": seed, "detector": det,
                    "n_train": n, "n_corrupted": int(truth.sum()), "core_sha256": core_sha,
                    "engine_check": max(train_eng.check_max_abs_diff, val_eng.check_max_abs_diff),
                    **detection_metrics(truth, susp[det], orders[det])})
    return {"rows": out, "checks": checks, "mismatch": mismatch, "seconds": round(time.time() - t0, 1),
            "unit": f"{study}/{sset}/s{seed}"}


# --------------------------------------------------------------------------- tables


def _ms(x):
    x = np.asarray(x, dtype=float)
    return f"{x.mean():.3f} +- {x.std(ddof=1):.3f}" if len(x) > 1 else (f"{x.mean():.3f}" if len(x) else "nan")


def duplicate_sets(s):
    """{set: earlier set} for sets whose recorded core weights equal an earlier set's at every seed (same sha256 of
    the ``objects`` state). R0 reads only training and validation rows, so such sets are the same detection problem
    (synthetic_shift differs from synthetic_reference only in its test split)."""
    if "core_sha256" not in s:
        return {}
    sha = s.drop_duplicates(["set", "seed"]).set_index(["set", "seed"]).core_sha256
    present = [x for x in SETS if x in set(s.set)] + sorted(set(s.set) - set(SETS))
    dup = {}
    for i, a in enumerate(present):
        for b in present[:i]:
            if b in dup:
                continue
            sa, sb = sha.xs(a, level="set"), sha.xs(b, level="set")
            if len(sa) and set(sa.index) == set(sb.index) and all(sa[k] == sb[k] for k in sa.index):
                dup[a] = b
                break
    return dup


def write_tables(df, out: Path, checks_total, mismatches):
    md = ["# R0: mislabel detection on the recorded synthetic revision-stress cores", "",
          "Exploratory, our choice, not a PI decision. Generated by `tools/t1_revise_detect.py synthetic` from run units "
          "only; no model trained. Higher suspicion = flagged earlier. Mean +- sd over the units of the distinct sets "
          "(a set whose recorded cores are byte-identical to an earlier set's is left out of the pooled table and named; "
          "the per-set table shows every set). all-case = `handoff_allcaseplan_r760`, masked = `plan_full_r760` (pre-top-k mask), both "
          "`revision_stress__classification/_core`, seeds 30-32.", "",
          f"Cross-check against the recorded condition units: {checks_total} precision values compared, "
          f"{len(mismatches)} mismatches.", ""]
    for m in mismatches:
        md.append(f"- MISMATCH {m}")
    cols = ("auroc", "ap", "p_at_10", "p_at_30", "p_at_nbad", "recall_at_30")
    for arm in ("all-case", "masked"):
        s = df[df.arm == arm]
        if s.empty:
            continue
        dup = duplicate_sets(s)
        used = [x for x in SETS if x in set(s.set) and x not in dup] + sorted(set(s.set) - set(SETS) - set(dup))
        pooled = s[s.set.isin(used)]
        md += [f"## {arm}: {len(used)} distinct sets ({pooled.groupby(['set', 'seed']).ngroups} units)", "",
               "Sets pooled: " + ", ".join(x.removeprefix("synthetic_") for x in used) + "."
               + ("".join(f" Left out: {a.removeprefix('synthetic_')}, its recorded cores are byte-identical to "
                          f"{b.removeprefix('synthetic_')} at every seed (same `objects` sha256; R0 reads no test row)."
                          for a, b in dup.items())), "",
               "| detector | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for det in DETECTORS:
            d = pooled[pooled.detector == det]
            if not d.empty:
                md.append(f"| {det} | " + " | ".join(_ms(d[c]) for c in cols) + " |")
        md.append("")
        md += [f"## {arm}: AUROC per set (mean over seeds)", "",
               "| detector | " + " | ".join(x.removeprefix("synthetic_") for x in SETS) + " |",
               "|---" * (len(SETS) + 1) + "|"]
        for det in DETECTORS:
            d = s[s.detector == det]
            if not d.empty:
                md.append(f"| {det} | " + " | ".join(
                    f"{d[d.set == x].auroc.mean():.3f}" if (d.set == x).any() else "-" for x in SETS) + " |")
        md.append("")
    (out / "tables.md").write_text("\n".join(md) + "\n")


def cmd_synthetic(a):
    import pandas as pd
    from model.common.tracking import runs_root
    root = Path(a.root) if a.root else runs_root()
    jobs = [(str(root), st, s, sd) for st in a.studies for s in a.sets for sd in a.seeds
            if (root / "t1" / st / EXPERIMENT / s / "_core" / f"s{sd}").is_dir()]
    print(f"{len(jobs)} recorded cores under {root}", flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    rows, checks, mismatches, failed = [], 0, [], []
    pool = Pool(a.workers) if a.workers > 1 else None
    for res in (pool.imap_unordered(_guarded, jobs) if pool else map(_guarded, jobs)):
        if "error" in res:
            failed.append(f"{res['unit']}: {res['error']}")
            print("ERROR", failed[-1], flush=True)
            continue
        rows += res["rows"]
        checks += len(res["checks"])
        mismatches += [f"{res['unit']} {m}" for m in res["mismatch"]]
        print(res["unit"], f"{res['seconds']}s", "mismatch" if res["mismatch"] else "check ok", flush=True)
    df = pd.DataFrame(rows).sort_values(["arm", "set", "seed", "detector"])
    df.to_csv(a.out / "units.csv", index=False)
    write_tables(df, a.out, checks, mismatches + [f"FAILED {f}" for f in failed])
    print(f"wrote {a.out / 'units.csv'} and {a.out / 'tables.md'}: {len(df)} rows, {checks} checks, "
          f"{len(mismatches)} mismatches, {len(failed)} failed")
    if mismatches or failed:
        raise SystemExit(1)


def _guarded(job):
    try:
        return one_unit(job)
    except Exception as exc:  # noqa: BLE001
        return {"error": repr(exc)[:500], "unit": "/".join(map(str, job[1:]))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("--root", default=None, help="run root (default $NNKNN_RUNS or NN-KNN/runs)")
    s.add_argument("--studies", nargs="+", default=list(STUDIES))
    s.add_argument("--sets", nargs="+", default=list(SETS))
    s.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    cmd_synthetic(a)


if __name__ == "__main__":
    main()
