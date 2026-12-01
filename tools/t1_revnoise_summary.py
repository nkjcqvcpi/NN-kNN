"""Summary of the REVISE label-noise study revnoise_20261130 (tools/t1_revise_noise.py). Exploratory, our choices,
3 seeds (50-52), not a PI decision.

Two steps; ``dump`` reads ONLY the run root (``runs/``, ``$NNKNN_RUNS``):

    python tools/t1_revnoise_summary.py dump --studies revnoise_20261130_r760 [--workers 2]
    python tools/t1_revnoise_summary.py summarize [results/t1/revnoise_20261130/units.jsonl]

Outputs go to ``results/t1/revnoise_20261130/`` (``--out`` overrides): ``units.jsonl`` (dump: one line per unit
directory with status and, for complete condition units, the scalar ``row`` fields), ``units.csv``, ``detection.csv``,
``detection_paired.csv``, ``repair.csv``, ``repair_paired.csv``, ``completeness.csv``, ``checks.csv`` (per
(rate, task, seed): one-core consistency checks; a failing one is excluded from every table) and ``tables.md``.

What a condition unit is: the core trained on noisy training labels (rate 10% or 20%) is flagged by one method; the top
b = round(f * n_train) cases (f = 0.05 or 0.10) are (i) dropped from memory with no retraining (``M1drop``), and (ii)
inspected by a simulated reviewer who relabels the truly corrupted ones (``M1`` edit only, ``M2`` edit + 5 epochs,
``MC`` the same 5 epochs without edits). Detection metrics (AUROC, AP, precision at the noise count) depend only on the
core and the detector; every condition unit of one (rate, task, seed) carries all detectors' values (``det_*``), and
``summarize`` checks that they agree across those units.

Pairing (as tools/t1_handoff1126_revstress.py): a task enters a comparison only with all 3 seeds for both sides; per
task the 3-seed mean of the paired difference decides win/tie/loss, tie = |mean diff| <= 0.005; +- is the sd over
seeds of the per-seed mean over tasks. Zebra (tiny, the all-case F core collapses on 2 of 3 seeds in p1) is kept and
footnoted.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO / "results" / "t1" / "revnoise_20261130"
EXPERIMENTS = {"revnoise_n10": 0.1, "revnoise_n20": 0.2}
SEEDS = ("s50", "s51", "s52")
DETECTORS = ("provenance_only", "bias_only", "random", "oracle", "self_confidence", "knn_shapley", "knn_shapley_raw",
             "loo_value", "knn_shapley_valref", "knn_shapley_raw_valref", "loo_value_valref")
DET_METRICS = ("auroc", "ap", "pnc")
DET_REFERENCES = ("bias_only", "knn_shapley_raw", "random")
REPAIR_METRICS = {  # metric -> lower is better
    "precision_at_budget": False, "test_M1drop_accuracy": False, "test_M1_accuracy_pre": False,
    "test_M2_accuracy_pre": False, "gain_M1drop_M0": False, "gain_M1_M0": False, "gain_M2_M0": False,
    "gain_M2_MC": False, "M2_minus_MC_loss": True}
REPAIR_REFERENCES = ("random", "oracle", "bias_only")
TIE = 0.005
SPREAD_TOL = 1e-9  # M0, MC and det_* must agree across the conditions of one (rate, task, seed): one core
ENGINE_TOL = 1e-6  # |engine full-memory test accuracy - M0 test accuracy|
FOOTNOTE = ("Zebra: the all-case F core collapsed on 2 of 3 seeds in pack p1; its rows are kept, read them with care. "
            "All numbers exploratory (our choices, not PI decisions), seeds 50-52.")


def _md(df, floatfmt=".4f") -> str:
    def f(v):
        return format(v, floatfmt) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _read_unit(u: str) -> dict:
    sys.path.insert(0, str(REPO))
    from model.common.tracking import TrackingError, load_run, run_status
    from model.t1.records import unordered
    if Path(u).parent.name.startswith("_"):  # stage units (_core, _revise) carry no row: status only
        return {"status": run_status(u).status}
    try:  # load_run verifies the unit and raises unless it is complete
        data = load_run(u, arrays=False)
    except TrackingError:
        return {"status": run_status(u).status}
    out = {"status": "complete"}
    try:
        row = unordered(data.record("row"))
        out["row"] = {k: v for k, v in row.items() if isinstance(v, (int, float, str, bool)) or v is None}
    except KeyError:
        pass
    return out


def dump(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, str(REPO))
    from model.common.tracking import runs_root
    root = runs_root() / "t1"
    todo = []
    for study in args.studies:
        for exp in EXPERIMENTS:
            ed = root / study / exp
            if not ed.is_dir():
                print(f"[warning] {ed} missing", file=sys.stderr)
                continue
            for dd in sorted(p for p in ed.iterdir() if p.is_dir()):
                for rd in sorted(p for p in dd.iterdir() if p.is_dir()):
                    for u in sorted(p for p in rd.iterdir() if p.is_dir() and p.name in SEEDS):
                        todo.append(({"study": study, "experiment": exp, "rate": EXPERIMENTS[exp], "task": dd.name,
                                      "run": rd.name, "seed": u.name}, str(u)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as fh, ProcessPoolExecutor(args.workers) as ex:
        for rec, res in zip((t[0] for t in todo), ex.map(_read_unit, [t[1] for t in todo], chunksize=4)):
            fh.write(json.dumps({**rec, **res}) + "\n")
    print(len(todo), "units ->", out, file=sys.stderr)


def _paired(a, b, metric, lower, nseeds=3):
    """a, b: frames with task, seed, metric. (summary dict, per-task frame) or (None, None)."""
    m = a.merge(b, on=["task", "seed"], suffixes=("", "_ref"))
    m = m.dropna(subset=[metric, metric + "_ref"])
    good = m.groupby("task").seed.nunique()
    tasks = sorted(good[good == nseeds].index)
    dropped = sorted((set(a.task) | set(b.task)) - set(tasks))
    m = m[m.task.isin(tasks)].copy()
    if not tasks:
        return None, None
    m["d"] = m[metric] - m[metric + "_ref"]
    pt = m.groupby("task").agg(mean_diff=("d", "mean"), std_diff=("d", "std"), arm_mean=(metric, "mean"),
                               ref_mean=(metric + "_ref", "mean"))
    w = int(((pt.mean_diff < -TIE) if lower else (pt.mean_diff > TIE)).sum())
    l_ = int(((pt.mean_diff > TIE) if lower else (pt.mean_diff < -TIE)).sum())
    s = {"n_tasks": len(tasks), "seeds": nseeds,
         "arm_mean": m[metric].mean(), "arm_std_over_seeds": m.groupby("seed")[metric].mean().std(ddof=1),
         "ref_mean": m[metric + "_ref"].mean(), "ref_std_over_seeds": m.groupby("seed")[metric + "_ref"].mean().std(ddof=1),
         "mean_diff": m.d.mean(), "std_diff_over_seeds": m.groupby("seed").d.mean().std(ddof=1),
         "wins": w, "ties": len(pt) - w - l_, "losses": l_, "dropped_tasks": ";".join(dropped)}
    return s, pt.reset_index()


def _pm(mean, sd):
    return f"{mean:.3f} ± {sd:.3f}" if sd == sd else f"{mean:.3f}"


def summarize(args: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd

    dump_path = Path(args.dump)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in open(dump_path) if line.strip()]
    if not rows:
        raise SystemExit(f"{dump_path} has no units")
    units = pd.DataFrame(rows)
    units["kind"] = units.run.where(units.run.str.startswith("_"), "condition")
    comp = units.groupby(["study", "experiment", "kind", "status"]).size().unstack(fill_value=0).reset_index()
    comp.to_csv(out / "completeness.csv", index=False)
    md = ["# revnoise_20261130 tables (generated by tools/t1_revnoise_summary.py; numbers only)", "", FOOTNOTE, "",
          f"Source: `{dump_path}` (dump of the run root). Tie = |3-seed mean paired difference| <= {TIE}.", "",
          "## Unit completeness", "", _md(comp), ""]

    recs = []
    for r in rows:
        if r.get("status") != "complete" or "row" not in r:
            continue
        x = r["row"]
        rec = {"study": r["study"], "rate": r["rate"], "task": r["task"], "seed": r["seed"], "method": x["method"],
               "frac": float(x["review_budget_frac"]), "b": x["review_budget"], "condition": r["run"]}
        for k in ("n_train", "n_noisy", "precision_at_budget", "recall_at_budget", "corrections", "detect_auroc",
                  "detect_ap", "precision_at_noisecount", "test_M0_accuracy_pre", "test_M1_accuracy_pre",
                  "test_M1drop_accuracy", "test_M1drop_loss", "test_M2_accuracy_pre", "test_MC_accuracy_pre",
                  "test_M0_loss_pre", "test_M2_loss_pre", "test_MC_loss_pre", "M2_minus_MC_loss",
                  "test_engine_full_accuracy"):
            rec[k] = x.get(k)
        for d in DETECTORS:
            for mt in DET_METRICS:
                rec[f"det_{d}_{mt}"] = x.get(f"det_{d}_{mt}")
        recs.append(rec)
    if not recs:
        (out / "tables.md").write_text("\n".join(md) + "\nNo complete condition unit.\n")
        return
    df = pd.DataFrame(recs)
    for a, b_, name in (("test_M1drop_accuracy", "test_M0_accuracy_pre", "gain_M1drop_M0"),
                        ("test_M1_accuracy_pre", "test_M0_accuracy_pre", "gain_M1_M0"),
                        ("test_M2_accuracy_pre", "test_M0_accuracy_pre", "gain_M2_M0"),
                        ("test_M2_accuracy_pre", "test_MC_accuracy_pre", "gain_M2_MC")):
        df[name] = df[a].astype(float) - df[b_].astype(float)
    df.to_csv(out / "units.csv", index=False)

    # sanity: M0, MC, engine and detection values are one core's, equal across the conditions of a (rate, task, seed).
    # A (study, rate, task, seed) that fails is marked invalid, listed in checks.csv / tables.md and left out of every
    # table (its task then lacks a seed and drops out of the paired comparisons).
    det_cols = [c for c in df.columns if c.startswith("det_")]
    gkeys = ["study", "rate", "task", "seed"]
    chk_cols = [c for c in ["test_M0_accuracy_pre", "test_MC_accuracy_pre", *det_cols] if df[c].notna().any()]
    g0 = df.groupby(gkeys)
    spread = (g0[chk_cols].max() - g0[chk_cols].min()).fillna(0.0)
    checks = pd.DataFrame({"max_spread": spread.max(axis=1), "worst_field": spread.idxmax(axis=1)})
    checks["engine_gap"] = (df.test_engine_full_accuracy.astype(float) - df.test_M0_accuracy_pre.astype(float)).abs() \
        .groupby([df[k] for k in gkeys]).max()
    checks["valid"] = (checks.max_spread <= SPREAD_TOL) & (checks.engine_gap.fillna(np.inf) <= ENGINE_TOL)
    checks = checks.reset_index()
    checks.to_csv(out / "checks.csv", index=False)
    bad = checks[~checks.valid]
    md += [f"Checks (tolerance: spread across the conditions of one (rate, task, seed) <= {SPREAD_TOL:g} for M0, MC and "
           f"det_*; |engine full-memory test accuracy - M0 test accuracy| <= {ENGINE_TOL:g}): largest spread "
           f"{checks.max_spread.max():.3g}, largest engine gap {checks.engine_gap.max():.3g}; "
           f"{len(bad)} of {len(checks)} (rate, task, seed) INVALID and excluded from every table below.", ""]
    if len(bad):
        md += [_md(bad[gkeys + ["max_spread", "worst_field", "engine_gap"]], ".3g"), ""]
        print(f"[warning] {len(bad)} (rate, task, seed) failed the checks; excluded (see checks.csv)", file=sys.stderr)
        df = df.merge(checks[gkeys + ["valid"]], on=gkeys)
        df = df[df.valid].drop(columns="valid")
        if df.empty:
            (out / "tables.md").write_text("\n".join(md) + "\nNo valid condition unit.\n")
            return
    grp = df.groupby(gkeys)

    # ---------------------------------------------------------------- Table 1: detection
    det_rows = []
    for (study, rate, task, seed), g in grp:
        first = g.iloc[0]
        for d in DETECTORS:
            if pd.isna(first.get(f"det_{d}_auroc")):
                continue
            det_rows.append({"study": study, "rate": rate, "task": task, "seed": seed, "detector": d,
                             "n_noisy": first.n_noisy, "n_train": first.n_train,
                             **{mt: first[f"det_{d}_{mt}"] for mt in DET_METRICS}})
    det = pd.DataFrame(det_rows)
    det.to_csv(out / "detection.csv", index=False)
    paired_rows, paired_task = [], []
    md += ["## Table 1. Label-noise detection on the trained core (no review)", "",
           "AUROC, AP and precision at the noise count (pnc), mean over tasks of the 3-seed means ± sd over seeds of the "
           "per-seed mean over tasks; W/T/L over tasks vs bias_only, knn_shapley_raw and random (AUROC). `*_valref` "
           "detectors use the clean validation labels as reference; all others use only the noisy training set "
           "(leave-one-out).", ""]
    for (study, rate), g in det.groupby(["study", "rate"]):
        table = []
        for d in DETECTORS:
            gd = g[g.detector == d]
            if gd.empty:
                continue
            per_seed = gd.groupby("seed")[list(DET_METRICS)].mean()
            line = {"detector": d, "n_tasks": gd.task.nunique()}
            for mt in DET_METRICS:
                line[mt] = _pm(gd.groupby("task")[mt].mean().mean(), per_seed[mt].std(ddof=1))
            for ref in DET_REFERENCES:
                for mt in DET_METRICS:
                    if ref == d:
                        continue
                    s, pt = _paired(gd[["task", "seed", mt]], g[g.detector == ref][["task", "seed", mt]], mt, False)
                    if s is None:
                        continue
                    key = {"study": study, "rate": rate, "detector": d, "reference": ref, "metric": mt}
                    paired_rows.append({**key, **s})
                    paired_task += [{**key, **t} for t in pt.to_dict("records")]
                    if mt == "auroc":
                        line[f"vs {ref} (AUROC W/T/L)"] = f"{s['wins']}/{s['ties']}/{s['losses']}"
            table.append(line)
        md += [f"### {study}, noise rate {rate:g}", "", _md(pd.DataFrame(table).fillna("")), ""]
    pd.DataFrame(paired_rows).to_csv(out / "detection_paired.csv", index=False)
    pd.DataFrame(paired_task).to_csv(out / "detection_paired_per_task.csv", index=False)

    # ---------------------------------------------------------------- Table 2: repair
    rep = df.groupby(["study", "rate", "frac", "method"]).agg(
        n_tasks=("task", "nunique"), n_units=("seed", "size"),
        **{k: (k, "mean") for k in REPAIR_METRICS}, test_M0_accuracy_pre=("test_M0_accuracy_pre", "mean"),
        test_MC_accuracy_pre=("test_MC_accuracy_pre", "mean")).reset_index()
    rep.to_csv(out / "repair.csv", index=False)
    rp_rows, rp_task = [], []
    for (study, rate, frac), g in df.groupby(["study", "rate", "frac"]):
        for meth in sorted(g.method.unique()):
            for ref in REPAIR_REFERENCES:
                if ref == meth:
                    continue
                for metric, lower in REPAIR_METRICS.items():
                    a_ = g[g.method == meth][["task", "seed", metric]]
                    r_ = g[g.method == ref][["task", "seed", metric]]
                    s, pt = _paired(a_, r_, metric, lower)
                    if s is None:
                        continue
                    key = {"study": study, "rate": rate, "frac": frac, "method": meth, "reference": ref,
                           "metric": metric, "lower_is_better": lower}
                    rp_rows.append({**key, **s})
                    rp_task += [{**key, **t} for t in pt.to_dict("records")]
    rp = pd.DataFrame(rp_rows)
    rp.to_csv(out / "repair_paired.csv", index=False)
    pd.DataFrame(rp_task).to_csv(out / "repair_paired_per_task.csv", index=False)
    md += ["## Table 2. Repair after flagging (budget b = f x n_train)", "",
           "precision@b; test accuracy after dropping the flagged cases (M1drop, no retraining); after the simulated "
           "reviewer's relabels (M1, no retraining; M2, + 5 epochs); M2 - MC (matched 5-epoch control); M0 = the noisy "
           "core. Mean over tasks of 3-seed means ± sd over seeds. W/T/L over tasks vs random.", ""]
    for (study, rate, frac), g in df.groupby(["study", "rate", "frac"]):
        table = []
        for meth in [m for m in DETECTORS if m in set(g.method)]:
            gm = g[g.method == meth]
            per_seed = gm.groupby("seed")[list(REPAIR_METRICS) + ["test_M0_accuracy_pre"]].mean()
            line = {"method": meth, "n_tasks": gm.task.nunique()}
            for k in ("precision_at_budget", "test_M0_accuracy_pre", "test_M1drop_accuracy", "test_M1_accuracy_pre",
                      "test_M2_accuracy_pre", "gain_M2_MC"):
                line[k.replace("test_", "").replace("_accuracy_pre", "").replace("_accuracy", "")] = _pm(
                    gm.groupby("task")[k].mean().mean(), per_seed[k].std(ddof=1))
            if not rp.empty:
                for metric, tag in (("precision_at_budget", "p@b"), ("test_M1drop_accuracy", "M1drop"),
                                    ("test_M2_accuracy_pre", "M2")):
                    hit = rp[(rp.study == study) & (rp.rate == rate) & (rp.frac == frac) & (rp.method == meth)
                             & (rp.reference == "random") & (rp.metric == metric)]
                    if len(hit):
                        h = hit.iloc[0]
                        line[f"{tag} vs random W/T/L"] = f"{h.wins}/{h.ties}/{h.losses}"
            table.append(line)
        md += [f"### {study}, noise rate {rate:g}, budget fraction {frac:g}", "", _md(pd.DataFrame(table).fillna("")), ""]
    md += ["", FOOTNOTE, ""]
    (out / "tables.md").write_text("\n".join(md))
    print("tables ->", out / "tables.md", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--studies", nargs="+", default=["revnoise_20261130_r760"])
    d.add_argument("--out", default=str(DEFAULT_OUT / "units.jsonl"))
    d.add_argument("--workers", type=int, default=2)
    s = sub.add_parser("summarize")
    s.add_argument("dump", nargs="?", default=str(DEFAULT_OUT / "units.jsonl"))
    s.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    {"dump": dump, "summarize": summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
