"""RETAIN stage tables (2026-11-30): same-K comparison of our retention rules against the established case-selection
and data-valuation methods, the metric-vs-K curve and unit completeness. Exploratory, our choices, not PI decisions.

Two steps; ``dump`` reads ONLY the run root (``runs/``, ``$NNKNN_RUNS``), ``table`` reads only that dump:

    # 1. on the host whose run root holds the units (r760: source ../env.sh first)
    python tools/t1_retain_table.py dump --out retain_units.jsonl [--workers 8]
    # 2. anywhere
    python tools/t1_retain_table.py table retain_units.jsonl --out results/t1/retain_20261130

``dump`` writes one JSON line per policy unit ``runs/t1/<study>/<experiment>/<dataset>/<policy>_K<k>/s<seed>`` of the
studies in ``STUDIES`` (status, and for complete units the numeric ``final/`` scalars, verified by
``model.common.tracking.load_run``), plus one ``missing_study`` line per absent study. The line format is the one of
``tools/t1_handoff1126_p2.py dump``, so a p2 dump of the same studies can be tabulated too.

``table`` writes to ``--out``:
  same_K.csv/.md      policy x K: mean and sd over seeds (sd of the per-seed means over tasks) on the largest task set
                      on which every listed policy has all seeds at every main K; the task list is printed;
  direct_wtl.csv/.md  OURS vs EXT at the same K: d = ours - ext (accuracy; -RMSE for regression, so d > 0 means ours
                      is better), mean over tasks of the per-task seed mean, sd over seeds, W/T/L per task, n_tasks;
  curve.csv, curve_<task_type>.png  metric vs K for every policy and K present, W/T/L vs random and vs bias_current
                      per K, the full-memory core as a horizontal line;
  completeness.csv    policy x K x task: number of complete exact-capacity units among the seeds;
  fullmem_check.csv   per (task, seed): distinct full-memory metrics and losses across studies (pairing needs them
                      equal; ``conflict`` marks keys with more than one).
Every table is written twice: metric after the protocol's finetune (``test_accuracy_pre`` / ``test_rmse_pre``) and
without it (``test_nofinetune_*``, the closest to EnergyCompress as published).

Choices (ours, exploratory, not PI decisions):
- seeds s30-s32 (all recorded retention units; plan_full also holds s33/s34 on some regression tasks, dropped);
- a unit counts only when complete with exact capacity (``sel_K == n_cases``);
- a pair (same task, seed, K) counts only with equal ``n_before`` and identical ``fullmem_metric_pre`` and
  ``fullmem_loss_pre`` (same core; the loss separates cores whose test accuracy ties on small test sets; a dump without
  the loss on both sides is accepted on the metric alone);
  a task enters a cell only with all seeds paired; dropped tasks are listed;
- tie = |d| <= 0.005 on the per-task seed mean (``--tie``);
- ``ecpaper_retention__*`` units (energy_compress at the published margin 0.1) are the policy
  ``energy_compress_paper``;
- the curve is written on two task sets (column ``taskset``): ``own`` averages each (policy, K) over its own complete
  tasks (n_tasks is reported; K 0.05 is missing on 5 small tasks by design), ``common`` averages each policy over the
  tasks complete at every K > 0.05 that policy has, so its points share one task set; the plot draws the ``common``
  line and marks the ``own`` K 0.05 point with an open marker; the full-memory line averages the fullmem metric over
  the tasks of the curve.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# study -> experiment-name prefixes read from it (None = every experiment)
STUDIES = {
    "plan_full_r760": ("retention__",),
    "handoff_newpol_r760": ("newpol_retention__",),
    "handoff_kcurve_r760": ("kcurve__", "kcurve_noK005__"),
    "retain_transfer_r760": None,
    "retain_ecpaper_r760": None,
    "retain_kcurve_newpol_r760": None,
}
SEEDS = ("s30", "s31", "s32")
MAIN_KS = ("0.2", "0.5", "0.75")
CURVE_KS = ("0.05", "0.1", "0.2", "0.33", "0.5", "0.75", "0.9")
OURS = ("bias_current", "bias_normalized", "provenance_only")
EXT = ("energy_compress", "energy_compress_paper", "rc_cnn", "knn_shapley", "loo_value", "crr", "bbnr", "enn",
       "kcenter", "random", "stratified", "coverage_reachability")
SAME_K = OURS + EXT  # rows of the same-K table (full memory is added from the fullmem_* scalars)
OPTIONAL = ("energy_compress_paper",)  # optional arms: reported where complete, never shrink the common task set
TIE = 0.005
TASK_TYPES = ("classification", "regression")
RUN_RE = re.compile(r"^(?P<policy>[a-z_]+)_K(?P<K>[0-9.]+)$")
METRICS = {"m": ("test_accuracy_pre", "test_rmse_pre"),
           "m_nofinetune": ("test_nofinetune_accuracy_pre", "test_nofinetune_rmse_pre"),
           "m_fullmem": ("fullmem_accuracy_pre", "fullmem_rmse_pre")}
METRIC_LABEL = {"m": "after finetune", "m_nofinetune": "without finetune"}


# --------------------------------------------------------------------------- dump (reads only runs/)


def _read_unit(u: str) -> dict:
    from model.common.tracking import TrackingError, load_run, run_status
    try:  # load_run runs the full verification scan and raises unless the unit is complete
        fin = load_run(u, arrays=False).final()
        return {"status": "complete",
                "final": {k: v for k, v in fin.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}}
    except TrackingError:
        return {"status": run_status(u).status}


def unit_list(root: Path, studies=STUDIES) -> tuple[list, list]:
    """(records, missing): one record per policy unit directory ``<study>/<exp>/<dataset>/<policy>_K<k>/s<seed>``."""
    todo, missing = [], []
    for study in studies:
        sd = root / study
        if not sd.is_dir():
            missing.append({"study": study, "status": "missing_study"})
            continue
        for ed in sorted(p for p in sd.iterdir() if p.is_dir()):
            if not in_scope(study, ed.name, studies):
                continue
            for dd in sorted(p for p in ed.iterdir() if p.is_dir()):
                for rd in sorted(p for p in dd.iterdir() if p.is_dir() and RUN_RE.match(p.name)):
                    for u in sorted(p for p in rd.iterdir() if p.is_dir() and re.fullmatch(r"s\d+", p.name)):
                        todo.append(({"study": study, "experiment": ed.name, "dataset": dd.name, "run": rd.name,
                                      "seed": u.name}, str(u)))
    return todo, missing


def dump(args: argparse.Namespace) -> None:
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, str(REPO))
    from model.common.tracking import runs_root
    todo, missing = unit_list(runs_root() / "t1")
    if args.seeds:
        todo = [t for t in todo if t[0]["seed"] in args.seeds]
    with open(args.out, "w") as fh, ProcessPoolExecutor(args.workers) as ex:
        for m in missing:
            fh.write(json.dumps(m) + "\n")
        for n, (rec, res) in enumerate(zip((t[0] for t in todo), ex.map(_read_unit, [t[1] for t in todo], chunksize=8)), 1):
            fh.write(json.dumps({**rec, **res}) + "\n")
            if n % 200 == 0:
                print(n, "/", len(todo), "units", file=sys.stderr, flush=True)
    print(len(todo), "units ->", args.out, "; missing studies:", [m["study"] for m in missing], file=sys.stderr)


# --------------------------------------------------------------------------- table (reads only the dump)


def _md(df, floatfmt=".4f") -> str:
    def f(v):
        return format(v, floatfmt) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def in_scope(study: str, experiment: str, studies=STUDIES) -> bool:
    if study not in studies:
        return False
    return studies[study] is None or experiment.startswith(studies[study])


def load_units(path, seeds=SEEDS, exclude_tasks=()):
    """Policy units of the dump as a frame: task_type, task (``cla:<dataset>``), policy, K, seed, study, the metrics
    m / m_nofinetune / m_fullmem, n_before, sel_K, n_cases, fullmem_metric_pre, ok (complete, exact capacity)."""
    import numpy as np
    import pandas as pd
    recs, missing = [], []
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        if "run" not in r:
            missing.append(r)
            continue
        m = RUN_RE.match(r["run"])
        if not m or r["seed"] not in seeds or not in_scope(r["study"], r["experiment"]):
            continue  # a p2 dump also holds handoff_latency_r760 (copies of plan_full metrics): out of scope here
        tt = r["experiment"].rsplit("__", 1)[-1]
        if tt not in TASK_TYPES:
            continue
        policy = m["policy"]
        if r["experiment"].startswith("ecpaper_retention"):
            policy = "energy_compress_paper" if policy == "energy_compress" else policy + "_paper"
        f = r.get("final") or {}
        rec = {"study": r["study"], "experiment": r["experiment"], "task_type": tt, "task": f"{tt[:3]}:{r['dataset']}",
               "policy": policy, "K": m["K"], "seed": r["seed"], "status": r.get("status")}
        reg = tt == "regression"
        for name, (cla_key, reg_key) in METRICS.items():
            rec[name] = f.get(reg_key if reg else cla_key, np.nan)
        for k in ("n_before", "n_cases", "sel_K", "fullmem_metric_pre", "fullmem_loss_pre"):
            rec[k] = f.get(k, np.nan)
        recs.append(rec)
    df = pd.DataFrame(recs, columns=["study", "experiment", "task_type", "task", "policy", "K", "seed", "status", "m",
                                     "m_nofinetune", "m_fullmem", "n_before", "n_cases", "sel_K", "fullmem_metric_pre",
                                     "fullmem_loss_pre"])
    df = df[~df.task.isin(exclude_tasks)].copy()
    df["ok"] = (df.status == "complete") & (df.sel_K == df.n_cases) & np.isfinite(df.m.astype(float))
    return df, missing


def dedupe(df):
    """One unit per (task, policy, K, seed): the first study in STUDIES order wins; the duplicates are returned."""
    order = {s: i for i, s in enumerate(STUDIES)}
    d = df.assign(_o=df.study.map(order).fillna(len(order))).sort_values(["_o", "study", "experiment"])
    dup = d.duplicated(["task", "policy", "K", "seed"], keep="first")
    return d[~dup].drop(columns="_o"), d[dup].drop(columns="_o")


def paired(df, a: str, b: str, K: str, task_type: str, metric: str, n_seeds: int):
    """Per-unit pairs of policy ``a`` against ``b`` at K, with d signed so that d > 0 means ``a`` is better.
    Returns (pairs on tasks with all seeds paired, sorted list of dropped tasks)."""
    import numpy as np
    sub = df[(df.task_type == task_type) & (df.K == K) & df.ok]
    pa, pb = sub[sub.policy == a], sub[sub.policy == b]
    pairs = pa.merge(pb, on=["task", "seed"], suffixes=("", "_ref"), validate="one_to_one")
    la, lb = pairs.fullmem_loss_pre.astype(float), pairs.fullmem_loss_pre_ref.astype(float)
    same_loss = (la == lb) | (la.isna() & lb.isna())  # both missing: an older dump, judged on the metric alone
    valid = ((pairs.n_before == pairs.n_before_ref) & (pairs.fullmem_metric_pre == pairs.fullmem_metric_pre_ref)
             & same_loss
             & np.isfinite(pairs[metric].astype(float)) & np.isfinite(pairs[metric + "_ref"].astype(float)))
    pairs = pairs[valid]
    good = pairs.groupby("task").seed.nunique()
    tasks = set(good[good == n_seeds].index)
    dropped = sorted((set(pa.task) | set(pb.task)) - tasks)
    pairs = pairs[pairs.task.isin(tasks)].copy()
    sign = -1.0 if task_type == "regression" else 1.0
    pairs["d"] = sign * (pairs[metric] - pairs[metric + "_ref"])
    return pairs, dropped


def wtl(pairs, tie: float) -> dict:
    """Mean over tasks of the per-task seed mean of d, sd over seeds of the per-seed mean over tasks, W/T/L."""
    pt = pairs.groupby("task").d.mean()
    sm = pairs.groupby("seed").d.mean()
    w, l_ = int((pt > tie).sum()), int((pt < -tie).sum())
    return {"n_tasks": int(len(pt)), "d_mean": float(pt.mean()) if len(pt) else float("nan"),
            "d_sd_over_seeds": float(sm.std(ddof=1)) if len(sm) > 1 else float("nan"),
            "wins": w, "ties": int(len(pt)) - w - l_, "losses": l_}


def direct_table(df, tie: float, n_seeds: int, ours=OURS, ext=EXT, ks=MAIN_KS):
    import pandas as pd
    rows = []
    for metric in METRIC_LABEL:
        for tt in TASK_TYPES:
            for o in ours:
                for e in ext:
                    for K in ks:
                        pairs, dropped = paired(df, o, e, K, tt, metric, n_seeds)
                        if pairs.empty:
                            continue
                        rows.append({"metric": metric, "task_type": tt, "ours": o, "ext": e, "K": K,
                                     **wtl(pairs, tie), "dropped_tasks": ";".join(dropped)})
    return pd.DataFrame(rows)


def same_k_table(df, n_seeds: int, policies=SAME_K, ks=MAIN_KS, optional=OPTIONAL):
    """(table, task sets): per task type the largest task set on which every non-optional policy present there has
    all seeds at every K in ``ks`` (policies absent from every task of that type are left out of the set
    definition). An optional arm is reported on the part of that set where it is complete, with its own n_tasks."""
    import numpy as np
    import pandas as pd
    rows, tasksets = [], {}
    ok = df[df.ok & df.K.isin(ks)]
    for tt in TASK_TYPES:
        sub = ok[(ok.task_type == tt) & ok.policy.isin(policies)]
        if sub.empty:
            continue
        cnt = sub.groupby(["task", "policy", "K"]).seed.nunique()

        def complete(t, p):
            return all(cnt.get((t, p, K), 0) == n_seeds for K in ks)

        present = sorted(sub.policy.unique())
        core = [p for p in present if p not in optional]
        tasks = sorted(t for t in sub.task.unique() if all(complete(t, p) for p in core))
        tasksets[tt] = (tasks, core)
        s = sub[sub.task.isin(tasks)]
        for metric in METRIC_LABEL:
            for p in present:
                tp = [t for t in tasks if complete(t, p)]
                if not tp:
                    continue
                for K in ks:
                    c = s[(s.policy == p) & (s.K == K) & s.task.isin(tp)]
                    sm = c.groupby("seed")[metric].mean()
                    rows.append({"metric": metric, "task_type": tt, "policy": p, "K": K, "n_tasks": len(tp),
                                 "mean": float(c.groupby("task")[metric].mean().mean()),
                                 "sd_over_seeds": float(sm.std(ddof=1)) if len(sm) > 1 else np.nan})
            # full memory of the same cores: one fullmem value per (task, seed)
            fm = s.drop_duplicates(["task", "seed"])
            sm = fm.groupby("seed").m_fullmem.mean()
            for K in ks:
                rows.append({"metric": metric, "task_type": tt, "policy": "full_memory(core)", "K": K,
                             "n_tasks": len(tasks), "mean": float(fm.groupby("task").m_fullmem.mean().mean()),
                             "sd_over_seeds": float(sm.std(ddof=1)) if len(sm) > 1 else np.nan})
    return pd.DataFrame(rows), tasksets


def _curve_row(df, sub, p, K, tt, metric, tasks, taskset, tie, n_seeds):
    c = sub[(sub.policy == p) & (sub.K == K) & sub.task.isin(tasks)]
    row = {"metric": metric, "task_type": tt, "taskset": taskset, "policy": p, "K": float(K), "n_tasks": len(tasks),
           "mean": float(c.groupby("task")[metric].mean().mean())}
    for ref in ("random", "bias_current"):
        if ref == p:
            continue
        pairs, _ = paired(df, p, ref, K, tt, metric, n_seeds)
        pairs = pairs[pairs.task.isin(tasks)]
        if pairs.empty:
            continue
        r = wtl(pairs, tie)
        row.update({f"vs_{ref}_n": r["n_tasks"], f"vs_{ref}_d": r["d_mean"],
                    f"vs_{ref}_wtl": f"{r['wins']}/{r['ties']}/{r['losses']}"})
    return row


def curve_table(df, tie: float, n_seeds: int, ks=CURVE_KS):
    """Rows ``taskset == "own"``: each (policy, K) over its own complete tasks. Rows ``taskset == "common"``: each
    policy over the tasks complete at every K > 0.05 that policy has anywhere, so a line's points share one task set
    (K 0.05 is left out of ``common``: it is missing on 5 small tasks by design)."""
    import pandas as pd
    rows, common_rows = [], []
    ok = df[df.ok]
    for metric in METRIC_LABEL:
        for tt in TASK_TYPES:
            sub = ok[ok.task_type == tt]
            for p in sorted(sub.policy.unique()):
                n = sub[sub.policy == p].groupby(["K", "task"]).seed.nunique()
                full = {K: set(t for (k, t), v in n.items() if k == K and v == n_seeds) for K in ks}
                for K in ks:
                    if full[K]:
                        rows.append(_curve_row(df, sub, p, K, tt, metric, sorted(full[K]), "own", tie, n_seeds))
                kc = [K for K in ks if K != "0.05" and full[K]]
                common = set.intersection(*(full[K] for K in kc)) if kc else set()
                for K in kc if common else ():
                    common_rows.append(_curve_row(df, sub, p, K, tt, metric, sorted(common), "common", tie, n_seeds))
    return pd.DataFrame(rows + common_rows)


def plot_curves(curve, df, out: Path, n_seeds: int) -> list:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    written = []
    for tt in TASK_TYPES:
        c_all = curve[(curve.task_type == tt) & (curve.metric == "m")]
        c = c_all[c_all.taskset == "common"]
        if c.empty:
            continue
        fig, ax = plt.subplots(figsize=(7, 4.5))
        pols = [p for p in sorted(c.policy.unique()) if p != "full_memory"]  # drawn once, as the core's line
        colors = plt.get_cmap("tab20").colors
        for i, p in enumerate(pols):
            s = c[c.policy == p].sort_values("K")
            style = "-" if p in OURS else "--"
            ax.plot(s.K, s["mean"], style, marker="o", ms=3, label=p, lw=2 if p in OURS else 1,
                    color=colors[i % len(colors)])
            k05 = c_all[(c_all.taskset == "own") & (c_all.policy == p) & (c_all.K == 0.05)]
            if len(k05):  # K 0.05 lies on a smaller task set: an open marker, not joined to the line
                ax.plot(k05.K, k05["mean"], "o", mfc="none", ms=5, color=colors[i % len(colors)])
        tasks = df[df.ok & (df.task_type == tt) & df.policy.isin(c.policy.unique())].drop_duplicates(["task", "seed"])
        n = tasks.groupby("task").seed.nunique()
        fm = tasks[tasks.task.isin(n[n == n_seeds].index)].groupby("task").m_fullmem.mean().mean()
        ax.axhline(fm, color="black", lw=1, ls=":", label="full memory (core)")
        ax.set_xlabel("K (fraction of training cases kept)")
        ax.set_ylabel("test RMSE (lower is better)" if tt == "regression" else "test accuracy")
        ax.set_title(f"{tt}: mean of 3-seed means; lines on one task set per policy,\n"
                     "open marker K 0.05 on its own tasks (counts in curve.csv)", fontsize=9)
        ax.legend(fontsize=7, ncol=2)
        fig.tight_layout()
        path = out / f"curve_{tt}.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        written.append(path.name)
    return written


def table(args: argparse.Namespace) -> None:
    import numpy as np
    import pandas as pd
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seeds = tuple(args.seeds)
    n_seeds = len(seeds)
    raw, missing = load_units(args.dump, seeds, tuple(args.exclude_tasks))
    df, dup = dedupe(raw)
    md = ["# RETAIN tables (generated by tools/t1_retain_table.py; exploratory, our choices, not PI decisions)", "",
          f"dump `{args.dump}`; seeds {', '.join(seeds)}; tie |d| <= {args.tie}; a pair needs equal n_before, "
          "sel_K == n_cases and identical fullmem_metric_pre and fullmem_loss_pre; d > 0 = ours better (accuracy, -RMSE).", ""]
    if missing:
        md += ["missing studies: " + ", ".join(m.get("study", "?") for m in missing), ""]
    if len(dup):
        dup.to_csv(out / "duplicates.csv", index=False)
        md += [f"{len(dup)} duplicate units (same task, policy, K, seed in two studies) ignored: duplicates.csv", ""]

    # completeness
    comp = (df[df.ok].groupby(["task_type", "task", "policy", "K"]).seed.nunique().rename("seeds_ok").reset_index())
    allu = df.groupby(["task_type", "task", "policy", "K"]).seed.nunique().rename("seeds_found").reset_index()
    comp = allu.merge(comp, how="left").fillna({"seeds_ok": 0})
    comp["seeds_ok"] = comp.seeds_ok.astype(int)
    comp.to_csv(out / "completeness.csv", index=False)
    wide = comp.assign(full=comp.seeds_ok == n_seeds).groupby(["task_type", "policy", "K"]).full.sum().unstack("K")
    md += ["## Completeness: tasks with all seeds complete at exact capacity, per policy and K", "",
           _md(wide.fillna(0).astype(int).reset_index()), ""]

    # fullmem check across studies
    fmc = (df[df.ok].groupby(["task", "seed"]).agg(studies=("study", lambda s: ";".join(sorted(set(s)))),
                                                  distinct_fullmem=("fullmem_metric_pre", "nunique"),
                                                  fullmem_min=("fullmem_metric_pre", "min"),
                                                  fullmem_max=("fullmem_metric_pre", "max"),
                                                  distinct_fullmem_loss=("fullmem_loss_pre", "nunique")).reset_index())
    fmc["maxdiff"] = fmc.fullmem_max - fmc.fullmem_min
    fmc["conflict"] = (fmc.distinct_fullmem > 1) | (fmc.distinct_fullmem_loss > 1)
    fmc.to_csv(out / "fullmem_check.csv", index=False)
    bad = fmc[fmc.conflict]
    md += ["## fullmem check", "", f"(task, seed) keys {len(fmc)}; with more than one full-memory metric or loss: {len(bad)}"
           + (f" (max |diff| {bad.maxdiff.max():.3g}: {', '.join(sorted(set(bad.task)))})" if len(bad) else ""), ""]

    # (a) same K
    sk, tasksets = same_k_table(df, n_seeds)
    sk.to_csv(out / "same_K.csv", index=False)
    skmd = ["# Same-K table (mean over tasks of the per-task seed mean; sd over seeds of the per-seed mean)", ""]
    for tt, (tasks, present) in tasksets.items():
        skmd += [f"{tt}: {len(tasks)} tasks with every non-optional policy ({len(present)}) complete at K "
                 f"{'/'.join(MAIN_KS)}: " + ", ".join(tasks), ""]
    for metric, label in METRIC_LABEL.items():
        for tt in TASK_TYPES:
            s = sk[(sk.metric == metric) & (sk.task_type == tt)]
            if s.empty:
                continue
            n_all = len(tasksets[tt][0])
            s = s.assign(cell=[f"{a:.4f} ± {b:.4f}" + (f" (n {n})" if n != n_all else "")
                               for a, b, n in zip(s["mean"], s.sd_over_seeds, s.n_tasks)])
            piv = s.pivot(index="policy", columns="K", values="cell").reset_index()
            skmd += [f"## {tt}, {'RMSE' if tt == 'regression' else 'accuracy'} {label}", "", _md(piv), ""]
    (out / "same_K.md").write_text("\n".join(skmd))
    md += skmd[2:]

    # (b) direct ours vs external
    dt = direct_table(df, args.tie, n_seeds)
    dt.to_csv(out / "direct_wtl.csv", index=False)
    dmd = [f"# Direct same-K comparison: ours - external (d > 0 = ours better), W/T/L per task, tie |d| <= {args.tie}", ""]
    for metric, label in METRIC_LABEL.items():
        for o in OURS:
            s = dt[(dt.metric == metric) & (dt.ours == o)] if len(dt) else dt
            if s.empty:
                continue
            s = s.assign(cell=[f"{d:+.4f} {w}/{t}/{l} (n {n})" for d, w, t, l, n in
                               zip(s.d_mean, s.wins, s.ties, s.losses, s.n_tasks)],
                         row=s.task_type.str[:3] + " " + s.K)
            piv = s.pivot(index="row", columns="ext", values="cell")
            piv = piv[[e for e in EXT if e in piv.columns]].reset_index()
            dmd += [f"## {o}, metric {label}", "", _md(piv), ""]
    (out / "direct_wtl.md").write_text("\n".join(dmd))
    md += dmd[2:]

    # (c) curve
    cv = curve_table(df, args.tie, n_seeds)
    cv.to_csv(out / "curve.csv", index=False)
    pngs = plot_curves(cv, df, out, n_seeds) if len(cv) else []
    md += ["## Curve", "", "curve.csv" + (" and " + ", ".join(pngs) if pngs else " (no plot: matplotlib missing)"), ""]
    (out / "tables.md").write_text("\n".join(md))
    print("wrote", out, f"({int(df.ok.sum())} complete exact-capacity units, {len(dup)} duplicates, "
          f"{len(bad)} fullmem conflicts)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="read the run root, write one JSON line per policy unit")
    d.add_argument("--out", required=True)
    d.add_argument("--workers", type=int, default=8)
    d.add_argument("--seeds", nargs="*", default=list(SEEDS), help="seed folders to read (default s30 s31 s32)")
    d.add_argument("--extra-studies", nargs="*", default=[], help="more studies, every experiment (e.g. a smoke_ study)")
    t = sub.add_parser("table", help="tables from a dump")
    t.add_argument("dump")
    t.add_argument("--out", default=str(REPO / "results/t1/retain_20261130"))
    t.add_argument("--seeds", nargs="*", default=list(SEEDS))
    t.add_argument("--tie", type=float, default=TIE)
    t.add_argument("--exclude-tasks", nargs="*", default=[], help="tasks left out, e.g. cla:synthetic_diag")
    t.add_argument("--extra-studies", nargs="*", default=[], help="as for dump")
    a = ap.parse_args()
    STUDIES.update({s: None for s in a.extra_studies if s not in STUDIES})
    dump(a) if a.cmd == "dump" else table(a)


if __name__ == "__main__":
    main()
