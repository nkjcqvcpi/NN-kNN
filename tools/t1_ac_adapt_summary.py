"""Compare AC-Audit adaptations using the verified predictions for each split.

Use --query-only to write a separate query_only/ report before OOF fits finish.
Method columns contain classification error or RMSE on the reference scale.
Accuracy columns are in percent. The changes in accuracy (percentage points)
and RMSE are arm minus reference. Each comparison averages seeds within
tasks and uses tasks with all three seeds for both methods.

The auxiliary two-sided Wilcoxon test uses task means of log error ratios.
Only this test adds half a classification error per split to both methods.
Within each scope p_holm groups external tests by focal method, new methods
by fixed internal reference, and remaining internal comparisons together.
p_holm_scope covers all testable comparisons in that scope. p_holm_29 repeats
the external adjustment for comparators with complete 29-task coverage.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

os.environ.setdefault("NNKNN_DEVICE", "cpu")
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from threadpoolctl import threadpool_limits

from model.t1 import records, sota_gap as sg
from tools import t1_ac_pair_summary as pair, t1_ac_query_adapt as query
from tools import t1_paper_main_table as paper, t1_sota_gap as gap, t1_sota_stage2 as stage

STUDY = "ac_oad_20261217"
PAIR_STUDY = "ac_pair_20261217"
QUERY_STUDY = "ac_query_20261217"
SEEDS = pair.SEEDS
QUERY = ("query", "ridge", "residual", "adapt")
OOF = ("raw", "raw4", "oof", "oof4", "local", "context", "correct", "pool")
CONTROLS = ("et", "blind", "xonly", "common", "cross")
CHOICES = ("mode_raw4", "mode_oof4", "correct_choice", "pool_choice")


def _read_oof(study, task, seed, root):
    from tools import t1_ac_oof
    return t1_ac_oof.read_seed(study, task, seed, root=root)


def _merge(row, source, methods, label):
    """Validate a replayed score table against the identical frozen base split."""
    where = f"{label} {row['task']} s{row['seed']}"
    for field in ("task", "seed", "n", "n_train", "split_sha256"):
        if row[field] != source[field]:
            raise ValueError(f"{where} {field} mismatch")
    if not math.isclose(row["scale"], source["scale"], rel_tol=1e-12):
        raise ValueError(f"{where} scale mismatch")
    cls = row["task_type"] == "classification"
    for arm in ("base", *methods):
        cell = source[arm]
        err, wrong = float(cell["test_error"]), cell["wrong"]
        if cell["n"] != row["n"] or not math.isfinite(err) or err < 0:
            raise ValueError(f"{where} invalid {arm} score")
        if cls:
            if (wrong is None or not 0 <= wrong <= row["n"] or int(wrong) != wrong
                    or not math.isclose(err, wrong / row["n"], abs_tol=1e-12, rel_tol=1e-12)):
                raise ValueError(f"{where} invalid {arm} wrong count")
            wrong = int(wrong)
        elif wrong is not None:
            raise ValueError(f"{where} regression {arm} has a wrong count")
        if arm == "base":
            if row["base_wrong"] != wrong or not math.isclose(row["base"], err, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError(f"{where} base mismatch")
            continue
        row[arm] = err
        row[arm + "_wrong"] = wrong
        row[arm + "_accuracy_pct"] = 100 * (1 - err) if cls else None


def seed_row(study, task, seed, baseline_study=sg.STUDY, root=None, query_only=False, controls=False):
    detail, missing = pair.seed_row(PAIR_STUDY, task, seed, baseline_study, root)
    row = dict(detail, query_study=QUERY_STUDY)
    q = query.read_seed(QUERY_STUDY, task, seed, root=root)
    _merge(row, q, QUERY, QUERY_STUDY)
    if q["winner"] not in ("base", *QUERY[:-1]) or q["adapt"] != q[q["winner"]]:
        raise ValueError(f"Query winner mismatch at {task} s{seed}")
    row.update(adapt_winner=q["winner"], adapt_choice=q["choice"], adapt_alpha=q["alpha"],
               adapt_helped=q["helped"], adapt_harmed=q["harmed"])
    if not query_only:
        oof = _read_oof(study, task, seed, root)
        _merge(row, oof, OOF, study)
        row.update(oof_study=study, **{k: oof[k] for k in (*CHOICES, "neg_oof", "neg_orig")})
    if controls:
        from tools import t1_ac_query_control as ctl
        if study not in (ctl.OOF_STUDY, ctl.oo.CENTERED_STUDY) or query_only:
            raise ValueError("Controls require the full reference OOF study")
        result = ctl.run_one(ctl.STUDY, task, seed, root, replay=True)
        for k in ("task", "seed", "n", "split_sha256", "base", "query"):
            if row[k] != result[k]:
                raise ValueError(f"Control {k} mismatch at {task} s{seed}")
        for arm in CONTROLS:
            row[arm], row[arm+"_wrong"] = result[arm], result[arm+"_wrong"]
            row[arm+"_accuracy_pct"] = 100*(1-result[arm]) if row["task_type"] == "classification" else None
            if arm != "et":
                row[arm+"_alpha"] = result[arm+"_alpha"]
    return row, missing


def _task_rows(rows, query_only=False, controls=False):
    # The existing reader checks the seed set and handles missing external fits.
    tasks, cells = pair._task_rows(rows)
    indexed = {(r["task"], r["seed"]): r for r in rows}
    methods = QUERY if query_only else QUERY + OOF + (CONTROLS if controls else ())
    for task, result in tasks.items():
        group = [indexed[task, s] for s in SEEDS]
        cls = result["task_type"] == "classification"
        for arm in methods:
            vals = {r["seed"]: dict(err=r[arm], raw=r[arm], wrong=r[arm + "_wrong"], n=r["n"]) for r in group}
            cells[arm, task] = vals
            result[arm] = mean(c["err"] for c in vals.values())
            result[arm + "_wrong"] = sum(c["wrong"] for c in vals.values()) if cls else None
            result[arm + "_accuracy_pct"] = 100 * (1 - result[arm]) if cls else None
        fields = ("adapt_winner", "adapt_choice", "adapt_alpha")
        for field in (fields if query_only else fields + CHOICES):
            result[field] = "/".join(str(r[field]) for r in group)
        if controls:
            for name in CONTROLS[1:]:
                result[name+"_alpha"] = "/".join(str(r[name+"_alpha"]) for r in group)
        for field in ("adapt_helped", "adapt_harmed"):
            result[field] = sum(r[field] for r in group)
        if not query_only:
            for field in ("neg_orig", "neg_oof"):
                vals = [r[field] for r in group]
                result[field] = mean(vals) if all(v is not None for v in vals) else None
    return tasks, cells


def _adjust(rows, field, size):
    p = {(r["arm"], r["reference"]): r["p"] for r in rows if math.isfinite(r["p"])}
    adjusted = paper.holm(p)
    for r in rows:
        r[field] = adjusted.get((r["arm"], r["reference"]))
        r[size] = len(adjusted)


def _correct_scope(rows):
    families = defaultdict(list)
    for r in rows:
        arm, ref = r["arm"], r["reference"]
        if ref in pair.EXTERNAL:
            family = f"{arm}_vs_external"
        elif arm not in pair.INTERNAL and ref in pair.INTERNAL:
            family = f"adaptations_vs_{ref}"
        else:
            family = "other_internal"
        r["holm_family"] = family
        families[family].append(r)
    for group in families.values():
        _adjust(group, "p_holm", "holm_family_size")
        full = [r for r in group if r["scope"] == "all" and r["reference"] in pair.EXTERNAL and r["n_tasks"] == 29]
        _adjust(full, "p_holm_29", "holm_29_family_size")
    _adjust(rows, "p_holm_scope", "holm_scope_size")


def aggregate(rows, *, query_only=False, controls=False):
    tasks, cells = _task_rows(rows, query_only, controls)
    cls = [t for t in tasks if tasks[t]["task_type"] == "classification"]
    scopes = dict(all=list(tasks), no_zebra=[t for t in tasks if t not in stage.ZEBRA_TASKS], cls14=cls,
                  cls12=[t for t in cls if t not in stage.ZEBRA_TASKS],
                  reg15=[t for t in tasks if tasks[t]["task_type"] == "regression"],
                  cap5=[t for t in tasks if tasks[t]["cap_changed"]],
                  nochange24=[t for t in tasks if not tasks[t]["cap_changed"]])
    # Include each internal contrast once, oriented toward the later method.
    internal = ("base", "top10", "pair", "guard", *QUERY) + (() if query_only else OOF)
    if controls:
        internal += CONTROLS
    comparisons = [(arm, ref) for i, arm in enumerate(internal) for ref in (*internal[:i], *pair.EXTERNAL)]
    summary = []
    for scope, group in scopes.items():
        if group:
            table = [pair._compare(tasks, cells, scope, group, arm, ref) for arm, ref in comparisons]
            _correct_scope(table)
            summary.extend(table)
    return list(tasks.values()), summary


def _job(args):
    if len(args) == 8:
        from model.common import tracking
        from tools import t1_ac_pair_rf as rf
        study, task, seed, _, root, _, _, deadline = args
        key = rf.key(study, task, seed, "eval")
        while tracking.resolve_unit(key, config=None, root=root) is None:
            if time.monotonic() > deadline:
                raise TimeoutError(key.run_id)
            time.sleep(10)
        args = args[:-1]
    with threadpool_limits(limits=1):
        return seed_row(*args)


def summarize(study=STUDY, baseline_study=sg.STUDY, workers=1, *, root=None, query_only=False, wait_seconds=0,
              controls=False):
    if workers < 1:
        raise ValueError("workers must be positive")
    for name in (study, baseline_study, PAIR_STUDY, QUERY_STUDY):
        records.check_study(name, root)
    jobs = [(study, task, s, baseline_study, root, query_only, controls) for task in gap.stems() for s in SEEDS]
    order = {(job[1], job[2]): i for i, job in enumerate(jobs)}
    if wait_seconds > 0 and not query_only:
        from model.common import tracking
        from tools import t1_ac_pair_rf as rf
        deadline = time.monotonic() + wait_seconds
        jobs = [(*job, deadline) for job in jobs]
        # Read finished splits first so late folds do not block the readers.
        jobs.sort(key=lambda j: tracking.resolve_unit(rf.key(study, j[1], j[2], "eval"),
                                                       config=None, root=root) is None)
    if workers == 1:
        groups = list(map(_job, jobs))
    else:
        # Bound concurrent run readers by the worker count. No nested task pools.
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            groups = list(pool.map(_job, jobs))
    groups.sort(key=lambda g: order[g[0]["task"], g[0]["seed"]])
    rows = [row for row, _ in groups]
    missing = [m for _, absent in groups for m in absent]
    tasks, summary = aggregate(rows, query_only=query_only, controls=controls)
    out = records.RESULTS / "t1" / study
    if query_only:
        out = out / "query_only"
    if controls:
        out = out / "controls"
    out.mkdir(exist_ok=True, parents=True)
    for name, group in (("seeds", rows), ("tasks", tasks), ("summary", summary)):
        gap.write_csv(out / f"{name}.csv", group)
    with (out / "missing.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=("task", "seed", "arm", "line", "reason"))
        writer.writeheader()
        writer.writerows(missing)
    print(f"Checked {len(rows)} splits across {len(tasks)} tasks. {len(missing)} external scores missing. "
          f"Output in {out}", flush=True)
    return rows, tasks, summary, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--wait-seconds", type=int, default=0, help="Wait for the last unfinished OOF splits")
    parser.add_argument("--baseline-study", default=sg.STUDY)
    parser.add_argument("--workers", type=int, default=1, help="Maximum number of simultaneous run readers")
    parser.add_argument("--query-only", action="store_true", help="Skip OOF runs and write to query_only/")
    parser.add_argument("--controls", action="store_true", help="Also replay matched ExtraTrees controls")
    args = parser.parse_args()
    torch.set_num_threads(1)
    summarize(args.study, args.baseline_study, args.workers, query_only=args.query_only,
              wait_seconds=args.wait_seconds, controls=args.controls)


if __name__ == "__main__":
    main()
