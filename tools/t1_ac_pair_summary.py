"""Compare the released AC-Audit and Pair-RF predictions with recorded baselines.

Run with python -m tools.t1_ac_pair_summary --study S [--workers 4].
All method columns in seeds.csv and tasks.csv are classification error or RMSE
in the original reference units. Each paired comparison uses complete three-seed
tasks only. The all-scope external Holm family is separate for each focal arm.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

os.environ.setdefault("NNKNN_DEVICE", "cpu")
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit_release as release, records, sota_gap as sg
from tools import t1_paper_main_table as paper, t1_sota_gap as gap, t1_sota_metrics as metrics
from tools import t1_sota_stage2 as stage

INTERNAL = ("base", "pair", "guard", "top10")
EXTERNAL = {f"{name}_{k}": f"{name}_eval_{k}" for name in ("catboost", "tabm", "mnca")
            for k in ("pick1", "top5")}
EXTERNAL["tabpfn8"] = "tabpfn8"
METHODS = (*INTERNAL, *EXTERNAL)
SEEDS = sg.EVAL_SEEDS


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _reference(row, root):
    """Get the ordered test targets from the released checkpoint's own unit."""
    task, seed = row["task"], row["seed"]
    entry = release._entry(task, seed, None)
    source = entry["source"]
    unit = tracking.load_unit(source, config=None, root=root, arrays=True)
    _check(unit is not None and unit.info.run_id == source and unit.info.result_digest == entry["result_digest"],
           f"Missing or changed release {source}")
    saved = records.record(unit, "row")
    split = unit.config["split_sha256"]
    _check((saved["task"], saved["seed"], saved["n_train"], saved["n_test"], saved["split_sha256"]) ==
           (task, seed, row["n_train"], row["n"], split), f"Release mismatch at {source}")
    _check(row["split_sha256"] == split, f"Pair-RF split mismatch at {source}")
    expected = stage.FULL_TRAIN_ROWS.get(task, {}).get(seed)
    _check(expected is None or row["n_train"] == expected, f"Unexpected training size at {source}")
    y = unit.array("test_target").reshape(-1)
    _check(len(y) == row["n"] and np.isfinite(y).all(), f"Invalid test target at {source}")
    score = sg.score_rows(unit.array("test_prediction"), y, sg.task_type_of(task))
    _check(row["base"]["wrong"] == score["wrong"]
           and math.isclose(row["base"]["test_error"], score["err"] * row["scale"], rel_tol=1e-9, abs_tol=1e-12),
           f"Pair-RF base differs from the released prediction at {source}")
    return entry, y


def _check_members(study, line, got, detail, y, checked, root):
    """The shared grid reader returns the first candidate's targets. Also verify each selected candidate."""
    task, seed = detail["task"], detail["seed"]
    kind, arm = metrics.line_source(line)
    if kind == "pfn":
        keys = [stage.pfn_full_key(study, task, seed) if detail["cap_changed"] else
                gap.ukey(study, "s0_7", task, "pfn8", seed)]
    else:
        keys = [stage.unit_key(study, arm, task, cid, seed) for cid in got["members"]]
    for key in keys:
        if key.run_id in checked:
            continue
        unit = tracking.load_unit(key, config=None, root=root, arrays=kind != "pfn")
        _check(unit is not None, f"Missing baseline {key.run_id}")
        saved = records.record(unit, "row")
        _check((saved["task"], saved["seed"], saved["split_sha256"]) == (task, seed, detail["split_sha256"]),
               f"Baseline split mismatch at {key.run_id}")
        if detail["cap_changed"]:
            _check(math.isclose(float(saved["y_sd_ratio"]), detail["scale"], rel_tol=1e-7),
                   f"Baseline target scale mismatch at {key.run_id}")
        n = detail["n_train"]
        if kind == "pfn":
            # read_line already loaded the targets from this unit's predictions state.
            detail["tabpfn8_n_train"] = saved["n_train"]
            n = min(n, stage.PFN_FULL_CAP)
        else:
            _check(np.array_equal(unit.array("test_target").reshape(-1), y),
                   f"Baseline target mismatch at {key.run_id}")
        _check(saved["n_train"] == n, f"Baseline training size mismatch at {key.run_id}")
        checked.add(key.run_id)


def seed_row(study, task, seed, baseline_study=sg.STUDY, root=None, mixed_from=None):
    """Check the four Pair-RF study scores and score external predictions once on the reference scale."""
    from tools.t1_ac_pair_rf import read_seed

    row = read_seed(study, task, seed, root=root, mixed_from=mixed_from)
    _check((row["task"], row["seed"]) == (task, seed), f"Wrong Pair-RF unit at {task} s{seed}")
    entry, y = _reference(row, root)
    kind = sg.task_type_of(task)
    changed = task in stage.binding_tasks()
    scale = float(row["scale"])
    _check(math.isfinite(scale) and scale > 0 and (scale == 1 or (changed and kind == "regression")),
           f"Invalid reference scale for {task} s{seed}")
    detail = dict(task=task, task_type=kind, cap_changed=changed, seed=seed, split_sha256=row["split_sha256"],
                  source=entry["source"], result_digest=entry["result_digest"], baseline_study=baseline_study,
                  context_study=mixed_from or study, training_pairs="mixed" if mixed_from else "local",
                  **{k: row[k] for k in ("n", "n_train", "scale", "leaf", "mode", "use_rf", "mass", "helped", "harmed")})
    scores = {name: row[name] for name in INTERNAL}
    missing = []
    # Pick-1 and Top-5 share each 32-unit view. Drop the cache after this seed.
    cache, checked = {}, set()
    for name, original in EXTERNAL.items():
        line = metrics.full(original) if changed else original
        got, reason = metrics.read_line(baseline_study, line, task, seed, root=root, cache=cache)
        if got is None:
            missing.append(dict(task=task, seed=seed, arm=name, line=line, reason=reason))
            continue
        where = f"{task} s{seed} {line}"
        pred = got["pred"]
        _check(got["split"] == detail["split_sha256"] and got["n"] == len(y) and np.array_equal(np.ravel(got["y"]), y),
               f"Split or target mismatch at {where}")
        _check(len(pred) == len(y) and np.isfinite(pred).all(), f"Invalid predictions at {where}")
        if name != "tabpfn8":
            need = 5 if name.endswith("top5") else 1
            if len(got["members"]) < need:
                missing.append(dict(task=task, seed=seed, arm=name, line=line,
                                    reason=f"Only {len(got['members'])} of {need} members available"))
                continue
            _check(len(got["members"]) == len(set(got["members"])) == need, f"Invalid members at {where}")
            detail[name + "_members"] = "+".join(got["members"])
        _check_members(baseline_study, line, got, detail, y, checked, root)
        score = sg.score_rows(pred, y, kind)
        scores[name] = dict(test_error=score["err"] * scale, wrong=score["wrong"], n=score["n"])

    for name in METHODS:
        cell = scores.get(name)
        err, wrong, acc = None, None, None
        if cell is not None:
            err, wrong = float(cell["test_error"]), cell["wrong"]
            _check(cell["n"] == len(y) and math.isfinite(err) and err >= 0, f"{task} s{seed} {name} score")
            if kind == "classification":
                _check(wrong is not None and 0 <= wrong <= len(y) and int(wrong) == wrong
                       and math.isclose(err, wrong / len(y), abs_tol=1e-12),
                       f"{task} s{seed} {name} wrong count")
                wrong = int(wrong)
                acc = 100 * (1 - err)
        detail[name] = err
        detail[name + "_wrong"] = wrong
        detail[name + "_accuracy_pct"] = acc
    selected = "pair" if row["use_rf"] else "base"
    _check(detail["guard"] == detail[selected], f"Guard mismatch at {task} s{seed}")
    return detail, missing


def _task_rows(rows):
    by_task = {}
    for r in rows:
        task, s = r["task"], r["seed"]
        group = by_task.setdefault(task, {})
        _check(s in SEEDS and s not in group, f"Invalid or duplicate seed at {task} s{s}")
        group[s] = r
    tasks, cells = {}, {}
    for task, group in by_task.items():
        _check(set(group) == set(SEEDS), f"Missing Pair-RF seed for {task}")
        values = [group[s] for s in SEEDS]
        kind = sg.task_type_of(task)
        changed = values[0]["cap_changed"]
        _check(all(r["cap_changed"] == changed for r in values), f"Training size policy changed at {task}")
        summary = dict(task=task, task_type=kind, cap_changed=changed,
                       n_train_mean=mean(r["n_train"] for r in values), n_test_total=sum(r["n"] for r in values),
                       leaf="/".join(str(r["leaf"]) for r in values), mode="/".join(r["mode"] for r in values),
                       use_rf=sum(r["use_rf"] for r in values), mass=mean(r["mass"] for r in values),
                       helped=sum(r["helped"] for r in values), harmed=sum(r["harmed"] for r in values))
        for name in METHODS:
            by_seed = {s: dict(err=r[name], raw=r[name], wrong=r[name + "_wrong"], n=r["n"])
                       for s, r in group.items() if r.get(name) is not None}
            _check(name in EXTERNAL or len(by_seed) == len(SEEDS), f"Missing {name} cell for {task}")
            cells[name, task] = by_seed
            complete = len(by_seed) == len(SEEDS)
            cls = complete and kind == "classification"
            err = mean(c["err"] for c in by_seed.values()) if complete else None
            summary[name] = err
            summary[name + "_wrong"] = sum(c["wrong"] for c in by_seed.values()) if cls else None
            summary[name + "_accuracy_pct"] = 100 * (1 - err) if cls else None
        tasks[task] = summary
    return tasks, cells


def prediction_metrics(tasks, cells, matched, arm, ref=None, seeds=SEEDS):
    """Macro averages on matched tasks. Deltas are arm minus reference.

    Higher accuracy is better (percentage points), lower RMSE is better.
    An absent task type has no corresponding aggregate or delta.
    """
    cls = [t for t in matched if tasks[t]["task_type"] == "classification"]
    reg = [t for t in matched if tasks[t]["task_type"] == "regression"]

    def error(name, task):
        return mean(cells[name, task][s]["err"] for s in seeds)

    def scores(name):
        accuracy = mean(100 * (1 - error(name, t)) for t in cls) if cls else None
        rmse = mean(error(name, t) for t in reg) if reg else None
        return accuracy, rmse

    accuracy, rmse = scores(arm)
    result = dict(n_tasks=len(matched), n_cls=len(cls), n_reg=len(reg), accuracy_pct=accuracy, rmse=rmse)
    if ref is not None:
        ref_accuracy, ref_rmse = scores(ref)
        result.update(reference_accuracy_pct=ref_accuracy, reference_rmse=ref_rmse,
                      accuracy_delta_pp=accuracy - ref_accuracy if cls else None,
                      rmse_delta=rmse - ref_rmse if reg else None)
    return result


def _compare(tasks, cells, scope, group, arm, ref):
    # Exact classification ties use wrong/n for every seed because fold sizes can differ.
    paired = paper.compare(cells, tasks, arm, ref, group, SEEDS)
    matched = [r["task"] for r in paired["per_task"]]
    return dict(scope=scope, arm=arm, reference=ref, n_requested=len(group),
                **prediction_metrics(tasks, cells, matched, arm, ref),
                **{k: paired[k] for k in ("wins", "ties", "losses", "wtl", "n_nonfinite",
                                          "wilcoxon_stat", "n_nonzero", "p")},
                p_holm=None, holm_family_size=None, p_holm_29=None, holm_29_family_size=None,
                missing_tasks="|".join(t for t in group if t not in matched))


def aggregate(rows):
    """Average seeds within tasks, then tasks within each method pair's common coverage."""
    tasks, cells = _task_rows(rows)
    cls = [t for t in tasks if tasks[t]["task_type"] == "classification"]
    scopes = dict(all=list(tasks), no_zebra=[t for t in tasks if t not in stage.ZEBRA_TASKS], cls14=cls,
                  cls12=[t for t in cls if t not in stage.ZEBRA_TASKS],
                  reg15=[t for t in tasks if tasks[t]["task_type"] == "regression"],
                  cap5=[t for t in tasks if tasks[t]["cap_changed"]],
                  nochange24=[t for t in tasks if not tasks[t]["cap_changed"]])
    pairs = [("pair", "base"), ("guard", "base"), ("guard", "pair"), ("top10", "base"),
             ("pair", "top10"), ("guard", "top10")]
    pairs.extend((a, b) for a in INTERNAL for b in EXTERNAL)
    summary = [_compare(tasks, cells, scope, group, a, b)
               for scope, group in scopes.items() if group for a, b in pairs]
    for arm in INTERNAL:
        external = [r for r in summary if r["arm"] == arm and r["scope"] == "all" and r["reference"] in EXTERNAL]
        # Report separately the family requiring all 29 tasks. ModernNCA has
        # no unit for 363702 and enters only the available-coverage family.
        for family, key, size in ((external, "p_holm", "holm_family_size"),
                                  ([r for r in external if r["n_tasks"] == 29], "p_holm_29", "holm_29_family_size")):
            adj = paper.holm({r["reference"]: r["p"] for r in family if math.isfinite(r["p"])})
            for r in family:
                r[key], r[size] = adj.get(r["reference"]), len(adj)
    return list(tasks.values()), summary


def _job(args):
    return seed_row(*args)


def routing_bound(rows):
    """Diagnostic only. Bound any single base-vs-selected-RF decision per split.

    Accumulate only the positive part of the observed improvement. No test
    choices or predictions are exported and this is excluded from the rankings.
    """
    groups = {"cls14": [], "cls12": [], "reg15": []}
    for r in rows:
        if r["task_type"] == "classification":
            groups["cls14"].append(r)
            if r["task"] not in stage.ZEBRA_TASKS:
                groups["cls12"].append(r)
        else:
            groups["reg15"].append(r)
    for scope, data in groups.items():
        if not data:
            continue
        # _task_rows has checked that every task has each seed exactly once.
        gain = [r["base"] - r["pair"] for r in data]
        floor = mean(r["base"] for r in data) - mean(max(0., g) for g in gain)
        yield dict(scope=scope, n_splits=len(data), enabled=sum(r["use_rf"] for r in data),
                   enabled_improved=sum(r["use_rf"] and g > 0 for r, g in zip(data, gain)),
                   enabled_worsened=sum(r["use_rf"] and g < 0 for r, g in zip(data, gain)),
                   missed_improvements=sum(not r["use_rf"] and g > 0 for r, g in zip(data, gain)),
                   avoided_regressions=sum(not r["use_rf"] and g < 0 for r, g in zip(data, gain)),
                   ties=sum(g == 0 for g in gain), error_lower_bound=floor,
                   accuracy_pct_upper_bound=100 * (1 - floor) if scope.startswith("cls") else None)


def summarize(study, baseline_study=sg.STUDY, workers=1, *, root=None, mixed_from=None):
    for label in (study, baseline_study, mixed_from or study):
        records.check_study(label, root)
    _check(workers >= 1, "workers must be positive")
    jobs = [(study, t, s, baseline_study, root, mixed_from) for t in gap.stems() for s in SEEDS]
    if workers == 1:
        groups = list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            groups = list(pool.map(_job, jobs))
    rows = [r for r, _ in groups]
    missing = [m for _, misses in groups for m in misses]
    tasks, summary = aggregate(rows)
    out = records.RESULTS / "t1" / study
    out.mkdir(exist_ok=True, parents=True)
    for name, values in (("seeds", rows), ("tasks", tasks), ("summary", summary)):
        gap.write_csv(out / f"{name}.csv", values)
    gap.write_csv(out / "routing_bound.csv", list(routing_bound(rows)))
    with (out / "missing.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=("task", "seed", "arm", "line", "reason"))
        writer.writeheader()
        writer.writerows(missing)
    print(f"Checked {len(rows)} seeds over {len(tasks)} tasks. {len(missing)} external scores absent. Output in {out}")
    return rows, tasks, summary, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--baseline-study", default=sg.STUDY)
    ap.add_argument("--mixed-from", help="Source of frozen retrieval contexts for the mixed training control")
    args = ap.parse_args()
    torch.set_num_threads(1)
    summarize(args.study, args.baseline_study, args.workers, mixed_from=args.mixed_from)


if __name__ == "__main__":
    main()
