"""Summarize recorded retrieval ablations with task-paired prediction metrics."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import argparse

import numpy as np
from model.t1 import records, sota_gap as sg
from tools import t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_sota_gap as gap
from tools.t1_sota_stage2 import ZEBRA_TASKS

REFERENCE = "ac_effect_20261217"


def metrics(pred, target, cls, scale):
    y = target.ravel()
    if pred.ndim != 2 or len(y) != len(pred) or not np.all(np.isfinite(pred)):
        raise ValueError("Invalid predictions")
    if cls:
        return dict(accuracy=100.*np.mean(pred.argmax(1) == y))
    error = pred.ravel() - y
    ss = ((y - y.mean())**2).sum()
    if not ss > 0:
        raise ValueError("Undefined R2")
    return dict(rmse=scale*np.sqrt(np.mean(error**2)), mae=scale*np.abs(error).mean(),
                r2=1.-np.sum(error**2)/ss)


def one(job):
    study, role, task, seed = job
    unit = oo.required(rf.key(study, task, seed, role))
    ref = oo.required(rf.key(REFERENCE, task, seed, "eval"))
    m, source = (records.record(u, "meta") for u in (unit, ref))
    cls = task.startswith("classification__")
    if (m["task"], m["seed"], m["split_sha256"], m["scale"]) != (
            task, seed, source["split_sha256"], source["scale"]):
        raise ValueError(f"Inconsistent metadata {task} {seed}")
    expected = unit.array("test_target")
    np.testing.assert_array_equal(expected.ravel(), ref.array("test_target").ravel())
    data = {k: unit.array("test_" + k) for k in m["methods"]}
    for k in ("base", "fixed", "raw", "neural"):
        pred = ref.array("test_" + k)
        if k in data:
            np.testing.assert_allclose(data[k], pred, rtol=2.e-6, atol=1.e-6)
        data[k] = pred
    diag = dict(task=task, seed=seed, n=len(expected))
    if role == "cases":
        diag.update(mass=m["test_mass"], missing=m.get("missing_class"),
                    **records.record(unit, "weights")["ac"])
    elif role == "probe":
        diag.update(arm=m["arm"], alpha=m["alpha"])
    elif role == "reuse":
        diag.update(records.record(unit, "weights")["cycle"])
        for name in ("transport", "transport_top"):
            diag[name+"_epoch"] = records.record(unit, name+"_validation")["best_epoch"]
        for name in ("change", "cycle", "episode", "neural_vote", "transport"):
            change = data[name] - data["base"]
            if cls:
                before = data["base"].argmax(1) == expected.ravel()
                after = data[name].argmax(1) == expected.ravel()
                diag[name+"_fixed"] = int((~before & after).sum())
                diag[name+"_broken"] = int((before & ~after).sum())
                diag[name+"_tv"] = .5 * np.abs(change).sum(1).mean()
            else:
                diag[name+"_edit"] = np.abs(change).mean()*m["scale"]
    else:
        for k in ("pair", "random", "refit"):
            diag[k] = records.record(unit, k+"_fit")["best_epoch"]
    by_method = defaultdict(list)
    for key, p in data.items():
        # Treat fixed validation neighborhoods separately, then average metrics.
        name = "common_" + key.split("_", 1)[1] if key.startswith("common") else key
        by_method[name].append(metrics(p, expected, cls, m["scale"]))
    rows = [dict(task=task, seed=seed, method=method,
                 **{k: np.mean([v[k] for v in versions]) for k in versions[0]})
            for method, versions in by_method.items()]
    return rows, diag


def aggregate(rows):
    by = defaultdict(list)
    for row in rows:
        by[row["task"], row["method"]].append(row)
    tasks = []
    for (task, method), group in by.items():
        if sorted(x["seed"] for x in group) != sorted(sg.EVAL_SEEDS):
            raise ValueError(f"Missing seed or duplicate {task}, {method}")
        keys = set(group[0]) - {"task", "seed", "method"}
        tasks.append(dict(task=task, method=method,
                          **{k: np.mean([x[k] for x in group]) for k in sorted(keys)}))
    return tasks


def summarize(tasks, role):
    methods = list(dict.fromkeys(r["method"] for r in tasks))
    by = {(r["method"], r["task"]): r for r in tasks}
    lines, contrasts = [], []
    rng = np.random.default_rng(1807)
    for group, key in (("classification", "accuracy"), ("no_zebra", "accuracy"), ("regression", "rmse")):
        names = [t for t in gap.stems() if t.startswith("classification" if key == "accuracy" else "regression")
                 and (group != "no_zebra" or t not in ZEBRA_TASKS)]
        draws = rng.integers(0, len(names), (20000, len(names)))
        scores = {}
        for method in methods:
            entries = [by[method, t] for t in names]
            scores[method] = np.array([r[key] for r in entries])
            lines.append(dict(group=group, method=method, tasks=len(names),
                              **{k: np.mean([r[k] for r in entries]) for k in entries[0]
                                 if k not in ("method", "task")}))
        focus = {"cases": ("ac", "full"), "probe": ("aggregate", "interaction", "neural"),
                 "reuse": ("cycle", "change", "neural_vote", "episode", "transport"),
                 "pair": ("pair", "random")}[role]
        for method in focus:
            for control in methods:
                if method == control:
                    continue
                d = scores[method] - scores[control]
                lo, hi = np.quantile(d[draws].mean(1), [.025, .975])
                gain = d if key == "accuracy" else -d
                contrasts.append(dict(group=group, metric=key, method=method, control=control,
                                      difference=d.mean(), low=lo, high=hi,
                                      wins=sum(gain > 1.e-12), ties=sum(abs(gain) <= 1.e-12),
                                      losses=sum(gain < -1.e-12)))
    for m in methods:
        print(f"{m:25}", "  ".join(f"{v:.5f}" for r in lines if r["method"] == m
                                    for v in [r.get("accuracy", r.get("rmse"))]))
    return lines, contrasts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--role", choices=("probe", "cases", "pair", "reuse"), required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    records.check_study(args.study)
    out = records.RESULTS / "t1" / args.study
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(args.study, args.role, t, s) for t in gap.stems() for s in sg.EVAL_SEEDS]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, jobs))
    rows = [r for data, _ in results for r in data]
    tasks = aggregate(rows)
    summary, pairs = summarize(tasks, args.role)
    for name, data in (("seeds", rows), ("diagnostics", [d for _, d in results]), ("tasks", tasks),
                       ("summary", summary), ("paired", pairs)):
        gap.write_csv(out / f"{name}.csv", data)
