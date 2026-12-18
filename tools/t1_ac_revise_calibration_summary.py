"""Validate and aggregate both reuse backbones from recorded feedback simulations."""
from __future__ import annotations

import argparse
from collections import Counter
import math
from statistics import mean

import numpy as np

from model.common import tracking
from model.t1 import records, ac_revise_calibration as cal
from tools import t1_ac_revise_calibration as cc, t1_ac_revise as sim
from tools import t1_ac_pair_rf as rf, t1_ac_oof as oo, t1_ac_pair_summary as pair
from tools import t1_sota_gap as gap, t1_paper_main_table as paper


def read_seed(study, task, seed, root=None):
    src, cfg, meta, early, later = cc.sources(task, seed, root)
    fit = oo.required(rf.key(study, task, seed, "fit"), cfg, root, False)
    u = oo.required(rf.key(study, task, seed, "forecast"), rf.identity(fit), root)
    target_unit = oo.required(rf.key(cc.FIRST, task, seed, "score"), rf.identity(src["revised"]), root)
    expected = dict(forecast=rf.identity(u), targets=rf.identity(target_unit))
    s = oo.required(rf.key(study, task, seed, "score"), expected, root, False)
    hit = u.array("hit")
    if not np.isin(hit, (0, 1)).all() or hit.shape != later.shape:
        raise ValueError("Invalid hit set")
    selection = records.record(fit, "selection")
    feedback = sim.load_feedback(src["proposal"])
    prefix, future = cc.base_by_stage(src, feedback, early, later)
    y = src["fixed"].array("test_target")
    np.testing.assert_array_equal(src["revised"].array("verified_prefix"), y[early])
    np.testing.assert_array_equal(target_unit.array("target"), y[later])
    truth = cal.target(y[early], prefix["correct"].shape[1])
    state = fit.load_state("residual", map_location="cpu")
    if tracking.state_digest(state) != fit.states()["residual"]["state_sha256"]:
        raise ValueError("Residual digest mismatch")
    residual = np.concatenate([truth - prefix[name] for name in cal.SOURCES], axis=1)
    np.testing.assert_array_equal(residual, state["values"].numpy())
    pred = {a: u.array(a) for a in cc.ARMS}
    for name in cal.SOURCES:
        np.testing.assert_array_equal(pred[name + "_frozen"], future[name])
        for k, v in selection[name].items():
            if not v["alpha"]:
                np.testing.assert_array_equal(pred[name+"_"+k], future[name])
            elif v["alpha"] not in cal.STEPS or v["kernel"] not in cal.KERNELS:
                raise ValueError("Unrecognised update")
    kind = task.split("__")[0]
    result = cc.metrics(pred, y[later], kind, meta["scale"], hit.astype(bool))
    if result != records.record(s, "scores"):
        raise ValueError("Score mismatch")
    rows = []
    for region, by_arm in result.items():
        row = dict(task=task, seed=seed, region=region, task_type=kind, split=meta["split_sha256"],
                   scale=meta["scale"], n_prefix=len(early), n=by_arm["n"])
        for a in cc.ARMS:
            m = by_arm.get(a, {})
            for key in ("err", "wrong", "changed", "helped", "harmed"):
                row[a+"_"+key] = m.get(key)
        rows.append(row)
    choices = [dict(task=task, seed=seed, source=name, method=k, **v)
               for name in cal.SOURCES for k, v in selection[name].items()]
    return rows, choices


def summarize_region(rows, region):
    tasks, cells = {}, {}
    for t in sorted(set(r["task"] for r in rows)):
        h = [r for r in rows if r["task"] == t and r["region"] == region]
        if sorted(r["seed"] for r in h) != list(sim.SEEDS):
            raise ValueError(f"Missing or duplicate seed at {t}")
        cls = h[0]["task_type"] == "classification"
        d = dict(task=t, task_type=h[0]["task_type"], region=region, n=sum(r["n"] for r in h),
                 complete=all(r["n"] for r in h))
        for a in cc.ARMS:
            d[a] = mean(r[a+"_err"] for r in h) if d["complete"] else None
            d[a+"_accuracy_pct"] = 100 * (1 - d[a]) if cls and d["complete"] else None
            for k in ("changed", "helped", "harmed"):
                d[a+"_"+k] = sum(r[a+"_"+k] or 0 for r in h)
            if d["complete"]:
                cells[a,t] = {r["seed"]: dict(err=r[a+"_err"], raw=r[a+"_err"], wrong=r[a+"_wrong"],
                                               n=r["n"]) for r in h}
        tasks[t] = d
    summary = []
    for scope in ("all", "classification", "regression"):
        group = [t for t in tasks if scope == "all" or tasks[t]["task_type"] == scope]
        if not group:
            continue
        for name in cal.SOURCES:
            for a in cal.STRATEGIES[1:]:
                arm, ref = name+"_"+a, name+"_frozen"
                row = pair._compare(tasks, cells, scope, group, arm, ref)
                row["region"] = region
                row["n_records"] = sum(tasks[t]["n"] for t in group)
                for k in ("changed", "helped", "harmed"):
                    row[k] = sum(tasks[t][arm+"_"+k] for t in group) if scope != "all" else None
                for unused in ("p_holm_29", "holm_29_family_size"):
                    del row[unused]
                summary.append(row)
    return list(tasks.values()), summary


def summarize(study, root=None):
    records.check_study(study, root)
    rows, choices, tasks, table = [], [], [], []
    for t in gap.stems():
        for seed in sim.SEEDS:
            block, tune = read_seed(study, t, seed, root)
            rows.extend(block)
            choices.extend(tune)
    for region in cc.REGIONS:
        subset, tests = summarize_region(rows, region)
        tasks.extend(subset)
        table.extend(tests)
    # Exclude by-construction identities (local outside the support set) only.
    adj = paper.holm({j: r["p"] if math.isfinite(r["p"]) else 1. for j, r in enumerate(table)
                      if not (r["region"] == "rest" and r["arm"].endswith("_local"))})
    for i, r in enumerate(table):
        r.update(p_holm=adj.get(i), holm_family_size=len(adj))
    out = records.RESULTS / "t1" / study
    out.mkdir(exist_ok=True, parents=True)
    for name, values in (("seeds", rows), ("choices", choices), ("tasks", tasks), ("summary", table)):
        gap.write_csv(out / (name + ".csv"), values)
    for a in cal.SOURCES:
        for k in cal.STRATEGIES[1:]:
            print(a, k, Counter(r["kernel"] for r in choices if r["source"] == a and r["method"] == k))
    for r in table:
        if r["scope"] == "all":
            print(r["region"], r["arm"], r["n_tasks"], r["n_records"],
                  "accuracy_pct", r["accuracy_pct"], "accuracy_delta_pp", r["accuracy_delta_pp"],
                  "rmse", r["rmse"], "rmse_delta", r["rmse_delta"], "wtl", r["wtl"], "p_holm", r["p_holm"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    summarize(parser.parse_args().study)
