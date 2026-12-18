"""Check and summarize the retrospective feedback simulation from tracked units only."""
from __future__ import annotations

import argparse
import math
from statistics import mean

import numpy as np

from model.t1 import ac_revise as rev, records
from tools import t1_ac_revise as sim, t1_ac_pair_rf as rf, t1_ac_oof as oo
from tools import t1_ac_pair_summary as pair, t1_paper_main_table as paper, t1_sota_gap as gap


def read_seed(study, task, seed, root=None):
    cfg = sim.config(task, seed, root)
    old = oo.required(rf.key(oo.CENTERED_STUDY, task, seed, "eval"), cfg["correction"], root)
    base = records.record(old, "row")
    split = base["split_sha256"]
    p = oo.required(rf.key(study, task, seed, "propose"), dict(cfg, split=split), root)
    r = oo.required(rf.key(study, task, seed, "revise"), rf.identity(p), root)
    s = oo.required(rf.key(study, task, seed, "score"), rf.identity(r), root)
    saved = records.record(s, "row")
    targets = old.array("test_target")
    early, later = rev.partition(len(targets), seed)
    np.testing.assert_array_equal(p.array("prefix"), early)
    np.testing.assert_array_equal(p.array("future"), later)
    np.testing.assert_array_equal(r.array("verified_prefix"), targets[early])
    np.testing.assert_array_equal(s.array("target"), targets[later])
    f = sim.load_feedback(p)
    if base["correct_choice"] != cfg["choice"] or len(f["p"]) != len(early):
        raise ValueError("Wrong source prediction or feedback count")
    for name, indices in rev.request_sets(f["risk"], seed).items():
        np.testing.assert_array_equal(f[name], indices)
    preds = {a: r.array(a) for a in rev.ARMS}
    before = old.array("test_correct")
    drift = float(max(abs(before[early] - f["p"]).max(), abs(before[later] - preds["frozen"]).max()))
    meta = dict(n_train=base["n_train"], split_sha256=split, choice=cfg["choice"],
                n_prefix=len(early), budget=len(f["random"]), scale=base["scale"], replay_max=drift)
    row = sim.scores(task, seed, preds, targets[later], f, targets[early], meta)
    if row != saved:
        raise ValueError(f"Metrics mismatch for {task} {seed}")
    cls = row["task_type"] == "classification"
    for name, ids, prob in (("prefix", early, f["p"]), ("future", later, preds["frozen"])):
        ref = before[ids]
        row[name + "_replay_above_1em5"] = int((np.max(abs(ref - prob), axis=1) > 1e-5).sum())
        row[name + "_replay_changed"] = int(np.sum(ref.argmax(1) != prob.argmax(1))) if cls else None
        ref_score = sim.sota_gap.score_rows(ref, targets[ids], row["task_type"])
        actual = row["frozen" if name == "future" else "feedback_all"]
        row[name + "_score_shift"] = actual - ref_score["err"] * row["scale"]
    return row


def aggregate(rows):
    tasks, cells = {}, {}
    for t in sorted(set(r["task"] for r in rows)):
        h = [r for r in rows if r["task"] == t]
        if sorted(r["seed"] for r in h) != list(sim.SEEDS):
            raise ValueError("Missing or duplicate seeds")
        cls = h[0]["task_type"] == "classification"
        d = dict(task=t, task_type=h[0]["task_type"], choices="/".join(r["choice"] for r in h),
                 replay_max=max(r["replay_max"] for r in h))
        for field in ["n", "n_prefix", "budget"] + [f for f in h[0] if f.endswith(("_helped", "_harmed"))]:
            d[field] = sum(r[field] for r in h)
        for arm in (*rev.ARMS, "feedback_all", "feedback_active", "feedback_random"):
            d[arm] = mean(r[arm] for r in h)
            d[arm + "_wrong"] = sum(r[arm + "_wrong"] for r in h) if cls else None
            d[arm + "_accuracy_pct"] = (1. - d[arm]) * 100 if cls else None
            if arm in rev.ARMS:
                cells[arm, t] = {r["seed"]: dict(n=r["n"], err=r[arm], wrong=r[arm + "_wrong"],
                                                raw=r[arm]) for r in h}
        tasks[t] = d
    table = []
    for scope in ("all", "classification", "regression"):
        group = [t for t in tasks if scope == "all" or tasks[t]["task_type"] == scope]
        if not group:
            continue
        for a, b in sim.PAIRS:
            row = pair._compare(tasks, cells, scope, group, a, b)
            for unused in ("p_holm_29", "holm_29_family_size", "missing_tasks"):
                del row[unused]
            for field in ("helped", "harmed"):
                row[field] = sum(tasks[t][f"{a}_vs_{b}_{field}"] for t in group) if scope != "all" else None
            table.append(row)
    adj = paper.holm({i: r["p"] if math.isfinite(r["p"]) else 1. for i, r in enumerate(table)})
    for i, r in enumerate(table):
        r.update(p_holm=adj[i], holm_family_size=len(table))
    return list(tasks.values()), table


def summarize(study, root=None):
    records.check_study(study, root)
    rows = [read_seed(study, t, s, root) for t in gap.stems() for s in sim.SEEDS]
    tasks, summary = aggregate(rows)
    out = records.RESULTS / "t1" / study
    out.mkdir(exist_ok=True, parents=True)
    for name, group in (("seeds", rows), ("tasks", tasks), ("summary", summary)):
        gap.write_csv(out / (name + ".csv"), group)
    print("seeds", len(rows), "prefix", sum(r["n_prefix"] for r in rows), "future", sum(r["n"] for r in rows),
          "replay_max", max(r["replay_max"] for r in rows))
    for part in ("prefix", "future"):
        print(part, "above 1e-5", sum(r[part + "_replay_above_1em5"] for r in rows),
              "changed classifications", sum(r[part + "_replay_changed"] or 0 for r in rows),
              "max score difference", max(abs(r[part + "_score_shift"]) for r in rows))
    for kind in ("classification", "regression"):
        group = [r for r in tasks if r["task_type"] == kind]
        print(kind, "prefix", sum(r["n_prefix"] for r in group), "budget", sum(r["budget"] for r in group),
              "future", sum(r["n"] for r in group))
        for a in ("feedback_all", "feedback_active", "feedback_random", *rev.ARMS):
            print(a, "mean", mean(r[a] for r in group), "wrong", sum(r[a+"_wrong"] or 0 for r in group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    summarize(parser.parse_args().study)
