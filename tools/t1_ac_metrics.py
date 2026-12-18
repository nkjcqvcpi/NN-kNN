"""Score frozen AC-Audit case rankings, then join the recorded prediction results.

Run with --study on the evaluation hosts. Use --summarize on the host
holding every ranking unit and the released prediction units. The label
proxies and K values are those of the existing T1 protocol, section 18.3.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.common import tracking
from model.t1 import ac_audit_release as release, allcase_fix, records, sota_gap as sg
from tools import t1_sota_gap as gap, t1_sota_metrics as metrics
from tools.t1_ac_case_effects import PLAIN
from tools.t1_ac_pair_rf import key
from tools.t1_sota_stage2 import ZEBRA_TASKS


def config(entry):
    return dict(version=1, retriever=entry, ks=list(metrics.KS), rank="bias_minus_distance",
                tie="training_row_index", relevance="label_agreement_or_target_distance",
                regression_tolerance=metrics.REL_TOL, regression_gain="max(0,1-distance)")


@torch.no_grad()
def score_rankings(model, data):
    """Rank before the softmax to retain order even for underflowed weights."""
    n = len(data.y_train)
    step = allcase_fix.eval_rows(n, model.base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
    arrays = {name: [] for name in metrics.RET_METRICS}
    for start in range(0, len(data.X_test), step):
        batch = slice(start, start + step)
        scores = model.retrieve(data.X_test[batch])["scores"].cpu().numpy()
        if scores.shape != (len(data.X_test[batch]), n) or not np.isfinite(scores).all():
            raise ValueError("Invalid all-case scores")
        # Targets enter only after computing the ranking scores.
        rel, gain = metrics.relevance(data.y_test[batch], data.y_train, data.task_type)
        for name, values in metrics.rank_metrics(scores, rel, gain).items():
            arrays[name].append(values)
    return {name: np.concatenate(values) for name, values in arrays.items()}


def evaluate(job):
    study, task, seed = job
    entry = release._entry(task, seed, None)

    def compute(run):
        run.load_resume()
        model, data = release.load_with_data(task, seed)
        values = score_rankings(model, data)
        for name, array in values.items():
            run.log_array(name.replace("@", "_at_"), array)
        run.log_record("row", dict(task=task, seed=seed, split_sha256=gap.split_sha(data),
                                   n_train=len(data.y_train), n_test=len(data.y_test)))
        run.log_final({k.replace("@", "_at_"): v for k, v in metrics.mean_metrics(values).items()
                       if math.isfinite(v)})

    with threadpool_limits(limits=1):
        gap.ensure(key(study, task, seed, "ranking"), config(entry), compute)


def read_split(job):
    study, task, seed = job
    entry = release._entry(task, seed, None)
    rank = tracking.load_unit(key(study, task, seed, "ranking"), config=config(entry))
    pred = tracking.load_unit(key(PLAIN, task, seed, "eval"), config=None)
    for unit in (rank, pred):
        if unit is None or tracking.verify_run(unit.info.path):
            raise ValueError(f"Missing or corrupt unit for {task} seed {seed}")
    info = records.record(rank, "row")
    meta = records.record(pred, "meta")
    source = pred.config["sources"]["base"]
    if (source["unit"], source["digest"]) != (entry["source"], entry["result_digest"]):
        raise ValueError(f"Retrieval checkpoint differs from prediction source for {task} seed {seed}")
    y = pred.array("test_target")
    if ((info["task"], info["seed"], info["n_test"]) != (task, seed, len(y))
            or info["split_sha256"] != meta["split_sha256"]):
        raise ValueError(f"Mismatched release split for {task} seed {seed}")
    values = {m: rank.array(m.replace("@", "_at_")) for m in metrics.RET_METRICS}
    if any(a.shape != (len(y),) for a in values.values()):
        raise ValueError("Incorrect query coverage")
    kind = sg.task_type_of(task)
    row = dict(task=task, task_type=kind, seed=seed, **metrics.mean_metrics(values))
    for name in ("base", "fixed"):
        scores = metrics.prediction_metrics(pred.array("test_" + name), y, kind)
        err = 1 - scores["accuracy"] if kind == "classification" else scores["rmse"]
        np.testing.assert_allclose(err, records.record(pred, "scores")[name]["err"], rtol=1e-10, atol=1e-10)
        if kind == "classification":
            row[name + "_accuracy_pct"] = 100 * scores["accuracy"]
            row[name + "_em_pct"] = 100 * scores["em"]
        else:
            row[name + "_rmse"] = scores["rmse"] * meta["scale"]
            row[name + "_mae"] = scores["mae"] * meta["scale"]
            row[name + "_r2"] = scores["r2"]
    return row


def average(group):
    """Equal weights per split within task, then per task, keeping undefined query counts."""
    out = dict(queries=sum(r["queries"] for r in group))
    for name in group[0]:
        if name in ("task", "task_type", "seed", "queries") or name.endswith("__undefined"):
            continue
        vals = [r[name] for r in group]
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"Undefined split mean for {name}")
        out[name] = mean(vals)
        count = sum(r.get(name + "__undefined", 0) for r in group)
        if count:
            out[name + "__undefined"] = count
    return out


def aggregate(rows):
    tasks = []
    for task in gap.stems():
        group = [r for r in rows if r["task"] == task]
        if sorted(r["seed"] for r in group) != list(sg.EVAL_SEEDS):
            raise ValueError(f"Missing or duplicate seed for {task}")
        tasks.append(dict(task=task, task_type=sg.task_type_of(task), **average(group)))
    cls = [r for r in tasks if r["task_type"] == "classification"]
    reg = [r for r in tasks if r["task_type"] == "regression"]
    groups = dict(classification=cls, classification_without_zebra=[r for r in cls if r["task"] not in ZEBRA_TASKS],
                  regression=reg)
    summary = [dict(scope=k, n_tasks=len(g), **average(g)) for k, g in groups.items() if g]
    return tasks, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=2)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--plan", type=Path, help="JSON array of [task, seed] pairs for a worker host")
    mode.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    records.check_study(args.study)
    pairs = [(t, s) for t in gap.stems() for s in sg.EVAL_SEEDS]
    if args.plan:
        selected = [tuple(item) for item in json.loads(args.plan.read_text(encoding="utf-8"))]
        if not selected or len(set(selected)) != len(selected) or not set(selected) <= set(pairs):
            ap.error("Expected unique AC-Audit task and evaluation seed pairs")
        pairs = selected
    jobs = [(args.study, t, s) for t, s in pairs]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(read_split if args.summarize else evaluate, jobs))
    if args.summarize:
        tasks, summary = aggregate(rows)
        out = records.RESULTS / "t1" / args.study
        out.mkdir(parents=True, exist_ok=True)
        for name, table in (("seeds", rows), ("tasks", tasks), ("summary", summary)):
            gap.write_csv(out / (name + ".csv"), table)
        print("Verified", len(rows), "splits,", len(tasks), "tasks in", out)


if __name__ == "__main__":
    main()
