"""Replay AC-Audit using only the ten cases saved in the Pair-RF context.

Keep the frozen query estimates, functions and blend weights. Report exact
agreement with the full prediction separately from predictive accuracy.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.common import tracking
from model.t1 import ac_audit as ac, ac_audit_release as release, ac_case_effects as ce
from model.t1 import ac_contrast as cc, records, sota_gap as sg
from tools import t1_ac_case_effects as driver, t1_ac_pair_rf as rf, t1_sota_gap as gap
from tools.t1_ac_oof import required


def truncate(ids, w, labels, case_values, query, names, weights, cls):
    """Use the same shortlist and renormalized weights for vote and adaptation."""
    if ids.shape != w.shape or ids.shape[0] != len(query) or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError("Invalid shortlist weights or shape")
    if ids.min() < 0 or ids.max() >= len(labels) or np.any(np.diff(np.sort(ids, axis=1), axis=1) == 0):
        raise ValueError("Invalid or repeated case ID")
    np.testing.assert_allclose(w.sum(1), 1., atol=1e-12, rtol=0)
    vote = np.einsum("bk,bkc->bc", w, labels[ids])
    projected = np.einsum("bk,bkjc->bjc", w, case_values[ids])
    options = ce.anchored(vote, query, projected, names, cls)
    return dict(base=vote, fixed=ce.mixture(options, weights))


def fidelity(full, short, target, cls, scale):
    if full.shape != short.shape or not (np.isfinite(full).all() and np.isfinite(short).all()):
        raise ValueError("Invalid predictions")
    if cls:
        a, b = full.argmax(1), short.argmax(1)
        y = target.reshape(-1)
        return dict(em_at_10_pct=100 * float(np.mean(a == b)),
                    full_accuracy_pct=100 * float(np.mean(a == y)),
                    top10_accuracy_pct=100 * float(np.mean(b == y)))

    def rmse(p):
        return float(np.sqrt(np.mean((p.ravel() - target.ravel()) ** 2))) * scale

    return dict(mean_abs_change=float(np.mean(np.abs(short - full))) * scale,
                full_rmse=rmse(full), top10_rmse=rmse(short))


def job(args):
    study, task, seed, summarize = args
    entry = release._entry(task, seed, None)
    source = rf.load_context("ac_pair_20261217", entry, None)
    pred = required(rf.key(driver.PLAIN, task, seed, "eval"), arrays=not summarize)
    config = dict(version=1, k=rf.K, context=rf.identity(source), predictions=rf.identity(pred))
    key = rf.key(study, task, seed, "fidelity")

    def compute(run):
        run.load_resume()
        model = ac.load_reuse(task, seed, method="fixed")
        delta = required(rf.key(driver.DELTA, task, seed, "fit"))
        ctx = rf.itc.numpy_state(source.load_state("context"))
        part = ctx["test"]
        meta = records.record(pred, "meta")
        cls = sg.task_type_of(task) == "classification"
        target = pred.array("test_target")
        if (meta["split_sha256"] != records.record(source, "row")["split_sha256"]
                or part["indices"].shape != (len(target), rf.K)
                or list(model.fitted) != meta["heads"]):
            raise ValueError("Mismatched split, shortlist or function order")
        np.testing.assert_array_equal(target.ravel(), part["target"].ravel())
        np.testing.assert_array_equal(pred.array("test_base"), part["p0_all"])
        core = model.retriever.base
        np.testing.assert_array_equal(core.labels[:core.case_count()].detach().numpy(), ctx["case_targets"])
        x = core.cases[:core.case_count()].detach().numpy().astype(np.float64)
        values = cc.values(model.fitted, x, x, cls)
        short = truncate(part["indices"], part["weights"], ctx["case_targets"], values,
                         delta.array("test_estimate"), model.fitted, model.weights, cls)
        np.testing.assert_allclose(short["base"], part["p0"], rtol=1e-10, atol=1e-10)
        row = dict(task=task, seed=seed, n=len(target))
        for method, p in short.items():
            run.log_array("top10_" + method, p)
            m = fidelity(pred.array("test_" + method), p, target, cls, meta["scale"])
            row.update({method + "_" + name: value for name, value in m.items()})
        run.log_record("metrics", row)
        run.log_final(records.numeric(row))

    if summarize:
        unit = required(key, config, arrays=False)
        if tracking.verify_run(unit.info.path):
            raise ValueError(key.run_id)
        return records.record(unit, "metrics")
    with threadpool_limits(limits=1):
        gap.ensure(key, config, compute)


def aggregate(rows):
    tasks = []
    for t in gap.stems():
        group = [r for r in rows if r["task"] == t]
        if sorted(r["seed"] for r in group) != list(sg.EVAL_SEEDS):
            raise ValueError(f"Missing or repeated seed for {t}")
        scores = {k: mean(r[k] for r in group) for k in group[0] if k not in ("task", "seed", "n")}
        tasks.append(dict(task=t, task_type=sg.task_type_of(t), **scores))
    summary = []
    for kind in ("classification", "regression"):
        group = [r for r in tasks if r["task_type"] == kind]
        scores = {k: mean(r[k] for r in group) for k in group[0] if k not in ("task", "task_type")}
        summary.append(dict(task_type=kind, n_tasks=len(group), **scores))
    return tasks, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s, args.summarize) for t in gap.stems() for s in sg.EVAL_SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(job, jobs))
    if args.summarize:
        tasks, summary = aggregate(rows)
        out = records.RESULTS / "t1" / args.study
        out.mkdir(parents=True, exist_ok=True)
        for name, table in (("seeds", rows), ("tasks", tasks), ("summary", summary)):
            gap.write_csv(out / (name + ".csv"), table)


if __name__ == "__main__":
    main()
