"""Reproduce validation choices, score matched controls and verify deployed inference."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit, ac_case_effects as ce, records, sota_gap as sg
from tools import t1_ac_case_effects as driver
from tools.t1_ac_oof import required
from tools.t1_ac_pair_rf import identity, key
from tools import t1_sota_gap as gap

STUDY = "ac_controls_20261217"
CHECKS = dict(version=1, matched=True, shuffled="retain_vote", without_trees=True, beta=0.75)


def reproduce(task, seed, hybrid):
    study = driver.HYBRID if hybrid else driver.PLAIN
    src = driver.load_inputs(task, seed, hybrid)
    unit = required(
        key(study, task, seed, "eval"),
        dict(protocol=driver.CONFIG, sources={k: identity(v) for k, v in src.items()}),
    )
    cls = task.startswith("classification")
    val, y = driver.inputs(src, "validation", cls)
    w = driver.fit(val, y, cls)
    saved = records.record(unit, "weights")
    for name, a in w.items():
        np.testing.assert_allclose([saved[name][k] for k in a], list(a.values()), rtol=1.0e-8, atol=1.0e-8)
    np.testing.assert_array_equal(src["old"].array("test_target").ravel(), unit.array("test_target").ravel())
    rows = dict(validation=val, test=driver.inputs(src, "test", cls)[0])
    for part, value in rows.items():
        np.testing.assert_array_equal(unit.array(part + "_target"), src["base"].array(part + "_target"))
        for name, pred in driver.predict(value, saved).items():
            np.testing.assert_allclose(pred, unit.array(part + "_" + name), rtol=1.0e-10, atol=1.0e-10)
    return src, unit, saved, rows


def fit_control(v, target, cls):
    old = v["orig"]
    direct = v["standalone"]
    smooth = {k: x for k, x in direct.items() if k not in ("extra", "boost")}
    return dict(
        reweight=ce.pilot({**direct, **old}, target, cls, mass=0.2), smooth=ce.solve(smooth, target, cls)
    )


def controls(w, fit, row, src, part, cls):
    base = row["orig"]["base"]
    a = row["anchored"]
    direct = row["standalone"]
    raw = ce.apply(w["raw"], direct)
    d = src["delta"]
    names = records.record(d, "row")["heads"]
    perm = ce.anchored(base, d.array(part + "_estimate"), d.array(part + "_perm_anchors"), names, cls)
    return dict(
        same=0.25 * base + 0.75 * raw,
        same_anchor=ce.apply(w["anchor"], dict(base=base, **direct)),
        same_joint=ce.apply(w["joint"], {**direct, **row["orig"]}),
        reweight=ce.apply(fit["reweight"], {**direct, **row["orig"]}),
        no_trees=0.25 * base + 0.75 * ce.apply(fit["smooth"], a),
        perm_effect=ce.apply(w["fixed"], perm),
        perm_fixed=ce.apply(w["fixed"], row["perm"]),
    )


def job(args):
    study, task, seed = args
    kind = sg.task_type_of(task)
    cls = kind == "classification"
    p = required(key(driver.PLAIN, task, seed, "eval"), arrays=False)
    h = required(key(driver.HYBRID, task, seed, "eval"), arrays=False)
    config = dict(plain=identity(p), hybrid=identity(h), checks=CHECKS)

    def compute(run):
        run.load_resume()
        src, unit, w, rows = reproduce(task, seed, False)
        reproduce(task, seed, True)
        fit = fit_control(rows["validation"], unit.array("validation_target"), cls)
        run.log_record("weights", fit)
        scores = {}
        for part, row in rows.items():
            for name, value in controls(w, fit, row, src, part, cls).items():
                run.log_array(part + "_" + name, value)
                if part == "test":
                    scores[name] = sg.score_rows(value, unit.array("test_target"), kind)
        run.log_record("scores", scores)
        run.log_final({k: v["err"] for k, v in scores.items()})

    with threadpool_limits(limits=1):
        gap.ensure(key(study, task, seed, "controls"), config, compute)

        def deploy(run):
            run.load_resume()
            model = ac_audit.load_reuse(task, seed, method="fixed")
            _, data = ac_audit.load_with_data(task, seed)
            full = required(key(driver.PLAIN, task, seed, "eval"))
            result = {}
            for part, X in (("validation", data.X_val), ("test", data.X_test)):
                saved = full.array(part + "_fixed")
                actual = model.predict(X)
                if not np.isfinite(actual).all() or saved.shape != actual.shape:
                    raise ValueError("Invalid deployment result")
                delta = np.abs(actual - saved)
                expect = full.array(part + "_target")
                score = sg.score_rows(actual, expect, kind)
                result[part + "_diff"] = float(delta.max())
                result[part + "_changed"] = int((delta.max(1) > 1.0e-5).sum())
                result[part + "_flips"] = int((actual.argmax(1) != saved.argmax(1)).sum()) if cls else 0
                result[part + "_err"] = score["err"]
                run.log_array(part + "_fixed", actual)
            run.log_record("replay", result)
            run.log_final(result)

        gap.ensure(key(study, task, seed, "replay"), dict(version=1, model=identity(p)), deploy)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tasks", nargs="+")
    args = ap.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s) for t in (args.tasks or gap.stems()) for s in sg.EVAL_SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for _ in pool.map(job, jobs):
            pass


if __name__ == "__main__":
    main()
