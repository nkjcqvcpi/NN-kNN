"""Retrospective Revise with bounded updates of the reuse weights.

Test labels are not available to propose(). Only the prefix from the separately
recorded feedback experiment is provided to update(). Score later rows only.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_case_effects as ce, records, sota_gap as sg
from tools import t1_ac_case_effects as driver, t1_ac_pair_summary as pair
from tools import t1_sota_gap as gap, t1_paper_main_table as paper
from tools.t1_ac_pair_rf import key, identity
from tools.t1_ac_oof import required

PREFIX_STUDY = "ac_rev_20261217"
ARMS = ("frozen", "pseudo", "verified", "bounded", "aligned", "joint")
PROTOCOL = dict(
    name="forward_weights_1",
    methods=list(ARMS),
    retained=0.5,
    reuse_base=0.25,
    prior_shrink=2.0,
    loss="Brier_or_MSE",
)
MATCH = "ac_rev_match_20261217"
MATCH_ARMS = ("frozen", "joint", "self_labels", "validation_only")


def recalibrate(row, y, old, cls):
    candidates = {**row["anchored"], **row["orig"]}
    updated = ce.solve(candidates, y, cls, shrink=2.0, prior={k: old.get(k, 0.0) for k in candidates})
    return {k: 0.5 * (old.get(k, 0.0) + w) for k, w in updated.items()}


def matched(valid, vy, prefix, checked, previous, cls):
    prediction = ce.apply(previous, prefix["anchored"])
    pseudo = prediction.argmax(1) if cls else prediction.ravel()
    return dict(
        frozen=previous,
        joint=recalibrate(prefix, checked, previous, cls),
        self_labels=recalibrate(prefix, pseudo, previous, cls),
        validation_only=recalibrate(valid, vy, previous, cls),
    )


def update(valid, vy, prefix, checked, previous, cls):
    """All arguments are validation/past feedback. Never accept a future stream."""
    pred = ce.apply(previous, prefix["anchored"])
    pseudo = pred.argmax(1) if cls else pred.ravel()

    def pool(answer):
        combined = {k: np.concatenate((p, prefix["standalone"][k])) for k, p in valid["standalone"].items()}
        target = np.r_[vy.ravel(), answer.ravel()]
        w = ce.solve(combined, target, cls)
        return dict(base=0.25, **{k: 0.75 * a for k, a in w.items()})

    result = dict(frozen=previous, pseudo=pool(pseudo), verified=pool(checked))
    result["bounded"] = {k: 0.5 * (v + result["verified"][k]) for k, v in previous.items()}
    adapted = prefix["anchored"]
    result["aligned"] = ce.solve(adapted, checked, cls, shrink=2.0, prior=previous)
    result["joint"] = recalibrate(prefix, checked, previous, cls)
    return result


def take(row, idx):
    return {g: {k: v[idx] for k, v in row[g].items()} for g in ("orig", "standalone", "anchored")}


def propose(rows, w):
    pool = {**rows["anchored"], **rows["orig"]}
    return {k: ce.apply(a, pool) for k, a in w.items()}


def execute(job):
    study, t, s, replay = job
    adjust = matched if study == MATCH else update
    methods = MATCH_ARMS if study == MATCH else ARMS
    protocol = dict(PROTOCOL, name="matched_joint_v1", methods=list(methods)) if study == MATCH else PROTOCOL
    kind = sg.task_type_of(t)
    cls = kind == "classification"
    src = driver.load_inputs(t, s, False)
    prev = required(key(driver.PLAIN, t, s, "eval"))
    order = required(key(PREFIX_STUDY, t, s, "propose"))
    feedback = required(key(PREFIX_STUDY, t, s, "revise"), identity(order))
    late = required(key(PREFIX_STUDY, t, s, "score"), identity(feedback))
    early, future = order.array("prefix"), order.array("future")
    if order.config["split"] != records.record(prev, "meta")["split_sha256"]:
        raise ValueError("Wrong feedback split")
    np.testing.assert_array_equal(np.sort(np.r_[early, future]), np.arange(len(prev.array("test_fixed"))))
    valid, vy = driver.inputs(src, "validation", cls)
    rows, _ = driver.inputs(src, "test", cls)
    old = records.record(prev, "weights")["fixed"]
    checked = feedback.array("verified_prefix")
    prior = take(rows, early)
    np.testing.assert_allclose(ce.apply(old, prior["anchored"]), prev.array("test_fixed")[early])

    def stage(role, cfg, compute):
        ref = key(study, t, s, role)
        if not replay:
            gap.ensure(ref, cfg, compute)
        return required(ref, cfg)

    def fit(unit):
        unit.load_resume()
        weights = adjust(valid, vy, prior, checked, old, cls)
        unit.log_record("weights", weights)
        unit.log_final(dict(prefix_size=len(checked)))

    fit_unit = stage(
        "revise",
        dict(protocol=protocol, source=identity(prev), order=identity(order), feedback=identity(feedback)),
        fit,
    )
    weights = records.record(fit_unit, "weights")

    def forecast(unit):
        unit.load_resume()
        for k, v in propose(take(rows, future), weights).items():
            unit.log_array(k, v)
        unit.log_final(dict(n=len(future)))

    pred = stage("predict", identity(fit_unit), forecast)
    if study == MATCH:
        ref = required(key("ac_rev3_20261217", t, s, "predict"))
        np.testing.assert_allclose(pred.array("joint"), ref.array("joint"), atol=1.0e-10)
    y = late.array("target")
    np.testing.assert_array_equal(y, prev.array("test_target")[future])
    np.testing.assert_allclose(pred.array("frozen"), prev.array("test_fixed")[future], atol=1e-10)

    def score(unit):
        unit.load_resume()
        scores = {k: sg.score_rows(pred.array(k), y, kind) for k in methods}
        unit.log_record("scores", scores)
        unit.log_final({k: v["err"] for k, v in scores.items()})

    scores = stage("score", dict(pred=identity(pred), target=identity(late)), score)
    if replay:
        ref = records.record(scores, "scores")
        fresh = adjust(valid, vy, prior, checked, old, cls)
        calc = propose(take(rows, future), fresh)
        row = dict(task=t, seed=s, n=len(y), feedback=len(early), task_type=kind)
        scale = records.record(prev, "meta")["scale"]
        for k, v in calc.items():
            np.testing.assert_allclose(pred.array(k), v, atol=1e-9, rtol=1e-9)
            sc = sg.score_rows(v, y, kind)
            np.testing.assert_allclose(ref[k]["err"], sc["err"], atol=1e-9)
            row[k], row[k + "_wrong"] = sc["err"] * scale, sc["wrong"]
            if cls:
                correct = v.argmax(1) == y.ravel()
                before = calc["frozen"].argmax(1) == y.ravel()
                row[k + "_helped"] = int((correct & ~before).sum())
                row[k + "_harmed"] = int((~correct & before).sum())
        return row


def report(study, rows):
    tasks, cells = {}, {}
    methods = MATCH_ARMS if study == MATCH else ARMS
    for t in gap.stems():
        g = [r for r in rows if r["task"] == t]
        assert len(g) == 3
        tasks[t] = dict(task=t, task_type=g[0]["task_type"])
        for k in methods:
            cells[k, t] = {r["seed"]: dict(err=r[k], wrong=r[k + "_wrong"], raw=r[k], n=r["n"]) for r in g}
            tasks[t][k] = mean(r[k] for r in g)
            if t.startswith("classification"):
                tasks[t][k + "_accuracy_pct"] = 100 * (1 - tasks[t][k])
    summary = []
    for scope in ("all", "classification", "regression"):
        names = [t for t in tasks if scope == "all" or tasks[t]["task_type"] == scope]
        pairs = [(k, "frozen") for k in methods[1:]]
        pairs += (
            [("joint", "self_labels"), ("joint", "validation_only")]
            if study == MATCH
            else [("verified", "pseudo")]
        )
        summary.extend(pair._compare(tasks, cells, scope, names, k, r) for k, r in pairs)
    adj = paper.holm({(r["scope"], r["arm"], r["reference"]): r["p"] for r in summary if np.isfinite(r["p"])})
    for r in summary:
        r.update(p_holm=adj.get((r["scope"], r["arm"], r["reference"])), holm_family_size=len(adj))
    out = records.RESULTS / "t1" / study
    out.mkdir(parents=True, exist_ok=True)
    for name, values in (("seeds", rows), ("tasks", list(tasks.values())), ("summary", summary)):
        gap.write_csv(out / (name + ".csv"), values)


def job(args):
    with threadpool_limits(limits=1):
        return execute(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s, args.summarize) for t in gap.stems() for s in sg.EVAL_SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(job, jobs))
    if args.summarize:
        report(args.study, rows)


if __name__ == "__main__":
    main()
