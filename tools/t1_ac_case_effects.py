"""Validation-only selection and independent case/randomization controls."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit_release as release, ac_case_effects as ce, records, sota_gap as sg
from tools import t1_sota_gap as gap, t1_ac_pair_rf as rf, t1_ac_oof as oo
from tools.t1_ac_contrast import STUDY as DELTA

PLAIN = "ac_effect_20261217"
HYBRID = "ac_hybrid_20261217"
CONFIG = dict(
    version=1,
    shrink=1.0,
    base_mass=0.35,
    pilot_loss="squared",
    fixed_strength=0.75,
    hybrid_floor=0.35,
    permutation="fixed_case_label_and_estimate",
)


def load_inputs(task, seed, hybrid):
    e = release._entry(task, seed, None)
    keys = dict(
        delta=(DELTA, "fit"),
        corr=(oo.CENTERED_STUDY, "correction"),
        old=(oo.CENTERED_STUDY, "eval"),
        neural=("ac_ncdh_20261217", "eval"),
        multi=("ac_mv_20261217", "eval"),
    )
    if hybrid:
        keys["extern"] = ("ac_views_20261217", "views")
    src = dict(base=rf.source_unit(e, None))
    for name, (study, role) in keys.items():
        src[name] = oo.required(rf.key(study, task, seed, role))
    meta = records.record(src["delta"], "row")
    if src["delta"].config["source"] != e:
        raise ValueError("Wrong source")
    if records.record(src["base"], "row")["split_sha256"] != meta["split_sha256"]:
        raise ValueError("Split mismatch")
    if hybrid:
        ext = records.record(src["extern"], "row")
        if ext["split_sha256"] != meta["split_sha256"] or ext["scale"] != meta["scale"]:
            raise ValueError("Different teacher source")
    return src


def inputs(src, part, cls):
    def array(name, field):
        return src[name].array(part + "_" + field)

    target = array("base", "target")
    vote = array("delta", "vote")
    np.testing.assert_array_equal(vote, array("base", "prediction"))
    for name in ("multi", "neural"):
        np.testing.assert_array_equal(array(name, "target").ravel(), target.ravel())
        np.testing.assert_allclose(array(name, "base"), vote, atol=1.0e-6, rtol=1.0e-6)
    chosen = records.record(src["corr"], "selection")["correct"]
    correct = vote if chosen == "base" else array("corr" if part == "validation" else "old", chosen)
    if part == "test":
        np.testing.assert_array_equal(correct, array("old", "correct"))
    orig = dict(base=vote, correct=correct, neural=array("neural", "neural"), multi=array("multi", "multi"))
    estimates = array("delta", "estimate")
    anchors = array("delta", "anchors")
    perm_anchors = array("delta", "perm_anchors")
    names = records.record(src["delta"], "row")["heads"]
    external = {}
    if "extern" in src:
        e = records.record(src["extern"], "row")
        external = {k: array("extern", k) for k in e["methods"]}
        ext = np.stack([external[k + "_top5"] for k in e["heads"]], axis=1)
        estimates = np.concatenate((estimates, ext), axis=1)
        anchors = np.concatenate((anchors, array("extern", "anchors")), axis=1)
        perm_anchors = np.concatenate((perm_anchors, array("extern", "perm_anchors")), axis=1)
        names = names + e["heads"]
    anchored = ce.anchored(vote, estimates, anchors, names, cls)
    perm = ce.anchored(array("delta", "perm_vote"), estimates, perm_anchors, names, cls)
    standalone = {name: estimates[:, j] for j, name in enumerate(names)}
    return dict(orig=orig, anchored=anchored, perm=perm, standalone=standalone, external=external), target


def fit(v, y, cls):
    base = v["orig"]["base"]
    anchored = v["anchored"]
    standalone = v["standalone"]
    w = dict(
        anchor=ce.pilot(anchored, y, cls),
        raw=ce.solve(standalone, y, cls),
        blend=ce.pilot(dict(base=base, **standalone), y, cls),
        joint=ce.pilot({**anchored, **v["orig"]}, y, cls, mass=0.2),
    )
    fixed = {k: 0.75 * a for k, a in w["raw"].items()}
    w["fixed"] = dict(base=0.25, **fixed)
    if v["external"]:
        teachers = {k: v["external"][k] for k in ("catboost_top5", "tabm_top5", "tabpfn8")}
        w["prior"] = ce.solve(teachers, y, cls)
        w["guided"] = ce.pilot(dict(base=base, **teachers), y, cls)
    return w


def predict(v, w):
    orig, a, f = v["orig"], v["anchored"], v["standalone"]
    base = orig["base"]
    preds = dict(
        **orig,
        **v["external"],
        anchor=ce.apply(w["anchor"], a),
        permuted=ce.apply(w["anchor"], v["perm"]),
        raw=ce.apply(w["raw"], f),
        fixed=ce.apply(w["fixed"], a),
        blend=ce.apply(w["blend"], dict(base=base, **f)),
        joint=ce.apply(w["joint"], {**a, **orig}),
    )
    if v["external"]:
        preds["prior"] = ce.apply(w["prior"], v["external"])
        preds["guided"] = ce.apply(w["guided"], dict(base=base, **v["external"]))
        preds["mixed"] = 0.35 * preds["joint"] + 0.65 * preds["prior"]
    return preds


def evaluate(job, replay=False):
    study, t, s = job
    src = load_inputs(t, s, study == HYBRID)
    cfg = dict(protocol=CONFIG, sources={k: rf.identity(u) for k, u in src.items()})
    kind = sg.task_type_of(t)
    cls = kind == "classification"
    key = rf.key(study, t, s, "eval")

    def calculate(unit=None):
        if unit:
            unit.load_resume()
        v, y = inputs(src, "validation", cls)
        w = fit(v, y, cls)
        if unit:
            unit.log_record("weights", w)
        scores = {}
        for part, (row, target) in (("validation", (v, y)), ("test", inputs(src, "test", cls))):
            preds = predict(row, w)
            if unit:
                unit.log_array(part + "_target", target)
            for k, p in preds.items():
                if not np.isfinite(p).all() or p.shape != row["orig"]["base"].shape:
                    raise ValueError(k)
                if unit:
                    unit.log_array(part + "_" + k, p)
                if part == "test":
                    scores[k] = sg.score_rows(p, target, kind)
        if unit:
            meta = records.record(src["delta"], "row")
            unit.log_record("meta", meta)
            unit.log_record("scores", scores)
            unit.log_final({k: x["err"] for k, x in scores.items()})
        return scores, w

    with threadpool_limits(limits=1):
        if replay:
            a = oo.required(key, cfg)
            scores, w = calculate()
            for k, r in scores.items():
                np.testing.assert_allclose(r["err"], records.record(a, "scores")[k]["err"], atol=1.0e-10)
                p = a.array("test_" + k)
                np.testing.assert_allclose(
                    sg.score_rows(p, a.array("test_target"), kind)["err"], r["err"], atol=1.0e-10
                )
            return scores
        gap.ensure(key, cfg, calculate)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True, choices=[PLAIN, HYBRID])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--replay", action="store_true")
    args = ap.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s) for t in (args.tasks or gap.stems()) for s in sg.EVAL_SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        runs = [pool.submit(evaluate, j, args.replay) for j in jobs]
        for f in runs:
            f.result()
    print("complete", len(jobs))


if __name__ == "__main__":
    main()
