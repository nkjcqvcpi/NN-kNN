"""Query-level adaptation using cached AC-Audit neighborhoods.

The fitted retriever stays fixed. Its training neighborhoods exclude the row's
own ID but its representations have seen the training labels (no cross-fitting).
Only validation selects the variant, interpolation and optional identity.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("NNKNN_DEVICE", "cpu")
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.common import tracking
from model.t1 import ac_audit_release as release, records, sota_gap as sg
from model.t1.pairwise_adaptation import local_ridge_predict, metrics
from tools import t1_ac_pair_rf as pair, t1_insert_clean as itc, t1_sota_gap as gap

SOURCE = "ac_pair_20261217"
VARIANTS = {
    "query": dict(family="query", n_estimators=64, max_features=.7, min_samples_leaf=3, max_depth=16),
    "ridge01": dict(family="ridge", ridge=.1),
    "ridge1": dict(family="ridge", ridge=1.),
    "residual": dict(family="residual"),
}
ARMS = ("base", "query", "ridge", "residual", "adapt")
ALPHAS = (.25, .5, 1.)
PROTOCOL = dict(version=1, variants=VARIANTS, order=list(VARIANTS), alphas=list(ALPHAS),
                selection="validation_error_loss_order_identity_first", cross_fit=False)


def features(ctx, part):
    """One row per query. All case-label summaries use the query's neighbors."""
    q, i, w = part["query_z"], part["indices"], part["weights"]
    center = np.empty_like(q)
    for start in range(0, len(q), 512):
        sl = slice(start, start + 512)
        center[sl] = np.einsum("nk,nkd->nd", w[sl], ctx["case_z"][i[sl]])
    y = ctx["case_targets"][i]
    spread = (w[..., None] * (y - part["p0"][:, None, :]) ** 2).sum(1)
    return np.column_stack((q, q-center, part["p0_all"], part["p0"], y[:, 0], spread,
                            part["mass"], w[:, 0], (w*w).sum(1))).astype(np.float32)


def check_train(ctx):
    part = ctx["train"]
    n = len(ctx["case_targets"])
    own = part["indices"] == np.arange(n)[:, None]
    if part["weights"][own].any() or np.any(part["weights"] < 0):
        raise ValueError("Invalid leave-one-out neighbors")
    np.testing.assert_allclose(part["weights"].sum(1), 1., atol=1e-8)
    target = ctx["case_targets"]
    if ctx["task_type"] == "classification":
        target = target.argmax(1)
    np.testing.assert_array_equal(target.reshape(n), part["target"].reshape(n))


def fit(ctx, variant, seed):
    cfg = VARIANTS[variant].copy()
    family = cfg.pop("family")
    if family == "query":
        from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
        constructor = ExtraTreesClassifier if ctx["task_type"] == "classification" else ExtraTreesRegressor
        model = constructor(**cfg, random_state=seed, n_jobs=1)
        return model.fit(features(ctx, ctx["train"]), ctx["train"]["target"].reshape(-1))
    if family == "residual":
        return ctx["case_targets"].astype(np.float64) - ctx["train"]["p0_all"]
    # The local ridge coefficients are fitted per held-out query on the
    # retrieved training cases. The case store is bound by the context digest.
    return cfg


def predict(ctx, part, variant, state):
    kind = ctx["task_type"]
    family = VARIANTS[variant]["family"]
    if family == "query":
        x = features(ctx, part)
        if kind == "classification":
            pred = np.zeros_like(part["p0_all"], dtype=np.float64)
            pred[:, state.classes_.astype(int)] = state.predict_proba(x)
        else:
            pred = state.predict(x)[:, None]
    elif family == "ridge":
        pred = local_ridge_predict(ctx, part, state["ridge"])
    else:
        delta = (part["weights"][..., None] * state[part["indices"]]).sum(1)
        pred = part["p0_all"] + delta
        if kind == "classification":
            pred = np.maximum(pred, 0.)
            pred /= pred.sum(1, keepdims=True)
    if pred.shape != part["p0_all"].shape or not np.isfinite(pred).all():
        raise ValueError("Invalid adaptation output")
    return pred


def blend(base, pred, alpha):
    return (1.-alpha)*base + alpha*pred


def decision(val, kind, predictions):
    base = val["p0_all"]
    options = []

    def add(family, variant, alpha, pred):
        score = sg.score_rows(pred, val["target"], kind)
        options.append(dict(family=family, variant=variant, alpha=alpha, **score))

    add("base", "base", 0., base)
    for variant, cfg in VARIANTS.items():
        for alpha in ALPHAS:
            add(cfg["family"], variant, alpha, blend(base, predictions[variant], alpha))
    ranked = sorted(options, key=lambda r: (r["err"], r["loss"]))
    winners = {arm: next(r for r in ranked if r["family"] == arm) for arm in ARMS[:-1]}
    winners["adapt"] = ranked[0]
    return dict(options=options, winners=winners)


def evaluate(ctx, part, selection, states):
    preds = {"base": part["p0_all"]}
    for arm in ARMS[1:-1]:
        row = selection["winners"][arm]
        v = row["variant"]
        preds[arm] = blend(preds["base"], predict(ctx, part, v, states[v]), row["alpha"])
    preds["adapt"] = preds[selection["winners"]["adapt"]["family"]]
    return preds


def score(meta, part, kind, preds, selection):
    best = selection["winners"]["adapt"]
    change = metrics(preds["adapt"], part["target"], kind, preds["base"])
    row = dict(meta, n=len(part["target"]), mass=float(part["mass"].mean()),
               winner=best["family"], choice=best["variant"], alpha=best["alpha"],
               helped=change["helped"], harmed=change["harmed"])
    for arm in ARMS:
        s = sg.score_rows(preds[arm], part["target"], kind)
        row[arm] = dict(test_error=s["err"]*meta["scale"], wrong=s["wrong"], n=s["n"])
    return row


def context(task, seed, root):
    entry = release._entry(task, seed, None)
    unit = pair.load_context(SOURCE, entry, root)
    state = unit.load_state("context")
    if tracking.state_digest(state) != unit.states()["context"]["state_sha256"]:
        raise ValueError("Context digest mismatch")
    ctx = itc.numpy_state(state)
    check_train(ctx)
    return unit, ctx


def config(unit):
    return dict(role="query_fit", context=pair.identity(unit), protocol=PROTOCOL)


def eval_config(unit):
    return dict(role="query_eval", fit=pair.identity(unit), protocol=PROTOCOL)


def fit_unit(study, task, seed, unit, ctx, root):
    def compute(run):
        run.load_resume()
        predictions = {}
        for variant in VARIANTS:
            state = fit(ctx, variant, seed)
            run.save_state(variant, records.pack(state))
            predictions[variant] = predict(ctx, ctx["val"], variant, state)
            run.log_array("validation_" + variant, predictions[variant])
        selection = decision(ctx["val"], ctx["task_type"], predictions)
        run.log_record("selection", selection)
        run.log_final({a: r["err"] for a, r in selection["winners"].items()})

    return gap.ensure(pair.key(study, task, seed, "query_fit"), config(unit), compute, root)


def restore(unit):
    return {v: records.unpack(unit.load_state(v)) for v in VARIANTS}


def run_seed(study, task, seed, root=None):
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        unit, ctx = context(task, seed, root)
        test = ctx.pop("test")
        fitted = fit_unit(study, task, seed, unit, ctx, root)

        def compute(run):
            run.load_resume()
            selection = records.record(fitted, "selection")
            preds = evaluate(ctx, test, selection, restore(fitted))
            row = score(records.record(unit, "row"), test, ctx["task_type"], preds, selection)
            run.log_record("row", row)
            run.log_array("test_target", test["target"])
            for arm, pred in preds.items():
                run.log_array("test_" + arm, pred)
            run.log_final({arm: row[arm]["test_error"] for arm in ARMS})

        result = gap.ensure(pair.key(study, task, seed, "query_eval"), eval_config(fitted), compute, root)
        print(f"[scored] {task} s{seed} " + json.dumps(records.record(result, "row")), flush=True)


def read_seed(study, task, seed, root=None):
    """Replay the validation choice and each reported test score without training."""
    def read(role, cfg):
        key = pair.key(study, task, seed, role)
        u = tracking.load_unit(key, config=cfg, root=root)
        if u is None:
            raise FileNotFoundError(key.run_id)
        issues = tracking.verify_run(u.info.path)
        if issues:
            raise ValueError(f"{key.run_id}: {issues}")
        return u

    unit, ctx = context(task, seed, root)
    source = pair.source_unit(release._entry(task, seed, None), root)
    for part, prefix in (("val", "validation"), ("test", "test")):
        np.testing.assert_array_equal(ctx[part]["target"], source.array(prefix + "_target"))
        np.testing.assert_array_equal(ctx[part]["p0_all"], source.array(prefix + "_prediction"))
    fitted = read("query_fit", config(unit))
    stored = records.record(fitted, "selection")
    val = {v: fitted.array("validation_" + v) for v in VARIANTS}
    selected = decision(ctx["val"], ctx["task_type"], val)
    for arm, winner in selected["winners"].items():
        saved = stored["winners"][arm]
        if (winner["variant"], winner["alpha"]) != (saved["variant"], saved["alpha"]):
            raise ValueError("Validation decision mismatch")
    result = read("query_eval", eval_config(fitted))
    test = ctx.pop("test")
    np.testing.assert_array_equal(test["target"], result.array("test_target"))
    with threadpool_limits(limits=1):
        preds = evaluate(ctx, test, selected, restore(fitted))
    row = score(records.record(unit, "row"), test, ctx["task_type"], preds, selected)
    saved = records.record(result, "row")
    for arm in ARMS:
        np.testing.assert_allclose(preds[arm], result.array("test_" + arm), rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(row[arm]["test_error"], saved[arm]["test_error"], rtol=1e-10)
    return dict(task=task, seed=seed, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--tasks", nargs="+")
    subset.add_argument("--plan", type=Path, help="JSON list of [task, seed, jobs], ignoring jobs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[50, 51, 52])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    records.check_study(args.study)
    if args.plan:
        queue = [(args.study, t, int(s)) for t, s, _ in json.loads(args.plan.read_text(encoding="utf-8"))]
    else:
        tasks = args.tasks or sorted({r["task"] for r in json.loads(release.MANIFEST.read_text())})
        queue = [(args.study, t, s) for t in tasks for s in args.seeds]
    if not queue or args.workers < 1 or args.study == SOURCE or len(queue) != len(set(queue)):
        parser.error("Use positive workers, a separate study and distinct splits")
    if args.workers == 1:
        for item in queue:
            run_seed(*item)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run_seed, *item) for item in queue]
            for f in futures:
                f.result()


if __name__ == "__main__":
    main()
