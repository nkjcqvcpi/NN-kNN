"""Matched ExtraTrees controls with and without neighbourhood features.

The same validation-selected interpolation with frozen retrieval is used
even in the query-only controls. The controls isolate the *adapter's* inputs.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.common import tracking
from model.t1 import records, sota_gap as sg
from tools import t1_ac_oof as oo, t1_ac_query_adapt as qa
from tools import t1_ac_pair_rf as rf, t1_sota_gap as gap, t1_paper_main_table as paper
from tools.t1_ac_pair_summary import prediction_metrics

ARMS = ("blind", "xonly", "common", "cross")
METHODS = ("base", "query", *ARMS)
STUDY = "ac_qctl_20261217"
OOF_STUDY = "ac_oad_20261217"


def feature(ctx, part, blind):
    return part["query_z"] if blind else qa.features(ctx, part)


def select(base, pred, target, kind):
    options = []
    for a in qa.ALPHAS:
        score = sg.score_rows(qa.blend(base, pred, a), target, kind)
        options.append(dict(alpha=a, err=score["err"], loss=score["loss"]))
    return min(options, key=oo.rank)


def predict(model, x, target_shape, kind):
    if kind == "regression":
        return model.predict(x)[:, None]
    p = np.zeros(target_shape)
    p[:, model.classes_.astype(int)] = model.predict_proba(x)
    return p


def compute_controls(run, contexts, original, seed):
    from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
    run.load_resume()
    kind = contexts["blind"]["task_type"]
    builder = ExtraTreesClassifier if kind == "classification" else ExtraTreesRegressor
    cfg = {k: v for k, v in qa.VARIANTS["query"].items() if k != "family"}
    selections, models = {}, {}
    for arm in ARMS:
        ctx = contexts[arm]
        train, val = ctx["train"], ctx["val"]
        blind = arm in ("blind", "xonly")
        if contexts["common"] is contexts["blind"] and arm in ("xonly", "common"):
            # Identical design for a raw-input release. Reuse the fitted estimator.
            model = models["blind"] if blind else records.unpack(original.load_state("query"))
        else:
            model = builder(**cfg, random_state=seed, n_jobs=1)
            model.fit(feature(ctx, train, blind), train["target"].reshape(-1))
            run.save_state(arm, records.pack(model))
        models[arm] = model
        pred = predict(model, feature(ctx, val, blind), val["p0_all"].shape, kind)
        selections[arm] = select(val["p0_all"], pred, val["target"], kind)
        run.log_array("val_" + arm, pred)
    run.log_record("selection", selections)
    run.log_final({a: v["err"] for a, v in selections.items()})


def references(task, seed, root):
    base = rf.load_context(oo.SOURCE, rf.release._entry(task, seed, None), root)
    raw = base if oo.raw_source(task, seed) == oo.SOURCE else oo.required(
        rf.key(oo.RAW_STUDY, task, seed, "ctx"), oo.context_config(base, []), root, False)
    folds = [oo.required(oo.folds.key(oo.FOLD_STUDY, task, seed, j),
                         oo.folds.config(task, seed, j), root, False) for j in range(oo.folds.FOLDS)]
    cross = oo.required(rf.key(OOF_STUDY, task, seed, "ctx"), oo.context_config(base, folds), root)
    query = oo.required(rf.key(oo.QUERY_STUDY, task, seed, "query_fit"), qa.config(base), root)
    ref = dict(original=base, common=raw, cross=cross, query=query)
    return ref, dict(algorithm="cross_et_v1", settings=qa.VARIANTS["query"], alphas=list(qa.ALPHAS),
                     inputs={k: rf.identity(v) for k, v in ref.items()})


def run_one(study, task, seed, root=None, *, replay=False):
    refs, config = references(task, seed, root)
    a = rf.itc.numpy_state(refs["original"].load_state("context"))
    data = oo.audit_final_data.load(task, seed)
    b = a if refs["original"] is refs["common"] else oo.shared_context(refs["common"], data)
    c = oo.shared_context(refs["cross"], data)
    fold = refs["cross"].array("fold_ids")
    np.testing.assert_array_equal(fold, sg.folds(data.y_train, data.task_type, seed, oo.folds.FOLDS))
    if np.any(fold[c["train"]["indices"]] == fold[:, None]):
        raise ValueError("Same-fold neighbour in cross")
    contexts = dict(blind=a, xonly=b, common=b, cross=c)
    for part in ("train", "val", "test"):
        np.testing.assert_array_equal(b[part]["query_z"], c[part]["query_z"])
        np.testing.assert_array_equal(a[part]["target"], c[part]["target"])
        if part != "train":
            for field in ("indices", "weights", "mass", "p0", "p0_all"):
                np.testing.assert_array_equal(b[part][field], c[part][field])
            np.testing.assert_array_equal(a[part]["p0_all"], c[part]["p0_all"])
    fit = rf.key(study, task, seed, "fit")
    query = refs["query"]
    def train(run):
        subset = {k: {key: v for key, v in ctx.items() if key != "test"} for k, ctx in contexts.items()}
        if a is b:
            subset["common"] = subset["blind"]
        compute_controls(run, subset, query, seed)
    unit = (oo.required(fit, config, root) if replay else gap.ensure(fit, config, train, root))
    test_key = rf.key(study, task, seed, "test")
    cfg = rf.identity(unit)
    def infer():
        saved = records.record(unit, "selection")
        preds = {}
        for arm in ARMS:
            ctx = contexts[arm]
            val, test, kind = ctx["val"], ctx["test"], ctx["task_type"]
            src, name = unit, arm
            if a is b and arm == "xonly":
                name = "blind"
            if a is b and arm == "common":
                src, name = query, "query"
            model = records.unpack(src.load_state(name))
            if replay:
                v = predict(model, feature(ctx, val, arm in ("blind", "xonly")), val["p0_all"].shape, kind)
                np.testing.assert_allclose(v, unit.array("val_"+arm), rtol=1e-10, atol=1e-10)
                check = select(val["p0_all"], v, val["target"], kind)
                if check["alpha"] != saved[arm]["alpha"]:
                    raise ValueError("Validation replay failed")
            value = predict(model, feature(ctx, test, arm in ("blind", "xonly")), test["p0_all"].shape, kind)
            preds[arm] = qa.blend(test["p0_all"], value, saved[arm]["alpha"])
            if arm == "xonly" and replay:
                # Pure ExtraTrees, independent of the selected interpolation.
                preds["et"] = value
        return preds
    def compute(run):
        run.load_resume()
        preds = infer()
        for arm, pred in preds.items():
            run.log_array("test_"+arm, pred)
        run.log_final({k: sg.score_rows(p, a["test"]["target"], a["task_type"])["err"]
                       for k, p in preds.items()})
    if not replay:
        gap.ensure(test_key, cfg, compute, root)
        return
    result = oo.required(test_key, cfg, root)
    preds = infer()
    for arm in ARMS:
        np.testing.assert_allclose(preds[arm], result.array("test_"+arm), rtol=1e-10, atol=1e-10)
    qtest = oo.required(rf.key(oo.QUERY_STUDY, task, seed, "query_eval"), qa.eval_config(query), root)
    preds.update(base=a["test"]["p0_all"], query=qtest.array("test_query"))
    if a is b:
        np.testing.assert_array_equal(preds["blind"], preds["xonly"])
        np.testing.assert_allclose(preds["query"], preds["common"], rtol=1e-12, atol=1e-12)
    meta = records.record(refs["original"], "row")
    row = dict(task=task, seed=seed, n=len(a["test"]["target"]), split_sha256=meta["split_sha256"])
    for arm, pred in preds.items():
        score = sg.score_rows(pred, a["test"]["target"], a["task_type"])
        row[arm], row[arm+"_wrong"] = score["err"] * meta["scale"], score["wrong"]
    row.update({k+"_alpha": v["alpha"] for k, v in records.record(unit, "selection").items()})
    return row


def job(args):
    study, t, s, deadline = args
    for src in (OOF_STUDY, oo.raw_source(t, s)):
        ref = rf.key(src, t, s, "ctx")
        while tracking.resolve_unit(ref, config=None) is None:
            if time.monotonic() > deadline:
                raise TimeoutError(ref.run_id)
            time.sleep(8)
    with threadpool_limits(limits=1):
        run_one(study, t, s)
        return run_one(study, t, s, replay=True)


def report(study, rows):
    info = {t: dict(task_type=sg.task_type_of(t)) for t in gap.stems()}
    cells = {(k, t): {r["seed"]: dict(err=r[k], raw=r[k], wrong=r[k+"_wrong"], n=r["n"])
                      for r in rows if r["task"] == t} for k in METHODS for t in info}
    summary = []
    for arm, ref in [(a, "base") for a in METHODS[1:]] + [
            ("query", "blind"), ("common", "xonly"), ("cross", "xonly"),
            ("cross", "common"), ("cross", "query")]:
        entry = dict(arm=arm, reference=ref)
        for scope in ("all", "classification", "regression"):
            tasks = [t for t in info if scope == "all" or sg.task_type_of(t) == scope]
            comp = paper.compare(cells, info, arm, ref, tasks, sg.EVAL_SEEDS)
            if comp["tasks_paired"] != len(tasks):
                raise ValueError("Incomplete coverage")
            entry["wtl_"+scope] = comp["wtl"]
            if scope == "all":
                entry.update(p=comp["p"], **prediction_metrics(info, cells, tasks, arm, ref))
        summary.append(entry)
    adj = paper.holm({(r["arm"], r["reference"]): r["p"] for r in summary if np.isfinite(r["p"])})
    for r in summary:
        r["holm"] = adj.get((r["arm"], r["reference"]))
    out = records.RESULTS / "t1" / study
    out.mkdir(parents=True, exist_ok=True)
    gap.write_csv(out / "seeds.csv", sorted(rows, key=lambda x: (x["task"], x["seed"])))
    gap.write_csv(out / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    records.check_study(args.study)
    deadline = time.monotonic() + args.wait_seconds
    jobs = [(args.study, t, s, deadline) for t in gap.stems() for s in sg.EVAL_SEEDS]
    jobs.sort(key=lambda j: tracking.resolve_unit(rf.key(OOF_STUDY, j[1], j[2], "ctx"), config=None) is None)
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(job, jobs))
    report(args.study, rows)


if __name__ == "__main__":
    main()
