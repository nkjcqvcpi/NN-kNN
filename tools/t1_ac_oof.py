"""Matched cross-fitting, Pair-RF and prediction-level adaptation on published AC-Audit.

Fold models generate only training neighbours, weights and predictions. All
adapter inputs use shared training-preprocessed columns, never coordinates
from separately trained encoders. Validation and test use the full retriever.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit_release as release, audit_final_data, records, sota_gap as sg
from model.t1.alternative_adaptation import retrieved_pairs
from tools import t1_ac_folds as folds, t1_ac_pair_rf as rf, t1_ac_query_adapt as query
from tools import t1_audit_final as final, t1_sota_gap as gap

SOURCE = "ac_pair_20261217"
FOLD_STUDY = "ac_oo_20261217"
RAW_STUDY = "ac_oraw_20261217"
QUERY_STUDY = "ac_query_20261217"
OOF_STUDY = "ac_oad_20261217"
CENTERED_STUDY = "ac_ost_20261217"
LEAVES = ("l0", "l1")
PROTOCOL = dict(version=1, columns="common_standardized_input", k=10, pair_selection="res_and_res_ren",
                correction="oof_target_residual", selection="validation_error_loss_identity_first")


def required(key, config=None, root=None, arrays=True):
    unit = tracking.load_unit(key, config=config, root=root, arrays=arrays)
    if unit is None:
        raise FileNotFoundError(key.run_id)
    return unit


def raw_source(task, seed):
    e = release._entry(task, seed, None)
    return SOURCE if final.plan(task, seed)[e["arm"]]["representation"] == "raw" else RAW_STUDY


def standardize(data):
    train = data.X_train.numpy().astype(np.float64)
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd < 1e-6, 1., sd)
    z = {p: ((getattr(data, "X_" + p).numpy() - mu)/sd).astype(np.float32) for p in ("train", "val", "test")}
    return z, dict(feature_mean=mu, feature_std=sd, feature_space="common_input")


def shared_context(unit, data):
    """Restore original input statistics for first-generation OOF and raw caches.

    Those caches stored correct z arrays, but inherited encoder statistics.
    Check the input coordinates before replacing the statistics in memory.
    """
    ctx = rf.itc.numpy_state(unit.load_state("context"))
    row = records.record(unit, "row")
    if row["split_sha256"] != gap.split_sha(data):
        raise ValueError("Different input split")
    z, stats = standardize(data)
    np.testing.assert_array_equal(ctx["case_z"], z["train"])
    for part, expected in z.items():
        np.testing.assert_array_equal(ctx[part]["query_z"], expected)
    ctx.update(stats)
    return ctx


def crossfit_part(ctx, fold, parts):
    # sg.oof_part deliberately preserves the old p0 fields. Replace both.
    n = len(fold)
    each = np.zeros(n, dtype=np.int64)
    p0 = np.empty_like(ctx["train"]["p0_all"])
    for j, f in parts.items():
        q, keep = f["rows"], f["subset"]
        np.testing.assert_array_equal(q, np.flatnonzero(fold == j))
        np.testing.assert_array_equal(keep, np.flatnonzero(fold != j))
        if (f["indices"].min() < 0 or f["indices"].max() >= len(keep)
                or f["indices"].shape != (len(q), folds.K)):
            raise ValueError("Invalid complement IDs")
        w, total = f["w_raw"], f["total"]
        if (w.shape != f["indices"].shape or total.shape != (len(q),)
                or not np.isfinite(w).all() or not np.isfinite(total).all()
                or np.any(w < 0) or np.any(total <= 0) or np.any(w.sum(1) > total + 1e-6)):
            raise ValueError("Invalid fold weights")
        if f["p0_all"].shape != p0[q].shape:
            raise ValueError("Mismatched fold prediction dimensions")
        each[q] += 1
        p0[q] = f["p0_all"]
    if not (each == 1).all() or not np.isfinite(p0).all():
        raise ValueError("Incomplete held-out predictions")
    train = sg.oof_part(ctx["train"], fold, parts)
    indices = train["indices"]
    if (fold[indices] == fold[:, None]).any():
        raise ValueError("Same-fold neighbour")
    train["p0_all"] = p0
    train["p0"] = np.einsum("nk,nkc->nc", train["weights"], ctx["case_targets"][indices])
    return train


def context_config(source, refs):
    return dict(protocol=PROTOCOL, source=rf.identity(source),
                folds=[rf.identity(u) for u in refs], neighbours="crossfit" if refs else "full_loo")


def inputs(study, task, seed, root, *, crossfit):
    entry = release._entry(task, seed, None)
    source = rf.load_context(SOURCE, entry, root)
    ctx = rf.itc.numpy_state(source.load_state("context"))
    data = audit_final_data.load(task, seed)
    split = gap.split_sha(data)
    if records.record(source, "row")["split_sha256"] != split:
        raise ValueError("Different split")
    z, stats = standardize(data)
    ctx.update(stats)
    for p in z:
        np.testing.assert_array_equal(getattr(data, "y_" + p).numpy(), ctx[p]["target"])
        ctx[p]["query_z"] = z[p]
    if raw_source(task, seed) == SOURCE:
        np.testing.assert_allclose(ctx["case_z"], z["train"], atol=1e-6, rtol=1e-6)
        if not crossfit:
            return source, ctx
    ctx["case_z"] = z["train"]
    refs = []
    if crossfit:
        refs = [required(folds.key(FOLD_STUDY, task, seed, j), folds.config(task, seed, j), root, False)
                for j in range(folds.FOLDS)]
        for u in refs:
            if records.record(u, "row")["split_sha256"] != split:
                raise ValueError("Different fold source")
    cfg = context_config(source, refs)

    def compute(run):
        run.load_resume()
        if refs:
            f = sg.folds(data.y_train, data.task_type, seed, folds.FOLDS)
            parts = {j: rf.itc.numpy_state(u.load_state("part")) for j, u in enumerate(refs)}
            ctx["train"] = crossfit_part(ctx, f, parts)
            run.log_array("fold_ids", f)
        query.check_train(ctx)
        run.save_state("context", records.storable(ctx))
        run.log_record("row", records.record(source, "row"))
        run.log_final(dict(n_train=len(data.y_train), dim=z["train"].shape[1]))
    cu = gap.ensure(rf.key(study, task, seed, "ctx"), cfg, compute, root)
    return cu, shared_context(cu, data)


def fit_forests(study, task, seed, jobs, root, *, crossfit):
    if not crossfit and raw_source(task, seed) == SOURCE:
        print(f"[reuse] {task} s{seed} original raw-input forests", flush=True)
        return
    cu, ctx = inputs(study, task, seed, root, crossfit=crossfit)
    ctx.pop("test")
    pairs = retrieved_pairs(ctx)
    for cid in LEAVES:
        rf.candidate(study, task, seed, cid, cu, ctx, lambda: pairs, jobs, root)


def sources(study, task, seed, root):
    """Reconstruct model references from the recorded configs."""
    entry = release._entry(task, seed, None)
    base = rf.load_context(SOURCE, entry, root)
    refs = [required(folds.key(FOLD_STUDY, task, seed, j), folds.config(task, seed, j), root, False)
            for j in range(folds.FOLDS)]
    src_study = OOF_STUDY if study == CENTERED_STUDY else study
    cu = required(rf.key(src_study, task, seed, "ctx"), context_config(base, refs), root, True)
    raw_id = raw_source(task, seed)
    raw = base if raw_id == SOURCE else required(
        rf.key(raw_id, task, seed, "ctx"), context_config(base, []), root, False)
    sources = dict(base_ctx=base, raw_ctx=raw, oof_ctx=cu)
    for arm, src, ctx in (("raw", raw_id, raw), ("oof", src_study, cu), ("pair", SOURCE, base)):
        for cid in LEAVES:
            sources[arm + cid] = required(rf.key(src, task, seed, cid), rf.candidate_config(ctx, cid), root)
    sources["query"] = required(rf.key(QUERY_STUDY, task, seed, "query_fit"), query.config(base), root)
    return sources


def option(name, pred, y, kind, **extra):
    sc = sg.score_rows(pred, y, kind)
    return dict(name=name, err=sc["err"], loss=sc["loss"], **extra)


def rank(row):
    return row["err"], row["loss"]


def select(ctx, units, correction_val):
    """All comparisons frozen on validation, with the identity first on exact ties."""
    val, kind = ctx["val"], ctx["task_type"]
    y, base = val["target"], val["p0_all"]
    scores = dict(base=option("base", base, y, kind))
    for name in ("raw", "oof", "pair"):
        opts = [option(name, units[name + cid].array("validation_" + mode), y, kind, cid=cid, mode=mode)
                for cid in LEAVES for mode in ("res", "ren")]
        if name == "pair":
            scores[name] = min(opts, key=rank)
        else:
            scores[name] = min((r for r in opts if r["mode"] == "res"), key=rank)
            scores[name+"4"] = dict(min(opts, key=rank), name=name+"4")
    for name, pred in correction_val.items():
        scores[name] = option(name, pred, y, kind)
    for name in ("query", "ridge", "residual"):
        chosen = records.record(units["query"], "selection")["winners"][name]
        variant, alpha = chosen["variant"], chosen["alpha"]
        pred = query.blend(base, units["query"].array("validation_" + variant), alpha)
        scores[name] = option(name, pred, y, kind, variant=variant, alpha=alpha)
    correct = min((scores[k] for k in ("base", "local", "context")), key=rank)["name"]
    pool = min(scores.values(), key=rank)["name"]
    return dict(scores=scores, correct=correct, pool=pool)


def test_predictions(ctx, test, units, fitted, selection):
    from model.t1 import oof_adaptation as oa
    scores = selection["scores"]
    outputs = dict(base=test["p0_all"], **oa.predict(fitted, ctx, test))
    cache = {}
    pool = selection["pool"]
    for name in ("raw", "raw4", "oof", "oof4") + (("pair",) if pool == "pair" else ()):
        s = scores[name]
        src = name.removesuffix("4") + s["cid"]
        if src not in cache:
            forest = records.unpack(units[src].load_state("model"))
            if name == "pair":
                original = rf.itc.numpy_state(units["base_ctx"].load_state("context"))
                cache[src] = rf.adapter.predict_modes(forest, original, original["test"])
            else:
                cache[src] = rf.adapter.predict_modes(forest, ctx, test)
        outputs[name] = cache[src][s["mode"]]
    if pool in ("query", "ridge", "residual"):
        # These use the original encoder and original training residuals.
        original = rf.itc.numpy_state(units["base_ctx"].load_state("context"))
        v, a = scores[pool]["variant"], scores[pool]["alpha"]
        state = records.unpack(units["query"].load_state(v))
        pred = query.predict(original, original["test"], v, state)
        outputs[pool] = query.blend(test["p0_all"], pred, a)
    outputs["correct"] = outputs[selection["correct"]]
    outputs["pool"] = outputs[pool]
    return {k: outputs[k] for k in ("base", "raw", "raw4", "oof", "oof4", "local", "context", "correct", "pool")}


def negative_rate(ctx):
    if ctx["task_type"] != "classification":
        return None
    p = ctx["train"]
    return float(np.mean(np.sum(p["weights"]*(p["target"][p["indices"]] != p["target"][:, None]), axis=1)))


def summary_row(ctx, test, units, selection, outputs):
    raw = rf.itc.numpy_state(units["raw_ctx"].load_state("context"))
    row = dict(records.record(units["oof_ctx"], "row"), n=len(test["target"]),
               mode_raw4=selection["scores"]["raw4"]["mode"], mode_oof4=selection["scores"]["oof4"]["mode"],
               correct_choice=selection["correct"], pool_choice=selection["pool"],
               neg_oof=negative_rate(ctx), neg_orig=negative_rate(raw))
    for name, pred in outputs.items():
        if pred.shape != test["p0_all"].shape or not np.isfinite(pred).all():
            raise ValueError(f"Nonfinite or invalid {name}")
        s = sg.score_rows(pred, test["target"], ctx["task_type"])
        row[name] = dict(test_error=row["scale"]*s["err"], wrong=s["wrong"], n=s["n"])
    return row


def correction_config(units, study):
    algorithm = "centered_differences_v2" if study == CENTERED_STUDY else "vote_calibration_ridge_and_tree_v1"
    return dict(protocol=PROTOCOL, algorithm=algorithm,
                sources={k: rf.identity(u) for k, u in units.items()})


def evaluate(study, task, seed, root):
    from model.t1 import oof_adaptation as oa
    units = sources(study, task, seed, root)
    ctx = shared_context(units["oof_ctx"], audit_final_data.load(task, seed))
    test = ctx.pop("test")
    def fit(run):
        run.load_resume()
        fitted = oa.fit({k: v for k, v in ctx.items() if k != "val"}, seed, centered=study == CENTERED_STUDY)
        validation = oa.predict(fitted, ctx, ctx["val"])
        selection = select(ctx, units, validation)
        run.save_state("model", records.pack(fitted))
        for name, pred in validation.items():
            run.log_array("validation_" + name, pred)
        run.log_record("selection", selection)
        run.log_final({k: v["err"] for k, v in selection["scores"].items()})
    u = gap.ensure(rf.key(study, task, seed, "correction"), correction_config(units, study), fit, root)
    def compute(run):
        run.load_resume()
        selection = records.record(u, "selection")
        preds = test_predictions(ctx, test, units, records.unpack(u.load_state("model")), selection)
        row = summary_row(ctx, test, units, selection, preds)
        for name, pred in preds.items():
            run.log_array("test_" + name, pred)
        run.log_array("test_target", test["target"])
        run.log_record("row", row)
        run.log_final({k: row[k]["test_error"] for k in preds})
    return gap.ensure(rf.key(study, task, seed, "eval"), rf.identity(u), compute, root)


def read_seed(study, task, seed, root=None):
    from model.t1 import oof_adaptation as oa
    units = sources(study, task, seed, root)
    u = required(rf.key(study, task, seed, "correction"), correction_config(units, study), root)
    result = required(rf.key(study, task, seed, "eval"), rf.identity(u), root)
    ctx = shared_context(units["oof_ctx"], audit_final_data.load(task, seed))
    test = ctx.pop("test")
    source = rf.source_unit(release._entry(task, seed, None), root)
    for part, name in ((ctx["val"], "validation"), (test, "test")):
        np.testing.assert_array_equal(part["target"], source.array(name+"_target"))
        np.testing.assert_array_equal(part["p0_all"], source.array(name+"_prediction"))
    for j in range(folds.FOLDS):
        ref = required(folds.key(FOLD_STUDY, task, seed, j), folds.config(task, seed, j), root, False)
        errors = tracking.verify_run(ref.info.path)
        if errors:
            raise ValueError(f"{ref.info.run_id}: {errors}")
    f = units["oof_ctx"].array("fold_ids")
    np.testing.assert_array_equal(f, sg.folds(ctx["train"]["target"], ctx["task_type"], seed, folds.FOLDS))
    if (f[ctx["train"]["indices"]] == f[:, None]).any():
        raise ValueError("Same-fold neighbour in recorded data")
    fitted = records.unpack(u.load_state("model"))
    val = oa.predict(fitted, ctx, ctx["val"])
    for k, v in val.items():
        np.testing.assert_allclose(v, u.array("validation_"+k), rtol=1e-9, atol=1e-10)
    selection = select(ctx, units, val)
    saved = records.record(u, "selection")
    if any(saved[k] != selection[k] for k in ("pool", "correct")):
        raise ValueError("Changed validation decision")
    preds = test_predictions(ctx, test, units, fitted, selection)
    row = summary_row(ctx, test, units, selection, preds)
    np.testing.assert_array_equal(test["target"], result.array("test_target"))
    for k, v in preds.items():
        np.testing.assert_allclose(v, result.array("test_"+k), rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(row[k]["test_error"], records.record(result, "row")[k]["test_error"], rtol=1e-10)
    return dict(task=task, seed=seed, **row)


def run_task(study, phase, task, seed, jobs=1, root=None):
    torch.set_num_threads(1)
    if phase == "raw":
        fit_forests(RAW_STUDY, task, seed, jobs, root, crossfit=False)
    elif phase == "oof":
        fit_forests(study, task, seed, jobs, root, crossfit=True)
    else:
        evaluate(study, task, seed, root)
    print(f"[finished] {task} s{seed} {phase}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--phase", choices=("raw", "oof", "eval"), required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", type=Path)
    group.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[50, 51, 52])
    args = parser.parse_args()
    records.check_study(args.study)
    if args.study == CENTERED_STUDY and args.phase != "eval":
        parser.error("The centered correction reuses saved folds and forests. Use --phase eval.")
    if (args.phase == "raw") != (args.study == RAW_STUDY):
        parser.error("The raw control has its own study " + RAW_STUDY)
    items = (json.loads(args.plan.read_text()) if args.plan else
             [(t, s, args.jobs) for t in (args.tasks or gap.stems()) for s in args.seeds])
    if len(set((t, s) for t, s, _ in items)) != len(items):
        parser.error("Repeated task/seed")
    if args.workers == 1:
        for item in items:
            run_task(args.study, args.phase, *item)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            fs = [pool.submit(run_task, args.study, args.phase, *it) for it in items]
            for f in fs:
                f.result()


if __name__ == "__main__":
    main()
