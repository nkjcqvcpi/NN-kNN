"""Evaluate the pre-existing local Pair-RF on each frozen AC-Audit release split.

The main arm selects among four forest options. An independent control admits
the unchanged release prediction using validation only. Test predictions are
never used to choose a model. No retriever is fitted or modified here.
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

from model.common import tracking
from model.t1 import ac_audit as ac, ac_audit_release as release, allcase_pair_adapter as adapter
from model.t1 import audit_final_data, insert_clean as ic, records, sota_gap as sg
from model.t1.alternative_adaptation import retrieved_pairs
from model.t1.pairwise_adaptation import metrics
from model.t1.pairwise_training import fit_forest
from tools import t1_insert_clean as itc, t1_sota_gap as gap

K = 10
PROTOCOL = dict(version=1, k=K, pairs="retrieved_loo", modes=list(adapter.MODES),
                select="validation_error_loss_candidate_mode", guard="identity_if_strictly_better",
                scale="reference_train_std")


def key(study, task, seed, role):
    return records.key(study, task, role, f"s{seed}")


def choose(options, bare):
    winner = min(options, key=adapter.selection_key)
    return winner, (winner["val_error"], winner["val_task_loss"]) <= (bare["error"], bare["task_loss"])


def identity(unit):
    return dict(**itc.identity(unit), digest=unit.info.result_digest)


def source_unit(entry, root):
    source = tracking.load_unit(entry["source"], config=None, root=root)
    if source is None or source.info.result_digest != entry["result_digest"]:
        raise ValueError(f"Unavailable or stale release source {entry['source']}")
    return source


def context_unit(study, entry, root):
    task, seed = entry["task"], entry["seed"]
    config = dict(role="ctx", protocol=PROTOCOL, entry=entry)

    def compute(run):
        run.load_resume()
        model, data = ac.load_with_data(task, seed, root=root)
        source = source_unit(entry, root)
        ctx = adapter.build_context(ic.Retriever(model), data, K)
        row = dict(n_train=len(data.y_train), split_sha256=gap.split_sha(data),
                   scale=audit_final_data.scale(data, gap.load_data(task, seed)))
        for part, name in (("val", "validation"), ("test", "test")):
            ref = np.asarray(source.array(name + "_prediction"), dtype=np.float64)
            actual = ctx[part]["p0_all"]
            np.testing.assert_allclose(actual, ref, rtol=1e-5, atol=1e-5, equal_nan=False)
            row[name + "_delta"] = float(np.abs(actual - ref).max())
            # Use the recorded baseline even in the last few bits of the residual correction.
            ctx[part]["p0_all"] = ref
        run.save_state("context", records.storable(ctx))
        run.log_record("row", row)
        run.log_final(records.numeric(row))
    return gap.ensure(key(study, task, seed, "ctx"), config, compute, root)


def settings(cid):
    from tools import t1_pair_random_forest as ar3
    family = "pair_random_forest" if cid.startswith("m") else "local_pair_random_forest"
    return ar3.CANDIDATES[family][cid]


def candidate_config(ctx_unit, cid):
    config = dict(role=cid, context=identity(ctx_unit), settings=settings(cid))
    if cid in ("m0", "m1"):
        from tools import t1_pair_random_forest as ar3
        config.update(training=ar3.PROTOCOL["mixed_pairs"], random_anchors=ar3.p.PROTOCOL["random_anchors"])
    return config


def candidate(study, task, seed, cid, ctx_unit, context, pairs, jobs, root):
    config = candidate_config(ctx_unit, cid)

    def compute(run):
        model, info = fit_forest(context, pairs(), config["settings"], seed=seed, run=run, fit_jobs=jobs)
        val = context["val"]
        predictions = adapter.predict_modes(model, context, val)
        row = dict(candidate=cid, n_pairs=len(pairs()["a"]), trees=info["selected_epoch"])
        for mode, pred in predictions.items():
            sc = metrics(pred, val["target"], context["task_type"], val["p0_all"])
            row.update({f"val_{k}_{mode}": v for k, v in sc.items()})
            run.log_array("validation_" + mode, pred)
        run.save_state("model", records.pack(model))
        run.log_record("row", row)
        run.log_record("history", info["history"])
        run.log_final(records.numeric(row))
    return gap.ensure(key(study, task, seed, cid), config, compute, root)


def eval_config(ctx_unit, forests):
    return dict(role="eval", protocol=PROTOCOL, context=identity(ctx_unit),
                candidates={cid: identity(u) for cid, u in forests.items()})


def decision(ctx, forests):
    _, options = itc.select(forests.values())
    val = ctx["val"]
    bare = metrics(val["p0_all"], val["target"], ctx["task_type"])
    winner, use_rf = choose(options, bare)
    return dict(winner=winner, use_rf=use_rf, bare=bare, options=options)


def selected_prediction(ctx, forests, winner):
    model = records.unpack(forests[winner["candidate"]].load_state("model"))
    return adapter.predict_modes(model, ctx, ctx["test"])[winner["mode"]]


def score(ctx_unit, ctx, pred, selection):
    meta = records.record(ctx_unit, "row")
    part, kind = ctx["test"], ctx["task_type"]
    y, base = part["target"], part["p0_all"]
    changes = metrics(pred, y, kind, base)
    winner, use_rf = selection["winner"], selection["use_rf"]
    leaf = settings(winner["candidate"])["min_samples_leaf"]
    row = dict(meta, n=len(y), leaf=leaf,
               mode=winner["mode"], use_rf=use_rf, mass=float(part["mass"].mean()),
               helped=changes["helped"], harmed=changes["harmed"])
    for arm, p in dict(base=base, top10=part["p0"], pair=pred, guard=pred if use_rf else base).items():
        sc = sg.score_rows(p, y, kind)
        row[arm] = dict(test_error=sc["err"] * meta["scale"], wrong=sc["wrong"], n=sc["n"])
    return row


def load_context(study, entry, root=None):
    config = dict(role="ctx", protocol=PROTOCOL, entry=entry)
    ref = key(study, entry["task"], entry["seed"], "ctx")
    unit = tracking.load_unit(ref, config=config, root=root, arrays=False)
    if unit is None:
        raise FileNotFoundError(ref.run_id)
    return unit


def run_seed(study, task, seed, jobs=1, root=None, *, mixed_from=None):
    torch.set_num_threads(1)
    entry = release._entry(task, seed, None)
    ctx_unit = load_context(mixed_from, entry, root) if mixed_from else context_unit(study, entry, root)
    ctx = itc.numpy_state(ctx_unit.load_state("context"))
    fit_ctx = {k: v for k, v in ctx.items() if k != "test"}
    training_pairs = None

    def pairs():
        nonlocal training_pairs
        if training_pairs is None:
            if mixed_from:
                from tools import t1_pair_random_forest as ar3
                training_pairs = ar3.training_pairs(fit_ctx, "pair_random_forest", seed)
            else:
                training_pairs = retrieved_pairs(fit_ctx)
        return training_pairs

    forests = {cid: candidate(study, task, seed, cid, ctx_unit, fit_ctx, pairs, jobs, root)
               for cid in (("m0", "m1") if mixed_from else itc.candidates())}

    def compute(run):
        run.load_resume()
        selection = decision(fit_ctx, forests)
        pred = selected_prediction(ctx, forests, selection["winner"])
        row = score(ctx_unit, ctx, pred, selection)
        run.log_array("test_prediction", pred)
        run.log_array("test_target", ctx["test"]["target"])
        run.log_record("selection", selection)
        run.log_record("row", row)
        run.log_final({arm: row[arm]["test_error"] for arm in ("base", "top10", "pair", "guard")})
    unit = gap.ensure(key(study, task, seed, "eval"), eval_config(ctx_unit, forests), compute, root)
    print(f"[scored] {task} s{seed} " + json.dumps(records.record(unit, "row")), flush=True)


def read_seed(study, task, seed, root=None, *, mixed_from=None):
    """Reconstruct a completed result, including its validation decision, without fitting."""
    entry = release._entry(task, seed, None)
    source = source_unit(entry, root)

    def read(role, config, src=study):
        unit_key = key(src, task, seed, role)
        unit = tracking.load_unit(unit_key, config=config, root=root)
        if unit is None:
            raise FileNotFoundError(unit_key.run_id)
        issues = tracking.verify_run(unit.info.path)
        if issues:
            raise ValueError(f"{unit_key.run_id}: {issues}")
        return unit

    ctx_unit = read("ctx", dict(role="ctx", protocol=PROTOCOL, entry=entry), mixed_from or study)
    ctx = itc.numpy_state(ctx_unit.load_state("context"))
    for part, name in (("val", "validation"), ("test", "test")):
        np.testing.assert_array_equal(ctx[part]["target"], source.array(name + "_target"))
        np.testing.assert_array_equal(ctx[part]["p0_all"], source.array(name + "_prediction"))
    for role in ("train", "val", "test"):
        part = ctx[role]
        np.testing.assert_allclose(part["weights"].sum(axis=1), 1., rtol=1e-10)
        if role == "train":
            self_pairs = part["indices"] == np.arange(len(part["target"]))[:, None]
            if part["weights"][self_pairs].any():
                raise ValueError("Positive-weight self pair in training context")
    cids = ("m0", "m1") if mixed_from else itc.candidates()
    forests = {cid: read(cid, candidate_config(ctx_unit, cid)) for cid in cids}
    val = ctx["val"]
    for u in forests.values():
        row = records.record(u, "row")
        for m in adapter.MODES:
            scores = metrics(u.array("validation_" + m), val["target"], ctx["task_type"], val["p0_all"])
            for k, v in scores.items():
                np.testing.assert_allclose(row[f"val_{k}_{m}"], v, rtol=1e-12, atol=1e-12)
    unit = read("eval", eval_config(ctx_unit, forests))
    selection = decision(ctx, forests)
    recorded = records.record(unit, "selection")
    # libm reductions can differ by a few ulps across CPUs. The decision and
    # stored option scores must still agree exactly.
    for field in ("winner", "use_rf", "options"):
        if selection[field] != recorded[field]:
            raise ValueError(f"Validation {field} mismatch at {unit.info.run_id}")
    for field, value in selection["bare"].items():
        np.testing.assert_allclose(value, recorded["bare"][field], rtol=1e-12, atol=1e-12)
    pred = unit.array("test_prediction")
    np.testing.assert_array_equal(ctx["test"]["target"], unit.array("test_target"))
    np.testing.assert_allclose(selected_prediction(ctx, forests, selection["winner"]), pred,
                               rtol=1e-12, atol=1e-12, equal_nan=False)
    row = score(ctx_unit, ctx, pred, selection)
    saved = records.record(unit, "row")
    for arm in ("base", "pair", "guard", "top10"):
        np.testing.assert_allclose(row[arm]["test_error"], saved[arm]["test_error"], rtol=1e-12, atol=1e-12)
    return dict(task=task, seed=seed, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--mixed-from", help="Use an existing local study's contexts with ar3 mixed pairs")
    parser.add_argument("--seeds", type=int, nargs="+", default=[50, 51, 52])
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent trees per fit")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent independent splits")
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--tasks", nargs="+")
    subset.add_argument("--plan", type=Path, help="JSON list of [task, seed, tree jobs]")
    args = parser.parse_args()
    records.check_study(args.study)
    if args.mixed_from:
        records.check_study(args.mixed_from)
        if args.mixed_from == args.study:
            parser.error("The mixed-pair control needs a separate study")
    if args.plan:
        queue = json.loads(args.plan.read_text(encoding="utf-8"))
    else:
        tasks = args.tasks or sorted({r["task"] for r in json.loads(release.MANIFEST.read_text())})
        queue = [(t, s, args.jobs) for t in tasks for s in args.seeds]
    if not queue or len({(t, s) for t, s, _ in queue}) != len(queue):
        parser.error("Supply a nonempty list of distinct task/seed pairs")
    if args.workers < 1 or any(j < 1 for _, _, j in queue):
        parser.error("Workers and concurrent trees must be positive")
    if args.workers == 1:
        for task, seed, jobs in queue:
            run_seed(args.study, task, seed, jobs, mixed_from=args.mixed_from)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run_seed, args.study, *item, mixed_from=args.mixed_from) for item in queue]
            for future in futures:
                future.result()


if __name__ == "__main__":
    main()
