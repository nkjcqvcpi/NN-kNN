"""Train or replay aggregate neural reuse from the recorded AC-Audit OOF context."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit_release as release, ac_neural_cdh as cdh, records, sota_gap as sg
from tools import t1_ac_pair_rf as rf, t1_sota_gap as gap


SOURCE = "ac_oad_20261217"
PROTOCOL = dict(version=1, method="nn_cdh_oof_aggregate_and_interaction",
                columns="common_standardized_input", k=10, folds=3, settings=cdh.SETTINGS,
                checkpoint="val_residual_mse_plus_cls_ce", selection="val_error_loss_identity_first")


def source(task, seed, root=None):
    key = records.key(SOURCE, task, "ctx", f"s{seed}")
    unit = tracking.load_unit(key, config=None, root=root)
    if unit is None:
        raise FileNotFoundError(key.run_id)
    cfg = unit.config
    if (cfg["protocol"]["columns"] != PROTOCOL["columns"] or cfg["neighbours"] != "crossfit"
            or len(cfg["folds"]) != PROTOCOL["folds"] or cfg["protocol"]["k"] != PROTOCOL["k"]):
        raise ValueError("Expected the common-input OOF context")
    return unit


def context(unit, seed):
    ctx = gap.numpy_state(unit.load_state("context"))
    fold = unit.array("fold_ids")
    np.testing.assert_array_equal(fold, sg.folds(ctx["train"]["target"], ctx["task_type"], seed, 3))
    cdh.check_training(ctx, fold)
    return ctx, fold


def predicted(fitted, ctx, val, test):
    """Finish selection before computing any test predictions."""
    validation = cdh.predict(fitted, ctx, val)
    choice = cdh.select(validation, val["target"], ctx["task_type"])
    outputs = dict(validation=validation, test=cdh.predict(fitted, ctx, test))
    for preds in outputs.values():
        preds["neural"] = cdh.blend(preds, choice["winner"])
    return choice, outputs


def score(task, seed, meta, kind, test, choice, preds):
    winner = choice["winner"]
    row = dict(task=task, seed=seed, task_type=kind, split_sha256=meta["split_sha256"],
               n_train=meta["n_train"], n_test=len(test["target"]), scale=meta["scale"],
               arm=winner["arm"], alpha=winner["alpha"])
    for name in cdh.ARMS:
        s = sg.score_rows(preds[name], test["target"], kind)
        row[name] = s["err"] * row["scale"]
    return row


def run_seed(study, task, seed, root=None):
    torch.set_num_threads(1)
    unit = source(task, seed, root)
    key = records.key(study, task, "eval", f"s{seed}")
    config = dict(source=rf.identity(unit), protocol=PROTOCOL)

    def compute(run):
        run.load_resume()
        ctx, fold = context(unit, seed)
        val, test = ctx.pop("val"), ctx.pop("test")
        fitted = cdh.fit(ctx, fold, val, seed)
        run.save_state("model", records.storable(fitted))
        for name, state in fitted.items():
            for j, m in enumerate(state["members"]):
                run.log_record(f"{name}_{j}", dict(best_epoch=m["best_epoch"], val_loss=m["history"]))
        selection, outputs = predicted(fitted, ctx, val, test)
        run.log_record("selection", selection)
        for split, part in (("validation", val), ("test", test)):
            run.log_array(split + "_target", part["target"])
            for name, pred in outputs[split].items():
                run.log_array(split + "_" + name, pred)
        row = score(task, seed, records.record(unit, "row"), ctx["task_type"],
                    test, selection, outputs["test"])
        run.log_record("row", row)
        run.log_final({name: row[name] for name in cdh.ARMS})

    return records.record(gap.ensure(key, config, compute, root), "row")


def read_seed(study, task, seed, root=None):
    """Check the stored weights, reproduce decisions and verify release alignment."""
    torch.set_num_threads(1)
    unit = source(task, seed, root)
    key = records.key(study, task, "eval", f"s{seed}")
    cfg = dict(source=rf.identity(unit), protocol=PROTOCOL)
    result = tracking.load_unit(key, config=cfg, root=root)
    if result is None:
        raise FileNotFoundError(key.run_id)
    issues = tracking.verify_run(result.info.path)
    if issues:
        raise ValueError(f"{key.run_id}: {issues}")
    ctx, _ = context(unit, seed)
    val, test = ctx.pop("val"), ctx.pop("test")
    selection, outputs = predicted(result.load_state("model"), ctx, val, test)
    saved = records.record(result, "selection")["winner"]
    if any(selection["winner"][k] != saved[k] for k in ("arm", "alpha")):
        raise ValueError("Validation choice differed")
    base = rf.source_unit(release._entry(task, seed, None), root)
    for split, part in (("validation", val), ("test", test)):
        np.testing.assert_array_equal(part["target"], base.array(split+"_target"))
        np.testing.assert_array_equal(part["p0_all"], base.array(split+"_prediction"))
        np.testing.assert_array_equal(part["target"], result.array(split+"_target"))
        for name, pred in outputs[split].items():
            np.testing.assert_allclose(pred, result.array(split+"_"+name), rtol=1e-6, atol=1e-7)
    row = score(task, seed, records.record(unit, "row"), ctx["task_type"],
                test, selection, outputs["test"])
    stored = records.record(result, "row")
    if any(row[k] != stored[k] for k in row if k not in cdh.ARMS):
        raise ValueError("Test metadata differed")
    for name in cdh.ARMS:
        np.testing.assert_allclose(row[name], stored[name], rtol=1e-6, atol=1e-7)
    return stored


def diagnostics(study, row, root=None):
    """Validation margins and concentration of test harm, for reporting only."""
    key = records.key(study, row["task"], "eval", f"s{row['seed']}")
    unit = tracking.load_unit(key, config=None, root=root)
    result = {k: row[k] for k in ("task", "seed", "arm", "alpha", "base", "neural")}
    for name in cdh.ARMS:
        pred = unit.array("validation_" + name)
        score_val = sg.score_rows(pred, unit.array("validation_target"), row["task_type"])
        result["val_" + name] = score_val["err"] * row["scale"]
    y = unit.array("test_target").reshape(-1)

    def losses(name):
        pred = unit.array("test_" + name)
        if row["task_type"] == "classification":
            return (pred.argmax(1) != y).astype(float)
        return ((pred.reshape(-1) - y)*row["scale"])**2

    change = losses("neural") - losses("base")
    result.update(n_helped=int((change < 0).sum()), n_harmed=int((change > 0).sum()),
                  benefit=float(-change[change < 0].sum()), harm=float(change[change > 0].sum()),
                  worst_harm=float(change.max(initial=0.)),
                  worst_index=int(change.argmax()) if np.any(change > 0) else "")
    # For regression, check if the largest harmful change involved
    # extrapolating past the train or validation differences.
    result.update(max_diff_train="", max_diff_val="", worst_diff="", worst_target="",
                  worst_top10="", worst_base="", worst_neural="")
    if row["task_type"] == "regression" and result["worst_index"] != "":
        i = result["worst_index"]
        ctx, _ = context(source(row["task"], row["seed"], root), row["seed"])
        for split in ("train", "val"):
            dz, _ = cdh.features(ctx, ctx[split])["aggregate"]
            result["max_diff_" + split] = float(dz.abs().max())
        query = {k: v[i:i+1] for k, v in ctx["test"].items()}
        dz, _ = cdh.features(ctx, query)["aggregate"]
        result.update(worst_diff=float(dz.abs().max()), worst_target=float(y[i]),
                      worst_top10=float(query["p0"][0, 0]), worst_base=float(query["p0_all"][0, 0]),
                      worst_neural=float(unit.array("test_neural")[i, 0]))
    return result


def summarize(study, rows):
    if {r["task"] for r in rows} != set(gap.stems()):
        raise ValueError("Expected all 29 tasks")
    tasks = []
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        if sorted(r["seed"] for r in group) != [50, 51, 52]:
            raise ValueError(f"Missing or duplicate seeds for {task}")
        tasks.append(dict(task=task, task_type=group[0]["task_type"],
                          **{name: np.mean([r[name] for r in group]) for name in cdh.ARMS}))
    summary = []
    for subset, kind in (("cls14", "classification"), ("cls12", "classification"),
                         ("reg15", "regression")):
        group = [r for r in tasks if r["task_type"] == kind and
                 (subset != "cls12" or "zebra" not in r["task"])]
        for name in cdh.ARMS:
            diff = np.array([r[name] - r["base"] for r in group])
            mean = np.mean([r[name] for r in group])
            summary.append(dict(subset=subset, method=name, n=len(group), error=mean,
                                accuracy_pct=100*(1-mean) if kind == "classification" else "",
                                win=int((diff < -1e-12).sum()), tie=int((abs(diff) <= 1e-12).sum()),
                                loss=int((diff > 1e-12).sum())))
    dest = Path("results/t1") / study
    dest.mkdir(parents=True, exist_ok=True)
    details = [diagnostics(study, r) for r in rows]
    for filename, table in (("seeds", rows), ("tasks", tasks), ("summary", summary),
                            ("diagnostics", details)):
        with (dest / f"{filename}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    print((dest / "summary.csv").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[50, 51, 52])
    parser.add_argument("--summary", action="store_true", help="Replay all units and write tables")
    args = parser.parse_args()
    torch.set_num_threads(1)
    records.check_study(args.study)
    tasks = args.tasks or gap.stems()
    jobs = [(args.study, t, seed) for t in tasks for seed in args.seeds]
    if (args.study == SOURCE or len(set(jobs)) != len(jobs) or args.workers < 1
            or (args.summary and (args.tasks or sorted(args.seeds) != [50, 51, 52]))):
        parser.error("Use a separate study, distinct jobs, positive workers and full summaries")
    fn = read_seed if args.summary else run_seed
    if args.workers == 1:
        rows = [fn(*job) for job in jobs]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(fn, *job) for job in jobs]
            rows = [f.result() for f in futures]
    if args.summary:
        summarize(args.study, rows)


if __name__ == "__main__":
    main()
