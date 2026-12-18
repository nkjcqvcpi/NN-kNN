"""Reconstruct the AC-Audit continuation manifests and diagnostics from source run units.

Run with python -m tools.t1_audit_schedule_sources --study S [--workers 7].
Only the matched 32 configurations compete for rank. The low-temperature grid
and the three displaced controls remain in grid.csv for diagnostics.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, median

import numpy as np
import torch

from model.common import tracking
from model.t1 import records, sota_gap as sg
from tools import t1_audit_radius as ar, t1_audit_radius_summary as summary
from tools import t1_sota_gap as data_api, t1_sota_stage2 as stage


RADIUS_STUDY = "ac_radius_20261217"


def _expect(actual, expected, source):
    for key, value in expected.items():
        if key not in actual or actual[key] != value:
            raise ValueError(f"{source} expected {key}={value!r}, got {actual.get(key)!r}")


def _unit(source, root, *, arrays):
    unit = tracking.load_unit(source, config=None, arrays=arrays, root=root)
    if unit is None:
        raise ValueError(f"Missing or incomplete unit {source}")
    return unit


def _grid(task, seed, base, radius, root):
    old, new = stage.declared("aca_eval", task), ar.options(task)
    replace = {summary._control(old, params): cid for cid, params in new}
    matched = [replace.get(cid, cid) for cid, _ in old]
    if len(old) != 32 or len(replace) != 3 or len(set(matched)) != 32:
        raise ValueError(f"{task} invalid matched grid")
    grids = [("aca_eval", old), ("radius", new)]
    if task in stage.arm_tasks("aca_lt"):
        grids.append(("aca_lt", stage.declared("aca_lt", task)))

    rows, splits, validation = [], set(), {}
    penalties = stage.task_lambdas(task)
    for arm, grid in grids:
        for cid, p in grid:
            key = (ar.unit_key(radius, task, cid, seed) if arm == "radius"
                   else stage.unit_key(base, arm, task, cid, seed))
            source = key.run_id
            unit = _unit(source, root, arrays=False)
            r, v = records.record(unit, "row"), records.record(unit, "scores")
            _expect(r, dict(task=task, seed=seed, candidate_id=cid, arm=arm, early_stop_rows="A"), source)
            _expect(unit.config, dict(parameters=p, epochs=300, patience=40, early_stop_rows="A",
                                      split_sha256=r["split_sha256"]), source)
            _expect(p, penalties, source)
            a, b, test = v["A"], v["B"], v["test"]
            if a["n"] + b["n"] != r["n_val"] or test["n"] != r["n_test"]:
                raise ValueError(f"{source} inconsistent score counts")
            splits.add((r["split_sha256"], r["split_sha256_trvt"], r["n_train"], r["n_val"], r["n_test"]))
            # Some aca_lt IDs also occur in aca_eval. Never overwrite a ranked score with its rerun.
            if arm != "aca_lt":
                validation[cid] = dict(A=a, B=b)
            rows.append(dict(task=task, seed=seed, arm=arm, cid=cid, source=source, train=r["n_train"],
                             va=a["n"], vb=b["n"], test=r["n_test"], rep=p["representation"],
                             sets=p["glocal_fw_set_num"], lr=p["lr_case"],
                             tau=r["radius"]["tau"] if arm == "radius" else p["tau"],
                             lb=p["lambda_case_bias"], loc=p.get("lambda_expdist"), best=r["best_epoch"],
                             ran=r["epochs_run"], diverged=int(bool(r.get("diverged"))), A=a["err"], B=b["err"],
                             A_loss=a["loss"], B_loss=b["loss"], test_error=test["err"], wrong=test["wrong"],
                             rank=None, split=r["split_sha256"]))
    if len(splits) != 1:
        raise ValueError(f"{task} s{seed} inconsistent splits")
    ranks = {matched[i]: rank for rank, i in enumerate(stage.eval_ranking(validation, matched), 1)}
    for row in rows:
        if row["arm"] != "aca_lt":
            row["rank"] = ranks.get(row["cid"])
    return rows


def _checkpoint(row, root):
    """Verify that Adam and the weights were saved at the winning epoch."""
    source = row["source"]
    unit = _unit(source, root, arrays=True)
    info = unit.load_state("model")["info"]
    h, cc, spec, opt = (info[k] for k in ("history", "core", "spec", "optimizer_state"))
    _expect(cc, dict(epochs=300, patience=40, batch_size=64, seed=row["seed"], weight_decay=1e-5,
                     grad_clip=.5, tau=row["tau"], glocal_fw_set_num=row["sets"], representation=row["rep"],
                     bias_init_k=5, lr_case=row["lr"], lr_glocal=row["lr"], lr_feature=.1 * row["lr"]), source)
    _expect(spec, dict(loo="id", normalizer="softmax", pre_topk_active=False, lambda_case_bias=row["lb"],
                       lambda_expdist=row["loc"] or 0.), source)
    for group in opt["param_groups"]:
        _expect(group, dict(lr=cc["lr_" + group["name"]], weight_decay=1e-5), source)
    n, best, batch = row["train"], row["best"], cc["batch_size"]
    nb = math.ceil(n / batch)
    if not (1 <= best == info["best_epoch"] <= len(h) == row["ran"] == min(300, best + 41)):
        raise ValueError(f"{source} inconsistent early stopping")
    if {int(v["step"]) for v in opt["state"].values()} != {nb * best}:
        raise ValueError(f"{source} inconsistent Adam steps")
    for epoch, record in enumerate(h, 1):
        _expect(record, dict(epoch=epoch, batches=nb, n_cases=n, train_queries_left_out=0,
                             train_self_retained_pairs=0, empty_rows=0, val_queries_left_out=0), source)
    chosen = h[best - 1]
    _expect(chosen, dict(val_criterion=info["best_val"]), source)
    plain = min(h, key=lambda x: x["val_task"])
    ratio = median(x["grad_reg_norm"]["all"] / max(x["grad_task_norm"]["all"], 1e-30) for x in h[:best])
    majority = predicted_classes = None
    if spec["task"] == "classification":
        target = unit.array("test_target")
        majority = max(np.unique(target, return_counts=True)[1]) / len(target)
        predicted_classes = len(np.unique(np.argmax(unit.array("test_prediction"), axis=1)))
    return dict(**row, features=spec["n_features"], batch=batch, tail=(n - 1) % batch + 1, batches=nb,
                best_steps=best * nb, clip_fraction=mean(x["clip_fraction"] for x in h),
                reg_over_task_firstbatch_median=ratio, plain_epoch=plain["epoch"],
                val_at_chosen=chosen["val_task"], val_at_plain=plain["val_task"],
                val_rel_excess=chosen["val_task"] / max(plain["val_task"], 1e-30) - 1,
                train_at_chosen=chosen["train_task_loss"], train_at_end=h[-1]["train_task_loss"],
                best_criterion=info["best_val"], test_majority=majority, predicted_classes=predicted_classes,
                classes=spec["classes"], feature_lr=cc["lr_feature"] if row["rep"] == "mlp" else None,
                eta_tau=cc["lr_case"] / cc["tau"], lb_tau2=row["lb"] * cc["tau"] ** 2)


def _pair(args):
    task, seed, base, radius, root = args
    rows = _grid(task, seed, base, radius, root)
    winners = [r for r in rows if r["rank"] == 1]
    if len(winners) != 1:
        raise ValueError(f"{task} s{seed} expected one matched winner, found {len(winners)}")
    return rows, _checkpoint(winners[0], root)


def manifests(checkpoints):
    """A trigger on any seed admits the entire task with its original three winners."""
    tasks = dict(selected={r["task"] for r in checkpoints},
                 clip5={r["task"] for r in checkpoints if r["clip_fraction"] >= .5},
                 even={r["task"] for r in checkpoints if r["tail"] <= 5})
    entries = [[r["task"], r["seed"], r["cid"], r["source"].split("/")[1]] for r in checkpoints]
    return {name: [entry for entry in entries if entry[0] in keep] for name, keep in tasks.items()}


def by_learning_rate(grid):
    """Pick within each fixed learning rate, matching the remaining grid across rates."""
    groups = defaultdict(list)
    for row in grid:
        if row["arm"] in ("aca_eval", "aca_lt"):
            groups[row["arm"], row["task"], row["seed"], row["lr"]].append(row)
    signatures, winners = {}, []
    for (arm, task, seed, lr), rows in groups.items():
        signature = sorted((r["rep"], r["sets"], r["tau"], r["lb"], r["loc"]) for r in rows)
        if signatures.setdefault((arm, task, seed), signature) != signature:
            raise ValueError(f"{task} {seed} {arm} has mismatched grids for lr={lr}")
        scores = {r["cid"]: {h: dict(err=r[h], loss=r[h + "_loss"]) for h in ("A", "B")} for r in rows}
        order = stage.eval_ranking(scores, [r["cid"] for r in rows])
        if not order:
            raise ValueError(f"{task} {seed} {arm} has no eligible candidate for lr={lr}")
        r = rows[order[0]]
        winners.append(dict(arm=arm, task=task, seed=seed, lr=lr, candidates=len(rows), cid=r["cid"],
                            rep=r["rep"], sets=r["sets"], tau=r["tau"], best=r["best"], ran=r["ran"],
                            test_error=r["test_error"], wrong=r["wrong"]))
    return winners


def sources(study, base=sg.STUDY, radius=RADIUS_STUDY, workers=1, *, root=None):
    """Write source diagnostics and return grid and checkpoint rows in task/seed order."""
    records.check_study(study, root)
    if workers < 1:
        raise ValueError("workers must be positive")
    jobs = [(t, s, base, radius, root) for t in data_api.stems() for s in sg.EVAL_SEEDS]
    if workers == 1:
        pairs = list(map(_pair, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            pairs = list(pool.map(_pair, jobs))
    grid = [row for rows, _ in pairs for row in rows]
    checkpoints = [cp for _, cp in pairs]
    out = records.RESULTS / "t1" / study
    out.mkdir(exist_ok=True, parents=True)
    data_api.write_csv(out / "grid.csv", grid)
    data_api.write_csv(out / "checkpoints.csv", checkpoints)
    data_api.write_csv(out / "by_lr.csv", by_learning_rate(grid))
    for name, entries in manifests(checkpoints).items():
        (out / f"{name}.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
        print(f"{name}: {len(entries)} sources", flush=True)
    return grid, checkpoints


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--base", default=sg.STUDY)
    ap.add_argument("--radius", default=RADIUS_STUDY)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    sources(args.study, args.base, args.radius, args.workers)


if __name__ == "__main__":
    main()
