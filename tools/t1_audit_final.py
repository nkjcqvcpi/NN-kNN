"""Train the uncapped AC-Audit candidate set. Seed templates are validation-only picks.

Run with python -m tools.t1_audit_final --study S [--tasks ...] [--seeds ...] [--arms ...].
Each run contains a restorable AuditFix, its optimizer, curves, scores, predictions and targets.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import os
import time
from pathlib import Path

os.environ.setdefault("NNKNN_DEVICE", "cpu")

import numpy as np
import torch
from model.common import tracking
from model.common.artifacts import config_id
from model.t1 import ac_audit as ac, audit_final_data as data_api, records, sota_gap as sg
from tools import t1_sota_gap as gap, t1_sota_stage2 as stage

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "t1" / "ac_audit"
STUDY = "ac_final_20261217"


@functools.cache
def seeds():
    return json.loads((CONFIG / "seeds.json").read_text(encoding="utf-8"))


def source_key(task, seed):
    stream, study, *parts = seeds()[task][str(seed)]["source"].split("/")
    if stream != "t1" or parts[0] != task or parts[-1] != f"s{seed}":
        raise ValueError("Invalid source")
    return records.key(study, *parts)


def plan(task, seed):
    """One-axis contrasts plus a joint low-bias-rate, unpenalized configuration."""
    p = dict(seeds()[task][str(seed)]["params"])
    lb = p["lambda_case_bias"]
    reg = "lambda_expdist" in p
    rates = dict(lr_bias=p["lr_bias"] * .1)
    choices = dict(anchor=p, bias=dict(p, **rates), metric=dict(p, lr_weights=p["lr_weights"] * 3))
    if p["lr_feature"] is not None:
        rates["lr_feature"] = p["lr_feature"] * 3
        choices["encoder"] = dict(p, lr_feature=rates["lr_feature"])
    choices["nobias"] = dict(p, lambda_case_bias=0.)
    zero = dict(lambda_case_bias=0.)
    soft = dict(lambda_case_bias=lb * .1)
    if reg:
        zero["lambda_expdist"] = 0.
        soft["lambda_expdist"] = p["lambda_expdist"] * .1
        choices["nolocal"] = dict(p, lambda_expdist=0.)
        choices["none"] = dict(p, **zero)
    choices.update(soft=dict(p, **soft), joint=dict(p, **zero, **rates))
    return choices


def unit_key(study, task, seed, arm):
    if arm == "anchor" and task not in stage.binding_tasks():
        return source_key(task, seed)
    params = plan(task, seed)[arm]
    return records.key(study, task, ac.FAMILY, arm, config_id(params), f"s{seed}")


def run_one(study, task, seed, arm, *, device="cpu", root=None):
    key = unit_key(study, task, seed, arm)
    if arm == "anchor" and task not in stage.binding_tasks():
        unit = tracking.load_unit(key, config=None, root=root, arrays=False)
        if unit is None:
            raise ValueError(f"Missing uncapped source {key.run_id}")
        return unit
    params = plan(task, seed)[arm]
    data = data_api.load(task, seed)
    n = len(data.y_train)
    epochs, patience = ac.schedule(n)
    config = dict(kind="ac_audit_final", version=1, task=task, seed=int(seed), arm=arm, parameters=params,
                  family=ac.FAMILY, template=source_key(task, seed).run_id, early_stop_rows="A",
                  split_sha256=gap.split_sha(data), epochs=epochs, patience=patience, batch_size=ac.BATCH,
                  data=dict(gap.task_info(task)["data"], splits=stage.full_splits(task)))

    def compute(run):
        start = time.monotonic()

        def progress(ep, row):
            if ep == 1 or ep % 20 == 0:
                print(f"{key.run_id} {ep}/{epochs} val={row['val_loss']:.5g} {time.monotonic()-start:.1f}s",
                      flush=True)

        model, info = ac.fit(params, stage.r9_fit_data(data, seed), seed, device=device, progress=progress)
        elapsed = time.monotonic() - start
        records.log_curves(run, info["history"])
        scores = {}
        for part, x, y in (("validation", data.X_val, data.y_val), ("test", data.X_test, data.y_test)):
            pred = np.asarray(ac.predict(model, x.to(device)), dtype=np.float64)
            if not np.isfinite(pred).all():
                raise FloatingPointError(f"{task} invalid {part} predictions")
            run.log_array(part + "_prediction", pred)
            run.log_array(part + "_target", y.numpy())
            if part == "validation":
                scores.update(gap.scores_of(pred, y, data.task_type, gap.row_sets(data, seed)))
            else:
                scores["test"] = sg.score_rows(pred, y, data.task_type)
        run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
        row = dict(task=task, family=ac.FAMILY, arm=arm, seed=int(seed), candidate_id=config_id(params),
                   device=device, fit_seconds=elapsed, n_train=n, n_val=len(data.y_val), n_test=len(data.y_test),
                   val_error=scores["all"]["err"], test_error=scores["test"]["err"],
                   early_stop_rows="A", split_sha256=config["split_sha256"],
                   split_sha256_trvt=stage.split_sha_trvt(data.meta["split_indices"]),
                   best_epoch=info["best_epoch"], epochs_run=info["epochs_run"], diverged=None)
        run.log_record("row", records.jsonable(row))
        run.log_record("scores", records.jsonable(scores))
        run.log_final(records.numeric(row))

    return gap.ensure(key, config, compute, root)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--tasks", nargs="+", choices=gap.stems(), default=gap.stems())
    ap.add_argument("--seeds", nargs="+", type=int, choices=sg.EVAL_SEEDS, default=sg.EVAL_SEEDS)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--arms", nargs="+")
    args = ap.parse_args()
    records.check_study(args.study)
    torch.set_num_threads(1)
    for task in args.tasks:
        for seed in args.seeds:
            for arm in args.arms or plan(task, seed):
                run_one(args.study, task, seed, arm, device=args.device)


if __name__ == "__main__":
    main()
