"""Three AC-Audit candidates with a training-only fifth-neighbour temperature.

Run with python -m tools.t1_audit_radius --study S [--tasks ...] [--seeds ...].
The data, per-task penalties and scoring are from the 2026-12-13 study, Round 9.
"""
from __future__ import annotations

import argparse
import math
import os
import time

os.environ.setdefault("NNKNN_DEVICE", "cpu")  # Initialise on CPU before fit moves the model.

import numpy as np
import torch

from model.common.artifacts import config_id
from model.t1 import audit_ablate, audit_radius, records, sota_gap as sg
from tools import t1_sota_gap as data_api, t1_sota_stage2 as stage

# With sigmoid(8*(b-d)/B - 4) the log odds have slope -8/B in distance.
# Use that slope for the softmax logits. No temperature fit on validation or test.
GRID = (("raw", 1, 0.05), ("raw", 4, 0.05), ("mlp", 4, 0.01))
DIVISOR = 8.0
EPOCHS, PATIENCE = 300, 40
FAMILY = audit_radius.FAMILY


def options(stem):
    template = dict(stage.declared("aca_eval", stem)[0][1])
    del template["tau"]
    out = []
    for representation, sets, lr in GRID:
        p = dict(template, representation=representation, glocal_fw_set_num=sets,
                 lr_case=lr, radius_divisor=DIVISOR)
        out.append((config_id(p), p))
    return tuple(out)


def unit_key(study, stem, cid, seed):
    return records.key(study, stem, FAMILY, "radius", cid, f"s{seed}")


def run_one(study, stem, seed, index, data, *, device="cpu", root=None):
    cid, p = options(stem)[index]
    config = dict(kind="t1_ac_audit_radius", version=1, task=stem, family=FAMILY, seed=int(seed),
                  candidate_id=cid, parameters=p, epochs=EPOCHS, patience=PATIENCE, k=5,
                  data=data_api.task_info(stem)["data"], split_sha256=data_api.split_sha(data),
                  early_stop_rows="A", torch_threads=1)

    def compute(run):
        d = stage.r9_fit_data(data, seed)
        start = time.perf_counter()
        model, info = audit_radius.fit(p, d, seed, EPOCHS, PATIENCE, device=device)
        seconds = time.perf_counter() - start
        if not math.isfinite(info["best_val"]):
            raise FloatingPointError("No finite validation epoch")
        records.log_curves(run, info["history"])
        run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
        scores = {}
        for name, x, y in (("validation", data.X_val, data.y_val), ("test", data.X_test, data.y_test)):
            pred = np.asarray(audit_ablate.predict(model, x), dtype=np.float64)
            if not np.isfinite(pred).all():
                raise FloatingPointError(f"Non-finite {name} predictions")
            run.log_array(name + "_prediction", pred)
            run.log_array(name + "_target", y.numpy())
            if name == "validation":
                scores.update(data_api.scores_of(pred, y, data.task_type, data_api.row_sets(data, seed)))
            else:
                scores["test"] = sg.score_rows(pred, y, data.task_type)
        row = dict(task=stem, family=FAMILY, arm="radius", seed=int(seed), candidate_id=cid,
                   radius=info["radius"], device=device, fit_seconds=seconds,
                   n_train=len(data.y_train), n_val=len(data.y_val), n_test=len(data.y_test),
                   val_error=scores["all"]["err"], val_loss=scores["all"]["loss"],
                   test_error=scores["test"]["err"], early_stop_rows="A",
                   split_sha256=config["split_sha256"],
                   split_sha256_trvt=stage.split_sha_trvt(data.meta["split_indices"]),
                   best_epoch=info["best_epoch"], epochs_run=info["epochs_run"], diverged=None)
        run.log_record("row", records.jsonable(row))
        run.log_record("scores", records.jsonable(scores))
        run.log_final(records.numeric({**row, **info["radius"]}))

    return data_api.ensure(unit_key(study, stem, cid, seed), config, compute, root)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--tasks", nargs="+", choices=data_api.stems(), default=data_api.stems())
    ap.add_argument("--seeds", nargs="+", type=int, choices=sg.EVAL_SEEDS, default=sg.EVAL_SEEDS)
    ap.add_argument("--configs", nargs="+", type=int, choices=range(len(GRID)), default=range(len(GRID)))
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    records.check_study(args.study)
    torch.set_num_threads(1)
    for stem in args.tasks:
        for seed in args.seeds:
            data = data_api.load_data(stem, seed)
            for i in args.configs:
                run_one(args.study, stem, seed, i, data, device=args.device)


if __name__ == "__main__":
    main()
