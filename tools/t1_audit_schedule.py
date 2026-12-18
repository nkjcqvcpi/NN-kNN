"""Paired continuation of validation-selected AC-Audit checkpoints, no new model search.

Each manifest entry is [task, seed, candidate_id, source_study]. Run both arms with
python -m tools.t1_audit_schedule --study S --manifest selected.json
The recorded source run contains the best weights and the corresponding Adam state.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
from pathlib import Path

os.environ.setdefault("NNKNN_DEVICE", "cpu")

import numpy as np
import torch

from model.common import tracking
from model.common.core import CoreConfig
from model.t1 import audit_ablate as aa, records
from tools import t1_audit_radius as radius
from tools import t1_sota_gap as data_api, t1_sota_stage2 as stage

FACTORS = {"hold": 1.0, "drop": 0.2, "clip5": 1.0, "even": 1.0}
EXTRA_EPOCHS = 120
PATIENCE = 40
ORDER_OFFSET = 100_000


def source_key(source, task, seed, cid):
    if cid in dict(radius.options(task)):
        return radius.unit_key(source, task, cid, seed)
    if cid not in dict(stage.declared("aca_eval", task)):
        raise ValueError(f"Unknown candidate {task} {cid}")
    return stage.unit_key(source, "aca_eval", task, cid, seed)


def unit_key(study, task, seed, cid, arm):
    return records.key(study, task, radius.FAMILY, arm, cid, f"s{seed}")


def fit_tail(parent, d, arm, order_seed):
    """Use a common, fresh permutation stream. Allow epoch zero to win either criterion."""
    info = parent["info"]
    cc = CoreConfig(**info["core"])
    if cc.mlp_dropout or info["spec"]["family"] != radius.FAMILY:
        raise ValueError("Expected the deterministic AC-Audit architecture")
    factor = FACTORS[arm]
    cc = dataclasses.replace(cc, epochs=EXTRA_EPOCHS, patience=PATIENCE, lr_case=cc.lr_case * factor,
                             lr_glocal=cc.lr_glocal * factor, lr_feature=cc.lr_feature * factor,
                             grad_clip=5.0 if arm == "clip5" else cc.grad_clip)
    model = aa.from_state(parent)
    model.spec = dict(model.spec, matrix_distance=len(d["X_train"]) > radius.audit_radius.MATRIX_THRESHOLD)
    torch.testing.assert_close(model.base.cases, d["X_train"], rtol=0, atol=0)
    plain = {}
    initial = {}

    def monitor(ep, val, current, opt):
        if ep == 0:
            initial.update(val)
            if not math.isclose(val["val_criterion"], info["best_val"], rel_tol=1e-4, abs_tol=1e-5):
                raise ValueError(f"Validation replay mismatch: {val} vs {info['best_val']}")
        if cc.task_type == "regression" and val["val_task"] < plain.get("best_val", math.inf) - 1e-9:
            plain.update(best_val=val["val_task"], best_epoch=ep, weights=copy.deepcopy(current.state_dict()),
                         opt=copy.deepcopy(opt.state_dict()))

    opt, record = aa.train(model, d["X_train"], d["y_train"], d["X_val"], d["y_val"], cc,
                           optimizer_state=info["optimizer_state"], order_seed=order_seed,
                           keep_initial=True, on_validation=monitor, even_batches=arm == "even")
    if not math.isfinite(record["best_val"]):
        raise FloatingPointError("Invalid validation loss")
    common = dict(core=dataclasses.asdict(cc), spec=model.spec, case_default_bias=info["case_default_bias"],
                  bias_init=info["bias_init"], audit=info["audit"], start_epoch=info["best_epoch"],
                  initial_validation=initial, order_seed=order_seed, lr_factor=factor, **record)
    if "radius" in info:
        common["radius"] = info["radius"]
    states = {"model": dict(model_state=model.state_dict(),
                            info=dict(common, optimizer_state=opt.state_dict(), criterion="val_criterion"))}
    if plain:
        states["plain"] = dict(model_state=plain["weights"],
                               info=dict(common, optimizer_state=plain["opt"], criterion="val_task",
                                         best_epoch=plain["best_epoch"], best_val=plain["best_val"]))
    return states


def run_one(study, task, seed, cid, source, arm, *, source_root=None, root=None):
    key = source_key(source, task, seed, cid)
    u = tracking.load_unit(key, config=None, arrays=True, root=source_root)
    if u is None:
        raise ValueError(f"Source unavailable: {key.run_id}")
    r = records.record(u, "row")
    if (r["task"], r["seed"], r["candidate_id"], r["early_stop_rows"]) != (task, seed, cid, "A"):
        raise ValueError("Source does not match manifest")
    config = dict(kind="ac_audit_schedule", version=1, parent=key.run_id, parent_result=u.info.result_digest,
                  split_sha256=r["split_sha256"], arm=arm, lr_factor=FACTORS[arm], max_extra=EXTRA_EPOCHS,
                  patience=PATIENCE, batch_order_seed=seed + ORDER_OFFSET, keep_initial=True,
                  matrix_threshold=radius.audit_radius.MATRIX_THRESHOLD, early_stop_rows="A", torch_threads=1)

    if arm == "even":
        config["even_batches"] = True
    if arm == "clip5":
        config["grad_clip"] = 5.0

    def compute(run):
        data = data_api.load_data(task, seed)
        if data_api.split_sha(data) != r["split_sha256"]:
            raise ValueError("Split differs from original")
        for part, arr in (("validation", data.y_val), ("test", data.y_test)):
            np.testing.assert_array_equal(arr.numpy(), u.array(part + "_target"))
            run.log_array(part + "_target", arr.numpy())
        states = fit_tail(u.load_state("model"), stage.r9_fit_data(data, seed), arm, config["batch_order_seed"])
        records.log_curves(run, states["model"]["info"]["history"])
        metrics = {}
        for name, state in states.items():
            info = state["info"]
            run.save_state(name, records.storable(state))
            model = aa.from_state(state)
            scores = {}
            for part, x, y in (("validation", data.X_val, data.y_val), ("test", data.X_test, data.y_test)):
                pred = np.asarray(aa.predict(model, x), dtype=np.float64)
                if not np.isfinite(pred).all():
                    raise FloatingPointError(f"Invalid {part} prediction")
                run.log_array(name + "_" + part, pred)
                if part == "validation":
                    scores.update(data_api.scores_of(pred, y, data.task_type, data_api.row_sets(data, seed)))
                else:
                    scores["test"] = radius.sg.score_rows(pred, y, data.task_type)
            run.log_record(name + "_scores", records.jsonable(scores))
            metrics[name + "_test_error"] = scores["test"]["err"]
            metrics[name + "_best_epoch"] = info["best_epoch"]
        run.log_final(metrics)

    return data_api.ensure(unit_key(study, task, seed, cid, arm), config, compute, root)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--source-root", type=Path)
    ap.add_argument("--arms", choices=list(FACTORS), nargs="+", default=["hold", "drop"])
    args = ap.parse_args()
    records.check_study(args.study)
    torch.set_num_threads(1)
    for row in json.loads(args.manifest.read_text()):
        for arm in args.arms:
            run_one(args.study, *row, arm, source_root=args.source_root)


if __name__ == "__main__":
    main()
