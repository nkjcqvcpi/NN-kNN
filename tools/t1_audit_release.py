"""Verify an entire AC-Audit release by replaying its selected checkpoints on CPU.

Use --install to update the default manifest only after all references pass.
This does not train, score new candidates or modify the underlying run units.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit as ac, ac_audit_release as release, records
from tools import t1_audit_final as runner, t1_audit_final_summary as summary


def verify_one(study, task, seed, manifest, root=None):
    rows = summary.seed_rows(study, task, seed, root)
    chosen, = summary.manifests(rows)["final"]
    if chosen != release._entry(task, seed, manifest):
        raise ValueError(f"Selection does not match validation ranks for {task} s{seed}")
    model, data = ac.load_with_data(task, seed, manifest=manifest, root=root)
    unit = tracking.load_unit(chosen["source"], config=None, root=root)
    info = unit.load_state("model", map_location="cpu")["info"]
    params = runner.plan(task, seed)[chosen["arm"]]
    groups = {g["name"]: g["lr"] for g in info["optimizer_state"]["param_groups"]}
    if unit.config.get("kind") == "ac_audit_final":
        expected = dict(bias=params["lr_bias"], weights=params["lr_weights"])
    else:
        expected = dict(case=params["lr_bias"], glocal=params["lr_weights"])
    if params["lr_feature"] is not None:
        expected["feature"] = params["lr_feature"]
    if (groups != expected or model.spec["lambda_case_bias"] != params["lambda_case_bias"]
            or model.spec["lambda_expdist"] != params.get("lambda_expdist", 0.)):
        raise ValueError(f"Optimizer or penalty mismatch in {chosen['source']}")
    epochs, patience = ac.schedule(len(data.y_train))
    steps = math.ceil(len(data.y_train) / ac.BATCH)
    epoch = info["best_epoch"]
    if ((info["core"]["epochs"], info["core"]["patience"], info["core"]["batch_size"]) !=
            (epochs, patience, ac.BATCH) or not 1 <= epoch <= info["epochs_run"] <= epochs):
        raise ValueError(f"Schedule mismatch in {chosen['source']}")
    state = info["optimizer_state"]["state"]
    if not state or any(int(v["step"]) != epoch * steps for v in state.values()):
        raise ValueError(f"Adam step mismatch in {chosen['source']}")
    replay = {}
    for part, x in (("validation", data.X_val), ("test", data.X_test)):
        actual, saved = ac.predict(model, x), unit.array(part + "_prediction")
        np.testing.assert_allclose(actual, saved, rtol=1e-5, atol=1e-5, equal_nan=False,
                                   err_msg=f"{chosen['source']} {part}")
        if data.task_type == "classification":
            np.testing.assert_array_equal(actual.argmax(1), saved.argmax(1))
        replay[part + "_max_difference"] = float(np.abs(actual - saved).max())
    return dict(**chosen, n_train=len(data.y_train), epochs=epochs, patience=patience,
                best_epoch=epoch, epochs_run=info["epochs_run"], adam_steps=epoch * steps,
                effective_tau=float(model.base.tau), **params, **replay)


def _job(args):
    return verify_one(*args)


def verify(study, workers=1, *, install=False, root=None):
    records.check_study(study, root)
    if workers < 1:
        raise ValueError("workers must be positive")
    out = records.RESULTS / "t1" / study
    manifest = out / "selection.json"
    content = manifest.read_bytes()
    jobs = [(study, t, s, manifest, root) for t in runner.gap.stems() for s in runner.sg.EVAL_SEEDS]
    if len(json.loads(content)) != len(jobs):
        raise ValueError("Unexpected number of selected checkpoints")
    if workers == 1:
        rows = list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            rows = list(pool.map(_job, jobs))
    if manifest.read_bytes() != content:
        raise ValueError("Selection changed during verification")
    runner.gap.write_csv(out / "resolved.csv", rows)
    if install:
        path = Path(release.MANIFEST)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_bytes(content)
        tmp.replace(path)
    print(f"Verified {len(rows)} AC-Audit checkpoints in {study}, installed={install}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--install", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    verify(args.study, args.workers, install=args.install)


if __name__ == "__main__":
    main()
