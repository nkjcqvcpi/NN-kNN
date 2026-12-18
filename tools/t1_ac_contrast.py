"""Fit NN-kNN solution-difference candidates. Stacking is a separate run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import torch
import numpy as np
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit, ac_audit_release as release, ac_contrast as cc, records, audit_final_data
from tools import t1_ac_pair_rf as rf, t1_sota_gap as gap

STUDY = "ac_delta_20261217"


def run(args):
    study, task, seed = args
    torch.set_num_threads(1)
    e = release._entry(task, seed, None)
    cfg = dict(source=e, estimator=cc.SETTINGS, algorithm="anchor_effects_v1")

    def compute(unit):
        unit.load_resume()
        m, d = ac_audit.load_with_data(task, seed)
        cls = d.task_type == "classification"
        print("fitting", task, seed, flush=True)
        heads = cc.fit(d.X_train.numpy(), d.y_train.numpy(), cls, seed)
        unit.save_state("heads", records.pack(heads))
        unit.log_record(
            "row",
            dict(
                task=task,
                seed=seed,
                heads=list(heads),
                split_sha256=gap.split_sha(d),
                scale=audit_final_data.scale(d, gap.load_data(task, seed)),
            ),
        )
        u = rf.source_unit(e, None)
        metrics = {}
        for part, query in (("validation", d.X_val), ("test", d.X_test)):
            out = cc.predict_features(m, heads, d.X_train, query, cls, seed)
            base = u.array(part + "_prediction").astype(np.float64)
            np.testing.assert_allclose(out["vote"], base, rtol=1e-5, atol=1e-5)
            out["vote"] = base
            for name, a in out.items():
                unit.log_array(part + "_" + name, a)
            metrics[part + "_n"] = len(query)
        unit.log_final(metrics)

    with threadpool_limits(limits=1):
        gap.ensure(rf.key(study, task, seed, "fit"), cfg, compute)
    return task, seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    records.check_study(args.study)
    rows = (
        json.loads(args.plan.read_text())
        if args.plan
        else [(t, s, 1) for t in gap.stems() for s in (50, 51, 52)]
    )
    jobs = [(args.study, t, int(s)) for t, s, *_ in rows]
    if len(set(jobs)) != len(jobs):
        ap.error("duplicate split")
    if args.workers == 1:
        for job in jobs:
            run(job)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            pending = [pool.submit(run, job) for job in jobs]
            for job in pending:
                job.result()


if __name__ == "__main__":
    main()
