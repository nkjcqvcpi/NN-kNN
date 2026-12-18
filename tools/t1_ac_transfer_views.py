"""Hybrid controls and external references from already trained release splits.

The tabular models are kept separate from the native solution-difference study.
Projection uses only training cases. No external predictions enter the native arm.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit, ac_audit_release as release, ac_contrast as cc
from model.t1 import native_baselines as nb, records, sota_gap as sg, audit_final_data
from tools import t1_ac_pair_rf as rf, t1_sota_gap as gap, t1_sota_metrics as sm, t1_sota_stage2 as st
from tools.t1_ac_oof import required

STUDY = "ac_views_20261217"


def predict_train(arm, unit, data, raw):
    import io
    import joblib

    state = unit.load_state("model")
    if state["format"] != "joblib":
        raise ValueError(arm)
    model = joblib.load(io.BytesIO(state["bytes"].numpy().tobytes()))
    if isinstance(model, nb.NativeCatBoost):
        from catboost import Pool

        pool = Pool(
            model.frame(raw.train, model.numeric, model.categorical),
            cat_features=model.cat_indices(),
            thread_count=1,
        )
        if model.task == "classification":
            return nb.expand_proba(
                model.model.predict_proba(pool, thread_count=1), model.model.classes_, model.num_classes
            )
        return model.model.predict(pool, thread_count=1)
    return nb.predict(model, data.X_train, raw.train)


def references(task, seed, split):
    full = task in st.binding_tasks()
    refs = {}
    for k in ("catboost", "tabm", "mnca"):
        arm = k + "_eval" + ("_full" if full else "")
        if task not in st.arm_tasks(arm):
            continue
        data, _ = sm.selected_members(sg.STUDY, arm, task, seed)
        if data is None:
            raise ValueError(f"Missing {arm} {task} {seed}")
        members = data[arm + "_top5"]
        if members[0] != data[arm + "_pick1"][0]:
            raise ValueError("Different validation ranking")
        units = [required(st.unit_key(sg.STUDY, arm, task, i, seed)) for i in members]
        for u in units:
            if records.record(u, "row")["split_sha256"] != split:
                raise ValueError("Mismatched split")
        refs[k] = (arm, units)
    pfn = gap.require(
        st.pfn_full_key(sg.STUDY, task, seed) if full else gap.ukey(sg.STUDY, "s0_7", task, "pfn8", seed)
    )
    if records.record(pfn, "row")["split_sha256"] != split:
        raise ValueError("TabPFN split mismatch")
    return refs, pfn


def run(job):
    study, task, seed = job
    torch.set_num_threads(1)
    entry = release._entry(task, seed, None)
    src = rf.source_unit(entry, None)
    meta = records.record(src, "row")
    refs, pfn = references(task, seed, meta["split_sha256"])
    cfg = dict(
        algorithm="hybrid_case_effects_v1",
        source=entry,
        pfn=rf.identity(pfn),
        refs={k: [rf.identity(u) for u in units] for k, (_, units) in refs.items()},
    )

    def compute(unit):
        unit.load_resume()
        model, d = ac_audit.load_with_data(task, seed)
        raw = nb.raw_view(d, seed)
        train = {}
        shapes = {"validation": (len(d.y_val), -1), "test": (len(d.y_test), -1)}
        predictions = {k: {} for k in shapes}
        for name, (arm, units) in refs.items():
            if name in ("tabm", "catboost"):
                case = [
                    np.asarray(predict_train(arm, u, d, raw), dtype=np.float64).reshape(len(d.X_train), -1)
                    for u in units
                ]
                train[name] = np.mean(case, axis=0)
            for part, shape in shapes.items():
                values = []
                for u in units:
                    np.testing.assert_array_equal(
                        src.array(part + "_target").reshape(-1), u.array(part + "_target").reshape(-1)
                    )
                    values.append(u.array(part + "_prediction").reshape(shape))
                predictions[part][name + "_top5"] = np.mean(values, axis=0)
                predictions[part][name + "_pick1"] = values[0]
        p = rf.itc.numpy_state(pfn.load_state("predictions"))
        case_vals = np.stack(list(train.values()), axis=1)
        for part, shape in shapes.items():
            k = "val" if part == "validation" else "test"
            np.testing.assert_array_equal(src.array(part + "_target").reshape(-1), p["y_" + k].reshape(-1))
            predictions[part]["tabpfn8"] = p[k].reshape(shape)
            for name, v in predictions[part].items():
                if not np.isfinite(v).all():
                    raise ValueError(f"Invalid {name}")
                unit.log_array(part + "_" + name, v)
            a, b = cc.project(model, getattr(d, "X_" + k), case_vals, shuffle_seed=seed + 1443)
            np.testing.assert_allclose(a[:, 0], src.array(part + "_prediction"), rtol=1e-5, atol=1e-5)
            unit.log_array(part + "_anchors", a[:, 1:])
            unit.log_array(part + "_perm_anchors", b[:, 1:])
        unit.log_record(
            "row",
            dict(
                heads=list(train),
                methods=list(predictions["test"]),
                scale=audit_final_data.scale(d, gap.load_data(task, seed)),
                split_sha256=gap.split_sha(d),
            ),
        )
        unit.log_final(dict(n=len(d.X_train)))

    with threadpool_limits(limits=1):
        gap.ensure(rf.key(study, task, seed, "views"), cfg, compute)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--tasks", nargs="+")
    ap.add_argument("--seeds", nargs="+", type=int, default=sg.EVAL_SEEDS)
    args = ap.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s) for t in (args.tasks or gap.stems()) for s in args.seeds]
    if args.workers == 1:
        for job in jobs:
            run(job)
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            futures = [pool.submit(run, j) for j in jobs]
            for f in futures:
                f.result()


if __name__ == "__main__":
    main()
