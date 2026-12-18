"""Audit the paired AC-Audit continuations from recorded units and replay their checkpoints."""
from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch

from model.common import tracking
from model.t1 import audit_ablate as aa, records, sota_gap as sg
from tools import t1_audit_schedule as schedule, t1_sota_gap as gap
from tools.t1_pair_gate import compare
from tools.t1_audit_final_summary import _means


def _verify(condition, where):
    if not condition:
        raise ValueError(f"Missing or inconsistent schedule record at {where}")


def _checkpoint_rows(args):
    torch.set_num_threads(1)
    study, task, seed, cid, arms = args
    kind = sg.task_type_of(task)
    rows = []
    data = gap.load_data(task, seed)
    source = None
    for arm in arms:
        key = schedule.unit_key(study, task, seed, cid, arm)
        u = tracking.load_unit(key, config=None)
        _verify(u is not None, key.run_id)
        cfg = u.config
        _verify(cfg["split_sha256"] == gap.split_sha(data) and cfg["arm"] == arm and
                cfg["batch_order_seed"] == seed + schedule.ORDER_OFFSET and cfg["keep_initial"] and
                cfg["lr_factor"] == schedule.FACTORS[arm] and cfg["early_stop_rows"] == "A", key.run_id)
        if source is None:
            source = tracking.load_unit(cfg["parent"], config=None)
            _verify(source is not None, cfg["parent"])
            parent = records.record(source, "row")
            _verify((parent["task"], parent["seed"], parent["candidate_id"]) == (task, seed, cid), key.run_id)
            base = records.record(source, "scores")
            base_info = source.load_state("model")["info"]
            old_lr = base_info["core"]["lr_case"]
            rows.append(dict(task=task, seed=seed, cid=cid, arm="base", n=base["test"]["n"],
                             test_error=base["test"]["err"], wrong=base["test"]["wrong"], lr=old_lr,
                             val_A=base["A"]["err"], val_B=base["B"]["err"], best=parent["best_epoch"],
                             ran=parent["epochs_run"], hit_cap=parent["epochs_run"] == 300))
        _verify(cfg["parent"] == source.info.run_id and cfg["parent_result"] == source.info.result_digest,
                key.run_id)
        for name in ("test_target", "validation_target"):
            np.testing.assert_array_equal(u.array(name), source.array(name))
        for name in (["model", "plain"] if kind == "regression" else ["model"]):
            state = u.load_state(name)
            info = state["info"]
            core = info["core"]
            expected_lr = old_lr * cfg["lr_factor"]
            _verify(core["lr_case"] == expected_lr and core["grad_clip"] == (5.0 if arm == "clip5" else 0.5)
                    and bool(cfg.get("even_batches")) == (arm == "even") and core["batch_size"] == 64, key.run_id)
            h = info["history"]
            _verify(len(h) == info["epochs_run"] <= schedule.EXTRA_EPOCHS and
                    not any(r["train_self_retained_pairs"] or r["empty_rows"] for r in h), key.run_id)
            metric = info["criterion"]
            best, at = info["initial_validation"][metric], 0
            for r in h:
                if r[metric] < best - 1e-9:
                    best, at = r[metric], r["epoch"]
            _verify(info["best_epoch"] == at and info["best_val"] == best, key.run_id)
            steps = {int(s["step"]) for s in info["optimizer_state"]["state"].values()}
            _verify(steps == {(parent["best_epoch"] + at) * math.ceil(parent["n_train"] / 64)}, key.run_id)
            saved = u.array(name + "_test")
            replay = aa.predict(aa.from_state(state), data.X_test)
            np.testing.assert_allclose(replay, saved, rtol=1e-4, atol=1e-5)
            scores = records.record(u, name + "_scores")
            test = sg.score_rows(saved, data.y_test, kind)
            _verify(test["err"] == scores["test"]["err"], key.run_id)
            rows.append(dict(task=task, seed=seed, cid=cid, arm=arm if name == "model" else arm + "_plain",
                             n=test["n"], test_error=test["err"], wrong=test["wrong"], lr=expected_lr,
                             val_A=scores["A"]["err"], val_B=scores["B"]["err"], best=at, ran=len(h),
                             hit_cap=parent["epochs_run"] == 300, replay_max=float(np.max(np.abs(saved - replay))),
                             clip_fraction=mean(r["clip_fraction"] for r in h)))
    return rows


def aggregate(rows):
    cells = {}
    for r in rows:
        group = cells.setdefault((r["arm"], r["task"]), {})
        _verify(r["seed"] not in group, r["task"])
        group[r["seed"]] = r
    per_task = []
    for (arm, t), by in cells.items():
        _verify(set(by) == set(sg.EVAL_SEEDS), t)
        err = mean(r["test_error"] for r in by.values())
        per_task.append(dict(task=t, arm=arm, error_mean=err,
                             accuracy_pct=100 * (1 - err) if sg.task_type_of(t) == "classification" else None,
                             best_epochs="/".join(str(by[s]["best"]) for s in sg.EVAL_SEEDS),
                             mean_clip=mean(r["clip_fraction"] for r in by.values()) if arm != "base" else None))
    table = []
    for a, b in (("hold", "base"), ("drop", "base"), ("drop", "hold"),
                 ("hold_plain", "hold"), ("drop_plain", "drop"), ("clip5", "hold"), ("even", "hold")):
        tasks = [t for arm, t in cells if arm == a]
        cls = [t for t in tasks if sg.task_type_of(t) == "classification"]
        reg = [t for t in tasks if t not in cls]
        for label, subset in (("all", tasks), ("no_zebra", [t for t in tasks if "zebra" not in t]),
                              ("cls", cls), ("cls_no_zebra", [t for t in cls if "zebra" not in t]), ("reg", reg)):
            if not subset:
                continue
            pair = compare(cells, sg.task_type_of, a, b, subset, sg.EVAL_SEEDS)
            _verify(pair["tasks"] == len(subset), (a, b, label))
            test, ref = (_means({t: mean(v["test_error"] for v in cells[arm, t].values())
                                for t in subset}, subset) for arm in (a, b))
            row = dict(arm=a, reference=b, scope=label, n_tasks=len(subset), wtl=pair["wtl"],
                       **test, reference_accuracy_pct=ref["accuracy_pct"], reference_rmse=ref["rmse"],
                       accuracy_delta_pp=test["accuracy_pct"] - ref["accuracy_pct"] if test["n_cls"] else None,
                       rmse_delta=test["rmse"] - ref["rmse"] if test["n_reg"] else None,
                       p_unadjusted=pair["p"])
            if label.startswith("cls") or label == "reg":
                metric = "accuracy_pct" if label.startswith("cls") else "rmse"
                row.update(result=test[metric], baseline=ref[metric])
            table.append(row)
    return per_task, table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    records.check_study(args.study)
    d = records.RESULTS / "t1" / args.study
    d.mkdir(exist_ok=True, parents=True)
    units = {}
    root = tracking.runs_root() / "t1" / args.study
    for unit in tracking.iter_runs(root):
        _, _, task, family, arm, cid, seed = unit.run_id.split("/")
        _verify(family == schedule.radius.FAMILY and arm in schedule.FACTORS, unit.run_id)
        units.setdefault((task, int(seed[1:]), cid), []).append(arm)
    _verify(len(units) == len(gap.stems()) * len(sg.EVAL_SEEDS), "study dimensions")
    _verify({(t, s) for t, s, _ in units} == {(t, s) for t in gap.stems() for s in sg.EVAL_SEEDS},
            "missing seeds")
    _verify(all({"hold", "drop"} <= set(arms) for arms in units.values()), "paired arms")
    jobs = [(args.study, *key, sorted(arms)) for key, arms in sorted(units.items())]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for result in pool.map(_checkpoint_rows, jobs) for r in result]
    tasks, summary = aggregate(rows)
    for file, table in (("cells", rows), ("per_task", tasks), ("summary", summary)):
        gap.write_csv(d / (file + ".csv"), table)
    print(f"Checked {sum(map(len, units.values()))} continuations and {len(rows)-len(units)} checkpoints.")


if __name__ == "__main__":
    main()
