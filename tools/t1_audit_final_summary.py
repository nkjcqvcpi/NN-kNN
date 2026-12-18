"""Summarise AC-Audit Pick-1 policies and export the validation-selected model references.

Run with python -m tools.t1_audit_final_summary --study S. The ranking is recomputed
within each pool of candidates, in plan order. Errors in the comparison tables use
the original capped split's target units. No model is fitted or replayed here.
"""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch

from model.common import tracking
from model.t1 import audit_final_data as streams, records, sota_gap as sg
from tools import t1_audit_final as runner, t1_sota_gap as data_api, t1_sota_stage2 as stage
from tools.t1_pair_gate import compare


POLICIES = ("capped", "anchor", "lr", "reg", "final")
LR = frozenset(("anchor", "bias", "metric", "encoder"))
REG = frozenset(("anchor", "nobias", "nolocal", "none", "soft"))
MANIFESTS = {"final": "selection.json", "lr": "lr.json", "reg": "reg.json"}


def _check(condition, where):
    if not condition:
        raise ValueError(f"Missing or inconsistent AC-Audit record at {where}")


def select(validation):
    """Return the winning arm and pool size. Only validation half scores enter this function."""
    _check("anchor" in validation, "anchor")
    picks = {}
    for policy, keep in (("anchor", {"anchor"}), ("lr", LR), ("reg", REG), ("final", set(validation))):
        pool = [arm for arm in validation if arm in keep]
        order = stage.eval_ranking(validation, pool)
        _check(order, f"{policy} validation scores")
        picks[policy] = (pool[order[0]], len(pool))
    return picks


def _checked_unit(key, task, seed, data, split, sets, ratio, root, *, arm=None, params=None):
    """Check the two target arrays and re-score the stored predictions on their own scale."""
    unit = tracking.load_unit(key, config=None, root=root, arrays=True)
    source = key.run_id
    _check(unit is not None and unit.info.run_id == source and unit.info.result_digest, source)
    _check("model" in unit.states(), source)
    row, scores = records.record(unit, "row"), records.record(unit, "scores")
    _check((row["task"], row["seed"], row["split_sha256"]) == (task, seed, split), source)
    _check(row["split_sha256_trvt"] == stage.split_sha_trvt(data.meta["split_indices"]), source)
    _check(row["candidate_id"] == key.unit[-2] and row["family"] == runner.ac.FAMILY, source)
    _check((row["n_train"], row["n_val"], row["n_test"]) ==
           (len(data.y_train), len(data.y_val), len(data.y_test)), source)
    _check(not row.get("diverged") and 1 <= row["best_epoch"] <= row["epochs_run"], source)
    cfg = unit.config
    _check(cfg["split_sha256"] == split and cfg["early_stop_rows"] == row["early_stop_rows"] == "A", source)
    if arm is not None:
        _check(cfg["arm"] == row["arm"] == arm and cfg["parameters"] == params, source)
        _check(cfg["template"] == runner.source_key(task, seed).run_id, source)
        epochs, patience = runner.ac.schedule(len(data.y_train))
        _check((cfg["epochs"], cfg["patience"], cfg["batch_size"]) ==
               (epochs, patience, runner.ac.BATCH), source)
    else:
        # Match the three explicit rates to the two implicit ties in the old runner.
        template = runner.seeds()[task][str(seed)]
        p = dict(template["params"])
        lr = p.pop("lr_bias")
        _check(p.pop("lr_weights") == lr and p.pop("lr_feature") ==
               (lr * .1 if p["representation"] == "mlp" else None), source)
        expected = dict(p, lr_case=lr, top_k=10, pre_topk_mask=False)
        _check(cfg["parameters"] == expected and row["n_train"] == template["reference_rows"], source)
    kind = data.task_type
    for part, target in (("validation", data.y_val), ("test", data.y_test)):
        expected = target.cpu().numpy()
        pred = unit.array(part + "_prediction")
        _check(np.array_equal(unit.array(part + "_target"), expected), f"{source} {part} target")
        _check(len(pred) == len(expected) and np.isfinite(pred).all(), f"{source} {part} prediction")
        for name, rows in (sets.items() if part == "validation" else (("test", None),)):
            measured = sg.score_rows(pred, target, kind, rows)
            saved = scores[name]
            _check(measured["n"] == saved["n"] and measured["wrong"] == saved["wrong"] and
                   all(math.isclose(measured[k], saved[k], rel_tol=1e-9, abs_tol=1e-12)
                       for k in ("err", "loss")), f"{source} {name} scores")
    # Within a pool all candidates share one training target scale. Rank the
    # original scores and convert only the exported errors for paired comparisons.
    validation = {name: scores[name] for name in stage.RANK_ROWS}
    test = scores["test"]
    values = dict(source=source, result_digest=unit.info.result_digest, split_sha256=split,
                  n_train=row["n_train"], n_val=row["n_val"], n=test["n"], best_epoch=row["best_epoch"],
                  epochs_run=row["epochs_run"], scale=ratio, val_error=scores["all"]["err"] * ratio,
                  val_A=scores["A"]["err"] * ratio,
                  val_B=scores["B"]["err"] * ratio, test_error_native=test["err"],
                  test_error=test["err"] * ratio, wrong=test["wrong"])
    return validation, values


def seed_rows(study, task, seed, root=None, *, include_candidates=False):
    """Require every planned candidate. On unchanged splits the anchor reuses its original unit."""
    reference = data_api.load_data(task, seed)
    data = streams.load(task, seed)
    ratio = streams.scale(data, reference)
    old_split, split = data_api.split_sha(reference), data_api.split_sha(data)
    changed = len(data.y_train) > len(reference.y_train)
    _check(changed == (task in stage.binding_tasks()), f"{task} s{seed} training cap")
    _check(changed or (split == old_split and ratio == 1.), f"{task} s{seed} unchanged split")
    sets = data_api.row_sets(data, seed)
    source = runner.source_key(task, seed)
    old_validation, capped = _checked_unit(source, task, seed, reference, old_split, sets, 1., root)
    validation, values = {}, {}
    plan = runner.plan(task, seed)
    for arm, params in plan.items():
        key = runner.unit_key(study, task, seed, arm)
        if arm == "anchor":
            _check((key.run_id == source.run_id) == (not changed), key.run_id)
            if not changed:
                validation[arm], values[arm] = old_validation, capped
                continue
        validation[arm], values[arm] = _checked_unit(key, task, seed, data, split, sets, ratio, root,
                                                   arm=arm, params=params)
    picks = {"capped": ("capped", 1), **select(validation)}
    values["capped"] = capped
    rows = [dict(task=task, seed=seed, arm=policy, selected_arm=winner, candidates=count,
                 cap_changed=changed, **values[winner]) for policy, (winner, count) in picks.items()]
    if not include_candidates:
        return rows
    candidates = []
    for arm, p in plan.items():
        params = {"tau": None, "radius_divisor": None, "lambda_expdist": None, **p}
        epochs, patience = runner.ac.schedule(values[arm]["n_train"])
        candidates.append(dict(task=task, seed=seed, arm=arm, selected=arm == picks["final"][0],
                               epochs=epochs, patience=patience, **params, **values[arm]))
    return rows, candidates


def manifests(rows):
    """Only identify the chosen checkpoints. Exclude test statistics from all manifests."""
    out = {policy: [] for policy in MANIFESTS}
    for row in rows:
        if row["arm"] in out:
            out[row["arm"]].append(dict(task=row["task"], seed=row["seed"], source=row["source"],
                                        result_digest=row["result_digest"], arm=row["selected_arm"]))
    return out


def _means(errors, tasks):
    cls = [errors[t] for t in tasks if sg.task_type_of(t) == "classification"]
    reg = [errors[t] for t in tasks if sg.task_type_of(t) == "regression"]
    return dict(n_cls=len(cls), n_reg=len(reg), accuracy_pct=100 * (1 - mean(cls)) if cls else None,
                rmse=mean(reg) if reg else None)


def aggregate(rows):
    """Weight seeds equally within task and tasks equally within each metric."""
    cells, changed = {}, {}
    for row in rows:
        a, t, s = row["arm"], row["task"], row["seed"]
        group = cells.setdefault((a, t), {})
        _check(a in POLICIES and s not in group, (a, t, s))
        _check(changed.setdefault(t, row["cap_changed"]) == row["cap_changed"], (t, s))
        group[s] = row
    tasks = list(changed)
    errors, validation, per_task = {a: {} for a in POLICIES}, {a: {} for a in POLICIES}, []
    for t in tasks:
        for a in POLICIES:
            by = cells.get((a, t), {})
            _check(set(by) == set(sg.EVAL_SEEDS), (t, a, "seeds"))
            seed_errors = {f"test_error_s{s}": by[s]["test_error"] for s in sg.EVAL_SEEDS}
            err = errors[a][t] = mean(seed_errors.values())
            val = validation[a][t] = mean(by[s]["val_error"] for s in sg.EVAL_SEEDS)
            per_task.append(dict(task=t, arm=a, cap_changed=changed[t], test_error_mean=err,
                                 val_error_mean=val,
                                 accuracy_pct=100 * (1 - err) if sg.task_type_of(t) == "classification" else None,
                                 selected_arms="/".join(by[s]["selected_arm"] for s in sg.EVAL_SEEDS),
                                 **seed_errors))
    cls = [t for t in tasks if sg.task_type_of(t) == "classification"]
    scopes = dict(all=tasks, no_zebra=[t for t in tasks if t not in stage.ZEBRA_TASKS], cls14=cls,
                  cls12=[t for t in cls if t not in stage.ZEBRA_TASKS], reg15=[t for t in tasks if t not in cls],
                  cap5=[t for t in tasks if changed[t]], nochange24=[t for t in tasks if not changed[t]])
    # Compare protocols first, then incremental changes at full training size.
    pairs = [(a, "capped") for a in POLICIES[1:]] + [(a, "anchor") for a in POLICIES[2:]]
    pairs += [("final", "lr"), ("final", "reg")]
    summary = []
    for scope, subset in scopes.items():
        if not subset:
            continue
        for a, b in pairs:
            pair = compare(cells, sg.task_type_of, a, b, subset, sg.EVAL_SEEDS)
            _check(pair["tasks"] == len(subset), (scope, a, b))
            ref = _means(errors[b], subset)
            val = _means(validation[a], subset)
            test = _means(errors[a], subset)
            summary.append(dict(scope=scope, arm=a, reference=b, n_tasks=len(subset), **test,
                                accuracy_delta_pp=test["accuracy_pct"] - ref["accuracy_pct"] if test["n_cls"] else None,
                                rmse_delta=test["rmse"] - ref["rmse"] if test["n_reg"] else None,
                                reference_accuracy_pct=ref["accuracy_pct"], reference_rmse=ref["rmse"],
                                val_accuracy_pct=val["accuracy_pct"], val_rmse=val["rmse"],
                                wtl=pair["wtl"]))
    return per_task, summary


def _job(args):
    return seed_rows(*args, include_candidates=True)


def summarize(study, workers=1, *, root=None):
    records.check_study(study, root)
    if workers < 1:
        raise ValueError("workers must be positive")
    jobs = [(study, t, s, root) for t in data_api.stems() for s in sg.EVAL_SEEDS]
    if workers == 1:
        groups = list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            groups = list(pool.map(_job, jobs))
    rows = [r for selected, _ in groups for r in selected]
    candidates = [r for _, group in groups for r in group]
    tasks, summary = aggregate(rows)
    out = records.RESULTS / "t1" / study
    out.mkdir(exist_ok=True, parents=True)
    for name, values in (("cells", rows), ("per_task", tasks), ("summary", summary), ("candidates", candidates)):
        data_api.write_csv(out / f"{name}.csv", values)
    for policy, entries in manifests(rows).items():
        _check(len(entries) == len(jobs), policy)
        (out / MANIFESTS[policy]).write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(jobs)} task/seed checkpoints per policy in {out}")
    return rows, tasks, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(1)
    summarize(args.study, args.workers)


if __name__ == "__main__":
    main()
