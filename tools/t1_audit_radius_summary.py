"""Compare radius-based AC-Audit with Round 9, from recorded units only.

Run with --study ac_radius_20261217 --baseline-study sota_gap_20261213_r760.
With --tasks, write one separate by_task/<stem>/ directory per task for parallel readers.
Without it, write the complete study tables directly under results/t1/<study>/.

The fixed controls match representation and set count at lr_case=.01 and tau=.25.
For the raw candidates this comparison changes the learning rate as well as the temperature.
The expanded ranking appends the new configurations after the old ones for tie breaking.
The matched ranking replaces the three controls in place, keeping the original budget of 32.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
from statistics import mean

import numpy as np

from model.common import tracking
from model.t1 import records, sota_gap as sg
from tools import t1_audit_radius as radius
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage2 as s2


BASELINE = "aca_eval"


def _unit(key, root):
    unit = tracking.load_unit(key, config=None, root=root, arrays=True)
    if unit is None:
        raise ValueError(f"Missing or incomplete unit {key.run_id}")
    return unit


def _control(opts, params):
    """Keep task-level penalties, representation and set count unchanged."""
    fixed = dict(params, lr_case=0.01, tau=0.25)
    del fixed["radius_divisor"]
    hits = [cid for cid, p in opts if p == fixed]
    if len(hits) != 1:
        raise ValueError(f"Expected one Round 9 control for {fixed}, found {len(hits)}")
    return hits[0]


def seed_rows(study, baseline_study, stem, seed, root=None):
    """Hold at most one task and seed of predictions, keeping only scalar rows afterwards."""
    old = s2.declared(BASELINE, stem)
    new = radius.options(stem)
    old_ids, new_ids = [c for c, _ in old], [c for c, _ in new]
    ids = old_ids + new_ids
    label = f"{stem} s{seed}"
    if len(old_ids) != 32 or not new_ids or len(ids) != len(set(ids)):
        raise ValueError(f"{label} invalid or overlapping candidate lists")
    view, miss = s2.load_eval_seed(baseline_study, BASELINE, stem, seed, root)
    if view is None:
        raise ValueError(f"{label} incomplete Round 9 baseline: {miss}")
    if view["options"] != old_ids or any(view["fit"][c]["params"] != p for c, p in old):
        raise ValueError(f"{label} Round 9 grid mismatch")
    # load_eval_seed checks all baseline split digests and returns the first unit's
    # test target. Read that same unit's validation target for the cross-study check.
    first = s2.unit_key(baseline_study, BASELINE, stem, old_ids[0], seed)
    yv = _unit(first, root).array("validation_target")
    y, split = view["y"], view["split"]
    if not split["grid"] or not split["trvt"] or split["n"] != len(y):
        raise ValueError(f"{label} invalid Round 9 split")
    sc, preds, fit = view["sc"], view["preds"], view["fit"]
    radii, picks, refs, replacements = {}, {}, {}, {}
    for cid, p in new:
        u = _unit(radius.unit_key(study, stem, cid, seed), root)
        row, scores = records.record(u, "row"), records.record(u, "scores")
        if u.config["parameters"] != p or (row["task"], row["seed"], row["candidate_id"]) != (stem, seed, cid):
            raise ValueError(f"{label} {cid} configuration mismatch")
        expected_config = dict(k=5, epochs=radius.EPOCHS, patience=radius.PATIENCE, early_stop_rows="A")
        if any(u.config.get(k) != v for k, v in expected_config.items()):
            raise ValueError(f"{label} {cid} protocol mismatch")
        got = dict(grid=u.config["split_sha256"], trvt=row["split_sha256_trvt"], n=row["n_test"])
        if got != split or row["split_sha256"] != split["grid"]:
            raise ValueError(f"{label} {cid} split mismatch")
        for name, expected in (("validation_target", yv), ("test_target", y)):
            if not np.array_equal(u.array(name), expected):
                raise ValueError(f"{label} {cid} {name} mismatch")
        sc[cid] = {h: scores[h] for h in s2.RANK_ROWS}
        if sum(sc[cid][h]["n"] for h in s2.RANK_ROWS) != len(yv):
            raise ValueError(f"{label} {cid} incomplete validation halves")
        fit[cid] = dict(params=p, best_epoch=row.get("best_epoch"), epochs_run=row.get("epochs_run"))
        r = radii[cid] = row["radius"]
        if (r["k"] != 5 or r["divisor"] != p["radius_divisor"] or
                not math.isfinite(r["scale"]) or r["scale"] <= 0 or
                (r["B"] != r["scale"] and r["B"] != 0) or
                r["tau"] != max(r["scale"] / r["divisor"], radius.audit_radius.MIN_TAU)):
            raise ValueError(f"{label} {cid} radius mismatch")
        if row.get("diverged"):
            preds[cid] = None
        else:
            pred = np.asarray(u.array("test_prediction"), dtype=np.float64)
            if len(pred) != len(y):
                raise ValueError(f"{label} {cid} incomplete test prediction")
            preds[cid] = pred if np.isfinite(pred).all() else None
        suffix = f"{p['representation']}_s{p['glocal_fw_set_num']}"
        arm, control = f"radius_{suffix}", f"fixed_{suffix}"
        if arm in picks:
            raise ValueError(f"{label} duplicate radius variant {arm}")
        picks[arm], picks[control] = [cid], [_control(old, p)]
        replacements[picks[control][0]] = cid
        refs[arm] = control

    matched = [replacements.get(c, c) for c in old_ids]
    for name, opts in ((BASELINE, old_ids), ("radius", new_ids), ("matched", matched), ("combined", ids)):
        # Recompute both half-ranks on the entire pool, including the old entries.
        order = [opts[i] for i in s2.eval_ranking(sc, opts)]
        if not order or (name != "radius" and len(order) < s2.TOP):
            raise ValueError(f"{label} too few eligible candidates for {name}")
        picks[f"{name}_pick1"] = order[:1]
        if name != "radius":
            picks[f"{name}_top5"] = order[:s2.TOP]
    refs.update(radius_pick1="aca_eval_pick1", combined_pick1="aca_eval_pick1", combined_top5="aca_eval_top5",
                matched_pick1="aca_eval_pick1", matched_top5="aca_eval_top5")
    kind = sg.task_type_of(stem)
    cells, chosen = [], []
    for arm, members in picks.items():
        key = dict(arm=arm, task=stem, seed=seed)
        score = s2.ensemble_score(preds, members, y, kind)
        cells.append(dict(**key, **s2.test_cell(score, kind), reference=refs.get(arm), members="+".join(members),
                          n_radius=sum(c in radii for c in members), split_sha256=split["grid"]))
        for rank, c in enumerate(members, 1):
            f, r = fit[c], radii.get(c) or {}
            p = f["params"]
            chosen.append(dict(**key, rank=rank, cid=c, source_study=study if c in radii else baseline_study,
                               representation=p["representation"], glocal_fw_set_num=p["glocal_fw_set_num"],
                               lr_case=p["lr_case"], B=r.get("B"), divisor=p.get("radius_divisor"),
                               tau=r.get("tau", p.get("tau")), fallback=r.get("fallback"),
                               best_epoch=f["best_epoch"], epochs_run=f["epochs_run"],
                               val_A_error=sc[c]["A"]["err"], val_B_error=sc[c]["B"]["err"]))
    return cells, chosen


def task_rows(study, baseline_study, stem, root=None):
    cells, chosen, per_task = [], [], []
    groups = {}
    for seed in sg.EVAL_SEEDS:
        rows, members = seed_rows(study, baseline_study, stem, seed, root)
        cells.extend(rows)
        chosen.extend(members)
        for r in rows:
            groups.setdefault(r["arm"], {})[seed] = r
    kind = sg.task_type_of(stem)
    for arm, by in groups.items():
        errs = {f"test_error_s{s}": by[s]["test_error"] for s in sg.EVAL_SEEDS}
        error = float(np.mean(list(errs.values())))
        ref = by[sg.EVAL_SEEDS[0]]["reference"]
        delta = error - mean(v["test_error"] for v in groups[ref].values()) if ref else None
        cls = kind == "classification"
        per_task.append(dict(arm=arm, task=stem, task_type=kind, test_error_mean=error,
                             accuracy_mean=1 - error if cls else None, **errs,
                             accuracy_pct=100 * (1 - error) if cls else None,
                             rmse=None if cls else error, reference=ref, delta_error=delta,
                             accuracy_delta_pp=-100 * delta if cls and ref else None,
                             rmse_delta=delta if not cls else None))
    return dict(cells=cells, per_task=per_task, chosen=chosen)


def _write(out, tables):
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        tsg.write_csv(out / f"{name}.csv", rows)
    print(f"{len(tables['cells'])} cells -> {out}", flush=True)


def overview(tables):
    """Task-weighted raw means and paired error comparisons for the full 29-task study."""
    from tools.t1_pair_gate import compare

    zebra, special = s2.ZEBRA_TASKS
    tasks = list(tsg.stems())
    cls = [t for t in tasks if sg.task_type_of(t) == "classification"]
    reg = [t for t in tasks if sg.task_type_of(t) == "regression"]
    natural = [t for t in cls if t not in (zebra, special)]
    cells = {}
    for row in tables["cells"]:
        cells.setdefault((row["arm"], row["task"]), {})[row["seed"]] = row
    errors, refs = {}, {}
    for row in tables["per_task"]:
        arm = row["arm"]
        errors.setdefault(arm, {})[row["task"]] = row["test_error_mean"]
        refs[arm] = row["reference"]
    result = []
    for arm, err in sorted(errors.items()):
        ref = refs[arm]
        metrics = dict(arm=arm, acc14=100 * mean(1 - err[t] for t in cls),
                       acc12=100 * mean(1 - err[t] for t in natural), rmse15=mean(err[t] for t in reg),
                       zebra=100 * (1 - err[zebra]), special=100 * (1 - err[special]), ref=ref)
        for scope, group in (("all29", tasks), ("noz27", natural + reg), ("cls12", natural), ("reg15", reg)):
            pair = compare(cells, sg.task_type_of, arm, ref, group, sg.EVAL_SEEDS) if ref else {}
            metrics[scope + "_wtl"] = pair.get("wtl")
        for field, group, factor in (("accuracy_delta_pp", cls, -100), ("no_zebra_accuracy_delta_pp", natural, -100),
                                     ("rmse_delta", reg, 1)):
            metrics[field] = factor * mean(err[t] - errors[ref][t] for t in group) if ref else None
        result.append(metrics)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--baseline-study", required=True)
    parser.add_argument("--tasks", nargs="+", help="Write individual task tables under by_task/<stem>/")
    parser.add_argument("--root", type=Path, help="Run root for both studies (default $NNKNN_RUNS)")
    args = parser.parse_args(argv)
    for study in (args.study, args.baseline_study):
        records.check_study(study, args.root)
    out = records.RESULTS / "t1" / args.study
    tasks = [tsg.resolve_task(t) for t in args.tasks] if args.tasks else tsg.stems()
    tables = dict(cells=[], per_task=[], chosen=[])
    for stem in dict.fromkeys(tasks):
        rows = task_rows(args.study, args.baseline_study, stem, args.root)
        if args.tasks:
            _write(out / "by_task" / stem, rows)
        else:
            for name, items in rows.items():
                tables[name].extend(items)
            print(f"{stem} complete", flush=True)
    if not args.tasks:
        if len(tasks) == 29:
            tables["summary"] = overview(tables)
        _write(out, tables)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
