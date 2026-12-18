"""Matched, validation-selected AC and AC-Audit searches.

    python tools/t1_ac_search.py --study wy15 --task wine --seed 50 --fit both
    python tools/t1_ac_search.py --study wy15 --task wine --seed 50 --score
    python tools/t1_ac_search.py --study wy15 --summary 50 51 52
    python tools/t1_ac_search.py --study cmp15 --task body_fat --seed 50 --fit both
    python tools/t1_ac_search.py --study cmp15 --task body_fat --seed 50 --score
    python tools/t1_ac_search.py --study cmp15 --summary 50 51 52 --suite followup

Use --fit ac_audit to run AC-Audit alone. Scoring requires both completed fit
grids. The stored audit family names stay unchanged.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path
import sys

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model.common import tracking
from model.common.artifacts import config_id
from model.regression_workflow import evaluate_regression_predictions
from model.t1 import allcase_fix as ac, audit_ablate as audit, records
from tools import t1_grid_search as grid

ORIGINAL = {"wine": "classification", "yacht": "regression"}
FOLLOWUP = {"breast_cancer": "classification", "energy_efficiency": "regression", "body_fat": "regression"}
TASKS = ORIGINAL | FOLLOWUP
FAMILIES = {"ac": ac.CONTROL, "ac_audit": "nnknn_aa_all_i"}
EPOCHS, PATIENCE = 300, 40


def inputs(name):
    stem = f"{TASKS[name]}__{name}"
    folder = ROOT / "configs/t1"
    old = yaml.safe_load((folder / f"allcase_fix_20261206/{stem}.yaml").read_text(encoding="utf-8"))
    new = yaml.safe_load((folder / f"audit_ablate_20261208/{stem}__p2.yaml").read_text(encoding="utf-8"))
    ds, = new["datasets"]
    if old["datasets"] != [ds] or old["splits"] != new["splits"] or ds["task_type"] != TASKS[name]:
        raise ValueError("The two reference studies must agree on the dataset and splits")
    if audit.family_switches(FAMILIES["ac_audit"]) != dict(audit.ALL, loo="id"):
        raise ValueError("The audited variant must use every audit switch except distance exclusion")
    base, = grid.expand_grid(old["grids"][ac.CONTROL])
    audited, = grid.expand_grid(new["grids"][FAMILIES["ac_audit"]])
    return grid.split_loader(new, ds), {"ac": base, "ac_audit": audited}


def candidates(bases, arm, *, compact=False):
    """Both arms see exactly the same settings for all six common parameters."""
    base = bases[arm]
    yield base
    seen = {config_id(base)}
    if compact:
        # Nine matched learning-rate/set choices and three representation/temperature checks.
        rep = bases["ac"]["representation"]
        other = "mlp" if rep == "raw" else "raw"
        settings = [*itertools.product((rep,), (1, 4, 16), (0.01, 0.05, 0.1), (0.5,)),
                    (rep, 4, 0.1, 0.05), (other, 4, 0.1, 0.5), (other, 4, 0.1, 0.05)]
    else:
        settings = itertools.product(("raw", "mlp"), (1, 4, 16), (0.01, 0.05, 0.1), (0.05, 0.5))
    for representation, sets, rate, tau in settings:
        params = dict(base, representation=representation, glocal_fw_set_num=sets,
                      lr_case=rate, tau=tau)
        cid = config_id(params)
        if cid not in seen:
            seen.add(cid)
            yield params
    # Include both historical references, preserving audit-only regularizers.
    for reference in bases.values():
        params = dict(base, **{k: reference[k] for k in ac.BASE_PARAMETERS})
        cid = config_id(params)
        if cid not in seen:
            seen.add(cid)
            yield params


def metrics(pred, target, task, scale):
    if not np.isfinite(pred).all():
        raise ValueError("Nonfinite predictions")
    if task == "regression":
        scores = evaluate_regression_predictions(torch.as_tensor(pred), target,
                                                 y_mean_raw=scale[0], y_std_raw=scale[1])
        return dict(error=scores["rmse_z"], loss=scores["rmse_z"]**2, rmse_raw=scores["rmse_raw"])
    scores = grid.numeric_metrics(pred, target.numpy(), task)
    wrong = int(np.count_nonzero(pred.argmax(1) != target.numpy()))
    return dict(error=wrong / len(target), loss=scores["loss"], wrong=wrong)


def trial(study, data, name, seed, params, arm, *, fit):
    family = FAMILIES[arm]
    cid = config_id(params)
    key = records.key(study, name, family, cid, f"s{seed}")
    cfg = grid.trial_config(Path(name) / family, family, cid, params, "validation",
                            data, seed, EPOCHS, PATIENCE)
    switches = ac.SWITCHES[family] if arm == "ac" else audit.family_switches(family)
    cfg.update(kind="t1_ac_search", switches=switches)
    unit = tracking.resolve_unit(key, config=cfg)
    if unit is not None:
        return tracking.load_run(unit.path, arrays=False).record("fit"), unit.path
    if not fit:
        raise ValueError(f"Missing fit for {name} {arm} {cid} seed {seed}")
    full = data(seed)
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val,
                   y_val=full.y_val, task=full.task_type, classes=full.num_classes)
    with tracking.open_run(key, config=cfg) as run:
        model, info = grid.fit_candidate(family, params, allowed, seed, EPOCHS, PATIENCE, run=run)
        history = info["history"]
        if any(h["train_distance_excluded_pairs"] or h.get("train_self_retained_pairs", 0) for h in history):
            raise RuntimeError("Unexpected leave-one-out behavior")
        records.log_curves(run, history)
        pred = grid.prediction(model, family, full.X_val, full.task_type)
        val = metrics(pred, full.y_val, full.task_type, full.y_scale)
        row = dict(cid=cid, family=family, params=params, seed=seed, best_epoch=info["best_epoch"],
                   epochs=info["epochs_run"], source_sha256=grid.current_source(),
                   split=grid.split_digest(full.meta["split_indices"]), **val)
        out = grid.TrialUnit(run)
        out.predictions("validation", pred, full.y_val)
        out.model(model, family, info)
        run.log_record("fit", row)
        run.log_final({f"validation/{k}": v for k, v in val.items()})
    return row, run.path


def ranked(fits):
    def key(item):
        row, _ = item
        p = row["params"]
        return (row["error"], row["loss"], p["representation"], p["glocal_fw_set_num"], p["lr_case"], p["tau"])
    return sorted(fits, key=key)


def selections(fits, *, paired=False):
    """Form groups without reading any test data. The first fit is each saved reference."""
    groups = {}
    for arm, items in fits.items():
        best = ranked(items)
        reference = items[0][0]["params"]
        rate_sets = [item for item in best if item[0]["params"]["tau"] == 0.5
                     and item[0]["params"]["representation"] == reference["representation"]]
        groups[arm + "_reference"] = items[:1]
        groups[arm + "_rate_sets"] = rate_sets[:1]
        groups[arm + "_one_set"] = [item for item in best if item[0]["params"]["glocal_fw_set_num"] == 1][:1]
        groups[arm + "_single"] = best[:1]
        groups[arm + "_top5"] = best[:5]
    if paired:
        # Keep AC's shared hyperparameters exactly fixed to distinguish retuning
        # from changing the model. Only AC-Audit has the audit-specific penalties.
        def shared(row):
            return tuple(row["params"][key] for key in sorted(ac.BASE_PARAMETERS))

        by_arm = {arm: {shared(row): (row, path) for row, path in items}
                  for arm, items in fits.items()}
        if by_arm["ac"].keys() != by_arm["ac_audit"].keys():
            raise ValueError("Unmatched AC and AC-Audit configurations")
        for arm, source in (("ac_audit", "ac_reference"), ("ac_audit", "ac_single"), ("ac", "ac_audit_single")):
            groups[f"{arm}_at_{source}"] = [by_arm[arm][shared(groups[source][0][0])]]
    for tag, group in groups.items():
        if not group:
            raise ValueError(f"No candidates available for {tag}")
    return groups


@torch.no_grad()
def score(study, name, seed, data, fits):
    groups = selections(fits, paired=name in FOLLOWUP)
    split = grid.split_digest(data(seed).meta["split_indices"])
    if any(row["split"] != split for items in fits.values() for row, _ in items):
        raise ValueError("Candidate splits disagree")
    key = records.key(study, name, "score", f"s{seed}")
    members = {tag: [[r["family"], r["cid"]] for r, _ in group] for tag, group in groups.items()}
    cfg = dict(kind="t1_ac_search_score", seed=seed, data=grid.data_definition(data), split=split,
               members=members, aggregation="mean_predictions", ranking="validation_error_then_loss")
    unit = tracking.resolve_unit(key, config=cfg)
    if unit is not None:
        return tracking.load_run(unit.path, arrays=False).record("scores")
    full = data(seed)
    predictions, scores = {}, {}
    with tracking.open_run(key, config=cfg) as run:
        run.log_array("test_target", full.y_test.numpy())
        run.log_record("scale", records.jsonable({"y_scale": full.y_scale}))
        for tag, chosen in groups.items():
            for row, path in chosen:
                if path in predictions:
                    continue
                unit = tracking.load_run(path)
                family = row["family"]
                impl = ac if family == ac.CONTROL else audit
                model = impl.from_state(unit.load_state("model"))
                np.testing.assert_allclose(impl.predict(model, full.X_val), unit.array("validation_prediction"),
                                           rtol=1e-5, atol=1e-7)
                predictions[path] = impl.predict(model, full.X_test)
            pred = np.mean([predictions[path] for _, path in chosen], axis=0, dtype=np.float64)
            scores[tag] = dict(metrics(pred, full.y_test, full.task_type, full.y_scale),
                               members=[r for r, _ in chosen], n=len(full.y_test))
            run.log_array(f"{tag}_prediction", pred)
        run.log_record("scores", scores)
        run.log_final({f"{tag}/error": row["error"] for tag, row in scores.items()})
    return scores


def summarize(study, seeds, tasks=ORIGINAL):
    """Verify each metric against the stored predictions before pooling seeds."""
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate seed")
    for name, task in tasks.items():
        results = []
        for seed in seeds:
            key = records.key(study, name, "score", f"s{seed}")
            run = tracking.load_run(tracking.unit_dir(key))
            rows = run.record("scores")
            target = torch.as_tensor(run.array("test_target"))
            scale = run.record("scale")["y_scale"]
            for tag, row in rows.items():
                value = metrics(run.array(f"{tag}_prediction"), target, task, scale)
                np.testing.assert_allclose(value["error"], row["error"], atol=1e-8)
                if tag.endswith("_single"):
                    winner = row["members"][0]
                    print(name, seed, tag, winner["params"], "best epoch", winner["best_epoch"])
            results.append(rows)
        print(name, "classification error" if task == "classification" else "standardized RMSE", seeds)
        for tag in results[0]:
            errors = [row[tag]["error"] for row in results]
            count = ""
            if task == "classification":
                count = f'{sum(r[tag]["wrong"] for r in results)}/{sum(r[tag]["n"] for r in results)} wrong'
            print(tag, " ".join(f"{x:.5f}" for x in errors), f"mean {np.mean(errors):.5f}", count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--suite", choices=("original", "followup"), help="tasks to include in --summary")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--fit", choices=(*FAMILIES, "both"))
    modes.add_argument("--score", action="store_true")
    modes.add_argument("--summary", nargs="+", type=int)
    args = parser.parse_args()
    records.check_study(args.study)
    torch.set_num_threads(1)
    if args.summary:
        if args.task or args.seed is not None:
            parser.error("--summary requires a study and list of seeds, optionally a suite")
        return summarize(args.study, args.summary, FOLLOWUP if args.suite == "followup" else ORIGINAL)
    if args.suite:
        parser.error("--suite applies only to --summary")
    if not args.task or args.seed is None:
        parser.error("--task and --seed are required for a fit or score")
    data, bases = inputs(args.task)
    fits = {}
    for arm in FAMILIES:
        if args.fit and args.fit not in (arm, "both"):
            continue
        fits[arm] = [trial(args.study, data, args.task, args.seed, params, arm, fit=bool(args.fit))
                     for params in candidates(bases, arm, compact=args.task in FOLLOWUP)]
        winner = ranked(fits[arm])[0][0]
        print(args.task, args.seed, arm, "validation", winner["error"], winner["params"], flush=True)
    if args.score:
        score(args.study, args.task, args.seed, data, fits)


if __name__ == "__main__":
    main()
