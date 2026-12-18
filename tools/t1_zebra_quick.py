"""Small CPU study of the audited, ID-only all-case model on both Zebra tasks.

Run once per task and seed, for example:
    python tools/t1_zebra_quick.py --study zq15 --task zebra_special --seed 50 --evaluate
Omit --evaluate for validation only. For completed pairs of tasks:
    python tools/t1_zebra_quick.py --study zq15 --summary 50 51 52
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
from model.t1 import audit_ablate as audit, records
from tools import t1_grid_search as grid

ID_ONLY = "nnknn_aa_all_i"
CUTOFF = "nnknn_aa_all"
TASKS = ("zebra", "zebra_special")


def inputs(name):
    path = ROOT / "configs/t1/audit_ablate_20261208" / f"classification__{name}__p2.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    base, = grid.expand_grid(cfg["grids"][ID_ONLY])
    assert audit.family_switches(ID_ONLY) == dict(audit.ALL, loo="id")
    assert audit.family_switches(CUTOFF) == audit.ALL
    return grid.split_loader(cfg, cfg["datasets"][0]), base


def candidates(base):
    for sets, tau, rate in itertools.product((4, 16), (0.25, 0.1, 0.05, 0.02), (0.01, 0.05)):
        yield dict(base, glocal_fw_set_num=sets, tau=tau, lr_case=rate)
    # A smaller temperature amplifies the case biases as well as the distances.
    for sets, tau in itertools.product((4, 16, 32), (0.1, 0.05)):
        yield dict(base, glocal_fw_set_num=sets, tau=tau, lr_case=0.05, lambda_case_bias=100.0)
    for tau in (0.1, 0.05):
        yield dict(base, glocal_fw_set_num=32, tau=tau, lr_case=0.05)
    for sets, tau, penalty in itertools.product((4, 16), (0.05, 0.1), (100.0, 1000.0)):
        yield dict(base, glocal_fw_set_num=sets, tau=tau, lr_case=0.1, lambda_case_bias=penalty)


def fit_unit(study, data, name, seed, params, family=ID_ONLY):
    cid = config_id(params)
    key = records.key(study, name, family, cid, f"s{seed}")
    config = grid.trial_config(Path(name) / family, family, cid, params, "validation",
                               data, seed, 300, 40)
    config.update(kind="t1_zebra_fit", switches=audit.family_switches(family))
    unit = tracking.resolve_unit(key, config=config)
    if unit is not None:
        return tracking.load_run(unit.path, arrays=False).record("fit"), unit.path
    full = data(seed)
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val,
                   y_val=full.y_val, task=full.task_type, classes=full.num_classes)
    with tracking.open_run(key, config=config) as run:
        model, info = grid.fit_candidate(family, params, allowed, seed, 300, 40, run=run)
        history = info["history"]
        records.log_curves(run, history)
        pred = audit.predict(model, full.X_val)
        val = grid.numeric_metrics(pred, full.y_val.numpy(), "classification")
        row = dict(cid=cid, params=params, family=family, seed=seed, name=name,
                   wrong=int((pred.argmax(1) != full.y_val.numpy()).sum()), loss=val["loss"],
                   best_epoch=info["best_epoch"], epochs=info["epochs_run"],
                   self_votes=sum(h["train_self_retained_pairs"] for h in history),
                   masked=sum(h["train_distance_excluded_pairs"] for h in history),
                   source_sha256=grid.current_source())
        if row["self_votes"] or (family == ID_ONLY and row["masked"]):
            raise RuntimeError(f"Unexpected leave-one-out behavior: {row}")
        out = grid.TrialUnit(run)
        out.predictions("validation", pred, full.y_val)
        out.model(model, family, info)
        run.log_record("fit", row)
        run.log_final(records.numeric(row))
    return row, run.path


def ranked(fits):
    """Tie-break validation mistakes by validation log loss, then declared order."""
    return sorted(fits, key=lambda item: (item[0]["wrong"], item[0]["loss"]))


def selections(fits, base):
    by_id = {row["cid"]: (row, path) for row, path in fits}

    def fixed(**changes):
        return [by_id[config_id(dict(base, **changes))]]

    best = ranked(fits)
    groups = {"audit": fixed(), "tau10": fixed(tau=0.1), "tau05": fixed(tau=0.05),
              "rate05": fixed(tau=0.05, lr_case=0.05)}
    for sets in (4, 16, 32):
        groups[f"sets{sets}"] = fixed(tau=0.05, lr_case=0.05, lambda_case_bias=100.0,
                                     glocal_fw_set_num=sets)
    return dict(groups, single=best[:1], top5=best[:5])


@torch.no_grad()
def score(study, name, seed, data, groups):
    """Freeze every comparison before touching test rows. Reuse fitted weights for all votes."""
    key = records.key(study, name, "score", f"s{seed}")
    members = {label: [[r["family"], r["cid"]] for r, _ in chosen] for label, chosen in groups.items()}
    config = dict(kind="t1_zebra_score", data=grid.data_definition(data), seed=seed,
                  members=members, ranking="validation_mistakes_loss_order", vote="mean_probabilities")
    unit = tracking.resolve_unit(key, config=config)
    if unit is not None:
        return tracking.load_run(unit.path, arrays=False).record("outcome")
    full = data(seed)
    y = full.y_test.numpy()
    with tracking.open_run(key, config=config) as run:
        run.log_array("test_target", y)
        cache, result = {}, {}
        for label, chosen in groups.items():
            for row, path in chosen:
                if path in cache:
                    continue
                saved = tracking.load_run(path)
                model = audit.from_state(saved.load_state("model"))
                np.testing.assert_allclose(audit.predict(model, full.X_val), saved.array("validation_prediction"),
                                           rtol=1e-5, atol=1e-7)
                weights = model.weights().numpy()
                # The two halves of Zebra (b) have different informative axes. Diagnostic only.
                indices = np.asarray(full.meta["split_indices"]["train"])
                axis = (indices >= 110).astype(int)
                share = weights[np.arange(len(axis)), axis] / weights.sum(1)
                cache[path] = audit.predict(model, full.X_test), float(share.mean())
            probs = np.mean([cache[path][0] for _, path in chosen], axis=0)
            pred = probs.argmax(1)
            result[label] = dict(wrong=int((pred != y).sum()), n=len(y),
                                 counts=np.bincount(pred, minlength=2).tolist(),
                                 signal_share=float(np.mean([cache[path][1] for _, path in chosen])),
                                 members=[row for row, _ in chosen])
            run.log_array(f"{label}_prediction", probs)
        run.log_record("outcome", result)
        run.log_final({f"{label}/accuracy": 1 - v["wrong"]/v["n"] for label, v in result.items()})
    return result


def summarize(study, seeds):
    """Read recorded predictions only. Include all seeds, including failures to learn."""
    if len(seeds) != len(set(seeds)):
        raise ValueError("Repeated seeds would double-count the same split")
    for name in TASKS:
        results = []
        for seed in seeds:
            path = tracking.unit_dir(records.key(study, name, "score", f"s{seed}"))
            run = tracking.load_run(path)
            outcome = run.record("outcome")
            target = run.array("test_target")
            for tag, row in outcome.items():
                predicted = run.array(f"{tag}_prediction").argmax(1)
                if row["n"] != len(target) or row["wrong"] != int((predicted != target).sum()):
                    raise ValueError(f"Inconsistent prediction record for {name} {seed} {tag}")
            winner = outcome["single"]["members"][0]
            control = outcome["cutoff"]["members"][0]
            changed = int((run.array("single_prediction").argmax(1) !=
                           run.array("cutoff_prediction").argmax(1)).sum())
            p = winner["params"]
            print(name, seed, "sets/tau/rate/penalty", p["glocal_fw_set_num"], p["tau"], p["lr_case"],
                  p["lambda_case_bias"], "class counts", outcome["single"]["counts"],
                  "cutoff pairs/changed labels", control["masked"], changed)
            results.append(outcome)
        for tag in results[0]:
            rows = [r[tag] for r in results]
            wrong = [r["wrong"] for r in rows]
            n = sum(r["n"] for r in rows)
            share = np.mean([r["signal_share"] for r in rows])
            print(name, tag, wrong, f"{n-sum(wrong)}/{n} = {1-sum(wrong)/n:.2%}",
                  f"mean weight on informative axis {share:.2%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--summary", nargs="+", type=int, metavar="SEED")
    parser.add_argument("--evaluate", action="store_true", help="score the frozen selections and cutoff control")
    args = parser.parse_args()
    records.check_study(args.study)
    if args.summary:
        if args.evaluate or args.task or args.seed is not None:
            parser.error("--summary reads completed scores and takes only --study and the list of seeds")
        return summarize(args.study, args.summary)
    if not args.task or args.seed is None:
        parser.error("training requires --task and --seed")
    torch.set_num_threads(1)
    data, base = inputs(args.task)
    fits = [fit_unit(args.study, data, args.task, args.seed, p) for p in candidates(base)]
    groups = selections(fits, base)
    winner = groups["single"][0][0]
    print(args.task, args.seed, "validation mistakes", winner["wrong"], winner["params"], flush=True)
    if args.evaluate:
        groups["cutoff"] = [fit_unit(args.study, data, args.task, args.seed, winner["params"], CUTOFF)]
        outcomes = score(args.study, args.task, args.seed, data, groups)
        print(args.task, args.seed, "test mistakes", {k: v["wrong"] for k, v in outcomes.items()}, flush=True)


if __name__ == "__main__":
    main()
