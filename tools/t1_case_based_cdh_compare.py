"""Compare full-softmax case-based CDH with the recorded NN-CDH and RF baselines."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch

from model.common import tracking
from model.common.core import CoreConfig
from model.nnknn_model import normalize_cases
from model.t1 import records
from model.t1.calibration import FreeRadius
from model.t1.case_based_cdh import CaseBasedCDH
from model.t1.pairwise_adaptation import metrics, predict_pairs
from model.t1.pairwise_training import fit_forest
from model.t1.reuse import train_regression_adapter
from model.t1.sync import train_synchronized
from tools import t1_adapter_dropout as drop
from tools import t1_case_based_cdh as pilot
from tools import t1_forest_alternating as forests
from tools import t1_pairwise_redesign_summary as historical

EXPERIMENT = "cdh_cmp_v1"
BANKS = (0, 4)
CONTEXT_WEIGHTS = (0., 1., 3.)
TEMPERATURES = (.05, .15, .4)
FEATURE_SCALES = ("standard", "retrieval")
STRENGTHS = (0., .25, .5, .75, 1.)
RIDGE_PENALTIES = (.005, .05, .5)
PROTOCOL = dict(banks=BANKS, context_weights=CONTEXT_WEIGHTS, temperatures=TEMPERATURES,
                scales=FEATURE_SCALES, strengths=STRENGTHS, pre_topk_mask=False,
                key="signed_delta_plus_weighted_midpoint", local_pairs="same_limit_as_cb2",
                selection="validation_error_then_task_loss_then_grid_order")


def key_for(study, task, seed, method):
    return records.key(study, EXPERIMENT, task.split("__", 1)[1], method, f"s{seed}")


def required(key):
    unit = tracking.load_unit(key, config=None, arrays=False)
    if unit is None:
        raise ValueError(f"missing completed unit {key.run_id}")
    return unit


def core_unit(study, task, seed):
    core_study = "cb2" if task in pilot.TASKS else study
    unit = required(pilot.key_for(core_study, task, seed, "retrieval"))
    if unit.config["core"]["pre_topk_mask"]:
        raise ValueError("the comparison requires a full-softmax retrieval core")
    return unit


def select(rows):
    return min(rows, key=lambda row: (row["error"], row["task_loss"]))


def feature_scale(model):
    """A positive, mean-one diagonal metric from the first tier's case weights."""
    weights = model.glocal_weights[:model.case_count()]
    contributions = model.glocal_weightor(weights.new_ones((1, len(weights), model.feature_dim)), weights)
    mean = contributions.mean(dim=(0, 1)).clamp_min(0)
    mean = mean / mean.mean().clamp_min(1e-8)
    return mean.clamp_min(.05).sqrt()


def local_linear_corrections(votes, query_delta, moments, penalties):
    """Predict signed solution differences using softmax-weighted affine ridge fits."""
    dimension = query_delta.shape[-1]
    mean_x, mean_y, mean_xy, mean_xx = (votes.double() @ moments).split(
        [dimension, 1, dimension, dimension ** 2], dim=-1)
    cov = mean_xx.reshape(-1, dimension, dimension) - mean_x[:, :, None] * mean_x[:, None, :]
    cross_cov = mean_xy - mean_x * mean_y
    offset = query_delta.double() - mean_x
    eye = torch.eye(dimension, dtype=cov.dtype, device=cov.device)
    predictions = []
    for penalty in penalties:
        slope = torch.linalg.solve(cov + penalty * eye, cross_cov[..., None]).squeeze(-1)
        predictions.append((mean_y + (offset * slope).sum(dim=-1, keepdim=True)).to(query_delta.dtype))
    return torch.stack(predictions)


@torch.no_grad()
def fixed_predictions(model, queries, temperatures, *, penalties=()):
    """Reuse fixed NN-kNN distances across a temperature grid on validation."""
    predictions = [[] for _ in range(len(temperatures) * max(1, len(penalties)))]
    pair_keys = model.adaptation.cases.double()
    pair_targets = model.adaptation.labels
    if penalties:
        if model.task_type != "regression":
            raise ValueError("local linear correction requires regression")
        dimension = model.retrieval.feature_dim
        deltas = pair_keys[:, :dimension]
        products = (deltas[:, :, None] * deltas[:, None, :]).flatten(1)
        moments = torch.cat((deltas, pair_targets.double(), deltas * pair_targets, products), dim=1)
    for batch in queries.split(8):
        retrieved = model.retrieval.retrieve(batch, exclude_identical=False)
        anchor_weights = retrieved["weights"]
        labels = model.retrieval.labels.float().reshape(len(model.retrieval.labels), -1)
        pre = anchor_weights @ labels
        keys = model._problem_keys(retrieved["case_features"][None, :, :],
                                   retrieved["query_features"][:, None, :]).flatten(0, 1)
        corrections = pre.new_zeros((len(predictions), len(keys), labels.shape[-1]))
        active = (anchor_weights.flatten() > 0).nonzero(as_tuple=True)[0]
        if model.task_type == "classification":
            classes = labels.argmax(dim=1).expand_as(anchor_weights).flatten()
            groups = [(active[classes[active] == label], model.source_classes == label)
                      for label in range(labels.shape[-1])]
        else:
            groups = [(active, torch.ones(len(pair_keys), device=keys.device, dtype=torch.bool))]
        for rows, eligible in groups:
            if not len(rows) or not eligible.any():
                continue
            cases = pair_keys[eligible]
            targets = pair_targets[eligible]
            for chunk in rows.split(512):
                # The matrix-product Euclidean formula uses double precision
                # to keep cancellation near duplicate keys below float32 scale.
                scores = -torch.cdist(keys[chunk].double(), cases).to(keys.dtype)
                for index, tau in enumerate(temperatures):
                    votes = normalize_cases(scores, normalizer="softmax", tau=tau)
                    if penalties:
                        start = index * len(penalties)
                        corrections[start:start + len(penalties), chunk] = local_linear_corrections(
                            votes, keys[chunk, :dimension], moments, penalties)
                    else:
                        corrections[index, chunk] = votes @ targets
        for result, correction in zip(predictions, corrections):
            correction = (anchor_weights[..., None] * correction.reshape(*anchor_weights.shape, -1)).sum(1)
            final = pre + correction
            base = pre
            if model.task_type == "classification":
                base = pre / pre.sum(1, keepdim=True)
                final = final.clamp_min(0)
                final = final / final.sum(1, keepdim=True)
            result.append(dict(p0=base.cpu(), final=final.cpu()))
    return [{name: torch.cat([batch[name] for batch in result]) for name in ("p0", "final")}
            for result in predictions]


def mix(prediction, strength):
    return dict(p0=prediction["p0"], final=torch.lerp(prediction["p0"], prediction["final"], strength))


def measured(prediction, target, kind):
    result = {key: np.asarray(value) for key, value in prediction.items()}
    return metrics(result["final"], np.asarray(target.cpu()), kind, result["p0"])


def save_predictions(run, prediction, target, kind, split, row):
    row.update({f"{split}_{key}": value for key, value in measured(prediction, target, kind).items()})
    run.save_state(f"{split}_predictions", records.storable(dict(prediction, target=target)))


def finish(run, row, model):
    run.save_state("model", records.pack(model))
    run.log_record("row", records.ordered(row))
    run.log_final(records.numeric(row))
    run.save_rng()
    print(f"[complete] {row['task']} s{row['seed']} {row['method']} test={row['test_error']:.6f}", flush=True)


def run_cdh(study, task, seed, core, data):
    key = key_for(study, task, seed, "cdh")
    config = dict(experiment=EXPERIMENT, task=task, seed=seed, core=pilot.identity(core), protocol=PROTOCOL)
    if tracking.load_unit(key, config=config, arrays=False) is not None:
        return
    with tracking.open_run(key, config=config) as run:
        model = records.unpack(core.load_state("model")).eval()
        scales = {"standard": None, "retrieval": feature_scale(model).detach()}
        local_count = min(pilot.SETTINGS["pair_neighbors"], model.top_k)

        def make_bank(settings):
            return CaseBasedCDH(model, metric="fixed", pair_neighbors=local_count,
                                random_pair_neighbors=settings["random_pairs"], seed=seed,
                                feature_scale=scales[settings["scale"]],
                                context_weight=settings["context_weight"], tau=settings.get("tau", TEMPERATURES[0]))

        grid = list(product(BANKS, FEATURE_SCALES, CONTEXT_WEIGHTS))
        resumed = run.load_resume()
        rows = [] if resumed is None else resumed.state["rows"]
        start = 0 if resumed is None else resumed.step + 1
        for index, (random_pairs, scale, context_weight) in enumerate(grid[start:], start=start):
            settings = dict(random_pairs=random_pairs, scale=scale, context_weight=context_weight)
            adapter = make_bank(settings)
            for tau, raw in zip(TEMPERATURES, fixed_predictions(adapter, data.X_val, TEMPERATURES)):
                for strength in STRENGTHS:
                    values = mix(raw, strength)
                    rows.append(dict(**settings, tau=tau, strength=strength,
                                     **measured(values, data.y_val, data.task_type)))
            run.log_step(index, dict(val_grid_error=min(r["error"] for r in rows)))
            run.save_resume(dict(rows=rows), step=index)
        # Keep a full-strength control and a single independently selected
        # policy for test. The latter can fall back to the frozen retrieval.
        chosen = {"full": select([r for r in rows if r["strength"] == 1.]), "calibrated": select(rows)}
        run.log_records("validation_candidates", [records.ordered(row) for row in rows])
        run.log_record("selection", records.ordered(chosen))
        models = {}
        for label, settings in chosen.items():
            adapter = make_bank(settings)
            models[label] = dict(model=adapter, strength=settings["strength"])
            row = dict(task=task, seed=seed, task_type=data.task_type, method=f"cdh_{label}", unit=key.run_id,
                       scale=settings["scale"], context_weight=settings["context_weight"],
                       random_pairs=settings["random_pairs"], tau=settings["tau"], strength=settings["strength"],
                       n_pairs=len(adapter.pair_case_ids))
            for split in ("val", "test"):
                features, target = getattr(data, f"X_{split}"), getattr(data, f"y_{split}")
                values = mix(pilot.predict(adapter, features), settings["strength"])
                baseline = core.load_state(f"{split}_predictions")
                torch.testing.assert_close(values["p0"], baseline["p0"], atol=1e-7, rtol=1e-6)
                torch.testing.assert_close(target.cpu(), baseline["target"], atol=0, rtol=0)
                row.update({f"{split}_{k}": v for k, v in measured(values, target, data.task_type).items()})
                run.save_state(f"{label}_{split}_predictions", records.storable(dict(values, target=target)))
            np.testing.assert_allclose(row["val_task_loss"], settings["task_loss"], rtol=5e-5, atol=5e-6)
            np.testing.assert_allclose(row["val_error"], settings["error"], rtol=0, atol=5e-7)
            run.log_record(f"{label}_row", records.ordered(row))
            run.log_final({f"{label}/{k}": v for k, v in records.numeric(row).items()})
            print(f"[complete] {task} s{seed} {label} test={row['test_error']:.6f}", flush=True)
        run.save_state("model", records.pack(models))
        run.save_rng()


def run_linear(study, task, seed, core, data):
    if data.task_type != "regression":
        return
    key = key_for(study, task, seed, "linear")
    source = required(key_for(study, task, seed, "cdh"))
    config = dict(experiment=EXPERIMENT, task=task, seed=seed, core=pilot.identity(core),
                  bank=pilot.identity(source), penalties=RIDGE_PENALTIES, temperatures=TEMPERATURES,
                  selection=PROTOCOL["selection"])
    if tracking.load_unit(key, config=config, arrays=False) is not None:
        return
    with tracking.open_run(key, config=config) as run:
        run.load_resume()
        adapter = records.unpack(source.load_state("model"))["full"]["model"]
        values = fixed_predictions(adapter, data.X_val, TEMPERATURES, penalties=RIDGE_PENALTIES)
        grid = [dict(tau=tau, penalty=penalty, **measured(pred, data.y_val, data.task_type))
                for (tau, penalty), pred in zip(product(TEMPERATURES, RIDGE_PENALTIES), values)]
        selection = select(grid)
        best_val = values[grid.index(selection)]
        best_test, = fixed_predictions(adapter, data.X_test, (selection["tau"],),
                                       penalties=(selection["penalty"],))
        row = dict(task=task, seed=seed, task_type=data.task_type, method="cdh_local_linear", unit=key.run_id,
                   tau=selection["tau"], penalty=selection["penalty"])
        run.log_records("validation_candidates", [records.ordered(candidate) for candidate in grid])
        for split, prediction in (("val", best_val), ("test", best_test)):
            save_predictions(run, prediction, getattr(data, f"y_{split}"), data.task_type, split, row)
        finish(run, row, dict(bank=adapter, tau=selection["tau"], penalty=selection["penalty"]))


@torch.no_grad()
def rf_context(model, data, splits):
    """The RF's original pair sample on train, with full anchor mass at prediction."""
    model.eval()
    targets = model.labels.float().cpu().numpy()
    case_rows = torch.arange(model.case_count(), device=model.cases.device)
    case_z = model._extract_features(case_rows).cpu().numpy()
    mean, sd = case_z.astype(np.float64).mean(0), case_z.astype(np.float64).std(0)
    sd = np.where(sd < 1e-6, 1., sd)
    kind = data.task_type
    context = dict(task_type=kind, case_z=((case_z - mean) / sd).astype(np.float32), case_targets=targets,
                   prior=targets.mean(0, dtype=np.float64) if kind == "classification" else None)
    for split in splits:
        x = getattr(data, f"X_{split}")
        ids = case_rows if split == "train" else None
        retrieved = model.retrieve(x, exclude_identical=False, query_case_ids=ids)
        w = retrieved["weights"]
        p0 = w @ model.labels.float()
        if kind == "classification":
            p0 = p0 / p0.sum(1, keepdim=True)
        if split == "train":
            w, indices = w.topk(min(model.top_k, model.case_count() - 1), dim=1)
            w = w / w.sum(1, keepdim=True)
        else:
            indices = case_rows.expand_as(w)
        z = ((retrieved["query_features"].cpu().numpy() - mean) / sd).astype(np.float32)
        context[split] = dict(query_z=z, indices=indices.cpu().numpy(), weights=w.cpu().numpy(),
                              p0=p0.cpu().numpy(), target=getattr(data, f"y_{split}").cpu().numpy())
    return context


def run_rf(study, task, seed, core, data, old_context):
    key = key_for(study, task, seed, "rf")
    family = "pair_random_forest" if data.task_type == "classification" else "local_pair_random_forest"
    source = forests.source_family(task, seed, family, old_context)
    config = dict(experiment=EXPERIMENT, task=task, seed=seed, core=pilot.identity(core),
                  family=family, settings=source["settings"], recipe=pilot.identity(source["candidate"]))
    if tracking.load_unit(key, config=config, arrays=False) is not None:
        return
    with tracking.open_run(key, config=config) as run:
        retrieval = records.unpack(core.load_state("model"))
        context = rf_context(retrieval, data, ("train", "val"))
        pairs = forests.training_pairs(context, family, seed)
        model, _ = fit_forest(context, pairs, source["settings"], seed=seed, run=run)
        row = dict(task=task, seed=seed, task_type=data.task_type, method="rf_matched", unit=key.run_id)
        context.update(test=rf_context(retrieval, data, ("test",))["test"])
        for split in ("val", "test"):
            part = context[split]
            final = predict_pairs(model, context, part, family="pair_trees")
            save_predictions(run, dict(final=final, p0=part["p0"]), getattr(data, f"y_{split}"),
                             data.task_type, split, row)
        finish(run, row, model)


def run_nncdh(study, task, seed, core, data, refs):
    key = key_for(study, task, seed, "nncdh")
    description = refs[1].load_state("checkpoint")["model_description"]
    engine, cfg, _, near_scale, radius = drop.settings(task, "sequential", "original", .2, description)
    core_cfg = CoreConfig(**core.config["core"])
    if engine == "sync" and "sync" not in description:
        core_cfg = replace(core_cfg, batch_size=description["adapter"]["batch_size"])
    config = dict(experiment=EXPERIMENT, task=task, seed=seed, core=pilot.identity(core),
                  recipe=pilot.identity(refs[1]), engine=engine, adapter=asdict(cfg), near_scale=near_scale, radius=radius)
    if tracking.load_unit(key, config=config, arrays=False) is not None:
        return
    with tracking.open_run(key, config=config) as run:
        model = records.unpack(core.load_state("model"))
        frozen = tracking.state_digest(model.state_dict())
        if engine == "reuse":
            adapter, _ = train_regression_adapter(model, data, cfg, run=run, dropout_placement="all_hidden")
        else:
            adapter, _ = train_synchronized(model, data, core_cfg, cfg,
                None if radius is None else FreeRadius(**radius), near_scale=near_scale,
                run=run, comparison_scheme="sequential", dropout_placement="all_hidden")
        if frozen != tracking.state_digest(model.state_dict()):
            raise AssertionError("the matched NN-CDH changed the frozen retrieval core")
        row = dict(task=task, seed=seed, task_type=data.task_type, method="nncdh_matched", unit=key.run_id)
        for split in ("val", "test"):
            features, target = getattr(data, f"X_{split}"), getattr(data, f"y_{split}")
            context = drop.q.context(model, features)
            final = drop.q.predict_context(adapter, data.task_type, context)
            if data.task_type == "classification":
                final = torch.softmax(final * cfg.score_scale, dim=1)
            save_predictions(run, dict(final=final.cpu(), p0=context["p0"].cpu()), target, data.task_type, split, row)
        finish(run, row, adapter)


def historical_rf_units(task, seed):
    for family in forests.rf.FAMILIES:
        yield "ar3_" + forests.rf.TAGS[family], required(
            forests.rf.key_for("ar3", task, seed, "e_" + forests.rf.TAGS[family]))
        yield "ar4_" + forests.rf.TAGS[family], required(
            forests.key_for("ar4", task, seed, "e" + forests.TAGS[family]))


def archived_nncdh_candidate(key, expected):
    unit = required(key)
    archived = dict(unit.config)
    settings = dict(archived["training_config"])
    current = expected["training_config"]
    # Older reuse runs predate this optional nominal-channel ablation.
    if "omit_nominal_channel" not in settings and current.get("omit_nominal_channel") is False:
        settings["omit_nominal_channel"] = False
    archived["training_config"] = settings
    if tracking.config_identity(archived) != tracking.config_identity(expected):
        raise tracking.ConfigMismatchError(f"{key.run_id} has a different archived adapter configuration")
    return unit


def checked_error(prediction, saved_target, baseline, kind):
    target = np.asarray(saved_target)
    np.testing.assert_array_equal(target, np.asarray(baseline["target"]))
    final = np.asarray(prediction)
    if not np.isfinite(final).all():
        raise ValueError("non-finite predictions")
    if kind == "classification":
        return float(np.count_nonzero(final.argmax(1) != target) / len(target))
    return float(np.sqrt(np.mean((final.astype(np.float64).reshape(-1) - target.reshape(-1)) ** 2)))


def summarize(study, tasks, seeds):
    rows = []
    validation_rows = []
    for task in tasks:
        for seed in seeds:
            core = core_unit(study, task, seed)
            kind = core.config["task_type"]
            baseline = core.load_state("test_predictions")
            refs, sources = drop.s.references(task, seed)
            old_unit, context = forests.a.source_context(task, seed)
            if old_unit.config["data_fingerprint"] != core.config["data_fingerprint"]:
                raise ValueError("the historical and current splits differ")

            def add(method, unit, saved, row, **extra):
                error = checked_error(saved["final"], saved["target"], baseline, kind)
                np.testing.assert_allclose(error, row["test_error"], rtol=1e-6, atol=1e-7)
                rows.append(dict(task=task, seed=seed, method=method, test_error=error,
                                 unit=unit, **extra))

            add("retrieval", core.info.run_id, baseline, records.record(core, "row"))
            if task in pilot.TASKS:
                for method in pilot.METHODS:
                    unit = required(pilot.key_for("cb2", task, seed, method))
                    add("cb2_" + method, unit.info.run_id, unit.load_state("test_predictions"), records.record(unit, "row"))
            for method in ("nncdh", "rf"):
                unit = required(key_for(study, task, seed, method))
                row = records.record(unit, "row")
                saved = unit.load_state("test_predictions")
                torch.testing.assert_close(saved["p0"].float(), baseline["p0"], rtol=1e-6, atol=1e-7)
                add(row["method"], unit.info.run_id, saved, row)
            unit = required(key_for(study, task, seed, "cdh"))
            validation = records.rows(unit, "validation_candidates")
            chosen = records.record(unit, "selection")
            assert chosen["full"] == select([r for r in validation if r["strength"] == 1.])
            assert chosen["calibrated"] == select(validation)
            validation_rows.extend(dict(task=task, seed=seed, **row) for row in validation)
            for label in ("full", "calibrated"):
                row = records.record(unit, f"{label}_row")
                saved = unit.load_state(f"{label}_test_predictions")
                torch.testing.assert_close(saved["p0"], baseline["p0"], rtol=1e-6, atol=1e-7)
                add(row["method"], unit.info.run_id, saved, row,
                    **{k: row[k] for k in ("tau", "context_weight", "random_pairs", "scale", "strength")})
            linear = tracking.load_unit(key_for(study, task, seed, "linear"), config=None, arrays=False)
            if linear is not None:
                linear_grid = records.rows(linear, "validation_candidates")
                row = records.record(linear, "row")
                best = select(linear_grid)
                assert (row["tau"], row["penalty"]) == (best["tau"], best["penalty"])
                saved = linear.load_state("test_predictions")
                torch.testing.assert_close(saved["p0"], baseline["p0"], rtol=1e-6, atol=1e-7)
                add(row["method"], linear.info.run_id, saved, row, tau=row["tau"], penalty=row["penalty"])
            for row, saved in historical.nncdh_references(task, seed, refs, sources, context,
                                                          load_candidate=archived_nncdh_candidate):
                if row["method"] in {"nncdh_original_seq20", "nncdh_all_selected"}:
                    add(row["method"], row["unit"], saved, row)
            for name, unit in historical_rf_units(task, seed):
                add(name, unit.info.run_id, unit.load_state("test_predictions"), unit.record("row"))

    archive_rf = {"ar3_m", "ar3_l", "ar4_m", "ar4_l"}
    means = []
    for task in tasks:
        task_means = []
        methods = tuple(dict.fromkeys(r["method"] for r in rows if r["task"] == task))
        for method in methods:
            group = [r for r in rows if r["task"] == task and r["method"] == method]
            if len(group) != len(seeds):
                raise ValueError(f"incomplete comparison for {task} / {method}")
            task_means.append(dict(task=task, method=method, test_error_mean=np.mean([r["test_error"] for r in group])))
        best_rf = min((r for r in task_means if r["method"] in archive_rf), key=lambda r: r["test_error_mean"])
        means.extend(task_means + [dict(best_rf, method="best_archived_rf", recipe=best_rf["method"])])
    output = records.results_dir(tracking.runs_root() / "t1" / study / EXPERIMENT)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("runs", rows), ("validation", validation_rows), ("summary", means)):
        with (output / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in table for k in row)))
            writer.writeheader()
            writer.writerows(table)
    print(output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--mode", choices=("run", "summarize"), default="run")
    parser.add_argument("--tasks", nargs="+", choices=pilot.source_runs.q.prior.TASKS, default=pilot.TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=pilot.SEEDS, default=pilot.SEEDS)
    methods = ("cdh", "rf", "nncdh", "linear")
    parser.add_argument("--methods", nargs="+", choices=methods, default=methods)
    args = parser.parse_args(argv)
    records.check_study(args.study)
    if args.mode == "summarize":
        summarize(args.study, args.tasks, args.seeds)
        return 0
    for task, seed in product(args.tasks, args.seeds):
        refs = pilot.source_runs.q.source_refs(task, seed)
        data = pilot.source_runs.load_data(task, seed, refs)
        if task not in pilot.TASKS:
            cfg = records.unpack(refs[2].load_state("objects"))["cc"]
            pilot.run_core(args.study, task, seed, cfg, data, refs[4])
        core = core_unit(args.study, task, seed)
        if refs[4] != core.config["data_fingerprint"]:
            raise ValueError("the recorded retrieval split differs")
        for method in args.methods:
            if method == "cdh":
                run_cdh(args.study, task, seed, core, data)
            elif method == "rf":
                old_context, _ = forests.a.source_context(task, seed)
                run_rf(args.study, task, seed, core, data, old_context)
            elif method == "nncdh":
                run_nncdh(args.study, task, seed, core, data, refs)
            else:
                run_linear(args.study, task, seed, core, data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
