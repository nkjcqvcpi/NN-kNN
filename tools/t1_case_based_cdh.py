"""Run or summarize the recorded two-tier NN-kNN adaptation pilot."""
from __future__ import annotations

import argparse
import copy
import csv
from dataclasses import asdict, replace
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch

from model.common import tracking
from model.common.core import build_model, train_retrieval
from model.t1 import records
from model.t1.case_based_cdh import CaseBasedCDH
from model.t1.forest_alternating import task_loss
from model.t1.pairwise_adaptation import metrics
from tools import t1_query_no_prediction as source_runs

EXPERIMENT = "cdh_v2"
TASKS = ("regression__yacht", "regression__diabets", "classification__iris", "classification__zebra_special")
SEEDS = (40, 41, 42)
METHODS = ("fixed", "shared", "independent")
SETTINGS = dict(pair_neighbors=4, tau=.25)
TRAINING = dict(epochs=25, batch_size=16, lr=.01, grad_clip=5.)
PROTOCOL = dict(
    retrieval="trained_with_all_case_softmax_then_frozen",
    pre_topk_mask=False, pairs="nearest_training_anchors_plus_unique_reverse_pairs",
    training_mask="exclude_pairs_touching_any_query_in_minibatch",
    problem_difference="signed_in_frozen_retrieval_feature_coordinates",
    classification="one_hot_differences_with_source_class_filter",
    independent="initialize_from_first_tier_then_train_global_metric",
    shared="tie_frozen_global_metric", trainable_pair_parameters="biases_and_local_mixtures",
    selection="lowest_validation_task_loss_including_epoch_zero",
)


def key_for(study, task, seed, method):
    return records.key(study, EXPERIMENT, task.split("__", 1)[1], method, f"s{seed}")


def identity(unit):
    return dict(unit=unit.info.run_id, config_identity=tracking.config_identity(unit.config))


@torch.no_grad()
def predict(model, features, *, trace=False):
    model.eval()
    batches = [model(batch, trace=trace) for batch in features.split(TRAINING["batch_size"])]
    return {key: torch.cat([batch[key] for batch in batches]).cpu() for key in batches[0]}


def fit(model, data, seed, *, run):
    """Fit the second tier with exact epoch resume and validation-only selection."""
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=TRAINING["lr"]) if trainable else None
    generator = torch.Generator().manual_seed(seed)
    best, first_epoch = None, 0
    resumed = run.load_resume()
    if resumed is not None:
        state = resumed.state
        model.adaptation.load_state_dict(state["adaptation"])
        if optimizer is not None:
            optimizer.load_state_dict(state["optimizer"])
        best, first_epoch = state["best"], state["epoch"] + 1
        resumed.restore_rng({"shuffle": generator})

    epochs = TRAINING["epochs"] if optimizer is not None else 0
    for epoch in range(first_epoch, epochs + 1):
        train_loss = 0.
        if epoch:
            model.train()
            order = torch.randperm(len(data.X_train), generator=generator, device="cpu")
            for batch in order.split(TRAINING["batch_size"]):
                batch = batch.to(data.X_train.device)
                ids = model.retrieval.case_ids[batch]
                prediction = model(data.X_train[batch], query_case_ids=ids)["final"]
                loss = task_loss(prediction, data.y_train[batch], model.task_type)
                if loss.requires_grad:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable, TRAINING["grad_clip"], error_if_nonfinite=True)
                    optimizer.step()
                train_loss += float(loss.detach()) * len(batch)
            train_loss /= len(order)
        val = predict(model, data.X_val)
        val_loss = metrics(val["final"].numpy(), data.y_val.cpu().numpy(), model.task_type)["task_loss"]
        if not np.isfinite(val_loss):
            raise ValueError("non-finite validation loss")
        if best is None or val_loss < best["val_loss"]:
            best = dict(epoch=epoch, val_loss=val_loss, adaptation=copy.deepcopy(model.adaptation.state_dict()))
        curve = dict(val_loss=val_loss)
        if epoch:
            curve["train_loss"] = train_loss
        run.log_step(epoch, curve)
        run.save_resume(dict(epoch=epoch, best=best, adaptation=model.adaptation.state_dict(),
                             optimizer=optimizer.state_dict() if optimizer is not None else None),
                        step=epoch, generators={"shuffle": generator})
    model.adaptation.load_state_dict(best["adaptation"])
    return best["epoch"], epochs


def score(prediction, target, kind):
    return metrics(prediction["final"].numpy(), target.cpu().numpy(), kind, prediction["p0"].numpy())


def run_core(study, task, seed, cfg, data, fingerprint):
    cfg = replace(cfg, pre_topk_mask=False)
    key = key_for(study, task, seed, "retrieval")
    config = dict(experiment=EXPERIMENT, task=task, seed=seed, task_type=data.task_type,
                  method="retrieval", core=asdict(cfg), data_fingerprint=fingerprint)
    unit = tracking.load_unit(key, config=config, arrays=False)
    if unit is not None:
        return unit
    with tracking.open_run(key, config=config) as run:
        model = build_model(data.X_train, data.y_train, cfg, data.num_classes)
        trained = train_retrieval(model, data.X_train, data.y_train, data.X_val, data.y_val,
                                  cfg, run=run, resumable=True)
        model.eval()
        row = dict(task=task, seed=seed, task_type=data.task_type, method="retrieval", unit=key.run_id,
                   selected_epoch=trained.best_epoch, epochs_run=trained.epochs_run, n_anchors=model.case_count())
        with torch.no_grad():
            for split in ("val", "test"):
                features = getattr(data, f"X_{split}")
                target = getattr(data, f"y_{split}").cpu()
                baseline = torch.cat([model(batch, exclude_identical=False)[0]
                                      for batch in features.split(TRAINING["batch_size"])]).cpu()
                values = dict(final=baseline, p0=baseline)
                row.update({f"{split}_{name}": value
                            for name, value in score(values, target, data.task_type).items()})
                run.save_state(f"{split}_predictions", dict(values, target=target))
        run.save_state("model", records.pack(model))
        run.log_record("row", records.ordered(row))
        run.log_final(records.numeric(row))
        run.save_rng()
    print(f"[complete] {task} s{seed} retrieval epoch={trained.best_epoch} test={row['test_error']:.6f}", flush=True)
    return tracking.load_unit(key, config=config, arrays=False)


def run_one(study, task, seed, method, core, data):
    key = key_for(study, task, seed, method)
    settings = dict(SETTINGS, pair_neighbors=min(SETTINGS["pair_neighbors"], core.config["core"]["top_k"]))
    config = dict(experiment=EXPERIMENT, task=task, seed=seed, task_type=data.task_type, method=method,
                  protocol=PROTOCOL, settings=settings, training=TRAINING, core=identity(core))
    if tracking.load_unit(key, config=config, arrays=False) is not None:
        print(f"[recorded] {task} s{seed} {method}", flush=True)
        return

    with tracking.open_run(key, config=config) as run:
        retrieval = records.unpack(core.load_state("model"))
        core_hash = tracking.state_digest(retrieval.state_dict())
        model = CaseBasedCDH(retrieval, metric=method, **settings)
        initial_metric = (model.adaptation.glocal_weightor.feature_weights.detach().clone()
                          if method != "fixed" else None)
        selected_epoch, epochs = fit(model, data, seed, run=run)
        row = dict(task=task, seed=seed, task_type=model.task_type, method=method,
                   unit=key.run_id, selected_epoch=selected_epoch, epochs_run=epochs,
                   n_pairs=len(model.pair_case_ids), n_anchors=retrieval.case_count())
        if initial_metric is not None:
            row["adapter_global_weight_change"] = float(
                (model.adaptation.glocal_weightor.feature_weights.detach() - initial_metric).norm()
            )
        for split in ("val", "test"):
            features = getattr(data, f"X_{split}")
            values = predict(model, features)
            target = getattr(data, f"y_{split}").cpu()
            baseline = core.load_state(f"{split}_predictions")
            torch.testing.assert_close(target, baseline["target"], rtol=0, atol=0)
            torch.testing.assert_close(values["p0"], baseline["p0"], rtol=1e-6, atol=1e-7)
            row.update({f"{split}_{name}": value
                        for name, value in score(values, target, model.task_type).items()})
            run.save_state(f"{split}_predictions", dict(values, target=target))
            if split == "test":
                # Save one complete trace. A full trace has an entry for every
                # anchor/pair combination and can be replayed from the model.
                trace = predict(model, features[:1], trace=True)
                run.save_state("first_test_trace", trace)
        if core_hash != tracking.state_digest(retrieval.state_dict()):
            raise AssertionError("the frozen first tier changed")
        run.save_state("model", records.pack(model))
        run.log_record("row", records.ordered(row))
        run.log_final(records.numeric(row))
        run.save_rng()
    print(f"[complete] {task} s{seed} {method} epoch={selected_epoch} test={row['test_error']:.6f}", flush=True)


def run_split(study, task, seed, methods):
    refs = source_runs.q.source_refs(task, seed)
    data = source_runs.load_data(task, seed, refs)
    cfg = records.unpack(refs[2].load_state("objects"))["cc"]
    core = run_core(study, task, seed, cfg, data, refs[4])
    for method in methods:
        run_one(study, task, seed, method, core, data)


def summarize(study, tasks, seeds, methods):
    rows = []
    for task in tasks:
        for seed in seeds:
            core_key = key_for(study, task, seed, "retrieval")
            core = tracking.load_unit(core_key, config=None, arrays=False)
            if core is None or core.config["core"]["pre_topk_mask"]:
                raise ValueError(f"missing all-case retrieval unit {core_key.run_id}")
            rows.append(records.record(core, "row"))
            for method in methods:
                key = key_for(study, task, seed, method)
                unit = tracking.load_unit(key, config=None, arrays=False)
                if unit is None or unit.config["core"] != identity(core):
                    raise ValueError(f"missing matching completed unit {key.run_id}")
                rows.append(records.record(unit, "row"))

    output = records.results_dir(tracking.runs_root() / "t1" / study / EXPERIMENT)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "method", "seeds", "test_error_mean", "test_task_loss_mean", "helped", "harmed"))
        for task in tasks:
            for method in ("retrieval", *methods):
                group = [r for r in rows if r["task"] == task and r["method"] == method]
                if group:
                    writer.writerow((task, method, len(group), np.mean([r["test_error"] for r in group]),
                                     np.mean([r["test_task_loss"] for r in group]),
                                     sum(r["test_helped"] for r in group), sum(r["test_harmed"] for r in group)))
    print(output, flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--mode", choices=("run", "summarize"), default="run")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args(argv)
    records.check_study(args.study)
    if args.mode == "summarize":
        summarize(args.study, args.tasks, args.seeds, args.methods)
    else:
        for task in args.tasks:
            for seed in args.seeds:
                run_split(args.study, task, seed, args.methods)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
