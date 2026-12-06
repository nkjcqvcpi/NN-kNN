"""Recorded RF-import, frozen soft-forest and joint fine-tuning comparisons."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np
import torch
from model.common import tracking
from model.common.core import clone_optimizer
from model.t1 import records
from model.t1.soft_forest import SoftForest, PairForestAdapter, pair_gate_scales, cached_terms, predict_cached
from model.t1.soft_forest_training import train_soft_forest, predict_online
from model.t1.forest_alternating import neighborhood_drift
from model.t1.pairwise_adaptation import metrics
from tools import t1_forest_alternating as previous

p, a = previous.p, previous.a
EXPERIMENT = "sf_v1"
TASKS = tuple("regression__" + name for name in ("airfoil", "yacht", "diabets"))
SEEDS = (40, 41, 42)
FAMILY = "local_pair_random_forest"
TEMPERATURES = {"w0": .03, "w1": .1}
SETTINGS = dict(epochs=12, patience=4, batch_size=64, microbatch_size=8, adapter_lr=.003, grad_clip=5.)
PROTOCOL = dict(version=1, source="ar3_selected_retrieved_only_RF_64_depth12",
    imported_topology="all_original_nodes_features_thresholds_leaves_no_pruning",
    routing="exact_soft_expectations_axis_aligned_fixed_features_and_topology",
    temperatures=TEMPERATURES, scaling="train_retrieved_oriented_pair_feature_SD_floor1_if_below1e-6",
    normalization="fixed_original_train_representation_mean_std",
    warm="two_temperatures_frozen_then_select_by_validation",
    continuation="same_selected_warm_adapter_and_Adam_state_frozen_control_vs_joint",
    selection="val_final_loss_then_val_error_then_earlier_epoch_including_zero",
    joint_objective="L_final_plus_original_w_pre_L_pre_plus_original_w_near_L_near_plus_case_bias",
    retrieval_lr_scale=.1, retrieval_optimizer="continue_original_pretrained_Adam",
    gradient="through_current_query_and_case_features_weights_and_p0_topk_indices_discrete",
    cases="fixed_original_train_cases_and_targets_self_ID_exclusion", test="selected_only")


def key_for(study, task, seed, step):
    return records.key(study, EXPERIMENT, task.split("__", 1)[1], step, f"s{seed}")


def identity(unit):
    return previous.identity(unit)


def train_context(context):
    return {k: v for k, v in context.items() if k != "test"}


def import_config(task, seed, source, context_unit):
    return dict(experiment=EXPERIMENT, protocol=PROTOCOL, task=task, task_type=task.split("__")[0],
        seed=seed, role="import", forest=identity(source["candidate"]),
        sequential_reference=identity(source["selected"]), context=identity(context_unit),
        profiling_microbatch_size=SETTINGS["microbatch_size"])


def run_import(study, task, seed, source, context_unit, context):
    config = import_config(task, seed, source, context_unit)
    key = key_for(study, task, seed, "i")
    existing = tracking.load_unit(key, config=config, arrays=False)
    if existing is not None:
        return existing
    with tracking.open_run(key, config=config) as run:
        run.load_resume()
        rf = records.unpack(source["candidate"].load_state("model"))
        scales = pair_gate_scales(train_context(context))
        adapter = PairForestAdapter(SoftForest.from_sklearn(rf, temperature=.1, feature_scales=scales), context)
        val = predict_cached(adapter, context, context["val"], hard=True, batch_size=64)
        expected = p.numpy_state(source["candidate"].load_state("val_predictions"))
        np.testing.assert_array_equal(expected["target"], context["val"]["target"])
        np.testing.assert_allclose(val, expected["final"], atol=1e-12, rtol=1e-12)
        # One forward/backward probe, without an optimizer update. This is
        # recorded evaluation, not an untracked benchmark or additional fitting.
        started = time.perf_counter()
        terms = cached_terms(adapter, context, context["train"], slice(0, SETTINGS["microbatch_size"]))
        terms["final"].square().mean().backward()
        probe_seconds = time.perf_counter()-started
        adapter.zero_grad(set_to_none=True)
        size = adapter.forest.size_info()
        pair_rows = 2 * SETTINGS["microbatch_size"] * context["train"]["indices"].shape[1]
        row = dict(task=task, task_type=context["task_type"], seed=seed, unit=key.run_id,
            **size, hard_fidelity_max_abs=float(np.max(np.abs(val-expected["final"]))),
            probe_forward_backward_seconds=probe_seconds,
            one_dense_node_tensor_estimate_bytes=int(pair_rows*size["nodes"]*4),
            soft_dtype="float32", hard_check_dtype="float32_inputs_float64_thresholds_and_leaves",
            n_train=len(context["train"]["target"]), n_val=len(context["val"]["target"]),
            feature_dim=context["case_z"].shape[1])
        run.save_state("adapter", records.storable(adapter.checkpoint()))
        run.save_state("val_hard_predictions", records.storable(dict(final=val,p0=expected["p0"],target=expected["target"])))
        run.log_record("row", row)
        run.log_final(records.numeric(row))
        records.save_rng(run)
    print(f"[import] {task} s{seed}: {size['nodes']} nodes, hard max error={row['hard_fidelity_max_abs']:.3g}, probe={probe_seconds:.3f}s", flush=True)
    return tracking.load_unit(key, config=config, arrays=False)


def regularizers(refs):
    description = refs[1].load_state("checkpoint")["model_description"]
    sync = description.get("sync", {})
    return dict(locality_weight=float(sync.get("w_near", 0.)),
        near_scale=float(description.get("near_scale", 1.)), retrieval_weight=float(sync.get("w_pre", 1.)))


def candidate_config(task, seed, cid, imported, core_unit, init_unit, reg):
    return dict(experiment=EXPERIMENT, protocol=PROTOCOL, task=task, task_type=task.split("__")[0],
        seed=seed, role="candidate", candidate=cid, settings=SETTINGS,
        joint=cid == "j", temperature=TEMPERATURES.get(cid), import_source=identity(imported),
        core_source=identity(core_unit), initialization=identity(init_unit), regularizers=reg)


def run_candidate(study, task, seed, cid, imported, core_unit, init_unit, context, reg, data_loader):
    config = candidate_config(task, seed, cid, imported, core_unit, init_unit, reg)
    key = key_for(study, task, seed, cid)
    existing = tracking.load_unit(key, config=config, arrays=False)
    if existing is not None:
        return existing
    started = time.perf_counter()
    with tracking.open_run(key, config=config) as run:
        adapter = PairForestAdapter.from_checkpoint(init_unit.load_state("adapter"))
        if cid in TEMPERATURES:
            adapter.forest.temperature.fill_(TEMPERATURES[cid])
        initial_state = copy.deepcopy(adapter.state_dict())
        optimizer_state = init_unit.load_state("adapter_optimizer") if cid in ("f", "j") else None
        model, cc, core_optimizer, data = None, None, None, None
        if cid == "j":
            objects = records.unpack(core_unit.load_state("objects"))
            model, cc = objects["model"], objects["cc"]
            if p.s.state_hash(model.state_dict()) != context["core_hash"]:
                raise AssertionError("source core/context mismatch")
            core_optimizer = clone_optimizer(objects["tr"].optimizer, model, cc)
            for group in core_optimizer.param_groups:
                group["lr"] *= PROTOCOL["retrieval_lr_scale"]
            data = data_loader()
        info = train_soft_forest(adapter, train_context(context), SETTINGS, seed=seed+100,
            run=run, model=model, data=data, core_config=cc, core_optimizer=core_optimizer,
            adapter_optimizer_state=optimizer_state, **reg)
        if cid == "j":
            values = predict_online(model, adapter, data.X_val, batch_size=SETTINGS["microbatch_size"])
            core_hash = p.s.state_hash(model.state_dict())
            run.save_state("objects", records.pack(dict(model=model, cc=cc, optimizer=core_optimizer)))
            run.save_state("core_state", records.storable(model.state_dict()))
        else:
            part = context["val"]
            values = dict(p0=part["p0"], final=predict_cached(adapter, context, part,
                batch_size=SETTINGS["microbatch_size"]), weights=part["weights"], indices=part["indices"])
            core_hash = context["core_hash"]
        values["target"] = context["val"]["target"]
        measured = metrics(values["final"], values["target"], context["task_type"], values["p0"])
        if not np.isclose(measured["task_loss"], info["val_loss"], rtol=1e-7, atol=1e-9):
            raise AssertionError("selected validation checkpoint differs")
        history = info["history"]
        row = dict(task=task, task_type=context["task_type"], seed=seed, unit=key.run_id,
            candidate=cid, scheme="joint" if cid == "j" else "sequential",
            temperature=float(adapter.forest.temperature), selected_epoch=info["selected_epoch"],
            epochs_run=info["epochs_run"], initial_core_hash=context["core_hash"], selected_core_hash=core_hash,
            retrieval_updates_executed=sum(r["retrieval_updates"] for r in history),
            retrieval_updates_selected=sum(r["retrieval_updates"] for r in history if r["epoch"] <= info["selected_epoch"]),
            correction_feature_gradient_max=max((r["correction_feature_path_gradient"] for r in history),default=0.),
            direct_aggregation_gradient_max=max((r["direct_aggregation_path_gradient"] for r in history),default=0.),
            has_learned_embedding=model.feature_extractor is not None if model is not None else None,
            threshold_drift_l2=float((adapter.forest.thresholds.detach()-initial_state["forest.thresholds"]).norm()),
            leaf_drift_l2=float((adapter.forest.leaf_values.detach()-initial_state["forest.leaf_values"]).norm()),
            elapsed_seconds=time.perf_counter()-started,
            **{"val_"+k:v for k,v in measured.items()})
        run.save_state("adapter", records.storable(adapter.checkpoint()))
        run.save_state("adapter_optimizer", records.storable(info["optimizer"]))
        run.save_state("val_predictions", records.storable(values))
        run.log_record("row", row)
        run.log_record("history", history)
        run.log_final(records.numeric(row))
        records.save_rng(run)
    print(f"[candidate] {task} s{seed} {cid}: val={row['val_error']:.6f} epoch={row['selected_epoch']}", flush=True)
    return tracking.load_unit(key, config=config, arrays=False)


def choose_warm(units):
    return min(units, key=lambda unit: tuple(records.record(unit,"row")[k] for k in ("val_task_loss","val_error","candidate")))


def selected_config(task, seed, method, candidates, selected):
    return dict(experiment=EXPERIMENT, protocol=PROTOCOL, task=task, task_type=task.split("__")[0], seed=seed,
        role="selected", method=method, candidates=[identity(u) for u in candidates], selected=identity(selected))


def label_gap(context, part):
    labels = context["case_targets"][part["indices"]]
    if context["task_type"] == "regression":
        gap = np.abs(labels[...,0]-np.asarray(part["target"]).reshape(-1,1))
    else:
        gap = labels.argmax(-1) != np.asarray(part["target"]).reshape(-1,1)
    return float(np.mean((part["weights"]*gap).sum(1)))


def evaluate_selected(study, task, seed, method, candidates, selected, context, data_loader):
    config = selected_config(task,seed,method,candidates,selected)
    tag = dict(soft_forest_frozen="ew", soft_forest_frozen_continued="ef", soft_forest_joint="ej")[method]
    key = key_for(study,task,seed,tag)
    existing = tracking.load_unit(key,config=config,arrays=False)
    if existing is not None:
        return existing
    with tracking.open_run(key,config=config) as run:
        run.load_resume()
        adapter = PairForestAdapter.from_checkpoint(selected.load_state("adapter"))
        row = records.record(selected,"row")
        started = time.perf_counter()
        if row["scheme"] == "joint":
            objects = records.unpack(selected.load_state("objects"))
            model = objects["model"]
            if p.s.state_hash(model.state_dict()) != row["selected_core_hash"]:
                raise AssertionError("selected core state mismatch")
            values = predict_online(model,adapter,data_loader().X_test,batch_size=SETTINGS["microbatch_size"])
        else:
            part=context["test"]
            values=dict(p0=part["p0"],final=predict_cached(adapter,context,part,batch_size=SETTINGS["microbatch_size"]),
                weights=part["weights"],indices=part["indices"])
        inference_seconds=time.perf_counter()-started
        values["target"]=context["test"]["target"]
        row=dict(row,unit=key.run_id,candidate_unit=selected.info.run_id,method=method,
            test_initial_error=metrics(context["test"]["p0"],values["target"],context["task_type"])["error"],
            test_pre_error=metrics(values["p0"],values["target"],context["task_type"])["error"],
            test_neighbor_target_gap=label_gap(context,values),
            initial_neighbor_target_gap=label_gap(context,context["test"]),
            test_inference_seconds=inference_seconds, **adapter.forest.size_info(),
            **neighborhood_drift(context["test"],values),
            **{"test_"+k:v for k,v in metrics(values["final"],values["target"],context["task_type"],values["p0"]).items()})
        run.save_state("test_predictions",records.storable(values))
        run.log_record("row",row)
        run.log_final(records.numeric(row))
        records.save_rng(run)
    print(f"[selected] {task} s{seed} {method}: test={row['test_error']:.6f}",flush=True)
    return tracking.load_unit(key,config=config,arrays=False)


def run_split(study, task, seed, *, import_only=False):
    cu, context = a.source_context(task,seed)
    source = previous.source_family(task,seed,FAMILY,cu)
    imported=run_import(study,task,seed,source,cu,context)
    if import_only:
        return
    refs,_=p.s.references(task,seed)
    reg=regularizers(refs)
    loaded=[]
    def data_loader():
        if not loaded:
            loaded.append(p.s.n.load_data(task,seed,refs))
        return loaded[0]
    warm=[run_candidate(study,task,seed,cid,imported,refs[2],imported,context,reg,data_loader) for cid in TEMPERATURES]
    winner=choose_warm(warm)
    frozen=run_candidate(study,task,seed,"f",imported,refs[2],winner,context,reg,data_loader)
    joint=run_candidate(study,task,seed,"j",imported,refs[2],winner,context,reg,data_loader)
    for method, units, selected in (("soft_forest_frozen",warm,winner),
            ("soft_forest_frozen_continued",[frozen],frozen),("soft_forest_joint",[joint],joint)):
        evaluate_selected(study,task,seed,method,units,selected,context,data_loader)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",required=True)
    parser.add_argument("--mode",choices=("run","import","summarize"),default="run")
    parser.add_argument("--tasks",nargs="+",choices=p.q.prior.TASKS,default=list(TASKS))
    parser.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    args=parser.parse_args(argv)
    records.check_study(args.study)
    if args.mode == "summarize":
        from tools.t1_soft_forest_summary import summarize
        return summarize(args.study,args.tasks,args.seeds)
    for task in args.tasks:
        for seed in args.seeds:
            run_split(args.study,task,seed,import_only=args.mode=="import")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
