"""Gated adaptation on the all-case retrieved-pairs Random Forest adapter (recorded units of the ungated tool).

Exploratory, our choice, not a PI decision (configs/t1/handoff_20261126/p6-pair-gate/DECLARATION.md). Design:
reports/ADAPTATION_HANDOFF_2026-11-27.md ("Three gating variants" to "Proposed first comparison"); model code
model/t1/pair_gate.py.

Per (task, seed, arm) it reads the recorded units of the ungated pair-RF study (``tools/t1_allcase_pair_rf.py``,
default ``handoff_pairrf_r760``): the context unit (frozen retrieval), the eval unit (the (leaf, mode) chosen there on
validation) and the chosen candidate unit (the forest fitted on all training pairs). Nothing of that study is refit.
It reloads the frozen retrieval model once from the source study (``handoff_allcaseF_r760``) only to obtain every
training query's all-case weights (needed to retrieve anchors outside a fold), fits 5 cross-fit forests (same
settings; fold k: pairs whose query and anchor are both outside fold k) to make gate-training proposals for every
training query, trains a query gate and a per-pair gate on them with the local-expectation loss, selects the
checkpoints (and the ``agree_gate`` threshold) on validation, then scores test once for every variant.

Units: runs/t1/<study>/pairgate_v1/<dataset>/{<arm>_cf0..cf4, <arm>_gate}/s<seed>. Complete units are reused,
an interrupted forest resumes from its last 16-tree step, an interrupted gate unit is computed again.

Run:        tools/t1_pair_gate.py --study handoff_pairgate_r760 --tasks regression__yacht --seeds 50 51 52
Summarize:  tools/t1_pair_gate.py --study handoff_pairgate_r760 --mode summarize   (reads only run units)
``--pairrf-runs`` / ``--source-runs`` name the run roots holding the ungated study / the source study when they are
not the output run root (``$NNKNN_RUNS``).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("NNKNN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np
import torch

from model.common import tracking
from model.t1 import records
from model.t1 import allcase_pair_adapter as adapter
from model.t1 import pair_gate as pg
from model.t1.alternative_adaptation import retrieved_pairs
from model.t1.pairwise_training import fit_forest
from tools import t1_allcase_pair_rf as pairrf

EXPERIMENT = "pairgate_v1"
PAIRRF_STUDY = "handoff_pairrf_r760"
TASKS, SEEDS, ARMS = pairrf.TASKS, pairrf.SEEDS, pairrf.ARMS
ZEBRA = ("classification__zebra", "classification__zebra_special")
STATUS = "exploratory, our choice, not a PI decision"
PROTOCOL = dict(version=1, declaration="configs/t1/handoff_20261126/p6-pair-gate/DECLARATION.md",
    status="exploratory_our_choice_not_a_PI_decision", design="reports/ADAPTATION_HANDOFF_2026-11-27.md",
    ungated=f"recorded_{pairrf.EXPERIMENT}_units_selected_leaf_and_mode_never_refit",
    rule="final_eq_base_plus_sum_g_i_c_i__closed_keeps_case_solution_and_weight",
    crossfit=f"{pg.N_FOLDS}_folds_seeded_before_pairs__forest_k_on_pairs_query_and_anchor_outside_k__"
             "held_out_query_anchors_outside_its_fold_topK_renormalised__retrieval_not_refit",
    gate=f"mlp_{'x'.join(map(str, pg.GATE['hidden']))}_adam_lr{pg.GATE['lr']}_epochs{pg.GATE['epochs']}_"
         f"batch{pg.GATE['batch_queries']}_queries_local_expectation_loss_hard_p_gt_0.5",
    checkpoint="lowest_validation_hard_gated_task_loss_earliest_epoch",
    agree_gate="threshold_on_tree_agreement_chosen_on_validation_task_loss_then_error_then_lower",
    oracles="test_target_diagnostics_only_never_selection", test="once_per_variant_after_selection_record")


def ukey(study, task, unit, seed):
    return records.key(study, EXPERIMENT, pairrf.dataset_key(task), unit, f"s{seed}")


def planned_units(task, arms):
    out = []
    for arm in arms:
        if arm == "F" and task in pairrf.NO_F:
            continue
        out += [f"{arm}_cf{k}" for k in range(pg.N_FOLDS)] + [f"{arm}_gate"]
    return out


def identity(unit):
    return tracking.config_identity(unit.config)


# ----------------------------------------------------------------------------- inputs


def ungated_inputs(task, seed, arm, pairrf_study, root):
    """The recorded ungated pair-RF of (task, seed, arm): context, chosen forest, mode and their unit ids."""
    def load(key):
        unit = tracking.load_unit(key, config=None, root=root, arrays=False)
        if unit is None:
            raise FileNotFoundError(f"recorded unit {key.run_id} is missing or incomplete under "
                                    f"{tracking.runs_root(root)}: run tools/t1_allcase_pair_rf.py first")
        return unit
    ev = load(pairrf.ukey(pairrf_study, task, f"{arm}_eval", seed))
    if ev.config["family"] != "pair":
        raise ValueError(f"{ev.info.run_id} is not a pair-forest eval unit")
    row = records.record(ev, "row")
    cand = load(tracking._as_key(row["candidate_unit"]))
    ctx = load(pairrf.ukey(pairrf_study, task, f"ctx_{arm}", seed))
    if cand.config["context_unit"] != ctx.info.run_id or cand.config["context_config_identity"] != identity(ctx):
        raise AssertionError("the chosen candidate was not fitted on this context unit")
    if ev.config["selected_unit"] != cand.info.run_id:
        raise AssertionError("eval unit and candidate unit disagree")
    context = pairrf.numpy_state(ctx.load_state("context"))
    forest = records.unpack(cand.load_state("model"))
    mode = row["selected_mode"]
    restored = adapter.predict_modes(forest, context, context["val"])[mode]
    if not np.array_equal(restored, cand.load_state("val_predictions")[mode].numpy()):
        raise AssertionError("restored validation prediction differs from the recorded candidate unit")
    ids = dict(eval_unit=ev.info.run_id, eval_identity=identity(ev), candidate_unit=cand.info.run_id,
               candidate_identity=identity(cand), context_unit=ctx.info.run_id, context_identity=identity(ctx),
               selected_candidate=row["selected_candidate"], selected_mode=mode,
               selected_leaf=row["selected_leaf"], pair_digest=records.record(cand, "row")["pair_digest"])
    return context, forest, mode, cand.config["settings"], ids


W_ATOL, W_RTOL = 1e-7, 1e-4  # tolerance of recomputed vs recorded float32 retrieval weights (other CPU family)


def retrieval_matrix(task, seed, arm, root, context, *, batch_size=128):
    """All-case (leave-one-out) weights of every training query over every case, from the recorded frozen model
    (read only; one verified pass per source unit), checked against the context's recorded top K (see weights_of).
    Returns (W, parity)."""
    model_label, parity_label = pairrf.ARM_SOURCE[arm]
    model_unit = pairrf.source_unit(task, seed, model_label, root)
    parity_unit = model_unit if parity_label == model_label else pairrf.source_unit(task, seed, parity_label, root)
    data = pairrf.load_data(task, seed, parity_unit.manifest)
    model = pairrf.arm_model(arm, model_unit, data)
    return weights_of(model, data, context, batch_size=batch_size)


def weights_of(model, data, context, *, batch_size=128, atol=W_ATOL, rtol=W_RTOL):
    """(W, parity). The context may have been built on another host (the source units of 10 tasks were trained, and
    their p5 contexts built, on q-lab / xps8960): float32 softmax weights then differ in the last bits. Accepted when,
    for every training query, (1) the recorded top-K weights are reproduced within ``atol + rtol * |w|``, (2) the
    recorded order is non-increasing in the recomputed weights within that tolerance and (3) every recorded case
    weighs at least the heaviest unrecorded case minus the tolerance (the recorded set is a valid top K). The
    recorded top-K entries are then written into W, so the recorded retrieval is what every later step sees; W
    supplies only what the context does not hold (weights outside the recorded top K, i.e. cross-fit anchors).
    On the host that built the context W is reproduced bit-exactly and the write is a no-op."""
    if pairrf.split_sha256(data.meta["split_indices"]) != context["split_indices_sha256"]:
        raise AssertionError("splits differ from the context unit")
    if tracking.state_digest(model.state_dict()) != context["core_hash"]:
        raise AssertionError("retrieval model differs from the one of the context unit")
    X = data.X_train
    n = len(X)
    out = np.empty((n, n), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n, batch_size):
            x = X[start:start + batch_size]
            r = model.retrieve(x, exclude_identical=False, query_case_ids=torch.arange(start, start + len(x)))
            if not torch.equal(r["case_indices"].cpu(), torch.arange(n)):
                raise AssertionError("case order differs from training rows")
            out[start:start + len(x)] = r["weights"].cpu().numpy()
    parity = check_recorded_topk(out, context["train"]["indices"], context["train"]["w_raw"], atol=atol, rtol=rtol)
    rows = np.arange(n)[:, None]
    out[rows, context["train"]["indices"]] = np.asarray(context["train"]["w_raw"], dtype=np.float32)
    return out, parity


def check_recorded_topk(W, indices, w_raw, *, atol=W_ATOL, rtol=W_RTOL):
    """Parity of a recomputed weight matrix with the recorded top K (AssertionError when it is not float noise)."""
    n, K = indices.shape
    rows = np.arange(n)[:, None]
    rec = W[rows, indices].astype(np.float64)
    cw = np.asarray(w_raw, dtype=np.float64)
    diff = np.abs(rec - cw)
    tol = atol + rtol * np.abs(cw)
    others = W.copy()
    others[rows, indices] = -np.inf
    outside = others.max(1).astype(np.float64)
    del others
    order = np.argsort(-W, axis=1, kind="stable")[:, :K]
    parity = dict(n=int(n), K=int(K), atol=atol, rtol=rtol, max_abs_diff=float(diff.max()),
                  max_rel_diff=float((diff / np.maximum(cw, 1e-300))[cw > 0].max()) if (cw > 0).any() else 0.,
                  rows_bit_exact=int((diff == 0).all(1).sum()),
                  rows_same_topk_order=int((order == indices).all(1).sum()),
                  rows_same_topk_set=int(sum(set(a) == set(b) for a, b in zip(order.tolist(), indices.tolist()))),
                  weights_ok=bool((diff <= tol).all()),
                  order_ok=bool((rec[:, 1:] <= rec[:, :-1] + tol[:, :-1]).all()),
                  set_ok=bool((rec.min(1) >= outside - atol - rtol * np.abs(outside)).all()))
    if not (parity["weights_ok"] and parity["order_ok"] and parity["set_ok"]):
        raise AssertionError(f"recomputed training retrieval differs from the context unit beyond float noise: {parity}")
    return parity


# ----------------------------------------------------------------------------- units


def base_config(task, seed, arm, context, settings, ids, folds):
    return dict(experiment=EXPERIMENT, protocol=PROTOCOL, task=task, seed=seed, arm=arm, K=context["K"],
                settings=settings, ungated=ids, n_folds=pg.N_FOLDS, folds_sha256=pg.folds_digest(folds))


def run_fold_forest(study, task, seed, arm, k, base_cfg, context, fold_part, root=None):
    """Cross-fit forest k: the ungated forest's settings on the pairs whose query and anchor lie outside fold k."""
    key = ukey(study, task, f"{arm}_cf{k}", seed)
    pairs = pg.part_pairs(context, fold_part)
    digest = pairrf.heuzi()["pair_digest"](pairs)
    config = dict(base_cfg, role="crossfit_forest", fold=k, pair_digest=digest)
    existing = tracking.load_unit(key, config=config, root=root, arrays=False)
    if existing is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return records.unpack(existing.load_state("model")), pairs
    started = time.perf_counter()
    fold_context = dict(context, train=fold_part)
    with tracking.open_run(key, config=config, root=root) as run:
        model, info = fit_forest(fold_context, pairs, base_cfg["settings"], seed=seed, run=run)
        row = dict(task=task, seed=seed, arm=arm, fold=k, n_queries=len(fold_part["query_ids"]),
                   n_pairs=len(pairs["a"]), pair_digest=digest, elapsed_seconds=time.perf_counter() - started)
        run.save_state("model", records.pack(model))
        run.log_record("row", row)
        run.log_record("history", info["history"])
        run.log_final({k_: v for k_, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        records.save_rng(run)
    print(f"[crossfit] {key.run_id}: {row['n_pairs']} pairs, {row['elapsed_seconds']:.1f}s", flush=True)
    return model, pairs


def split_inputs(context, forest, part, train_pairs, mode, *, ungated=None):
    """Cached proposals, decomposition, gate inputs and the identity checks of one part."""
    kind = context["task_type"]
    prop = pg.proposals(forest, context, part, train_pairs)
    dec = pg.decompose(context, part, prop["values"], mode)
    if ungated is None:
        ungated = adapter.predict_modes(forest, context, part)[mode]
    gap = pg.check_identities(dec["base"], dec["c"], ungated, kind)
    pair_x, query_x = pg.gate_features(context, part, prop, dec)
    return dict(prop=prop, dec=dec, ungated=ungated, pair_x=pair_x, query_x=query_x, identity_gap=gap)


def crossfit_train_inputs(context, fold_models, fold_parts, mode):
    """Gate-training inputs of every training query, from the forest of its own fold, in training-row order."""
    pieces, ids = [], []
    for model, pairs, held in zip(*zip(*fold_models), fold_parts):
        pieces.append(split_inputs(context, model, held, pairs, mode))
        ids.append(held["query_ids"])
    ids = np.concatenate(ids)
    order = np.argsort(ids, kind="stable")
    if not np.array_equal(ids[order], np.arange(len(context["train"]["target"]))):
        raise AssertionError("cross-fit folds do not cover every training query exactly once")

    def cat(get):
        return np.concatenate([get(p) for p in pieces])[order]
    out = dict(prop={k: cat(lambda p, k=k: p["prop"][k]) for k in pieces[0]["prop"]},
               dec={k: cat(lambda p, k=k: p["dec"][k]) for k in pieces[0]["dec"]},
               ungated=cat(lambda p: p["ungated"]), pair_x=cat(lambda p: p["pair_x"]),
               query_x=cat(lambda p: p["query_x"]), identity_gap=max(p["identity_gap"] for p in pieces))
    return out


def gate_sets(inputs, target):
    dec = inputs["dec"]
    pair = dict(x=inputs["pair_x"], base=dec["base"], c=dec["c"], target=target)
    query = dict(x=inputs["query_x"][:, None, :], base=dec["base"], c=dec["c"].sum(1, keepdims=True), target=target)
    return dict(pair_gate=pair, query_gate=query)


def gate_decisions(inputs, models, threshold):
    """Inference-time decisions of the non-oracle variants (no target used). Per pair (n, K) or per query (n,)."""
    n, k = inputs["dec"]["c"].shape[:2]
    out = dict(ungated=np.ones((n, k)), closed=np.zeros((n, k)),
               agree_gate=pg.agree_gates(inputs["prop"]["agree"], threshold))
    for name, x in (("pair_gate", inputs["pair_x"]), ("query_gate", inputs["query_x"][:, None, :])):
        model, info = models[name]
        gate, _ = pg.hard_gates(model, x, info["mean"], info["std"])
        out[name] = gate if name == "pair_gate" else gate[:, 0]
    return out


def fit_and_score(context, forest, mode, fold_models, fold_parts, *, seed, run, reveal_test, epochs=None,
                  pair_digest=None):
    """Everything after the forests: gate training and selection on train/val, the selection record, then test.

    ``context["test"]`` carries no target here; ``reveal_test()`` returns it and is called only after the
    selection record is written. ``pair_digest``: the recorded digest of the training pairs the ungated forest was
    fitted on (checked before the leaf supports are computed from them).
    """
    if "target" in context["test"]:
        raise AssertionError("test targets must be withheld until the selection is recorded")
    kind = context["task_type"]
    epochs = epochs or pg.GATE["epochs"]
    train = crossfit_train_inputs(context, fold_models, fold_parts, mode)
    pairs = retrieved_pairs(context)
    if pair_digest is not None and pairrf.heuzi()["pair_digest"](pairs) != pair_digest:
        raise AssertionError("training pairs differ from the recorded pairs of the ungated forest")
    val = split_inputs(context, forest, context["val"], pairs, mode)
    train_sets = gate_sets(train, context["train"]["target"])
    val_sets = gate_sets(val, context["val"]["target"])
    models, selection = {}, {}
    for offset, name in enumerate(pg.LEARNED):
        model, info = pg.train_gate(train_sets[name], val_sets[name], kind, seed=seed * 10 + offset, epochs=epochs,
                                    log=lambda e, rec, name=name: run.log_step(e, {f"{name}/{k}": v for k, v in
                                                                                  rec.items() if k != "epoch"}))
        models[name] = (model, info)
        selection[name] = dict(selected_epoch=info["selected_epoch"], val_hard_loss=info["val_hard_loss"],
                               history=info["history"])
    chosen, options = pg.choose_agree_threshold(dict(base=val["dec"]["base"], c=val["dec"]["c"],
                                                     agree=val["prop"]["agree"], target=context["val"]["target"]),
                                                kind)
    selection["agree_gate"] = dict(chosen=chosen, options=options)
    val_rows = {}
    for name, gate in gate_decisions(val, models, chosen["threshold"]).items():
        pred = pg.combine(val["dec"]["base"], val["dec"]["c"], gate, kind)
        val_rows[name] = dict(val_error=pg.error_of(pred, context["val"]["target"], kind),
                              val_task_loss=float(pg.query_loss(pred, context["val"]["target"], kind).mean()),
                              val_open_rate=float(np.mean(gate)))
    run.log_record("selection", dict(gates={k: {k2: v2 for k2, v2 in v.items() if k2 != "history"}
                                            for k, v in selection.items()}, val=val_rows,
                                     identity_gap=dict(train=train["identity_gap"], val=val["identity_gap"])))
    run.log_record("gate_histories", {k: selection[k]["history"] for k in pg.LEARNED})
    run.save_state("gates", records.storable({name: dict(state=models[name][0].state_dict(),
        mean=models[name][1]["mean"], std=models[name][1]["std"], selected_epoch=models[name][1]["selected_epoch"])
        for name in pg.LEARNED}))
    # ---- test: inputs and decisions need no target; the target is revealed only now
    test = split_inputs(context, forest, context["test"], pairs, mode)
    decisions = gate_decisions(test, models, chosen["threshold"])
    target = reveal_test()
    decisions["oracle_query"] = pg.oracle_query_gates(test["dec"]["base"], test["dec"]["c"], target, kind)
    decisions["oracle_pair"] = pg.oracle_pair_gates(test["dec"]["base"], test["dec"]["c"], target, kind)
    rows, predictions = [], {}
    for name in pg.VARIANTS:
        pred = pg.combine(test["dec"]["base"], test["dec"]["c"], decisions[name], kind)
        predictions[name] = pred
        row = dict(variant=name, oracle=name in pg.ORACLES,
                   **pg.variant_metrics(pred, decisions[name], test["dec"], test["ungated"], target, kind))
        rows.append(row)
    # not a gate variant: the all-case retrieval-only prediction, the reference "vs retrieval only" (in ren mode
    # ``closed`` is the renormalised top-K base, not retrieval)
    predictions[pg.RETRIEVAL] = np.asarray(context["test"]["p0_all"], dtype=np.float64)
    rows.append(dict(variant=pg.RETRIEVAL, oracle=False,
                     **pg.prediction_metrics(predictions[pg.RETRIEVAL], target, kind)))
    if not np.allclose(predictions["ungated"], test["ungated"], atol=pg.IDENTITY_ATOL, rtol=0):
        raise AssertionError("ungated variant differs from the recorded forest rule")
    return dict(rows=rows, predictions=predictions, decisions=decisions, target=target, val_rows=val_rows,
                selection=selection, test_identity_gap=test["identity_gap"])


def run_gate(study, task, seed, arm, base_cfg, context, forest, mode, fold_models, fold_parts, cf_units, *,
             root=None, epochs=None, parity=None):
    key = ukey(study, task, f"{arm}_gate", seed)
    gate_cfg = dict(pg.GATE, epochs=epochs or pg.GATE["epochs"], agree_thresholds=list(pg.AGREE_THRESHOLDS),
                    pair_features=list(pg.PAIR_FEATURES[context["task_type"]]),
                    query_features=list(pg.QUERY_FEATURES[context["task_type"]]))
    config = dict(base_cfg, role="gate", gate=gate_cfg, crossfit_units=cf_units)
    existing = tracking.load_unit(key, config=config, root=root, arrays=False)
    if existing is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return existing
    kind = context["task_type"]
    withheld = dict(context, test={k: v for k, v in context["test"].items() if k != "target"})
    started = time.perf_counter()
    with tracking.open_run(key, config=config, root=root) as run:
        run.load_resume()  # deterministic: an interrupted session computes the unit again
        if parity is not None:  # a record, not config: units made before this check keep their identity
            run.log_record("retrieval_parity", parity)
        out = fit_and_score(withheld, forest, mode, fold_models, fold_parts, seed=seed, run=run,
                            reveal_test=lambda: context["test"]["target"], epochs=epochs,
                            pair_digest=base_cfg["ungated"]["pair_digest"])
        meta = dict(task=task, task_type=kind, seed=seed, arm=arm, K=context["K"], mode=mode,
                    leaf=base_cfg["ungated"]["selected_leaf"], unit=key.run_id,
                    test_p0_all_error=pg.error_of(context["test"]["p0_all"], out["target"], kind),
                    elapsed_seconds=time.perf_counter() - started)
        rows = [dict(meta, **r, **out["val_rows"].get(r["variant"], {})) for r in out["rows"]]
        run.log_record("rows", rows)
        run.save_state("test_predictions", records.storable(dict(
            predictions=out["predictions"], decisions=out["decisions"], target=out["target"])))
        final = {}
        for r in rows:
            for k_ in ("test_error", "test_task_loss", "open_rate", "applied_rate", "wrong_direction_all"):
                if r.get(k_) is not None:
                    final[f"{r['variant']}/{k_}"] = r[k_]
        run.log_final(final)
        records.save_rng(run)
    by = {r["variant"]: r for r in rows}
    print(f"[gate] {key.run_id} ({mode}): " + ", ".join(f"{v}={by[v]['test_error']:.4f}" for v in (pg.RETRIEVAL, *pg.VARIANTS))
          + f"  open pair={by['pair_gate']['open_rate']:.2f} query={by['query_gate']['open_rate']:.2f}"
          f"  {time.perf_counter() - started:.1f}s", flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


def run_split(study, task, seed, arms=ARMS, *, pairrf_study=PAIRRF_STUDY, pairrf_root=None, source_root=None,
              epochs=None):
    for arm in arms:
        if arm == "F" and task in pairrf.NO_F:
            print(f"[skip] {task} s{seed} arm F (as in the ungated tool)", flush=True)
            continue
        t0 = time.perf_counter()
        context, forest, mode, settings, ids = ungated_inputs(task, seed, arm, pairrf_study, pairrf_root)
        n = len(context["train"]["target"])
        folds = pg.assign_folds(n, pg.N_FOLDS, seed)
        base_cfg = base_config(task, seed, arm, context, settings, ids, folds)
        W, parity = retrieval_matrix(task, seed, arm, source_root, context)
        print(f"[parity] {task} s{seed} {arm}: recomputed training weights max abs diff "
              f"{parity['max_abs_diff']:.2e}, rows bit-exact {parity['rows_bit_exact']}/{parity['n']}, same top-K "
              f"order {parity['rows_same_topk_order']}/{parity['n']}", flush=True)
        parts = [pg.fold_parts(context, W, folds, k, context["K"]) for k in range(pg.N_FOLDS)]
        del W
        print(f"[inputs] {task} s{seed} {arm}: leaf {ids['selected_leaf']} mode {mode}, "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
        fold_models, cf_units = [], []
        for k, (forest_part, _) in enumerate(parts):
            fold_models.append(run_fold_forest(study, task, seed, arm, k, base_cfg, context, forest_part))
            unit = tracking.load_unit(ukey(study, task, f"{arm}_cf{k}", seed), config=None, arrays=False)
            cf_units.append(dict(unit=unit.info.run_id, identity=identity(unit)))
        run_gate(study, task, seed, arm, base_cfg, context, forest, mode, fold_models, [h for _, h in parts],
                 cf_units, epochs=epochs, parity=parity)


# ----------------------------------------------------------------------------- summary


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def compare(cells, kind_of, a, b, tasks, seeds):
    """A vs B over ``tasks`` with all seeds: W/T/L on the seed mean (classification ties exact on integer wrong
    counts, regression |d| <= 1e-9, as tools/t1_paper_main_table.py), GMR with its 0.5/n classification offset,
    two-sided Wilcoxon signed-rank over the per-task mean log ratios."""
    from tools.t1_paper_main_table import TIE, wilcoxon
    per = []
    for t in tasks:
        ca, cb = cells.get((a, t)), cells.get((b, t))
        if not ca or not cb or any(s not in ca or s not in cb for s in seeds):
            continue
        cls = kind_of(t) == "classification"
        d = sum(ca[s]["test_error"] - cb[s]["test_error"] for s in seeds) / len(seeds)
        if cls:
            exact = sum(ca[s]["wrong"] - cb[s]["wrong"] for s in seeds)  # the same test split per seed
            res = "tie" if exact == 0 else ("win" if exact < 0 else "loss")
        else:
            res = "tie" if abs(d) <= TIE else ("win" if d < 0 else "loss")
        logs = []
        for s in seeds:
            eps = .5 / ca[s]["n"] if cls else 0.
            num, den = ca[s]["test_error"] + eps, cb[s]["test_error"] + eps
            logs.append(math.log(num / den) if num > 0 and den > 0 else float("nan"))
        per.append(dict(task=t, d=d, result=res, log_ratio=sum(logs) / len(logs)))
    finite = [r["log_ratio"] for r in per if math.isfinite(r["log_ratio"])]
    stat, p, nz = wilcoxon(finite)
    w = lambda k: sum(r["result"] == k for r in per)  # noqa: E731
    return dict(A=a, B=b, tasks=len(per), wins=w("win"), ties=w("tie"), losses=w("loss"),
                wtl=f"{w('win')}/{w('tie')}/{w('loss')}",
                gmr=math.exp(sum(finite) / len(finite)) if finite else float("nan"), wilcoxon_stat=stat,
                n_nonzero=nz, p=p, per_task=per)


LABEL = {pg.RETRIEVAL: "retrieval (retrieval only, p0_all)",
         "closed": "closed (mode base; = retrieval only in res mode)",
         "oracle_query": "oracle_query (loss-oracle headroom)",
         "oracle_pair": "oracle_pair (loss-oracle headroom, greedy)"}


def _i(x):
    return "" if x is None else str(x)


def _diagnostics(vs):
    """Block means and sums of the per-unit diagnostics (None for the retrieval row, which has none)."""
    def total(key):
        values = [r[key] for r in vs if r.get(key) is not None]
        return sum(values) if values else None
    return dict(open_rate=_mean(r.get("open_rate") for r in vs), applied_rate=_mean(r.get("applied_rate") for r in vs),
                wrong_direction_all=_mean(r.get("wrong_direction_all") for r in vs),
                wrong_direction_applied=_mean(r.get("wrong_direction_applied") for r in vs),
                pair_wrong_direction=_mean(r.get("pair_wrong_direction") for r in vs),
                helpful_loss_total=total("helpful_loss_total"), harmful_loss_total=total("harmful_loss_total"),
                largest_harm=max((r["largest_harm"] for r in vs if r.get("largest_harm") is not None), default=None),
                discarded_helpful=total("discarded_helpful"), prevented_harmful=total("prevented_harmful"))


def summarize(study, tasks, seeds, arms, out_dir=None, root=None):
    """Reads only this study's gate units; writes markdown, json and csv under results/t1/<study>/."""
    from tools.t1_paper_main_table import holm
    rows, missing = [], []
    for task in tasks:
        for seed in seeds:
            for arm in arms:
                if arm == "F" and task in pairrf.NO_F:
                    continue
                unit = pairrf.try_unit(ukey(study, task, f"{arm}_gate", seed), root)
                if unit is None:
                    missing.append(f"{task} s{seed} {arm}")
                    continue
                rows.extend(records.record(unit, "rows"))
    kind_of = pairrf.task_type_of
    scopes = {"all": list(tasks), "classification": [t for t in tasks if kind_of(t) == "classification"],
              "regression": [t for t in tasks if kind_of(t) == "regression"],
              "classification_no_zebra": [t for t in tasks if kind_of(t) == "classification" and t not in ZEBRA],
              "all_no_zebra": [t for t in tasks if t not in ZEBRA]}
    families = {"ungated": ("closed", "query_gate", "pair_gate", "agree_gate"),
                pg.RETRIEVAL: ("ungated", "closed", "query_gate", "pair_gate", "agree_gate")}
    comparisons, blocks = [], []
    for arm in arms:
        cells = {}
        for r in rows:
            if r["arm"] == arm:
                cells.setdefault((r["variant"], r["task"]), {})[r["seed"]] = r
        for scope, scope_tasks in scopes.items():
            for ref, members in families.items():
                fam = [dict(compare(cells, kind_of, v, ref, scope_tasks, seeds), arm=arm, scope=scope,
                            family=f"{arm}/{scope}/vs_{ref}") for v in members]
                adj = holm({i: r["p"] for i, r in enumerate(fam) if math.isfinite(r["p"])})
                for i, r in enumerate(fam):
                    r.update(p_holm=adj.get(i, float("nan")), holm_family_size=len(adj))
                comparisons += fam
                comparisons += [dict(compare(cells, kind_of, v, ref, scope_tasks, seeds), arm=arm, scope=scope,
                                     family="loss-oracle headroom (uses test targets; not tested)", p_holm=float("nan"),
                                     holm_family_size=0) for v in pg.ORACLES]
        for kind in ("classification", "regression"):
            for zebra in (True, False):
                sub = [r for r in rows if r["arm"] == arm and r["task_type"] == kind and (zebra or r["task"] not in ZEBRA)]
                if not sub:
                    continue
                for v in (pg.RETRIEVAL, *pg.VARIANTS):
                    vs = [r for r in sub if r["variant"] == v]
                    blocks.append(dict(arm=arm, task_type=kind, zebra_included=zebra, variant=v, n_rows=len(vs),
                        n_tasks=len({r["task"] for r in vs}), mean_test_error=_mean(r["test_error"] for r in vs),
                        mean_test_task_loss=_mean(r["test_task_loss"] for r in vs),
                        **_diagnostics(vs)))
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "pairgate_rows.csv", rows)
    write_csv(out_dir / "pairgate_blocks.csv", blocks)
    write_csv(out_dir / "pairgate_comparisons.csv", [{k: v for k, v in c.items() if k != "per_task"}
                                                     for c in comparisons])
    (out_dir / "pairgate_summary.json").write_text(json.dumps(dict(study=study, experiment=EXPERIMENT,
        status=STATUS, n_rows=len(rows), missing=missing, blocks=blocks, comparisons=comparisons), indent=1,
        default=float))
    f = lambda x, d=6: "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, f".{d}f")  # noqa: E731
    lines = [f"# {study} / {EXPERIMENT}: gated pair-RF adaptation", "",
             f"Status: {STATUS} (configs/t1/handoff_20261126/p6-pair-gate/DECLARATION.md). Errors: classification "
             "error, regression RMSE in train-standardised units; test scored once per (task, seed, arm, variant). "
             "W/T/L over tasks on the 3-seed mean (classification ties exact on integer wrong counts, regression "
             "|d| <= 1e-9); GMR = geometric mean over tasks of the error ratio (0.5/n offset for classification); "
             "Wilcoxon two-sided with Holm within each family (arm/scope/reference); Holm is applied per (arm, scope) "
             "and the scopes overlap.", "",
             "References: `retrieval` = retrieval only, the all-case retrieval prediction `p0_all` (not a gate "
             "variant; the reference of the `vs_retrieval` families). `closed` = all gates closed = the selected "
             "mode's base: retrieval only in `res` mode, the renormalised top-K base in `ren` mode (not retrieval).", "",
             "Measured against: helpful/harmful loss totals and the largest harm are relative to `closed` (the mode "
             "base); discarded helpful / prevented harmful counts are relative to `ungated`. Rates (open, applied, "
             "wrong direction) are empty for `retrieval`.", "",
             "Loss-oracle headroom: `oracle_query` and `oracle_pair` use the test targets and minimise each query's "
             "task loss (squared error / log loss); they bound that loss, not classification error, and `oracle_pair` "
             "is greedy (single-pair flips), not the exact optimum. Never a method.", "",
             f"Rows: {len(rows)}; missing units: {len(missing)}", ""]
    for arm in arms:
        lines += [f"## arm {arm}", "", "| task type | Zebra | variant | tasks | mean error | mean loss | open | "
                  "applied | wrong/all | wrong/applied | pair wrong | discarded | prevented | largest harm |",
                  "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for b in blocks:
            if b["arm"] == arm:
                lines.append(f"| {b['task_type']} | {'yes' if b['zebra_included'] else 'no'} | {LABEL.get(b['variant'], b['variant'])} | "
                             f"{b['n_tasks']} | {f(b['mean_test_error'])} | {f(b['mean_test_task_loss'])} | "
                             f"{f(b['open_rate'], 3)} | {f(b['applied_rate'], 3)} | {f(b['wrong_direction_all'], 3)} | "
                             f"{f(b['wrong_direction_applied'], 3)} | {f(b['pair_wrong_direction'], 3)} | "
                             f"{_i(b['discarded_helpful'])} | {_i(b['prevented_harmful'])} | {f(b['largest_harm'], 4)} |")
        lines += ["", "| scope | A | vs | tasks | W/T/L | GMR | p | p Holm | family |", "|---|---|---|---:|---|---:|---:|---:|---|"]
        for c in comparisons:
            if c["arm"] == arm:
                lines.append(f"| {c['scope']} | {LABEL.get(c['A'], c['A'])} | {c['B']} | {c['tasks']} | {c['wtl']} | {f(c['gmr'], 4)} | "
                             f"{f(c['p'], 4)} | {f(c['p_holm'], 4)} | {c['family']} |")
        lines.append("")
    (out_dir / "pairgate_summary.md").write_text("\n".join(lines) + "\n")
    print(f"[summary] {len(rows)} rows, {len(missing)} missing -> {out_dir}", flush=True)
    return 0


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True)
    parser.add_argument("--mode", choices=("run", "summarize"), default="run")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--pairrf-study", default=PAIRRF_STUDY, help="study of the recorded ungated pair-RF units")
    parser.add_argument("--pairrf-runs", default=None, help="run root holding --pairrf-study (default: output root)")
    parser.add_argument("--source-runs", default=None, help="run root holding the source study (default: output root)")
    parser.add_argument("--out", default=None, help="summary directory (default: results/t1/<study>)")
    args = parser.parse_args(argv)
    records.check_study(args.study)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "summarize":
        return summarize(args.study, args.tasks, args.seeds, args.arms, args.out)
    for task in args.tasks:
        records.check_unit_paths(args.study, [(EXPERIMENT, pairrf.dataset_key(task), u, f"s{s}")
                                              for u in planned_units(task, args.arms) for s in args.seeds])
    for task in args.tasks:
        for seed in args.seeds:
            run_split(args.study, task, seed, args.arms, pairrf_study=args.pairrf_study,
                      pairrf_root=args.pairrf_runs, source_root=args.source_runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
