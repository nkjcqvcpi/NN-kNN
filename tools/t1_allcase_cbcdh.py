"""Heuzi's case-based CDH (two-tier NN-kNN adaptation) under our all-case protocol, on the recorded pair-RF contexts.

Exploratory, our choice, not a PI decision (configs/t1/handoff_20261126/p7-cb-cdh/DECLARATION.md). Design:
reports/CASE_BASED_CDH_DESIGN.md and reports/CASE_BASED_CDH_PILOT_2026-12-05.md (his cb3/cb4 "calibrated" protocol);
second tier: model/t1/case_based_cdh.py (his, unchanged); our glue: model/t1/allcase_cbcdh.py.

Per (task, seed, arm) the first tier is frozen and taken from the recorded pair-RF study (``tools/t1_allcase_pair_rf.py``,
default ``handoff_pairrf_r760``): the context unit ``ctx_<arm>`` holds the K=10 heaviest anchors of every query, their
all-case weights, the all-case retrieval prediction ``p0_all`` and the splits. The frozen retrieval model is loaded
once from the source study (``handoff_allcaseF_r760``, read only, never retrained) because Heuzi's pair bank and
feature scale need it; its recomputed retrieval must reproduce the recorded top K within float noise (the pair-gate
tolerance check, ``tools/t1_pair_gate.check_recorded_topk``), and the recorded top-K weights are what is used. Nothing
is fitted: his cb3/cb4 second tier is the fixed-metric NN-kNN, chosen on validation over 12 pair banks x 3
temperatures x 5 correction strengths x 2 combination modes (``res``/``ren``); test is scored once, after the
selection record, for the calibrated choice and the full-correction (alpha = 1) choice.

Units: runs/t1/<study>/cbcdh_v1/<dataset>/<arm>_cb/s<seed> (K anchors) and, where the task has at most
``ALL_ANCHOR_MAX_TRAIN`` training rows, <arm>_cball/s<seed> (every training case adapted: his pilot's rule, a
diagnostic of what the truncation to K anchors costs). A complete unit is reused; an interrupted K-anchor unit resumes
after its last finished pair bank.

Run:        tools/t1_allcase_cbcdh.py --study handoff_cbcdh_r760 --tasks <task> --seeds <seed> --arms core F
Summarize:  tools/t1_allcase_cbcdh.py --study handoff_cbcdh_r760 --mode summarize   (reads runs/ only)
``--pairrf-runs`` / ``--source-runs`` name the run roots holding the pair-RF study / the source study when they are
not the output run root (``$NNKNN_RUNS``).
"""
from __future__ import annotations

import argparse
import csv
import functools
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
from model.t1 import allcase_cbcdh as cb
from model.t1 import records
from model.t1.case_based_cdh import CaseBasedCDH
from model.t1.pairwise_adaptation import metrics
from tools import t1_allcase_pair_rf as pairrf

EXPERIMENT = "cbcdh_v1"
PAIRRF_STUDY = "handoff_pairrf_r760"
TASKS, SEEDS, ARMS = pairrf.TASKS, pairrf.SEEDS, pairrf.ARMS
ZEBRA = ("classification__zebra", "classification__zebra_special")
STATUS = "exploratory, our choice, not a PI decision"
ALL_ANCHOR_MAX_TRAIN = 300  # training rows; measured cost in the declaration (yacht, 184 rows: ~50 s per arm)
FEATURE_ATOL, FEATURE_RTOL = 1e-4, 1e-4  # recomputed vs recorded (train-standardised) features, other CPU family
METHODS = ("retrieval", "cbcdh_full", "cbcdh_cal")
ALL_METHODS = ("cbcdh_all_anchors", "cbcdh_all_anchors_full", "cbcdh_all_anchors_at_cal")
PROTOCOL = dict(version=1, declaration="configs/t1/handoff_20261126/p7-cb-cdh/DECLARATION.md",
    status="exploratory_our_choice_not_a_PI_decision", design="reports/CASE_BASED_CDH_DESIGN.md",
    first_tier=f"recorded_{pairrf.EXPERIMENT}_context_topK_weights_p0_all_never_refit__model_recomputed_for_"
               "features_and_pair_bank_with_float_noise_tolerance",
    second_tier="heuzi_case_based_cdh_fixed_metric_unchanged_cb3_cb4_protocol",
    pair_bank=f"heuzi_CaseBasedCDH_pair_neighbors{cb.PAIR_NEIGHBORS}_plus_reverse_plus_random_pairs_seeded",
    grid=dict(banks=cb.BANKS, scales=cb.FEATURE_SCALES, context_weights=cb.CONTEXT_WEIGHTS,
              temperatures=cb.TEMPERATURES, strengths=cb.STRENGTHS, modes=cb.MODES),
    anchors="recorded_topK_res_p0_all_plus_alpha_sum_w_delta__ren_renormalised_topK",
    selection="val_error_then_val_task_loss_then_grid_order_bank_tau_strength_res_before_ren",
    full="same_rule_restricted_to_strength_1", test="selected_only_once_after_selection_record")


def ukey(study, task, unit, seed):
    return records.key(study, EXPERIMENT, pairrf.dataset_key(task), unit, f"s{seed}")


def planned_units(task, arms):
    return [f"{arm}{s}" for arm in arms if not (arm == "F" and task in pairrf.NO_F) for s in ("_cb", "_cball")]


def identity(unit):
    return tracking.config_identity(unit.config)


@functools.cache
def heuzi_compare():
    """His cb3/cb4 module (grid constants and ``feature_scale``), imported lazily."""
    from tools import t1_case_based_cdh_compare as compare
    return compare


# ----------------------------------------------------------------------------- first tier


def context_of(task, seed, arm, pairrf_study, root):
    key = pairrf.ukey(pairrf_study, task, f"ctx_{arm}", seed)
    unit = tracking.load_unit(key, config=None, root=root, arrays=False)
    if unit is None:
        raise FileNotFoundError(f"recorded context unit {key.run_id} is missing or incomplete under "
                                f"{tracking.runs_root(root)}: run tools/t1_allcase_pair_rf.py first")
    if unit.config.get("role") != "context" or unit.config["K"] != pairrf.DEFAULT_K:
        raise ValueError(f"{key.run_id} is not a K={pairrf.DEFAULT_K} pair-RF context unit")
    return unit, pairrf.numpy_state(unit.load_state("context"))


def source_model(task, seed, arm, root):
    """The recorded frozen retrieval model and the data (read only; one verified pass per source unit)."""
    model_label, parity_label = pairrf.ARM_SOURCE[arm]
    model_unit = pairrf.source_unit(task, seed, model_label, root)
    parity_unit = model_unit if parity_label == model_label else pairrf.source_unit(task, seed, parity_label, root)
    data = pairrf.load_data(task, seed, parity_unit.manifest)
    return pairrf.arm_model(arm, model_unit, data), data


@torch.no_grad()
def split_retrieval(model, X, *, batch_size=128):
    """Recomputed all-case weights (B, n) and query features of the queries X (no self exclusion: val/test)."""
    W, Q, case_features = [], [], None
    for start in range(0, len(X), batch_size):
        r = model.retrieve(X[start:start + batch_size], exclude_identical=False)
        if not torch.equal(r["case_indices"].cpu(), torch.arange(model.case_count())):
            raise AssertionError("case order differs from training rows")
        W.append(r["weights"].cpu().numpy().astype(np.float32))
        Q.append(r["query_features"].cpu().float())
        case_features = r["case_features"].cpu().float()
    return np.concatenate(W), torch.cat(Q), case_features


def check_features(raw, recorded_z, mean, std, what):
    z = ((raw.numpy().astype(np.float64) - mean) / std).astype(np.float32)
    diff = np.abs(z.astype(np.float64) - recorded_z)
    if not np.allclose(z, recorded_z, atol=FEATURE_ATOL, rtol=FEATURE_RTOL):
        raise AssertionError(f"recomputed {what} features differ from the context unit beyond float noise "
                             f"(max abs {diff.max():.3e})")
    return float(diff.max()), bool(np.array_equal(z, recorded_z))


def frozen_first_tier(model, data, context):
    """Everything the second tier needs from the frozen first tier, checked against the recorded context.

    Returns features (raw, as Heuzi's module sees them), the case labels, the val/test all-case weight matrices with
    the recorded top-K weights written in, and the parity record. Uses no target.
    """
    from tools import t1_pair_gate as pgt
    if pairrf.split_sha256(data.meta["split_indices"]) != context["split_indices_sha256"]:
        raise AssertionError("splits differ from the context unit")
    if tracking.state_digest(model.state_dict()) != context["core_hash"]:
        raise AssertionError("retrieval model differs from the one of the context unit")
    n = len(data.X_train)
    if not torch.equal(model.active_case_ids().cpu(), torch.arange(n)):
        raise AssertionError("expected the training rows as active cases")
    W, train_parity = pgt.weights_of(model, data, context)  # leave-one-out train weights vs the recorded top K
    del W
    parity = dict(train=train_parity)
    out = dict(W={})
    for split in ("val", "test"):
        Wsplit, Q, case_features = split_retrieval(model, getattr(data, "X_" + split))
        part = context[split]
        parity[split] = pgt.check_recorded_topk(Wsplit, part["indices"], part["w_raw"])
        rows = np.arange(len(Wsplit))[:, None]
        Wsplit[rows, part["indices"]] = np.asarray(part["w_raw"], dtype=np.float32)
        out["W"][split], out[f"{split}_features"] = Wsplit, Q
        parity[f"{split}_feature_max_abs"], parity[f"{split}_feature_bit_exact"] = check_features(
            Q, part["query_z"], context["feature_mean"], context["feature_std"], split)
    out["case_features"] = case_features
    parity["case_feature_max_abs"], parity["case_feature_bit_exact"] = check_features(
        case_features, context["case_z"], context["feature_mean"], context["feature_std"], "case")
    out["labels"] = cb.case_labels(model).cpu()
    if not np.array_equal(out["labels"].numpy(), np.asarray(context["case_targets"], dtype=np.float32)):
        raise AssertionError("case labels differ from the context unit")
    out["parity"] = parity
    return out


def make_banks(model, seed):
    """Heuzi's 12 fixed-metric pair banks (his make_bank of run_cdh), in his grid order."""
    scales = {"standard": None, "retrieval": heuzi_compare().feature_scale(model).detach()}
    pair_neighbors = min(cb.PAIR_NEIGHBORS, model.top_k)
    for settings in cb.bank_grid():
        yield settings, CaseBasedCDH(model, metric="fixed", pair_neighbors=pair_neighbors,
                                     random_pair_neighbors=settings["random_pairs"], seed=seed,
                                     feature_scale=scales[settings["scale"]],
                                     context_weight=settings["context_weight"], tau=cb.TEMPERATURES[0])


def bank_parity(bank, context):
    """Directed local pairs of a bank without random pairs vs the pairs implied by the recorded train top K."""
    k = min(cb.PAIR_NEIGHBORS, context["K"])
    idx, w = context["train"]["indices"][:, :k], context["train"]["w_raw"][:, :k]
    dest = np.broadcast_to(np.arange(len(idx))[:, None], idx.shape)
    pairs = np.stack((idx[w > 0], dest[w > 0]), 1)
    recorded = {tuple(p) for p in pairs.tolist()} | {tuple(p[::-1]) for p in pairs.tolist()}
    built = {tuple(p) for p in bank.pair_case_ids.cpu().numpy().tolist()}
    return dict(n_pairs=len(built), n_recorded=len(recorded), missing=len(recorded - built), extra=len(built - recorded),
                self_pairs=int(sum(a == b for a, b in built)))


# ----------------------------------------------------------------------------- grid, selection, test


def grid_on(bank, settings, index, part, tier, kind, target):
    """Validation rows of one bank: every (tau, strength, mode) in selection order, and the empty-anchor share."""
    got = cb.anchor_deltas(bank, tier["val_features"], tier["case_features"], tier["labels"], part["indices"],
                           cb.TEMPERATURES)
    full = {(t, m): cb.full_correction(part, got["deltas"][t], tier["labels"].numpy(), kind, m)
            for t in range(len(cb.TEMPERATURES)) for m in cb.MODES}
    rows = []
    for row in cb.grid_rows(index, settings):
        base, corrected = full[(cb.TEMPERATURES.index(row["tau"]), row["mode"])]
        pred = cb.mix(base, corrected, row["strength"])
        m = metrics(pred, target, kind, part["p0_all"])
        rows.append(dict(row, val_error=m["error"], val_task_loss=m["task_loss"],
                         val_empty_anchor_share=float(got["empty"].mean()), n_pairs=len(bank.pair_case_ids)))
    return rows


def predict_at(bank, row, part, features, tier, kind, *, trace=False):
    got = cb.anchor_deltas(bank, features, tier["case_features"], tier["labels"], part["indices"], (row["tau"],),
                           votes_for=0 if trace else None)
    base, full = cb.full_correction(part, got["deltas"][0], tier["labels"].numpy(), kind, row["mode"])
    return cb.mix(base, full, row["strength"]), got


def score(name, pred, target, kind, part, extra=None):
    m = metrics(pred, target, kind, part["p0_all"])
    return dict(method=name, test_error=m["error"], test_task_loss=m["task_loss"], n=m["n"],
                wrong=cb.wrong_count(pred, target, kind), test_helped=m["helped"], test_harmed=m["harmed"],
                **(extra or {}))


def choices(rows):
    full_ids = [i for i, r in enumerate(rows) if r["strength"] == 1.]
    return {"cal": cb.select(rows), "full": full_ids[cb.select([rows[i] for i in full_ids])]}


def settings_of(row):
    keys = ("bank", "random_pairs", "scale", "context_weight", "tau", "strength", "mode", "val_error", "val_task_loss",
            "n_pairs")
    return {k: row[k] for k in keys if k in row}


def run_unit(study, task, seed, arm, context, ctx_ids, get_tier, *, root=None):
    """The K-anchor unit: validation grid (resumable per bank), selection record, then test once."""
    key = ukey(study, task, f"{arm}_cb", seed)
    config = dict(experiment=EXPERIMENT, role="k_anchors", protocol=PROTOCOL, task=task, seed=seed, arm=arm,
                  K=context["K"], context=ctx_ids)
    existing = tracking.load_unit(key, config=config, root=root, arrays=False)
    if existing is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return existing
    kind = context["task_type"]
    val, test = context["val"], {k: v for k, v in context["test"].items() if k != "target"}
    started = time.perf_counter()
    with tracking.open_run(key, config=config, root=root) as run:
        resumed = run.load_resume()
        rows = [] if resumed is None else list(resumed.state["rows"])
        done = 0 if resumed is None else resumed.step + 1
        model, tier = get_tier()
        # records logged before the first checkpoint are kept by tracking on resume: log them on a fresh session only
        if resumed is None:
            run.log_record("retrieval_parity", tier["parity"])
        banks = {}
        for index, (settings, bank) in enumerate(make_banks(model, seed)):
            banks[index] = bank
            if index == 0 and resumed is None:
                run.log_record("bank_parity", bank_parity(bank, context))
            if index < done:
                continue
            t0 = time.perf_counter()
            rows += grid_on(bank, settings, index, val, tier, kind, val["target"])
            run.log_step(index, dict(val_best_error=min(r["val_error"] for r in rows),
                                     bank_seconds=time.perf_counter() - t0))
            run.save_resume(dict(rows=rows), step=index)
        chosen = choices(rows)
        run.log_records("validation_candidates", rows)
        run.log_record("selection", {name: dict(index=i, **rows[i]) for name, i in chosen.items()})
        # ---- frozen; the test target is read only below
        preds, extra, traces = {}, {}, {}
        for name, i in chosen.items():
            row = rows[i]
            bank = banks[row["bank"]]
            again, _ = predict_at(bank, row, val, tier["val_features"], tier, kind)
            m = metrics(again, val["target"], kind, val["p0_all"])
            if (m["error"], m["task_loss"]) != (row["val_error"], row["val_task_loss"]):
                raise AssertionError("the selected validation point does not reproduce")
            preds[name], got = predict_at(bank, row, test, tier["test_features"], tier, kind, trace=name == "cal")
            extra[name] = dict(test_empty_anchor_share=float(got["empty"].mean()), **settings_of(row),
                               val_empty_anchor_share=row["val_empty_anchor_share"])
            if name == "cal":
                traces = dict(votes=got["votes"][0], anchors=cb.first_query_trace(bank, got["votes"][0], test,
                                                                                  got["deltas"][0]))
        target = context["test"]["target"]
        meta = dict(task=task, task_type=kind, seed=seed, arm=arm, K=context["K"], unit=key.run_id,
                    core_hash=context["core_hash"], split_indices_sha256=context["split_indices_sha256"],
                    n_train=len(context["train"]["target"]), elapsed_seconds=time.perf_counter() - started)
        out = [dict(meta, **score("retrieval", test["p0_all"], target, kind, test))]
        out += [dict(meta, **score(f"cbcdh_{name}", preds[name], target, kind, test, extra[name]))
                for name in ("full", "cal")]
        trace_record = dict(query=0, prediction=[float(x) for x in np.ravel(preds["cal"][0])],
                            p0_all=[float(x) for x in np.ravel(test["p0_all"][0])],
                            target=float(np.ravel(target)[0]), selected=settings_of(rows[chosen["cal"]]),
                            anchors=traces["anchors"])
        run.log_record("first_test_trace", trace_record)
        run.log_record("rows", out)
        run.save_state("test_predictions", records.storable(dict(
            cal=preds["cal"], full=preds["full"], p0_all=test["p0_all"], target=target)))
        run.save_state("first_test_trace", records.storable(dict(votes=traces["votes"],
            pair_case_ids=banks[rows[chosen["cal"]]["bank"]].pair_case_ids.cpu().numpy())))
        run.log_final({f"{r['method']}/{k}": r[k] for r in out for k in ("test_error", "test_task_loss")})
        records.save_rng(run)
    by = {r["method"]: r for r in out}
    print(f"[cbcdh] {key.run_id}: retrieval={by['retrieval']['test_error']:.6f} "
          f"full={by['cbcdh_full']['test_error']:.6f} cal={by['cbcdh_cal']['test_error']:.6f} "
          f"(cal: bank {by['cbcdh_cal']['bank']} tau {by['cbcdh_cal']['tau']} alpha {by['cbcdh_cal']['strength']} "
          f"{by['cbcdh_cal']['mode']}) {time.perf_counter() - started:.1f}s", flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


def run_all_anchors(study, task, seed, arm, context, ctx_ids, k_unit, get_tier, *, root=None):
    """Diagnostic unit: every training case is an anchor (his pilot's rule; res = ren here). His grid and selection
    on validation over 12 banks x 3 temperatures x 5 strengths, plus the K-anchor unit's calibrated point."""
    key = ukey(study, task, f"{arm}_cball", seed)
    k_sel = records.record(k_unit, "selection")["cal"]
    config = dict(experiment=EXPERIMENT, role="all_anchors", protocol=PROTOCOL, task=task, seed=seed, arm=arm,
                  max_train=ALL_ANCHOR_MAX_TRAIN, context=ctx_ids,
                  k_anchor_unit=dict(unit=k_unit.info.run_id, identity=identity(k_unit)))
    existing = tracking.load_unit(key, config=config, root=root, arrays=False)
    if existing is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return existing
    kind = context["task_type"]
    started = time.perf_counter()
    with tracking.open_run(key, config=config, root=root) as run:
        run.load_resume()  # deterministic: an interrupted unit is computed again
        model, tier = get_tier()
        val = cb.all_anchor_part(tier["W"]["val"], context["val"]["p0_all"])
        test = cb.all_anchor_part(tier["W"]["test"], context["test"]["p0_all"])
        rows, banks = [], {}
        for index, (settings, bank) in enumerate(make_banks(model, seed)):
            banks[index] = bank
            got = cb.anchor_deltas(bank, tier["val_features"], tier["case_features"], tier["labels"], val["indices"],
                                   cb.TEMPERATURES)
            for t, tau in enumerate(cb.TEMPERATURES):
                base, full = cb.full_correction(val, got["deltas"][t], tier["labels"].numpy(), kind, "res")
                for strength in cb.STRENGTHS:
                    m = metrics(cb.mix(base, full, strength), context["val"]["target"], kind, val["p0_all"])
                    rows.append(dict(bank=index, **settings, tau=tau, strength=strength, mode="res",
                                     val_error=m["error"], val_task_loss=m["task_loss"],
                                     val_empty_anchor_share=float(got["empty"].mean()), n_pairs=len(bank.pair_case_ids)))
            run.log_step(index, dict(val_best_error=min(r["val_error"] for r in rows)))
        chosen = choices(rows)
        at_cal = dict(settings_of(k_sel), mode="res")
        run.log_records("validation_candidates", rows)
        run.log_record("selection", dict({name: dict(index=i, **rows[i]) for name, i in chosen.items()},
                                         at_cal=at_cal))
        preds, extra = {}, {}
        for name, row in (("cal", rows[chosen["cal"]]), ("full", rows[chosen["full"]]), ("at_cal", at_cal)):
            preds[name], got = predict_at(banks[row["bank"]], row, test, tier["test_features"], tier, kind)
            extra[name] = dict(test_empty_anchor_share=float(got["empty"].mean()), **settings_of(row))
        target = context["test"]["target"]
        meta = dict(task=task, task_type=kind, seed=seed, arm=arm, K=len(context["train"]["target"]), unit=key.run_id,
                    core_hash=context["core_hash"], split_indices_sha256=context["split_indices_sha256"],
                    n_train=len(context["train"]["target"]), elapsed_seconds=time.perf_counter() - started)
        names = dict(cal="cbcdh_all_anchors", full="cbcdh_all_anchors_full", at_cal="cbcdh_all_anchors_at_cal")
        out = [dict(meta, **score(names[k], preds[k], target, kind, context["test"], extra[k])) for k in names]
        run.log_record("rows", out)
        run.save_state("test_predictions", records.storable(dict(preds, p0_all=context["test"]["p0_all"],
                                                                 target=target)))
        run.log_final({f"{r['method']}/{k}": r[k] for r in out for k in ("test_error", "test_task_loss")})
        records.save_rng(run)
    print(f"[cbcdh-all] {key.run_id}: " + ", ".join(f"{r['method']}={r['test_error']:.6f}" for r in out)
          + f" {time.perf_counter() - started:.1f}s", flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


def run_split(study, task, seed, arms=ARMS, *, pairrf_study=PAIRRF_STUDY, pairrf_root=None, source_root=None,
              all_anchor_max_train=None):
    limit = ALL_ANCHOR_MAX_TRAIN if all_anchor_max_train is None else all_anchor_max_train
    for arm in arms:
        if arm == "F" and task in pairrf.NO_F:
            print(f"[skip] {task} s{seed} arm F (as in the pair-RF tool)", flush=True)
            continue
        ctx_unit, context = context_of(task, seed, arm, pairrf_study, pairrf_root)
        ctx_ids = dict(unit=ctx_unit.info.run_id, identity=identity(ctx_unit))
        cache = {}

        def get_tier():
            if not cache:
                t0 = time.perf_counter()
                model, data = source_model(task, seed, arm, source_root)
                cache["v"] = (model, frozen_first_tier(model, data, context))
                p = cache["v"][1]["parity"]
                print(f"[parity] {task} s{seed} {arm}: train max abs {p['train']['max_abs_diff']:.2e}, val "
                      f"{p['val']['max_abs_diff']:.2e}, test {p['test']['max_abs_diff']:.2e}; features bit-exact "
                      f"{p['val_feature_bit_exact'] and p['test_feature_bit_exact'] and p['case_feature_bit_exact']}"
                      f" ({time.perf_counter() - t0:.1f}s)", flush=True)
            return cache["v"]

        k_unit = run_unit(study, task, seed, arm, context, ctx_ids, get_tier)
        if len(context["train"]["target"]) <= limit:
            run_all_anchors(study, task, seed, arm, context, ctx_ids, k_unit, get_tier)


# ----------------------------------------------------------------------------- summary


def _mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def pairrf_rows(pairrf_study, task, seed, arm, n, root=None):
    """Recorded pair-RF rows of (task, seed, arm): the selected pair forest, the direct ExtraTrees control, the
    retrieval-only error it recorded, and F with its own NN-CDH (``F_post``, from the context units' controls; for
    diabets the frozen-core reuse arm, as the pair-RF summary)."""
    kind = pairrf.task_type_of(task)
    out = {}
    for name, unit_name in (("pair_rf", f"{arm}_eval"), ("direct_et", f"{arm}_deval")):
        unit = pairrf.try_unit(pairrf.ukey(pairrf_study, task, unit_name, seed), root)
        if unit is None:
            continue
        row = records.record(unit, "row")
        pred = unit.load_state("test_predictions")
        final, target = pred["final"].numpy(), pred["target"].numpy()
        out[name] = dict(test_error=row["test_error"], n=len(target), wrong=cb.wrong_count(final, target, kind),
                         unit=row["unit"], core_hash=row["core_hash"], split=row["split_indices_sha256"],
                         retrieval_error=row["test_retrieval_error"])
    controls = dict(retrieval_only=None, reuse=None, F=None)
    for a in ARMS:
        unit = pairrf.try_unit(pairrf.ukey(pairrf_study, task, f"ctx_{a}", seed), root)
        if unit is not None:
            controls.update({k: v and v["row"] for k, v in records.record(unit, "controls").items()})
    f_row = controls["reuse"] if task in pairrf.NO_F else controls["F"]
    if f_row is not None:
        err = pairrf.recorded_error(f_row, "test", kind, "post")
        wrong = None
        if kind == "classification":
            wrong = int(round(err * n))
            if abs(err * n - wrong) > 1e-3:
                raise AssertionError(f"{task} s{seed}: recorded F accuracy is not a multiple of 1/{n}")
        out["F_post"] = dict(test_error=err, n=n, wrong=wrong)
    return out


def summarize(study, tasks, seeds, arms, out_dir=None, root=None, pairrf_study=PAIRRF_STUDY, pairrf_root=None):
    """Reads only run units (this study's and the recorded pair-RF units); writes under results/t1/<study>/."""
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import holm, load_tasks
    groups = {k: v["group"] for k, v in load_tasks().items()}
    rows, missing = [], []
    for task in tasks:
        kind = pairrf.task_type_of(task)
        for seed in seeds:
            for arm in arms:
                if arm == "F" and task in pairrf.NO_F:
                    continue
                unit = pairrf.try_unit(ukey(study, task, f"{arm}_cb", seed), root)
                if unit is None:
                    missing.append(f"{task} s{seed} {arm}")
                    continue
                mine = records.record(unit, "rows")
                unit_all = pairrf.try_unit(ukey(study, task, f"{arm}_cball", seed), root)
                if unit_all is not None:
                    mine = mine + records.record(unit_all, "rows")
                ret = next(r for r in mine if r["method"] == "retrieval")
                base = dict(task=task, task_type=kind, group=groups.get(task), seed=seed, arm=arm)
                for r in mine:
                    rows.append(dict(base, **{k: v for k, v in r.items() if k not in base}))
                for name, r in pairrf_rows(pairrf_study, task, seed, arm, ret["n"], pairrf_root).items():
                    if "core_hash" in r:
                        if (r["core_hash"], r["split"]) != (ret["core_hash"], ret["split_indices_sha256"]):
                            raise AssertionError(f"{task} s{seed} {arm}: {name} was recorded on another retrieval")
                        if abs(r["retrieval_error"] - ret["test_error"]) > 1e-12:
                            raise AssertionError(f"{task} s{seed} {arm}: retrieval error differs from {name}'s")
                    rows.append(dict(base, method=name, **{k: r[k] for k in ("test_error", "n", "wrong")},
                                     unit=r.get("unit")))
    kind_of = pairrf.task_type_of
    scopes = {"all": list(tasks), "classification": [t for t in tasks if kind_of(t) == "classification"],
              "regression": [t for t in tasks if kind_of(t) == "regression"],
              "legacy": [t for t in tasks if groups.get(t) == "legacy"],
              "transfer": [t for t in tasks if groups.get(t) == "transfer"],
              "all_no_zebra": [t for t in tasks if t not in ZEBRA],
              "classification_no_zebra": [t for t in tasks if kind_of(t) == "classification" and t not in ZEBRA]}
    primary = [("cbcdh_cal", "retrieval"), ("cbcdh_cal", "pair_rf"), ("cbcdh_cal", "F_post"),
               ("cbcdh_cal", "direct_et")]
    reference = [("pair_rf", "retrieval"), ("cbcdh_full", "retrieval"), ("cbcdh_cal", "cbcdh_full"),
                 ("cbcdh_all_anchors", "retrieval"), ("cbcdh_all_anchors", "cbcdh_cal"),
                 ("cbcdh_all_anchors_at_cal", "cbcdh_cal")]
    comparisons, means = [], []
    for arm in arms:
        cells = {}
        for r in rows:
            if r["arm"] == arm:
                cells.setdefault((r["method"], r["task"]), {})[r["seed"]] = r
        for scope, scope_tasks in scopes.items():
            fam = [dict(compare(cells, kind_of, a, b, scope_tasks, seeds), arm=arm, scope=scope,
                        family=f"{arm}/{scope}/cbcdh_cal") for a, b in primary]
            adj = holm({i: c["p"] for i, c in enumerate(fam) if math.isfinite(c["p"])})
            for i, c in enumerate(fam):
                c.update(p_holm=adj.get(i, float("nan")), holm_family_size=len(adj))
            comparisons += fam
            for a, b in reference:
                c = compare(cells, kind_of, a, b, scope_tasks, seeds)
                if c["tasks"]:
                    comparisons.append(dict(c, arm=arm, scope=scope, family="reference (not corrected)",
                                            p_holm=float("nan"), holm_family_size=0))
            for method in ("retrieval", "cbcdh_cal", "cbcdh_full", "pair_rf", "F_post", "direct_et", *ALL_METHODS):
                vs = [r for r in rows if r["arm"] == arm and r["method"] == method and r["task"] in scope_tasks]
                if vs:
                    means.append(dict(arm=arm, scope=scope, method=method, n_rows=len(vs),
                                      n_tasks=len({r["task"] for r in vs}),
                                      mean_test_error=_mean(r["test_error"] for r in vs),
                                      mean_test_task_loss=_mean(r.get("test_task_loss") for r in vs)))
    selections = [r for r in rows if r["method"] == "cbcdh_cal"]
    picks = dict(alpha={str(a): sum(r["strength"] == a for r in selections) for a in cb.STRENGTHS},
                 mode={m: sum(r["mode"] == m for r in selections) for m in cb.MODES},
                 empty_anchor_share_test_max=max((r["test_empty_anchor_share"] for r in selections), default=None))
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "cbcdh_rows.csv", rows)
    write_csv(out_dir / "cbcdh_means.csv", means)
    write_csv(out_dir / "cbcdh_comparisons.csv", [{k: v for k, v in c.items() if k != "per_task"} for c in comparisons])
    (out_dir / "cbcdh_summary.json").write_text(json.dumps(dict(study=study, experiment=EXPERIMENT, status=STATUS,
        n_rows=len(rows), missing=missing, selections=picks, means=means, comparisons=comparisons), indent=1,
        default=float))
    f = lambda x, d=6: "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, f".{d}f")  # noqa: E731
    lines = [f"# {study} / {EXPERIMENT}: case-based CDH (two-tier NN-kNN) on the recorded all-case retrieval", "",
             f"Status: {STATUS} (configs/t1/handoff_20261126/p7-cb-cdh/DECLARATION.md). Errors: classification "
             "error, regression RMSE in train-standardised units; test scored once per (task, seed, arm). W/T/L over "
             "tasks on the 3-seed mean (classification ties exact on integer wrong counts, regression |d| <= 1e-9, as "
             "tools/t1_paper_main_table.py); GMR = geometric mean over tasks of the error ratio (0.5/n offset for "
             "classification); two-sided Wilcoxon over per-task mean log ratios, Holm within the four cbcdh_cal "
             "comparisons of each (arm, scope); scopes overlap and are not jointly corrected.", "",
             "Rows: `retrieval` = all-case retrieval only (`p0_all`); `cbcdh_cal` = Heuzi's calibrated policy on the K=10 "
             "recorded anchors (grid and alpha chosen on validation); `cbcdh_full` = alpha 1; `pair_rf` = the recorded "
             "pair-RF selection (handoff_pairrf_r760); `F_post` = F with its own NN-CDH (diabets: the frozen-core reuse "
             "arm); `direct_et` = the recorded direct ExtraTrees control; `cbcdh_all_anchors*` = every training case "
             "adapted (small tasks only; diagnostic).", "",
             f"Rows: {len(rows)}; missing units: {len(missing)}; calibrated picks: alpha {picks['alpha']}, mode "
             f"{picks['mode']}; max test empty-anchor share {picks['empty_anchor_share_test_max']}", ""]
    for arm in arms:
        lines += [f"## arm {arm}", "", "| scope | method | tasks | rows | mean error | mean task loss |",
                  "|---|---|---:|---:|---:|---:|"]
        lines += [f"| {m['scope']} | {m['method']} | {m['n_tasks']} | {m['n_rows']} | {f(m['mean_test_error'])} | "
                  f"{f(m['mean_test_task_loss'])} |" for m in means if m["arm"] == arm]
        lines += ["", "| scope | A | vs | tasks | W/T/L | GMR | p | p Holm | family |",
                  "|---|---|---|---:|---|---:|---:|---:|---|"]
        lines += [f"| {c['scope']} | {c['A']} | {c['B']} | {c['tasks']} | {c['wtl']} | {f(c['gmr'], 4)} | "
                  f"{f(c['p'], 4)} | {f(c['p_holm'], 4)} | {c['family']} |" for c in comparisons if c["arm"] == arm]
        lines.append("")
    (out_dir / "cbcdh_summary.md").write_text("\n".join(lines) + "\n")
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
    parser.add_argument("--pairrf-study", default=PAIRRF_STUDY, help="study of the recorded pair-RF units")
    parser.add_argument("--pairrf-runs", default=None, help="run root holding --pairrf-study (default: output root)")
    parser.add_argument("--source-runs", default=None, help="run root holding the source study (default: output root)")
    parser.add_argument("--out", default=None, help="summary directory (default: results/t1/<study>)")
    args = parser.parse_args(argv)
    records.check_study(args.study)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "summarize":
        return summarize(args.study, args.tasks, args.seeds, args.arms, args.out, pairrf_study=args.pairrf_study,
                         pairrf_root=args.pairrf_runs)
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
