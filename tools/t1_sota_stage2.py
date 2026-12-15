"""Stage 2 of the 2026-12-13 SOTA-gap plan (study sota_gap_20261213_r760): the first evaluation-seed run of the
shared-weight ensemble core ``nnknn_be`` (DECLARATION section 14).

Exploratory, our choice, not a PI decision. Driven through tools/t1_sota_gap.py (``configs``, ``run --arm be_eval``,
``jobs --arm be_eval``, ``timing --arm be_eval``, ``summarize --stage 2``); this module holds the logic.

Arm ``be_eval``: all 29 T1 tasks, evaluation seeds 50, 51, 52, the same 32 ``nnknn_be`` configurations (same
configuration ids) as the Stage 1 arm ``be`` (``configs/t1/sota_gap_20261213/stage1/be.json``), each trained exactly as
a ``be`` screen unit: 300 epochs / patience 40, early stopping and the best-state restore on validation half A of its
own seed (``t1_sota_stage1.grid_data`` / ``fit_family``). Units ``runs/t1/<study>/<task>/nnknn_be/s2e/<cid>/s<seed>``
hold what a ``be`` screen unit holds (per-epoch history, validation prediction and target, scores on the validation
rows all / A / B, the weights) and, for this arm only, the test prediction, the test target and the test score. A
diverged configuration is recorded with inf scores, as in Stage 1.

Summary (``summarize --stage 2``, reads runs/ only, writes results/t1/<study>/stage2/): for each task and evaluation
seed the 32 configurations are ranked by the mean of their rank on that seed's validation half A and their rank on
that seed's validation half B (error, then loss, then declared order within each half; ties of the mean by the half-B
error, then declared order). Half A is also the half every unit early-stopped on. No test row and no other seed is
read to rank. ``be_eval_top5`` averages the test predictions of the best five (regression the mean value,
classification the mean class probability, then argmax); ``be_eval_pick1`` is the best single configuration (a
reference). A kept member without a finite test prediction makes the cell inf (sections 11 and 12); no member is
dropped or replaced. The two lines are compared on the test rows with every recorded evaluation-seed baseline that can
be read (``BASELINES``); every baseline's split digest and test size must equal the ``be_eval`` units' (ValueError
otherwise); a baseline that cannot be read is an absent row.

Round 5 (DECLARATION section 15): the native baselines under be_eval's treatment. Arms ``mnca_eval`` (ModernNCA-q),
``tabm_eval`` (TabM, native inputs) and ``catboost_eval`` (CatBoost, native inputs), CPU arms: every point of the
method's own 32-point grid of native_baselines_20261208 (``grids.<family>`` of its yamls, unchanged, same
configuration ids), on all 29 tasks minus the tasks the native study declares not applicable (``NOT_APPLICABLE``:
ModernNCA-q on tabarena_363702), evaluation seeds 50-52. Each unit is fitted as that study fits a trial
(``model/t1/native_baselines.fit`` with the study's evaluation budget 300 / 40, one torch thread, the raw view without
test rows for CatBoost and TabM, the numeric-column count for ModernNCA-q), except that its validation rows are half A
of the unit's own seed (early stopping and the best-state restore), as ``mnca_s1`` does in Stage 1. The unit records
what a be_eval unit records, so the summary ranks and averages it with the same code (``select_cells`` for any arm):
``<arm>_top5`` and ``<arm>_pick1``, compared with be_eval's lines, with the recorded native winner of the same method
and with TabPFN v2. An arm without any unit gives absent rows.

Round 7 (DECLARATION section 17): the 3000-row training cap off. Arms ``be_eval_full``, ``mnca_eval_full``,
``tabm_eval_full``, ``catboost_eval_full`` (the parent with make_splits' max_train removed, nothing else changed;
units under stage ``s2f``) and ``tabpfn8_full`` (TabPFN v2, 8 estimators, at most 10,000 training rows), on the 5 tasks
where the cap binds; the summary adds reference rows (no decision rule).
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_sota_stage1 as s1

DECLARATION_R4 = "configs/t1/sota_gap_20261213/DECLARATION.md#14"
PROTOCOL_STAGE2 = dict(version=1, declaration=DECLARATION_R4, status="exploratory_our_choice_not_a_PI_decision")
STAGE2_DIR = "stage2"
TOP = 5                      # members of be_eval_top5 (the section 12 choice selAB_top5)
RANK_ROWS = ("A", "B")       # the scoring seed's own validation halves; A is also the early-stopping half
RULE_R4 = (0.98, 1.02)       # orientation only: be_eval_top5 vs a baseline GMR <= 0.98 ahead, >= 1.02 behind
NATIVE_STUDY = "native_baselines_20261208"
AC_STUDY = "allcase_fix_20261206_r760"
INS_STUDY = "insert_clean_20261207_r760"
PAIRRF_STUDY = "handoff_pairrf_r760"
BE_SCREEN_HOURS = 2.0        # the be screen (16 tasks x 2 seeds x 32 configurations) took about 2 GPU-hours on r760

ARMS = {
    "be_eval": dict(family="nnknn_be", stage="s2e", kind="eval", source_arm="be", device="cuda", round=4,
                    plan="round 4: first evaluation-seed run of be (DECLARATION section 14)",
                    role="the 32 be configurations (same ids) trained as be screen units on the evaluation seeds "
                         "50-52 of all 29 tasks, with test predictions recorded"),
}
LINES = ("be_eval_top5", "be_eval_pick1")

# ---- round 5 (DECLARATION section 15): the native baselines under be_eval's treatment. Round 4 is unchanged.
DECLARATION_R5 = "configs/t1/sota_gap_20261213/DECLARATION.md#15"
PROTOCOL_STAGE2_R5 = dict(version=1, declaration=DECLARATION_R5, status="exploratory_our_choice_not_a_PI_decision")
NATIVE_PACK = "configs/t1/native_baselines_20261208"   # grids.<family>: the same in its 4 yamls
NATIVE_EPOCHS, NATIVE_PATIENCE = 300, 40   # the native study's refit / evaluation budget (refit_epochs, refit_patience)
NATIVE_THREADS = 1                         # its torch_threads (CatBoost: thread_count 1 in model/t1/native_baselines)
NATIVE_TRIALS_PER_JOB = 73                 # one native (task, family) job: 32 x 2 screens + 3 x 2 refits + 3 evaluations
NATIVE_UNIT_EPOCHS = 110                   # mean epochs of a 300 / 40 unit (the Stage 1 mnca_s1 estimate's figure)
CHUNK_SECONDS_R5 = 3 * 3600                # CPU job lines of round 5 hold at most about 3 estimated hours
ARMS.update({
    "mnca_eval": dict(family="modernnca_q", stage="s2e", kind="native_eval", baseline="modernnca_q", device="cpu",
                      round=5, plan="round 5: the native baselines under be_eval's treatment (DECLARATION section 15)",
                      role="ModernNCA-q's 32-point native grid on the evaluation seeds 50-52, early stopping on "
                           "validation half A, ranked and averaged as be_eval"),
    "tabm_eval": dict(family="tabm_native", stage="s2e", kind="native_eval", baseline="tabm_native", device="cpu",
                      round=5, plan="round 5: the native baselines under be_eval's treatment (DECLARATION section 15)",
                      role="TabM's (native inputs) 32-point native grid on the evaluation seeds 50-52, early stopping "
                           "on validation half A, ranked and averaged as be_eval"),
    "catboost_eval": dict(family="catboost_native", stage="s2e", kind="native_eval", baseline="catboost_native",
                          device="cpu", round=5,
                          plan="round 5: the native baselines under be_eval's treatment (DECLARATION section 15)",
                          role="CatBoost's (native inputs) 32-point native grid on the evaluation seeds 50-52, early "
                               "stopping on validation half A, ranked and averaged as be_eval"),
})
ROUND4_ARMS = ("be_eval",)
ROUND5_ARMS = ("mnca_eval", "tabm_eval", "catboost_eval")
# tasks a method cannot run, as its native study declares (t1_native_baselines.NOT_APPLICABLE): absent rows
NOT_APPLICABLE = {"mnca_eval": ("classification__tabarena_363702",)}
BASELINES = {
    "tabpfn8": dict(
        label="TabPFN v2 (S0-7)", study="this study, probe s0_7 (unit pfn8)",
        selection="none: TabPFN v2 with 8 estimators on the raw columns, fitted on the seed's training rows; no "
                  "hyper-parameter or row choice",
        model="one pretrained model; its 8 estimators are an internal ensemble over preprocessing variants"),
    "catboost_native": dict(
        label="CatBoost (native)", study=f"{NATIVE_STUDY} (evaluation stage)",
        selection="32-point grid screened on development seeds 20, 21, 3 finalists refitted, winner by the refit "
                  "ranking (t1_grid_search.rank_candidates) over the development seeds; refitted per evaluation "
                  "seed with early stopping on that seed's validation rows",
        model="single model (one boosted tree ensemble)"),
    "tabm_native": dict(
        label="TabM (native)", study=f"{NATIVE_STUDY} (evaluation stage)",
        selection="as CatBoost (native): grid chosen on development seeds 20, 21, early stopping on the evaluation "
                  "seed's validation rows",
        model="single model with k shared-weight ensemble heads (k from its grid): an internal ensemble like be"),
    "modernnca_q": dict(
        label="ModernNCA (quantile)", study=f"{NATIVE_STUDY} (evaluation stage)",
        selection="as CatBoost (native); not applicable to tabarena_363702 (no numeric column), absent there",
        model="single model"),
    "ac": dict(
        label="ac core, retrieval only", study=f"{AC_STUDY} (nnknn_ac evaluation trial)",
        selection="fixed per-task configuration: the all-case grid winner of review_gridallcase_r760, chosen on the "
                  "validation rows of development seeds 20, 21 (configs/t1/allcase_fix_20261206/DECLARATION.md); "
                  "early stopping on the evaluation seed's validation rows",
        model="single model (reference)"),
    "ac_rf": dict(
        label="ac core + pair RF", study=f"{INS_STUDY} (insclean_v1, arm full, unit full_eval)",
        selection="the ac core above plus Heuzi's local pair random forest (K = 10); leaf {5, 20} x mode {res, ren} "
                  "chosen on the evaluation seed's validation rows; the evaluation-seed counterpart of rf4 (rf4 "
                  "chose the same 4 options cross-seed on half B of the development seeds)",
        model="single core plus one forest"),
    "pairrf_F": dict(
        label="F + pair RF", study=f"{PAIRRF_STUDY} (pairrf_v1, F_eval; diabets core_eval)",
        selection="the recorded F retrieval of handoff_allcaseF_r760 (tuned__F; how its configuration was tuned: "
                  "not determined here) plus the pair random forest, leaf x mode chosen on the evaluation seed's "
                  "validation rows",
        model="single core plus one forest"),
}


def tsg():
    from tools import t1_sota_gap as m
    return m


def arm_tasks(arm: str) -> tuple:
    """All 29 T1 tasks, minus the tasks the arm's method cannot run (``NOT_APPLICABLE``). A round-7 arm: the tasks
    on which the 3000-row cap binds (``binding_tasks``), minus its parent's not-applicable tasks."""
    if is_full(arm):
        skip = NOT_APPLICABLE.get(ARMS[arm]["parent"], ())
        return tuple(t for t in binding_tasks() if t not in skip)
    skip = NOT_APPLICABLE.get(arm, ())
    return tuple(t for t in tsg().stems() if t not in skip)


def is_native(arm: str) -> bool:
    return ARMS[arm]["kind"] == "native_eval"


def lines_of(arm: str) -> tuple[str, str]:
    """(top-5 line, pick-1 line) of an arm."""
    return f"{arm}_top5", f"{arm}_pick1"


def held_out_tasks(tasks) -> list:
    """The tasks never used by the be development screen (not in FOCUS_GUARD)."""
    return [t for t in tasks if t not in sg.FOCUS_GUARD]


def declared(arm: str) -> tuple:
    """((cid, params), ...): be_eval the source arm's declared list (stage1/be.json), the same configuration ids; a
    round-5 arm its native grid as written in stage2/<arm>.json (``native_entries`` when the file is absent); a
    round-7 arm its parent's list (tabpfn8_full: none)."""
    if is_full(arm):
        return () if ARMS[arm]["kind"] == "pfn_full" else declared(ARMS[arm]["parent"])
    if is_native(arm):
        return native_declared(arm)
    return s1.declared(ARMS[arm]["source_arm"])


@functools.cache
def native_grid(family: str) -> dict:
    """``grids.<family>`` of native_baselines_20261208 (AssertionError unless its 4 yamls agree)."""
    import yaml
    paths = sorted((tsg().REPO / NATIVE_PACK).glob("*.yaml"))
    grids = [yaml.safe_load(p.read_text())["grids"][family] for p in paths]
    if not grids or any(g != grids[0] for g in grids):
        raise AssertionError(f"the {family} grids of {NATIVE_PACK} differ")
    return grids[0]


def native_entries(arm: str) -> list[dict]:
    """The native study's own candidate list: ``t1_grid_search.expand_grid`` of the grid, ids ``config_id(params)``
    (the candidate directory names of native_baselines_20261208), in its order (the declared tie order here)."""
    from model.common.artifacts import config_id
    from tools import t1_grid_search as gs
    out = [dict(cid=config_id(p), params=p) for p in gs.expand_grid(native_grid(ARMS[arm]["family"]))]
    if len(out) != s1.N_EQUAL or len({e["cid"] for e in out}) != len(out):
        raise AssertionError(f"{arm}: the native grid has {len(out)} points or duplicate ids")
    return out


@functools.cache
def native_declared(arm: str) -> tuple:
    path = tsg().PACK / STAGE2_DIR / f"{arm}.json"
    entries = json.loads(path.read_text())["configs"] if path.is_file() else records.jsonable(native_entries(arm))
    return tuple((e["cid"], e["params"]) for e in entries)


# ============================================================================ configuration file


def arm_document(arm: str) -> dict:
    a = ARMS[arm]
    src = a["source_arm"]
    tasks = list(arm_tasks(arm))
    return dict(study=sg.STUDY, status=sg.STATUS, arm=arm, round=4, declaration=DECLARATION_R4, family=a["family"],
                stage=a["stage"], plan_item=a["plan"], role=a["role"], source_arm=src,
                source_file=f"configs/t1/sota_gap_20261213/{s1.STAGE1_DIR}/{src}.json",
                epochs=s1.EPOCHS, patience=s1.PATIENCE, eval_seeds=list(sg.EVAL_SEEDS), tasks=tasks,
                development_tasks=list(sg.FOCUS_GUARD), tasks_not_used_in_development=held_out_tasks(tasks),
                early_stop_rows=f"validation half {s1.EARLY_STOP_ROWS} of the unit's own seed",
                records="as a be screen unit, plus test_prediction, test_target and the test score",
                selection=dict(rule="selAB, evaluation-time form",
                               rank="mean of the rank on the seed's validation half A and on its half B (error, "
                                    "loss, declared order within each half; ties by the half-B error, then declared "
                                    "order); half A is also the early-stopping half; no test row and no other seed "
                                    "is read",
                               top=TOP, lines={"be_eval_top5": "mean test prediction of the best 5 (regression mean "
                                                               "value, classification mean class probability, "
                                                               "argmax)",
                                               "be_eval_pick1": "the best single configuration (reference)"},
                               diverged="a kept member without a finite test prediction makes the cell inf"),
                baselines={k: dict(v) for k, v in BASELINES.items()},
                rule=dict(ahead=RULE_R4[0], behind=RULE_R4[1], note="orientation only; no claim of a win"),
                configs=records.jsonable(s1.arm_entries(src)))


def native_document(arm: str) -> dict:
    """stage2/<arm>.json of a round-5 arm (DECLARATION section 15)."""
    a = ARMS[arm]
    tasks = list(arm_tasks(arm))
    top, pick = lines_of(arm)
    return dict(study=sg.STUDY, status=sg.STATUS, arm=arm, round=5, declaration=DECLARATION_R5, family=a["family"],
                stage=a["stage"], device=a["device"], plan_item=a["plan"], role=a["role"],
                grid_source=f"{NATIVE_PACK}/*.yaml grids.{a['family']} (the same in its 4 yamls), unchanged",
                grid=native_grid(a["family"]), native_study=NATIVE_STUDY,
                training=dict(fit="model/t1/native_baselines.fit, as tools/t1_native_baselines.fit_trial fits a trial",
                              epochs=NATIVE_EPOCHS, patience=NATIVE_PATIENCE, torch_threads=NATIVE_THREADS,
                              inputs="the raw view without its test rows (CatBoost, TabM) or the numeric-column count "
                                     "(ModernNCA-q), as the native study",
                              early_stop_rows=f"validation half {s1.EARLY_STOP_ROWS} of the unit's own seed (the "
                                              "native study: all validation rows of the seed)"),
                eval_seeds=list(sg.EVAL_SEEDS), tasks=tasks, not_applicable=list(NOT_APPLICABLE.get(arm, ())),
                development_tasks=list(sg.FOCUS_GUARD), tasks_not_used_in_development=held_out_tasks(tasks),
                records="as a be_eval unit (validation prediction and target, scores on all / A / B, test prediction, "
                        "test target and test score, the fitted model)",
                selection=dict(rule="be_eval's (section 14), the same code",
                               lines={top: "mean test prediction of the best 5", pick: "the best single configuration"},
                               top=TOP),
                comparisons=[f"be_eval_top5 vs {top} (orientation rule {RULE_R4[0]} / {RULE_R4[1]})",
                             f"be_eval_pick1 vs {pick}", f"{top} vs {a['baseline']} (recorded native winner)",
                             f"{top} vs tabpfn8"],
                configs=records.jsonable(native_entries(arm)))


def config_files(rounds=(4,)) -> dict:
    """{path: text} of the stage2/ files of ``rounds`` (round 4 alone by default: its file set is pinned by the round-4
    tests; ``write_or_check`` covers every round)."""
    d = tsg().PACK / STAGE2_DIR
    def doc(arm):
        return full_document(arm) if is_full(arm) else native_document(arm) if is_native(arm) else arm_document(arm)
    return {d / f"{arm}.json": json.dumps(doc(arm), indent=1, default=float) + "\n"
            for arm, a in ARMS.items() if a["round"] in rounds}


def write_or_check(check: bool, arms=None) -> int:
    files = config_files(rounds=(4, 5, 7))
    if arms:
        files = {p: t for p, t in files.items() if p.stem in arms}
    bad = []
    for path, text in files.items():
        if check:
            if not path.is_file() or path.read_text() != text:
                bad.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path}", file=sys.stderr)
    for p in bad:
        print(f"{p} differs from the generated configurations", file=sys.stderr)
    return 1 if bad else 0


# ============================================================================ units


def unit_key(study, arm, stem, cid, seed):
    a = ARMS[arm]
    return records.key(study, stem, a["family"], a["stage"], cid, f"s{int(seed)}")


def split_sha_trvt(split_indices) -> str:
    """The split digest of the pair-RF units (tools/t1_allcase_pair_rf.split_sha256: train / validation / test only)."""
    payload = {k: list(map(int, split_indices[k])) for k in ("train", "validation", "test")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def unit_config(arm, stem, cid, params, seed, data) -> dict:
    a = ARMS[arm]
    return dict(kind="t1_sota_stage2_eval", protocol=PROTOCOL_STAGE2, family=a["family"], stage=a["stage"],
                source_arm=a["source_arm"], task=stem, candidate_id=cid, parameters=records.jsonable(params),
                seed=int(seed), epochs=s1.EPOCHS, patience=s1.PATIENCE, early_stop_rows=s1.EARLY_STOP_ROWS,
                data=tsg().task_info(stem)["data"], split_sha256=tsg().split_sha(data), test_prediction=True)


def inf_score(n) -> dict:
    return dict(err=math.inf, wrong=None, loss=math.inf, n=int(n))


def run_unit(study, arm, stem, cid, params, seed, device="cuda", root=None, data=None):
    """One (configuration, evaluation seed): trained exactly as a be screen unit (validation half A for early stopping
    and the best-state restore), the validation prediction scored on all / A / B, and the test prediction recorded
    and scored. A diverged fit is recorded with inf scores. A complete unit with the same config is read back."""
    a = ARMS[arm]
    src, family = a["source_arm"], a["family"]
    data = data if data is not None else arm_data(arm, stem, seed)
    config = unit_config(arm, stem, cid, params, seed, data)
    extra = full_config(arm, stem, seed, data, config)   # round 7 only: cap off, checked against the capped split

    def compute(run):
        from model.t1.nnknn_wide import NonFiniteLoss
        d = s1.grid_data(src, data, seed, params)
        rows = tsg().row_sets(data, seed)
        started = time.perf_counter()
        diverged, model, info = None, None, {}
        try:
            model, info = s1.fit_family(family, params, d, int(seed), s1.EPOCHS, s1.PATIENCE, device,
                                        log_step=lambda ep, v: run.log_step(ep, s1.numeric_values(v)))
        except NonFiniteLoss as exc:
            diverged = str(exc)
        fit_s = time.perf_counter() - started
        pt = None
        if model is not None:
            pred = np.asarray(s1.screen_prediction(model, family, data.X_val, data.task_type), dtype=np.float64)
            pt = np.asarray(s1.screen_prediction(model, family, data.X_test, data.task_type), dtype=np.float64)
            if not np.isfinite(pred).all():
                diverged = "non-finite validation prediction"
            run.log_array("validation_prediction", pred)
            run.log_array("test_prediction", pt)
            if hasattr(model, "cpu"):
                model = model.cpu()
            run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
        if diverged:
            rows = {k: (np.arange(len(data.y_val)) if v is None else v) for k, v in rows.items()}
            scores = s1.diverged_scores(rows)
        else:
            scores = s1.finite_scores(tsg().scores_of(pred, data.y_val, data.task_type, rows))
        if diverged or pt is None or not np.isfinite(pt).all():
            scores["test"] = inf_score(len(data.y_test))
        else:
            scores["test"] = sg.score_rows(pt, data.y_test, data.task_type)
        run.log_array("validation_target", data.y_val.numpy())
        run.log_array("test_target", data.y_test.numpy())
        row = dict(arm=arm, family=family, task=stem, seed=int(seed), candidate_id=cid, n_train=int(len(data.y_train)),
                   n_val=int(len(data.y_val)), n_test=int(len(data.y_test)), best_epoch=info.get("best_epoch"),
                   epochs_run=info.get("epochs_run"), fit_seconds=fit_s, device=str(info.get("device", "cpu")),
                   val_error=scores["all"]["err"], val_loss=scores["all"]["loss"], test_error=scores["test"]["err"],
                   early_stop_rows=s1.EARLY_STOP_ROWS, diverged=diverged, split_sha256=config["split_sha256"],
                   split_sha256_trvt=split_sha_trvt(data.meta["split_indices"]), **extra)
        run.log_record("row", records.jsonable(row))
        run.log_record("scores", records.jsonable(scores))
        run.log_final(records.numeric(dict(val_error=row["val_error"], val_loss=row["val_loss"],
                                           test_error=row["test_error"], fit_seconds=fit_s,
                                           best_epoch=row["best_epoch"], epochs_run=row["epochs_run"])))
    return tsg().ensure(unit_key(study, arm, stem, cid, seed), config, compute, root)


# ---- round 5: the native families


def native_unit_config(arm, stem, cid, params, seed, data) -> dict:
    from model.t1 import native_baselines as nb
    a = ARMS[arm]
    return dict(kind="t1_sota_stage2_eval", protocol=PROTOCOL_STAGE2_R5, arm=arm, family=a["family"], stage=a["stage"],
                source=f"{NATIVE_STUDY} grids.{a['family']}", task=stem, candidate_id=cid,
                parameters=records.jsonable(params), seed=int(seed), epochs=NATIVE_EPOCHS, patience=NATIVE_PATIENCE,
                torch_threads=NATIVE_THREADS, native_recipe=nb.RECIPE, early_stop_rows=s1.EARLY_STOP_ROWS,
                data=tsg().task_info(stem)["data"], split_sha256=tsg().split_sha(data), test_prediction=True)


def native_raw(arm, data, seed):
    """The raw view of the split (``native_baselines.raw_view``) for CatBoost and TabM; None for ModernNCA-q (the
    native study loads none for it)."""
    from model.t1 import native_baselines as nb
    return None if ARMS[arm]["family"] == "modernnca_q" else nb.raw_view(data, int(seed))


def native_fit_data(arm, data, seed, raw) -> dict:
    """What ``tools/t1_native_baselines.fit_trial`` passes to ``native_baselines.fit``, with the validation rows
    replaced by half ``s1.EARLY_STOP_ROWS`` of the seed's validation rows (tensors and raw rows alike). No test row
    is passed (the raw view's test part is None, as in the native study)."""
    family = ARMS[arm]["family"]
    rows = np.asarray(tsg().row_sets(data, seed)[s1.EARLY_STOP_ROWS], dtype=np.int64)
    idx = torch.as_tensor(rows)
    d = dict(X_train=data.X_train, y_train=data.y_train, X_val=data.X_val[idx], y_val=data.y_val[idx],
             task=data.task_type, classes=data.num_classes)
    if family == "modernnca_q":
        d["numeric_columns"] = s1.numeric_columns(data, seed)
    else:
        d["raw"] = dataclasses.replace(raw, val=raw.val.iloc[rows].reset_index(drop=True), test=None)
    return d


def is_native_divergence(family, exc: Exception) -> bool:
    """The native fits' own non-finite stops, recorded like a diverged configuration (the native study drops such a
    candidate from its ranking; here it gets inf scores, which ``eval_ranking`` leaves out the same way)."""
    if family == "modernnca_q":
        return s1.is_mnca_divergence(exc)
    return family == "tabm_native" and "Nonfinite neural baseline loss" in str(exc)


def native_history(model, info) -> list[dict]:
    """Per-epoch (TabM, ModernNCA-q: ``info['history']``) or per-iteration (CatBoost: its evaluation record on the
    learn and half-A rows) training numbers."""
    if info.get("history"):
        return list(info["history"])
    if hasattr(model, "model") and hasattr(model.model, "get_evals_result"):
        ev = model.model.get_evals_result()
        series = {f"{part}_{metric}": vals for part, by in ev.items() for metric, vals in by.items()}
        n = max((len(v) for v in series.values()), default=0)
        return [dict(epoch=i + 1, **{k: float(v[i]) for k, v in series.items() if i < len(v)}) for i in range(n)]
    return []


def run_native_unit(study, arm, stem, cid, params, seed, root=None, data=None, raw=None):
    """One (configuration, evaluation seed) of a round-5 arm: fitted as the native study fits a trial, with
    validation half A of the seed for early stopping; the validation prediction scored on all / A / B, the test
    prediction recorded and scored. A diverged fit is recorded with inf scores. A complete unit with the same config is
    read back, never refitted."""
    from model.t1 import native_baselines as nb
    from tools import t1_grid_search as gs
    family = ARMS[arm]["family"]
    data = data if data is not None else arm_data(arm, stem, seed)
    raw = raw if raw is not None or family == "modernnca_q" else native_raw(arm, data, seed)
    config = native_unit_config(arm, stem, cid, params, seed, data)
    extra = full_config(arm, stem, seed, data, config)   # round 7 only

    def compute(run):
        d = native_fit_data(arm, data, seed, raw)
        rows = tsg().row_sets(data, seed)
        started = time.perf_counter()
        diverged, model, info = None, None, {}
        try:
            model, info = nb.fit(family, params, d, int(seed), NATIVE_EPOCHS, NATIVE_PATIENCE, gs.numeric_metrics)
        except ValueError as exc:
            if not is_native_divergence(family, exc):
                raise
            diverged = str(exc)
        fit_s = time.perf_counter() - started
        pt = None
        if model is not None:
            for rec in native_history(model, info):
                run.log_step(rec["epoch"], s1.numeric_values({k: v for k, v in rec.items() if k != "epoch"}))
            pred = np.asarray(nb.predict(model, data.X_val, None if raw is None else raw.val), dtype=np.float64)
            pt = np.asarray(nb.predict(model, data.X_test, None if raw is None else raw.test), dtype=np.float64)
            if not np.isfinite(pred).all():
                diverged = "non-finite validation prediction"
            run.log_array("validation_prediction", pred)
            run.log_array("test_prediction", pt)
            run.save_state("model", {"format": "joblib", "bytes": nb.to_bytes(model)})   # as the native study
        if diverged:
            rows = {k: (np.arange(len(data.y_val)) if v is None else v) for k, v in rows.items()}
            scores = s1.diverged_scores(rows)
        else:
            scores = s1.finite_scores(tsg().scores_of(pred, data.y_val, data.task_type, rows))
        if diverged or pt is None or not np.isfinite(pt).all():
            scores["test"] = inf_score(len(data.y_test))
        else:
            scores["test"] = sg.score_rows(pt, data.y_test, data.task_type)
        run.log_array("validation_target", data.y_val.numpy())
        run.log_array("test_target", data.y_test.numpy())
        row = dict(arm=arm, family=family, task=stem, seed=int(seed), candidate_id=cid, n_train=int(len(data.y_train)),
                   n_val=int(len(data.y_val)), n_test=int(len(data.y_test)), best_epoch=info.get("best_epoch"),
                   epochs_run=info.get("epochs_run"), fit_seconds=fit_s, device="cpu",
                   val_error=scores["all"]["err"], val_loss=scores["all"]["loss"], test_error=scores["test"]["err"],
                   early_stop_rows=s1.EARLY_STOP_ROWS, diverged=diverged, split_sha256=config["split_sha256"],
                   split_sha256_trvt=split_sha_trvt(data.meta["split_indices"]),
                   native_inputs=nb.describe(model) if model is not None else None, **extra)
        run.log_record("row", records.jsonable(row))
        run.log_record("scores", records.jsonable(scores))
        run.log_final(records.numeric(dict(val_error=row["val_error"], val_loss=row["val_loss"],
                                           test_error=row["test_error"], fit_seconds=fit_s,
                                           best_epoch=row["best_epoch"], epochs_run=row["epochs_run"])))
    return tsg().ensure(unit_key(study, arm, stem, cid, seed), config, compute, root)


def cmd_run_native(a, tasks, seeds) -> int:
    m = tsg()
    arm = a.arm
    bad = [t for t in tasks if t in NOT_APPLICABLE.get(arm, ())]
    if bad:
        raise SystemExit(f"{arm}: not applicable to {bad} (declared by {NATIVE_STUDY})")
    entries = declared(arm)
    family, stage = ARMS[arm]["family"], ARMS[arm]["stage"]
    picks = list(s1.parse_range(a.configs, len(entries)))
    records.check_unit_paths(a.study, [(t, family, stage, entries[i][0], f"s{s}") for t in tasks for i in picks
                                       for s in seeds], a.root)
    failed = []
    for stem in tasks:
        for s in seeds:
            data = arm_data(arm, stem, s)
            try:
                raw = native_raw(arm, data, s)
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                failed.append(f"{stem} s{s} raw view: {type(exc).__name__}: {exc}")
                continue
            for i in picks:
                cid, params = entries[i]
                try:
                    run_native_unit(a.study, arm, stem, cid, params, s, a.root, data, raw)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    failed.append(f"{stem} s{s} {cid}: {type(exc).__name__}: {exc}")
    for f in failed:
        print(f"[failed] {f}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def cmd_run(a) -> int:
    m = tsg()
    arm = a.arm
    tasks = list(dict.fromkeys(m.resolve_task(t) for t in a.tasks)) if a.tasks else list(arm_tasks(arm))
    seeds = [int(s) for s in a.seeds] if a.seeds else list(sg.EVAL_SEEDS)
    bad = [s for s in seeds if s not in sg.EVAL_SEEDS]
    if bad:
        raise SystemExit(f"{arm} runs on the evaluation seeds {sg.EVAL_SEEDS} only (declared); got {bad}")
    if a.finalist is not None:
        raise SystemExit("--finalist belongs to the Stage 1 rf arms")
    s1.check_tasks(tasks)
    records.check_study(a.study, a.root)
    if is_full(arm):
        check_full_tasks(arm, tasks)
        if ARMS[arm]["kind"] == "pfn_full":
            return cmd_run_pfn_full(a, tasks, seeds)
    if is_native(arm):
        torch.set_num_threads(NATIVE_THREADS)   # the native study's torch_threads, whatever --threads says
        return cmd_run_native(a, tasks, seeds)
    torch.set_num_threads(a.threads)
    entries = declared(arm)
    family, stage = ARMS[arm]["family"], ARMS[arm]["stage"]
    picks = list(s1.parse_range(a.configs, len(entries)))
    records.check_unit_paths(a.study, [(t, family, stage, entries[i][0], f"s{s}") for t in tasks for i in picks
                                       for s in seeds], a.root)
    from model.t1 import nnknn_wide as nw
    device = str(nw.resolve_device(a.device))   # cuda without a visible GPU stops here, before any unit
    failed = []
    for stem in tasks:
        for s in seeds:
            data = arm_data(arm, stem, s)
            for i in picks:
                cid, params = entries[i]
                try:
                    run_unit(a.study, arm, stem, cid, params, s, device, a.root, data)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    failed.append(f"{stem} s{s} {cid}: {type(exc).__name__}: {exc}")
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
    for f in failed:
        print(f"[failed] {f}", file=sys.stderr, flush=True)
    return 1 if failed else 0


# ============================================================================ timing, jobs


def cmd_timing(a) -> int:
    """The be timing path: ``t1_sota_stage1.run_timing`` of the source arm (a recorded be timing unit with the same
    config is read back, nothing is retrained); the per-epoch cost of a be_eval unit is that of a be unit."""
    records.check_study(a.study, a.root)
    if is_full(a.arm):
        return cmd_timing_full(a)
    if is_native(a.arm):
        return cmd_timing_native(a)
    torch.set_num_threads(a.threads)
    src = ARMS[a.arm]["source_arm"]
    for r in s1.run_timing(a.study, src, a.device, a.epochs, a.root):
        gpu = f", peak GPU {r['peak_gpu_gb']:.2f} GB" if r.get("peak_gpu_gb") is not None else ""
        print(f"{a.arm} (timing of {src}) {r['candidate_id']} on {r['device']}: {r['seconds_per_epoch']:.2f} s/epoch "
              f"over {r['epochs_run']} epochs{gpu}, process peak RSS {r['peak_rss_gb']:.2f} GB", flush=True)
    return 0


def measured_factor() -> float:
    """``BE_SCREEN_HOURS`` over the Stage 1 formula estimate of the be screen (``t1_sota_stage1.config_seconds``,
    16 tasks x 2 seeds x 32 configurations): the formula's guess scaled to the measured screen."""
    est = sum(s1.config_seconds("be", t) for t in sg.FOCUS_GUARD) * len(sg.DEV_SEEDS) * s1.N_EQUAL
    return BE_SCREEN_HOURS * 3600 / est


def unit_seconds(arm, stem) -> float:
    if is_full(arm):
        return full_unit_seconds(arm, stem)
    if is_native(arm):
        return native_unit_seconds(arm, stem)
    return s1.config_seconds(ARMS[arm]["source_arm"], stem) * measured_factor()


def native_unit_seconds(arm, stem) -> float:
    """Estimated r760 seconds of one round-5 unit (one thread; an estimate, not measured here). ModernNCA-q: the
    Stage 1 mnca_s1 unit estimate (``t1_sota_stage1.config_seconds``: S0-2's per-epoch cost x 110 epochs x 1.2 + 10 s).
    TabM and CatBoost: from ``t1_native_baselines.job_estimate`` (its r760 seconds of one native (task, family) job,
    fitted on the accel probes of 2026-12-08 and scaled by ACCEL_TO_R760): TabM per epoch = job / EPOCHS_PER_JOB, a
    unit 110 epochs x 1.2 + 10 s; CatBoost per trial = job / 73 trials, a unit x 1.2 (patience 40 against the screens'
    15) + 5 s."""
    from tools import t1_native_baselines as nbt
    if is_full(arm):
        return full_unit_seconds(arm, stem)
    family = ARMS[arm]["family"]
    if family == "modernnca_q":
        return s1.config_seconds("mnca_s1", stem)
    job = nbt.job_estimate(stem, family)[0]
    if family == "tabm_native":
        return 1.2 * NATIVE_UNIT_EPOCHS * job / nbt.EPOCHS_PER_JOB + 10.0
    return 1.2 * job / NATIVE_TRIALS_PER_JOB + 5.0


def native_mem_gb(stem, arm=None) -> int:
    from tools import t1_native_baselines as nbt
    rss = tsg()._sizes(stem)[4]
    gb = max(2.0, 1.5 * rss, nbt.job_estimate(stem, "catboost_native")[1])
    if arm is not None and is_full(arm):   # round 7: the data part grows with the uncapped training rows
        gb += full_extra_gb(stem)
    return int(math.ceil(gb))


def native_job_lines(arm, study=sg.STUDY, tasks=None, timing=False) -> list[dict]:
    """Supervisor-queue CPU lines of a round-5 arm, in the format of the Stage 1 CPU arms: one line per task, seed and
    chunk of configurations (``--configs lo:hi``), each chunk at most about ``CHUNK_SECONDS_R5`` estimated."""
    m = tsg()
    py, cwd, logs = m.R760["python"], m.R760["cwd"], m.R760["logs"]
    if timing:
        n_t = len(native_timing_entries(arm))
        est = n_t * (native_unit_seconds(arm, s1.TIMING_TASK) if ARMS[arm]["family"] == "catboost_native"
                     else 60 * s1.TIMING_EPOCHS + 30)
        return [dict(name=f"s2_timing_{arm}_cpu", cwd=cwd,
                     argv=[py, "tools/t1_sota_gap.py", "timing", "--arm", arm, "--study", study, "--device", "cpu"],
                     log=f"{logs}/{study}/s2_timing_{arm}_cpu.log", est_seconds=int(est),
                     mem_gb=native_mem_gb(s1.TIMING_TASK))]
    tasks = list(tasks) if tasks else list(arm_tasks(arm))
    bad = [t for t in tasks if t in NOT_APPLICABLE.get(arm, ())]
    if bad:
        raise SystemExit(f"{arm}: not applicable to {bad} (declared by {NATIVE_STUDY})")
    n_cfg = len(declared(arm))
    out = []
    for stem in tasks:
        per = native_unit_seconds(arm, stem)
        size = max(1, min(n_cfg, int(CHUNK_SECONDS_R5 // max(per, 1.0))))
        for s in sg.EVAL_SEEDS:
            for lo in range(0, n_cfg, size):
                hi = min(n_cfg, lo + size)
                out.append(dict(name=f"s2_{arm}_{stem}_s{s}_c{lo}", cwd=cwd,
                                argv=[py, "tools/t1_sota_gap.py", "run", "--arm", arm, "--study", study, "--tasks",
                                      stem, "--seeds", str(s), "--configs", f"{lo}:{hi}"],
                                log=f"{logs}/{study}/s2_{arm}__{stem}__s{s}__c{lo}.log",
                                est_seconds=int(per * (hi - lo)), mem_gb=native_mem_gb(stem, arm)))
    out.sort(key=lambda j: (-j["est_seconds"], j["name"]))
    return out


def native_timing_entries(arm) -> list:
    """The configurations timed: the first, the middle and the last declared (for CatBoost the last is the grid's
    most expensive point, depth 8 and 600 iterations)."""
    e = list(declared(arm))
    return [e[i] for i in sorted({0, len(e) // 2, len(e) - 1})]


def native_timing_key(study, arm, cid, epochs):
    tag = "full" if ARMS[arm]["family"] == "catboost_native" else f"e{int(epochs)}"
    return records.key(study, "s2timing", s1.TIMING_TASK, arm, f"{cid}_cpu_{tag}", f"s{s1.TIMING_SEED}")


def run_native_timing(study, arm, epochs=s1.TIMING_EPOCHS, root=None, data=None) -> list[dict]:
    """Timing units of TabM / CatBoost (recorded; read back when present): the timing configurations on
    ``s1.TIMING_TASK``, development seed 20 (no evaluation seed, no test row), half A of its validation rows, one
    thread. TabM: ``epochs`` epochs without early stop (seconds per epoch); CatBoost: one whole fit at the arm's
    budget (its iterations, patience 40; seconds per fit). Each row carries ``unit_seconds``: the measured cost of one
    round-5 unit (TabM: seconds per epoch x 110 x 1.2 + 10 s, as the estimate)."""
    import resource
    from model.t1 import native_baselines as nb
    from tools import t1_grid_search as gs
    m = tsg()
    family = ARMS[arm]["family"]
    if family == "modernnca_q":
        raise ValueError("mnca_eval is timed by the mnca_s1 timing units (t1_sota_stage1.run_timing)")
    seed = s1.TIMING_SEED
    data = data if data is not None else m.load_data(s1.TIMING_TASK, seed)
    raw = native_raw(arm, data, seed)
    full = family == "catboost_native"
    rows = []
    for cid, params in native_timing_entries(arm):
        config = dict(kind="t1_sota_stage2_timing", protocol=PROTOCOL_STAGE2_R5, arm=arm, family=family,
                      task=s1.TIMING_TASK, candidate_id=cid, parameters=records.jsonable(params), seed=seed,
                      epochs=NATIVE_EPOCHS if full else int(epochs), patience=NATIVE_PATIENCE if full else int(epochs),
                      torch_threads=NATIVE_THREADS, device="cpu", data=m.task_info(s1.TIMING_TASK)["data"],
                      early_stop_rows=s1.EARLY_STOP_ROWS)

        def compute(run, cid=cid, params=params):
            d = native_fit_data(arm, data, seed, raw)
            t0 = time.perf_counter()
            model, info = nb.fit(family, params, d, seed, config["epochs"], config["patience"], gs.numeric_metrics)
            total = time.perf_counter() - t0
            hist = native_history(model, info)
            for rec in hist:
                run.log_step(rec["epoch"], s1.numeric_values({k: v for k, v in rec.items() if k != "epoch"}))
            ep_run = int(info.get("epochs_run") or len(hist) or 1)
            per = total / max(ep_run, 1)
            unit = total if full else 1.2 * NATIVE_UNIT_EPOCHS * per + 10.0
            row = dict(arm=arm, family=family, candidate_id=cid, device="cpu", n_train=int(len(data.y_train)),
                       epochs_run=ep_run, fit_seconds=total, seconds_per_epoch=per, unit_seconds=unit,
                       peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                       params=records.jsonable(params))
            run.save_state("model", {"format": "joblib", "bytes": nb.to_bytes(model)})
            run.log_record("row", records.jsonable(row))
            run.log_final(records.numeric({k: v for k, v in row.items() if k != "params"}))
        u = m.ensure(native_timing_key(study, arm, cid, epochs), config, compute, root)
        rows.append(records.unordered(u.record("row")))
    return rows


def cmd_timing_native(a) -> int:
    """timing --arm of a round-5 arm: mnca_eval reads (or runs) the mnca_s1 timing units, tabm_eval / catboost_eval
    their own; then the measured cost of one unit on the timing task against the formula's, and the arm's total
    scaled by that ratio."""
    torch.set_num_threads(NATIVE_THREADS)
    arm = a.arm
    if ARMS[arm]["family"] == "modernnca_q":
        rows = s1.run_timing(a.study, "mnca_s1", "cpu", a.epochs, a.root)
        for r in rows:
            r["unit_seconds"] = 1.2 * NATIVE_UNIT_EPOCHS * r["seconds_per_epoch"] + 10.0
    else:
        rows = run_native_timing(a.study, arm, a.epochs, a.root)
    for r in rows:
        print(f"{arm} {r['candidate_id']} on cpu: {r['seconds_per_epoch']:.3f} s per epoch (iteration) over "
              f"{r['epochs_run']}, {r['unit_seconds']:.1f} s per unit, process peak RSS {r['peak_rss_gb']:.2f} GB",
              flush=True)
    measured = float(np.mean([r["unit_seconds"] for r in rows]))
    formula = native_unit_seconds(arm, s1.TIMING_TASK)
    total = sum(native_unit_seconds(arm, t) for t in arm_tasks(arm)) * len(sg.EVAL_SEEDS) * len(declared(arm))
    print(f"{arm}: measured {measured:.1f} s per unit on {s1.TIMING_TASK} vs the formula's {formula:.1f} s (ratio "
          f"{measured / formula:.2f}); the arm's formula total {total / 3600:.1f} CPU-h, scaled "
          f"{total * measured / formula / 3600:.1f} CPU-h", flush=True)
    return 0


def job_lines(arm, study=sg.STUDY, tasks=None, timing=False) -> list[dict]:
    if is_full(arm) and tasks:
        check_full_tasks(arm, tasks)
    if is_full(arm) and ARMS[arm]["kind"] == "pfn_full":
        return pfn_full_job_lines(study, tasks, timing)
    if is_native(arm):
        return native_job_lines(arm, study, tasks, timing)
    m = tsg()
    py, cwd, logs = m.R760["python"], m.R760["cwd"], m.R760["logs"]
    tasks = list(tasks) if tasks else list(arm_tasks(arm))
    if timing:
        rss = m._sizes(s1.TIMING_TASK)[4]
        return [dict(name=f"s2_timing_{arm}_cuda", cwd=cwd,
                     argv=[py, "tools/t1_sota_gap.py", "timing", "--arm", arm, "--study", study, "--device", "cuda"],
                     log=f"{logs}/{study}/s2_timing_{arm}_cuda.log",
                     est_seconds=int(s1.TIMING_CONFIGS * (s1.TIMING_EPOCHS * 2 + 30)),
                     mem_gb=int(math.ceil(max(4.0, 2 * rss))))]
    seeds = sg.EVAL_SEEDS
    n_cfg = len(declared(arm))
    est = sum(unit_seconds(arm, t) for t in tasks) * len(seeds) * n_cfg
    mem = max(m._sizes(t)[4] + (full_extra_gb(t) if is_full(arm) else 0.0) for t in tasks) * 2 + 4
    tag = f"seq{len(tasks)}_{hashlib.sha256(' '.join(tasks).encode()).hexdigest()[:8]}"
    argv = [py, "tools/t1_sota_gap.py", "run", "--arm", arm, "--study", study, "--tasks", *tasks,
            "--seeds", *map(str, seeds), "--device", "cuda"]
    return [dict(name=f"s2_{arm}_{tag}", cwd=cwd, argv=argv, log=f"{logs}/{study}/s2_{arm}__{tag}.log",
                 est_seconds=int(est), mem_gb=int(math.ceil(mem)))]


def cmd_jobs(a) -> int:
    m = tsg()
    tasks = [m.resolve_task(t) for t in a.tasks] if a.tasks else None
    lines = job_lines(a.arm, a.study, tasks, a.timing)
    names = [j["name"] for j in lines]
    if len(names) != len(set(names)):
        raise AssertionError("duplicate job names")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(j) + "\n" for j in lines))
    hours = sum(j["est_seconds"] for j in lines) / 3600
    if ARMS[a.arm]["device"] == "cpu":
        print(f"{len(lines)} jobs, {hours:.1f} CPU-h estimated (not measured; one thread each, longest line "
              f"{max((j['est_seconds'] for j in lines), default=0) / 3600:.1f} h), peak "
              f"{max((j['mem_gb'] for j in lines), default=0)} GB per job -> {a.out}", file=sys.stderr)
        return 0
    kind = ("GPU-h" if a.timing or ARMS[a.arm]["kind"] == "pfn_full"
            else "GPU-h, one sequential job (scaled to the measured be screen)")
    print(f"{len(lines)} jobs, {hours:.1f} {kind} estimated (not measured), peak "
          f"{max((j['mem_gb'] for j in lines), default=0)} GB per job -> {a.out}", file=sys.stderr)
    return 0


# ============================================================================ summary: selection


def eval_ranking(sc: dict, options) -> list[int]:
    """Indices of ``options`` in the evaluation-time selAB order for ONE seed. ``sc``: {cid: {"A": score, "B":
    score}} of that seed's validation halves only (nothing else is passed in, so neither a test row nor another seed
    can be read). Rank on A and rank on B by (error, loss, declared order) among the configurations finite on both;
    order by the mean of the two ranks, ties by the half-B error, then declared order."""
    ok = [i for i in range(len(options)) if all(math.isfinite(sc[options[i]][r]["err"]) for r in RANK_ROWS)]
    ra = {i: r for r, i in enumerate(sorted(ok, key=lambda i: sg.selection_key(sc[options[i]]["A"], i)))}
    rb = {i: r for r, i in enumerate(sorted(ok, key=lambda i: sg.selection_key(sc[options[i]]["B"], i)))}
    return sorted(ok, key=lambda i: ((ra[i] + rb[i]) / 2, sc[options[i]]["B"]["err"], i))


def ensemble_score(preds: dict, members, y, task_type) -> dict:
    """Test score of the mean prediction of ``members`` (regression mean value, classification mean class
    probability then argmax via ``sg.score_rows``); inf when there is no member or a member has no finite
    prediction (the member is never dropped or replaced)."""
    if not members or any(preds.get(c) is None for c in members):
        return inf_score(len(y))
    return sg.score_rows(np.mean([preds[c] for c in members], axis=0), y, task_type)


def test_cell(score: dict, task_type: str) -> dict:
    """A cell for ``t1_pair_gate.compare`` (key ``test_error``: here a test-row error). An inf classification cell
    counts every row wrong for W/T/L (it is left out of the GMR by its inf error)."""
    wrong = score.get("wrong")
    if task_type == "classification" and wrong is None:
        wrong = int(score["n"])
    return dict(test_error=float(score["err"]), n=int(score["n"]), wrong=wrong)


def load_eval_seed(study, arm, stem, seed, root=None) -> tuple[dict | None, dict | None]:
    """(view, missing) of one task and evaluation seed: the 32 units' half-A / half-B scores, test predictions
    (None when absent or not finite), test target and split digests. view None when a unit is missing."""
    from model.common import tracking
    opts = [c for c, _ in declared(arm)]
    sc, preds, y, split, missing, full, reason = {}, {}, None, set(), [], set(), None
    for cid in opts:
        try:
            u = tracking.load_unit(unit_key(study, arm, stem, cid, seed), config=None, root=root, arrays=True)
        except (FileNotFoundError, tracking.TrackingError) as exc:
            u = None
            reason = reason or str(exc)[:300]   # e.g. a round-7 unit that failed (out of memory) says why
        if u is None:
            missing.append(cid)
            continue
        scores = records.unordered(u.record("scores"))
        row = records.unordered(u.record("row"))
        sc[cid] = {r: scores[r] for r in RANK_ROWS}
        y = u.array("test_target") if y is None else y
        try:
            p = np.asarray(u.array("test_prediction"), dtype=np.float64)
        except KeyError:
            p = None
        preds[cid] = p if p is not None and np.isfinite(p).all() else None
        split.add((u.config.get("split_sha256"), row.get("split_sha256_trvt"), int(row["n_test"])))
        if "test_sha256" in row:   # round 7: the uncapped unit's link to the capped split
            full.add((row["test_sha256"], row["split_sha256_capped"], float(row["y_sd_ratio"]), int(row["n_train"])))
    if missing:
        miss = dict(arm=arm, task=stem, seed=int(seed), unit=f"{len(missing)} of {len(opts)} units "
                                                              f"(first {missing[0]})")
        if reason and is_full(arm):
            miss["reason"] = reason
        return None, miss
    if len(split) != 1 or len(full) > 1:
        raise ValueError(f"{arm} {stem} s{seed}: the units disagree on the split ({sorted(split)}, {sorted(full)})")
    grid, trvt, n = split.pop()
    view = dict(options=opts, sc=sc, preds=preds, y=y, split=dict(grid=grid, trvt=trvt, n=n))
    if full:
        test, capped, ratio, n_train = full.pop()
        view["full"] = dict(test=test, capped=capped, y_sd_ratio=ratio, n_train=n_train)
    return view, None


def select_cells(view: dict, task_type: str, arm: str = "be_eval") -> dict:
    """{line: dict(score, members)} for <arm>_top5 and <arm>_pick1 from one seed's view: the one ranking and
    averaging code of every Stage 2 arm (be_eval and the round-5 arms alike)."""
    opts = view["options"]
    order = eval_ranking(view["sc"], opts)
    out = {}
    for line, k in zip(lines_of(arm), (TOP, 1)):
        members = [opts[i] for i in order[:k]]
        out[line] = dict(ensemble_score(view["preds"], members, view["y"], task_type), members=members)
    return out


# ============================================================================ summary: baselines


def _trial_score(path, task_type) -> dict | None:
    """(err, wrong, n, split) of a completed evaluation trial (t1_grid_search layout), None when unreadable."""
    from model.common import tracking
    from tools.t1_paper_main_table import wrong_count
    try:
        tr = records.unordered(tracking.load_run(path, arrays=False).record("trial"))
    except (FileNotFoundError, tracking.TrackingError, KeyError):
        return None
    if tr.get("status") != "completed" or tr.get("stage") != "evaluation" or tr.get("test_stream_evaluated") is not True:
        return None
    ds = dict(tr.get("dataset") or {})
    split = ds.get("split_indices_sha256")
    if split is None and "split_indices" in ds:
        from tools import t1_grid_search as gs
        split = gs.split_digest(ds["split_indices"])
    n, tm = ds.get("n_test"), dict(tr.get("test_metrics") or {})
    if n is None:
        return None
    if task_type == "classification":
        if tm.get("accuracy") is None:
            return None
        w = wrong_count(float(tm["accuracy"]), int(n))
        return dict(err=w / int(n), wrong=w, n=int(n), split=split, split_kind="grid")
    if tm.get("rmse_standardized") is None:
        return None
    return dict(err=float(tm["rmse_standardized"]), wrong=None, n=int(n), split=split, split_kind="grid")


def read_tabpfn8(study, stem, seed, root=None) -> dict | None:
    u = tsg().try_unit(tsg().ukey(study, "s0_7", stem, "pfn8", seed), root)
    if u is None:
        return None
    r = records.record(u, "row")
    t = r["test"]
    return dict(err=float(t["err"]), wrong=t.get("wrong"), n=int(t["n"]), split=r.get("split_sha256"),
                split_kind="grid")


def read_native(family):
    def read(study, stem, seed, root=None) -> dict | None:
        base = records.unit_tree(NATIVE_STUDY, stem, family, "evaluation", root=root)
        if not base.is_dir():
            return None
        cids = sorted(p.name for p in base.iterdir() if p.is_dir())   # one directory listed, not a recursive scan
        if len(cids) != 1:
            return None
        return _trial_score(records.trial_unit(NATIVE_STUDY, stem, family, "evaluation", cids[0], seed, root),
                            sg.task_type_of(stem))
    return read


def _ac_trial(stem, seed, root=None) -> dict | None:
    from tools import t1_insert_clean as itc
    try:
        cid = itc.task_config(stem)["candidate_id"]
    except (FileNotFoundError, ValueError, KeyError):
        return None
    return _trial_score(records.trial_unit(AC_STUDY, stem, itc.FAMILY, "evaluation", cid, seed, root),
                        sg.task_type_of(stem))


def read_ac(study, stem, seed, root=None) -> dict | None:
    return _ac_trial(stem, seed, root)


def read_ac_rf(study, stem, seed, root=None) -> dict | None:
    """insert_clean arm full (pair RF on the recorded ac core). Its split is the recorded ac trial's (the arm checked
    it against the split it loaded when it ran); without a readable ac trial the cell is absent."""
    from tools import t1_insert_clean as itc
    u = itc.try_unit(itc.ukey(INS_STUDY, stem, "full_eval", seed), root)
    src = _ac_trial(stem, seed, root)
    if u is None or src is None:
        return None
    row = next((r for r in records.record(u, "rows") if r["case_base"] == "full"), None)
    if row is None:
        return None
    return dict(err=float(row["test_error"]), wrong=row.get("wrong"), n=int(row["n"]), split=src["split"],
                split_kind="grid")


def read_pairrf_f(study, stem, seed, root=None) -> dict | None:
    try:
        from tools import t1_allcase_pair_rf as apr
        unit = "core_eval" if stem in apr.NO_F else "F_eval"
        key = apr.ukey(PAIRRF_STUDY, stem, unit, seed)
    except Exception:  # noqa: BLE001 - no allcaseF config of the task, or the reader is unavailable: absent
        return None
    u = tsg().try_unit(key, root)
    if u is None:
        return None
    r = records.record(u, "row")
    n, err = r.get("test_n"), r.get("test_error")
    if n is None or err is None:
        return None
    wrong = None
    if sg.task_type_of(stem) == "classification":
        from tools.t1_paper_main_table import wrong_count
        wrong = wrong_count(1.0 - float(err), int(n))
        err = wrong / int(n)
    return dict(err=float(err), wrong=wrong, n=int(n), split=r.get("split_indices_sha256"), split_kind="trvt")


READERS = {"tabpfn8": read_tabpfn8, "catboost_native": read_native("catboost_native"),
           "tabm_native": read_native("tabm_native"), "modernnca_q": read_native("modernnca_q"), "ac": read_ac,
           "ac_rf": read_ac_rf, "pairrf_F": read_pairrf_f}


def check_split(name, stem, seed, got: dict, ours: dict) -> None:
    """ValueError unless the baseline's split digest (in its own encoding) and test size equal the be_eval units'."""
    want = ours["grid"] if got["split_kind"] == "grid" else ours["trvt"]
    if got["split"] is None or got["split"] != want or int(got["n"]) != int(ours["n"]):
        raise ValueError(f"{name} {stem} s{seed}: split {str(got['split'])[:12]} / n_test {got['n']} differs from "
                         f"be_eval's {str(want)[:12]} / {ours['n']}")


# ============================================================================ summary


def rule_verdict(c: dict | None) -> str:
    if c is None or c["gmr"] is None or not math.isfinite(c["gmr"]):
        return "incomplete"
    lo, hi = RULE_R4
    return "ahead" if c["gmr"] <= lo else "behind" if c["gmr"] >= hi else "level"


def comparison(cells, a, b, tasks, scope) -> dict | None:
    have = [t for t in tasks if (a, t) in cells and (b, t) in cells
            and all(s in cells[(a, t)] and s in cells[(b, t)] for s in sg.EVAL_SEEDS)]
    if not have:
        return None
    c = tsg().gmr_wtl(cells, a, b, have, seeds=sg.EVAL_SEEDS)
    return dict(A=a, B=b, scope=scope, tasks=len(have), wtl=f"{c['wins']}/{c['ties']}/{c['losses']}", gmr=c["gmr"],
                finite=sum(math.isfinite(t["log_ratio"]) for t in c["per_task"]), per_task=c["per_task"])


def scopes(tasks) -> dict:
    return {"all": list(tasks),
            "classification": [t for t in tasks if sg.task_type_of(t) == "classification"],
            "regression": [t for t in tasks if sg.task_type_of(t) == "regression"],
            "tasks not used in development": held_out_tasks(tasks)}


def arm_present(study, arm, tasks, root=None) -> bool:
    """True when the arm has a unit directory for one of ``tasks`` (one directory test per task, no scan)."""
    a = ARMS[arm]
    return any(records.unit_tree(study, t, a["family"], a["stage"], root=root).is_dir()
               for t in tasks if t in arm_tasks(arm))


def comparison_row(cells, a, b, tl, scope, ruled: bool) -> dict:
    c = comparison(cells, a, b, tl, scope)
    return dict(A=a, B=b, scope=scope, tasks=c["tasks"] if c else 0, wtl=c["wtl"] if c else "-",
                gmr=c["gmr"] if c else None, finite_tasks=c["finite"] if c else 0,
                rule="orientation: <= 0.98 ahead, >= 1.02 behind" if ruled else "reference",
                verdict=rule_verdict(c) if ruled else "-")


def round5_pairs(arm) -> list[tuple[str, str, bool, str]]:
    """(A, B, orientation rule?, label) of a round-5 arm's comparison rows (DECLARATION section 15)."""
    top, pick = lines_of(arm)
    base = ARMS[arm]["baseline"]
    return [("be_eval_top5", top, True, "like for like: both chosen per evaluation seed, best 5 averaged"),
            ("be_eval_pick1", pick, False, "like for like, pick-1 (reference)"),
            (top, base, False, "what the treatment gives the baseline: vs its recorded native winner"),
            (top, "tabpfn8", False, "vs TabPFN v2 (no configuration choice, as recorded)")]


def summarize(study, out_dir=None, root=None, tasks=None, baselines=None, arm="be_eval") -> int:
    """Stage 2 tables from runs/ only; writes results/t1/<study>/stage2/. Round 5: every round-5 arm with a unit
    directory for one of the tasks is read too; an arm without any gives absent rows."""
    m = tsg()
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study / STAGE2_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(tasks) if tasks else list(arm_tasks(arm))
    names = list(baselines) if baselines else list(BASELINES)
    bad = [b for b in names if b not in BASELINES]
    if bad:
        raise SystemExit(f"unknown baselines {bad} (known: {', '.join(BASELINES)})")
    r5 = [x for x in ROUND5_ARMS if arm_present(study, x, tasks, root)]
    cells, choice_rows, missing, split_rows, parent_split = {}, [], [], [], {}
    for stem in tasks:
        task = sg.task_type_of(stem)
        ours = {}
        for own in [arm] + [x for x in r5 if stem in arm_tasks(x)]:
            for s in sg.EVAL_SEEDS:
                view, miss = load_eval_seed(study, own, stem, s, root)
                if view is None:
                    missing.append(dict(miss, kind=own))
                    continue
                if s not in ours:
                    ours[s] = view["split"]
                elif view["split"] != ours[s]:
                    raise ValueError(f"{own} {stem} s{s}: split {view['split']} differs from {arm}'s {ours[s]}")
                parent_split[(stem, s)] = ours[s]
                for line, v in select_cells(view, task, own).items():
                    cells.setdefault((line, stem), {})[s] = test_cell(v, task)
                    choice_rows.append(dict(arm=line, task=stem, seed=s, members="+".join(v["members"]),
                                            n_members=len(v["members"]), test_error=v["err"], n=v["n"],
                                            ranked_on=f"{s}:A+{s}:B", early_stop_rows=s1.EARLY_STOP_ROWS))
        for name in names:
            for s in sg.EVAL_SEEDS:
                got = READERS[name](study, stem, s, root)
                if got is None:
                    missing.append(dict(arm=name, task=stem, seed=s, unit=BASELINES[name]["study"], kind="baseline"))
                    continue
                if s in ours:
                    check_split(name, stem, s, got, ours[s])
                    split_rows.append(dict(baseline=name, task=stem, seed=s, split_kind=got["split_kind"],
                                           split=got["split"], n_test=got["n"], check="equal"))
                cells.setdefault((name, stem), {})[s] = test_cell(got, task)
    cells = {k: v for k, v in cells.items() if all(s in v for s in sg.EVAL_SEEDS)}

    comps = []
    sc = scopes(tasks)
    for a in LINES:
        for b in [x for x in names]:
            for scope, tl in sc.items():
                c = comparison(cells, a, b, tl, scope)
                top = a == "be_eval_top5"
                comps.append(dict(A=a, B=b, scope=scope, tasks=c["tasks"] if c else 0, wtl=c["wtl"] if c else "-",
                                  gmr=c["gmr"] if c else None, finite_tasks=c["finite"] if c else 0,
                                  rule="orientation: <= 0.98 ahead, >= 1.02 behind" if top else "reference",
                                  verdict=rule_verdict(c) if top else "-"))
    for scope, tl in sc.items():
        c = comparison(cells, "be_eval_top5", "be_eval_pick1", tl, scope)
        comps.append(dict(A="be_eval_top5", B="be_eval_pick1", scope=scope, tasks=c["tasks"] if c else 0,
                          wtl=c["wtl"] if c else "-", gmr=c["gmr"] if c else None,
                          finite_tasks=c["finite"] if c else 0, rule="reference", verdict="-"))
    n_r4 = len(comps)
    for x in ROUND5_ARMS:   # round 5: rows of every round-5 arm, absent (0 tasks) when the arm has no cell
        for a5, b5, ruled, _ in round5_pairs(x):
            comps += [comparison_row(cells, a5, b5, tl, scope, ruled) for scope, tl in sc.items()]
    n_r5 = len(comps)
    r7 = round7(study, tasks, cells, parent_split, choice_rows, missing, split_rows, root)
    comps += r7["comps"]

    per_task, cell_rows = [], []
    for (name, stem), by_seed in sorted(cells.items()):
        errs = [by_seed[s]["test_error"] for s in sg.EVAL_SEEDS]
        per_task.append(dict(arm=name, task=stem, task_type=sg.task_type_of(stem), used_in_development=stem in
                             sg.FOCUS_GUARD, test_error_mean=float(np.mean(errs))))
        cell_rows += [dict(arm=name, task=stem, seed=s, **by_seed[s]) for s in sg.EVAL_SEEDS]
    per_task += r7["per_task"]
    cell_rows += r7["cells"]
    m.write_csv(out_dir / "choices.csv", choice_rows)
    m.write_csv(out_dir / "comparisons.csv", comps)
    m.write_csv(out_dir / "per_task.csv", per_task)
    m.write_csv(out_dir / "cells.csv", cell_rows)
    m.write_csv(out_dir / "splits.csv", split_rows)
    m.write_csv(out_dir / "missing.csv", missing)
    fmt = m._f
    held = held_out_tasks(tasks)
    md = [f"# {study}: Stage 2, be on the evaluation seeds (test rows)", "",
          f"Status: {sg.STATUS} (DECLARATION section 14). Exploratory with 3 seeds (50, 51, 52); the 16 development "
          "tasks (focus 12 + guard 4) informed the design of be and of its selection rule, the baselines were tuned "
          "in earlier studies under their own protocols, and nothing here is a claim of a win. The verdict column "
          "is for orientation only.", "",
          f"be_eval: the 32 be configurations (same ids as stage 1 arm be), each trained as a be screen unit on the "
          f"evaluation seed (early stopping on validation half {s1.EARLY_STOP_ROWS}). For each task and seed the 32 "
          "are ranked by the mean of their rank on that seed's validation half A and on its half B (selAB in its "
          "evaluation-time form); half A is also the half every unit early-stopped on, so its rank reuses those "
          "rows. No test row and no other seed is read to rank. be_eval_top5 averages the test predictions of the "
          "best 5 (regression mean value, classification mean class probability then argmax); be_eval_pick1 is the "
          "best single configuration (reference). A kept member without a finite test prediction makes the cell inf "
          "(left out of the GMR, a loss in W/T/L). Error: classification 1 - accuracy, regression RMSE of the "
          "train-standardised target, on the test rows of each seed; GMR and W/T/L over 3-seed means "
          "(tools/t1_pair_gate.compare: classification ties exact on wrong counts, offset 0.5 / n_test).", "",
          "Like for like: be_eval_top5 is an ensemble of 5 configurations (each itself a shared-weight ensemble of "
          "8 or 16 members), chosen per evaluation seed among 32 on that seed's validation rows; the baselines' "
          "configurations were chosen once on the development seeds (or not at all for TabPFN v2) and are single "
          "models, some with an internal ensemble:", "",
          "| baseline | source | how its configuration was selected | single model or ensemble |", "|---|---|---|---|"]
    md += [f"| {k} ({v['label']}) | {v['study']} | {v['selection']} | {v['model']} |"
           for k, v in BASELINES.items() if k in names]
    md += ["", f"Split check: every baseline cell's split digest (grid encoding, or the train / validation / test "
           f"encoding of the pair-RF units) and n_test equal the be_eval units' of the same task and seed "
           f"({len(split_rows)} checks, splits.csv); a mismatch stops the summary. Scope 'tasks not used in "
           f"development': {len(held)} tasks ({', '.join(held)}).", "",
           "| A | vs B | scope | tasks | W/T/L | GMR (A/B) | finite | rule | verdict |",
           "|---|---|---|---:|---|---:|---:|---|---|"]
    md += [f"| {c['A']} | {c['B']} | {c['scope']} | {c['tasks']} | {c['wtl']} | {fmt(c['gmr'])} | "
           f"{c['finite_tasks']} | {c['rule']} | {c['verdict']} |" for c in comps[:n_r4]]
    own = [x for x in missing if x["kind"] == arm]
    base_missing = [x for x in missing if x["kind"] == "baseline"]
    md += ["", f"Missing (missing.csv): {len(own)} be_eval (task, seed) cells; {len(base_missing)} baseline "
           "(task, seed) cells, which are absent rows."]
    md += round5_md(r5, missing, comps[n_r4:n_r5], fmt)
    md += round7_md(r7, missing, fmt)
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out_dir}", file=sys.stderr)
    return 2 if any(x["kind"] != "baseline" for x in missing) else 0


def round5_md(present, missing, comps, fmt) -> list[str]:
    md = ["", "## Round 5 (DECLARATION section 15): the native baselines under be_eval's treatment", "",
          f"mnca_eval, tabm_eval, catboost_eval: every point of the method's own 32-point grid of {NATIVE_STUDY} "
          "(unchanged, same configuration ids), fitted on each evaluation seed as that study fits a trial "
          f"({NATIVE_EPOCHS} / {NATIVE_PATIENCE}, one thread, its input handling) except that early stopping uses "
          "validation half A of the seed, as be_eval. Ranking and top-5 averaging are be_eval's own code (the same "
          "function), on the seed's halves A and B only. `<arm>_top5` vs the recorded native winner says what the "
          "treatment itself gives the baseline; TabPFN v2 has no configuration choice and stays as recorded. "
          "Exploratory, 3 seeds; 16 of the 29 tasks informed the be design. The verdict column (be_eval_top5 vs "
          "<arm>_top5 only) is for orientation."]
    for x in ROUND5_ARMS:
        n_miss = sum(1 for r in missing if r["kind"] == x)
        na = NOT_APPLICABLE.get(x, ())
        state = (f"read, {n_miss} (task, seed) cells missing" if x in present else "no unit yet: absent rows")
        md.append(f"- {x} ({ARMS[x]['device'].upper()} arm): {state}"
                  + (f"; not applicable to {', '.join(na)} (declared by {NATIVE_STUDY}), absent there" if na else ""))
    md += ["", "| A | vs B | scope | tasks | W/T/L | GMR (A/B) | finite | rule | verdict |",
           "|---|---|---|---:|---|---:|---:|---|---|"]
    md += [f"| {c['A']} | {c['B']} | {c['scope']} | {c['tasks']} | {c['wtl']} | {fmt(c['gmr'])} | "
           f"{c['finite_tasks']} | {c['rule']} | {c['verdict']} |" for c in comps]
    return md


# ============================================================================ round 7: the 3000-row cap off
# DECLARATION section 17 (owner's order 2026-12-14: turn the 3000-row training cap off and rerun once; one pass, no
# decision rule). New arms <parent>_full differ from their parent ONLY in the cap: same configurations (ids), seeds,
# training function, early stopping on half A and selection. Units under stage "s2f" (TabPFN: probe "s2f_pfn"), so
# no recorded unit is touched. Rounds 4 and 5 are unchanged.

DECLARATION_R7 = "configs/t1/sota_gap_20261213/DECLARATION.md#17"
PROTOCOL_STAGE2_R7 = dict(version=1, declaration=DECLARATION_R7, status="exploratory_our_choice_not_a_PI_decision")
FULL_STAGE = "s2f"
PFN_FULL_PROBE = "s2f_pfn"
PFN_FULL_CAP = sg.PFN_MAX_TRAIN    # TabPFN v2's documented regime: 10,000 training rows
PFN_RULE = ("all training rows when there are at most 10,000; otherwise 10,000 rows drawn by "
            "sklearn train_test_split(train_size=10000, random_state=<evaluation seed>, stratify=y for "
            "classification), sorted; the drawn rows' digest is recorded")
# Training rows of the uncapped split (make_splits without max_train) on the evaluation seeds, measured on accel on
# 2026-12-14 for the 9 tasks whose split options carry max_train (the T1 transfer tasks; the tenth transfer dataset
# of grid_transfer_20261013, tabarena_363697, is not one of the 29 T1 tasks). Every run checks its split against it.
FULL_TRAIN_ROWS = {
    "classification__tabarena_363623": {50: 2500, 51: 2499, 52: 2499},
    "classification__tabarena_363681": {50: 6342, 51: 6342, 52: 6342},
    "classification__tabarena_363702": {50: 1595, 51: 1594, 52: 1595},
    "classification__tabarena_363704": {50: 2212, 51: 2211, 52: 2211},
    "classification__tabarena_363711": {50: 849, 51: 849, 52: 849},
    "regression__tabarena_363631": {50: 26970, 51: 26970, 52: 26970},
    "regression__tabarena_363686": {50: 6888, 51: 6888, 52: 6888},
    "regression__tabarena_363693": {50: 22865, 51: 22864, 52: 22865},
    "regression__tabarena_363705": {50: 10632, 51: 10631, 52: 10631},
}
# cost exponent in the training rows (a guess until the timing lines run): the all-case models (be, ModernNCA-q)
# attend over a candidate share of all N cases in N / 1024 batches per epoch (N^2); TabM and CatBoost are linear
SCALE_POWER = {"nnknn_be": 2.0, "modernnca_q": 2.0, "tabm_native": 1.0, "catboost_native": 1.0}
_R7_PLAN = "round 7: the Stage 2 comparison with the 3000-row training cap off (DECLARATION section 17)"
for _p in ("be_eval",) + ROUND5_ARMS:
    ARMS[f"{_p}_full"] = dict(ARMS[_p], stage=FULL_STAGE, round=7, parent=_p, plan=_R7_PLAN,
                              role=f"{_p} with the 3000-row training cap off, on the tasks where the cap binds; "
                                   "everything else as the parent")
ARMS["tabpfn8_full"] = dict(family="tabpfn_v2", stage=FULL_STAGE, kind="pfn_full", parent="tabpfn8", device="cuda",
                            round=7, plan=_R7_PLAN,
                            role="TabPFN v2, 8 estimators, no tuning (the S0-7 line tabpfn8) on the uncapped training "
                                 "rows, subsampled to 10,000 when larger")
ROUND7_ARMS = ("be_eval_full", "mnca_eval_full", "tabm_eval_full", "catboost_eval_full", "tabpfn8_full")
FULL_LINES = {"be_eval_full_top5": "be_eval_top5", "be_eval_full_pick1": "be_eval_pick1",
              **{f"{p}_full_{k}": f"{p}_{k}" for p in ROUND5_ARMS for k in ("top5", "pick1")},
              "tabpfn8_full": "tabpfn8"}
COMPARE7 = ("tabpfn8_full", "catboost_eval_full_top5", "tabm_eval_full_top5", "mnca_eval_full_top5")
CAP_EFFECT = (("be_eval_full_top5", "be_eval_top5"), ("mnca_eval_full_top5", "mnca_eval_top5"),
              ("tabm_eval_full_top5", "tabm_eval_top5"), ("catboost_eval_full_top5", "catboost_eval_top5"),
              ("tabpfn8_full", "tabpfn8"))


def is_full(arm: str) -> bool:
    return ARMS[arm].get("round") == 7


def cap_of(stem: str):
    """The task's max_train (None: no cap)."""
    return tsg().task_info(stem)["data"]["splits"].get("max_train")


def capped_tasks() -> tuple:
    return tuple(t for t in tsg().stems() if cap_of(t) is not None)


def binding_tasks() -> tuple:
    """Capped tasks whose uncapped training part exceeds the cap on some evaluation seed. On the other capped tasks the
    uncapped split IS the capped split (make_splits cuts only when there are more rows), so their recorded units are
    the uncapped units and nothing is rerun."""
    return tuple(t for t in capped_tasks() if max(FULL_TRAIN_ROWS[t].values()) > cap_of(t))


def check_full_tasks(arm, tasks) -> None:
    why = []
    for t in tasks:
        if t in arm_tasks(arm):
            continue
        if cap_of(t) is None:
            why.append(f"{t}: no training cap (its recorded units are already uncapped)")
        elif t in binding_tasks():
            why.append(f"{t}: not applicable to {ARMS[arm]['parent']}")
        else:
            why.append(f"{t}: the cap does not bind (training rows <= {cap_of(t)} on every evaluation seed), so the "
                       "parent's recorded units are the uncapped units")
    if why:
        raise SystemExit(f"{arm} runs on {', '.join(arm_tasks(arm))} only: " + "; ".join(why))


def full_splits(stem) -> dict:
    """make_splits options of the task without max_train (everything else unchanged)."""
    return {k: v for k, v in tsg().task_info(stem)["data"]["splits"].items() if k != "max_train"}


def load_full(stem, seed):
    from model.t1.data import make_splits
    ds = tsg().task_info(stem)["data"]["dataset"]
    return make_splits(ds["name"], ds["task_type"], int(seed), **full_splits(stem))


def arm_data(arm, stem, seed):
    return load_full(stem, seed) if is_full(arm) else tsg().load_data(stem, seed)


def index_sha(rows) -> str:
    return hashlib.sha256(json.dumps(list(map(int, rows))).encode()).hexdigest()


def full_record(stem, seed, data) -> dict:
    """The uncapped split checked against the capped one (loaded here): the same validation rows and the same test
    rows (index lists equal, in order), the capped training rows a subset of the uncapped ones, and on an evaluation
    seed the declared number of training rows. ValueError otherwise. Returns what every round-7 unit records."""
    capped = tsg().load_data(stem, seed)
    si, ci = data.meta["split_indices"], capped.meta["split_indices"]
    for part in ("validation", "test", "maintenance"):
        if list(si.get(part) or []) != list(ci.get(part) or []):
            raise ValueError(f"{stem} s{seed}: the uncapped split's {part} rows differ from the capped split's")
    if not set(ci["train"]) <= set(si["train"]):
        raise ValueError(f"{stem} s{seed}: the capped training rows are not a subset of the uncapped ones")
    want = FULL_TRAIN_ROWS.get(stem, {}).get(int(seed))
    if int(seed) in sg.EVAL_SEEDS and want is not None and len(si["train"]) != want:
        raise ValueError(f"{stem} s{seed}: {len(si['train'])} uncapped training rows, declared {want}")
    ratio = 1.0 if data.task_type == "classification" else float(data.y_scale[1]) / float(capped.y_scale[1])
    return dict(cap="off", max_train_removed=cap_of(stem), n_train_capped=len(ci["train"]),
                split_sha256_capped=tsg().split_sha(capped), test_sha256=index_sha(si["test"]),
                validation_sha256=index_sha(si["validation"]), y_sd_ratio=ratio)


def full_config(arm, stem, seed, data, config) -> dict:
    """Round 7: put the uncapped split's identity into the unit config (protocol, split options without max_train,
    the check against the capped split) and return the record for the unit's row. Other rounds: {} and no change."""
    if not is_full(arm):
        return {}
    rec = full_record(stem, seed, data)
    config.update(protocol=PROTOCOL_STAGE2_R7, arm=arm, parent=ARMS[arm]["parent"],
                  data=dict(config["data"], splits=full_splits(stem)), uncapped=rec)
    return rec


def full_document(arm: str) -> dict:
    """stage2/<arm>.json of a round-7 arm (DECLARATION section 17)."""
    a = ARMS[arm]
    parent = a["parent"]
    capped, binding = capped_tasks(), binding_tasks()
    doc = dict(study=sg.STUDY, status=sg.STATUS, arm=arm, round=7, declaration=DECLARATION_R7, parent=parent,
               family=a["family"], stage=a["stage"], device=a["device"], plan_item=a["plan"], role=a["role"],
               cap=dict(removed="max_train of the task's split options (configs/t1/allcase_fix_20261206/<task>.yaml)",
                        value=sorted({cap_of(t) for t in capped}),
                        capped="model.t1.data.make_splits keeps max_train of the training rows left after the "
                               "validation rows are carved (random_state seed + 3)",
                        uncapped="make_splits with the same options minus max_train: the same OpenML outer split, the "
                                 "same validation and test rows, all remaining training rows"),
               capped_tasks=list(capped), tasks=list(arm_tasks(arm)),
               cap_does_not_bind=[t for t in capped if t not in binding],
               train_rows_uncapped={t: FULL_TRAIN_ROWS[t] for t in capped}, eval_seeds=list(sg.EVAL_SEEDS),
               split_check="each unit loads the capped split too and requires equal validation and test index lists "
                           "and capped training rows within the uncapped ones; it records the capped split digest, "
                           "the test-row digest and the uncapped training-row count; the summary requires every "
                           "uncapped unit of a (task, seed) to agree and the recorded capped digest to equal the "
                           "capped units' split digest",
               unit_path=(f"runs/t1/<study>/{PFN_FULL_PROBE}/<task>/pfn8/s<seed>" if a["kind"] == "pfn_full" else
                          f"runs/t1/<study>/<task>/{a['family']}/{FULL_STAGE}/<cid>/s<seed>"))
    if a["kind"] == "pfn_full":
        doc.update(tabpfn=dict(n_estimators=tsg().PFN_ESTIMATORS, tuning="none", inputs="raw columns, ordinal "
                               "categoricals (as S0-7)", max_train=PFN_FULL_CAP, subsample=PFN_RULE))
        return doc
    doc.update(training=f"as {parent} (unchanged)", selection=f"as {parent}: rank by the mean of the half-A and "
               f"half-B ranks of the seed, {lines_of(arm)[0]} = mean test prediction of the best {TOP}, "
               f"{lines_of(arm)[1]} = the best single configuration",
               configs=records.jsonable(s1.arm_entries(a["source_arm"]) if a["kind"] == "eval"
                                        else native_entries(parent)))
    return doc


# ---- TabPFN v2 on the uncapped rows


def pfn_rows(y, task_type, seed, cap=None) -> np.ndarray:
    """Positions (sorted) of the training rows TabPFN v2 is fitted on (``PFN_RULE``)."""
    cap = PFN_FULL_CAP if cap is None else int(cap)
    n = len(y)
    if n <= cap:
        return np.arange(n)
    from sklearn.model_selection import train_test_split
    keep, _ = train_test_split(np.arange(n), train_size=cap, random_state=int(seed),
                               stratify=np.asarray(y) if task_type == "classification" else None)
    return np.sort(keep)


def pfn_full_key(study, stem, seed):
    return tsg().ukey(study, PFN_FULL_PROBE, stem, "pfn8", seed)


def pfn_fit_predict(data, seed, device, keep, parts=("validation", "test")):
    """TabPFN v2 (8 estimators) fitted on the training rows ``keep`` of the raw view, as S0-7 (``run_s0_7``)."""
    from model.t1 import native_baselines as nb
    task = data.task_type
    view = nb.raw_view(data, seed)
    Xtr, Xva, Xte, cat_idx, enc = sg.raw_matrices(view)
    Xtr, ytr = Xtr[keep], data.y_train.numpy()[keep]
    classes = data.num_classes if task == "classification" else None
    reason = sg.pfn_in_regime(len(Xtr), Xtr.shape[1], classes)
    if reason:
        raise ValueError(f"{data.name} s{seed}: outside the TabPFN v2 regime: {reason}")
    t0 = time.perf_counter()
    model, info = sg.tabpfn_estimator(task, tsg().PFN_ESTIMATORS, seed, sg.resolve_device(device), cat_idx)
    model.fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    preds = {p: sg.tabpfn_predict(model, X, task, classes) for p, X in (("validation", Xva), ("test", Xte))
             if p in parts}
    return preds, dict(info, n_features=int(Xtr.shape[1]), encoding=enc, fit_seconds=fit_s,
                       predict_seconds=time.perf_counter() - t0)


def run_pfn_full(study, stem, seed, device="cuda", root=None, data=None):
    """tabpfn8_full: S0-7's TabPFN v2 line on the uncapped training rows (at most 10,000, ``PFN_RULE``)."""
    m = tsg()
    data = data if data is not None else load_full(stem, seed)
    task = data.task_type
    rec = full_record(stem, seed, data)
    keep = pfn_rows(data.y_train.numpy(), task, seed)
    sub = dict(rule=PFN_RULE, n_used=int(len(keep)), n_available=int(len(data.y_train)), random_state=int(seed),
               stratified=task == "classification" and len(keep) < len(data.y_train), rows_sha256=index_sha(keep))
    config = dict(kind="t1_sota_stage2_pfn_full", protocol=PROTOCOL_STAGE2_R7, arm="tabpfn8_full",
                  parent="tabpfn8 (S0-7 unit pfn8)", task=stem, seed=int(seed), n_estimators=m.PFN_ESTIMATORS,
                  inputs="raw_columns_ordinal_categoricals", data=dict(m.task_info(stem)["data"],
                                                                       splits=full_splits(stem)),
                  split_sha256=m.split_sha(data), max_train=PFN_FULL_CAP, subsample=sub, uncapped=rec)

    def compute(run):
        preds, info = pfn_fit_predict(data, seed, device, keep)
        pv, pt = preds["validation"], preds["test"]
        rows = m.row_sets(data, seed)
        row = dict(task=stem, task_type=task, seed=int(seed), split_sha256=config["split_sha256"],
                   n_train=int(len(keep)), n_train_available=int(len(data.y_train)), n_val=len(data.y_val),
                   n_test=len(data.y_test), subsample_rows_sha256=sub["rows_sha256"], **info,
                   val=m.scores_of(pv, data.y_val, task, rows), test=sg.score_rows(pt, data.y_test, task),
                   eval_seed=int(seed) in sg.EVAL_SEEDS, **rec)
        run.save_state("predictions", records.storable(dict(val=pv, test=pt, y_val=data.y_val.numpy(),
                                                            y_test=data.y_test.numpy(), train_rows=keep)))
        run.log_record("row", records.jsonable(row))
        run.log_final(records.numeric(dict(val_error=row["val"]["all"]["err"], test_error=row["test"]["err"],
                                           fit_seconds=info["fit_seconds"], n_train=row["n_train"])))
    return m.ensure(pfn_full_key(study, stem, seed), config, compute, root)


def cmd_run_pfn_full(a, tasks, seeds) -> int:
    device = sg.resolve_device(a.device)   # cuda without a visible GPU stops here, before any unit
    failed = []
    for stem in tasks:
        for s in seeds:
            try:
                run_pfn_full(a.study, stem, s, device, a.root)
            except Exception as exc:  # noqa: BLE001 - recorded as a failed unit (tracking) and listed here
                import traceback
                traceback.print_exc()
                failed.append(f"{stem} s{s}: {type(exc).__name__}: {exc}")
                if str(device).startswith("cuda"):
                    torch.cuda.empty_cache()
    for f in failed:
        print(f"[failed] {f}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def read_tabpfn8_full(study, stem, seed, root=None) -> dict | None:
    u = tsg().try_unit(pfn_full_key(study, stem, seed), root)
    if u is None:
        return None
    r = records.record(u, "row")
    t = r["test"]
    return dict(err=float(t["err"]), wrong=t.get("wrong"), n=int(t["n"]), split=r.get("split_sha256"),
                split_kind="grid", test=r["test_sha256"], capped=r["split_sha256_capped"],
                y_sd_ratio=float(r["y_sd_ratio"]), n_train=int(r["n_train"]))


# ---- cost, jobs, timing


def n_full(stem) -> float:
    return float(np.mean(list(FULL_TRAIN_ROWS[stem].values())))


def size_ratio(stem) -> float:
    """Uncapped over capped training rows (mean over the evaluation seeds)."""
    cap = cap_of(stem)
    return n_full(stem) / min(n_full(stem), cap) if cap else 1.0


def full_extra_gb(stem) -> float:
    """Host memory added by the uncapped rows (a guess: the recorded process RSS of a capped job is mostly the
    interpreter and libraries; 0.5 GB per extra 3000 rows covers the data, the raw view and the per-step tensors)."""
    return 0.5 * (size_ratio(stem) - 1.0)


def full_unit_seconds(arm, stem) -> float:
    """Estimated r760 seconds of one round-7 unit (a guess; the timing lines replace it): the parent's unit estimate x
    (uncapped / capped training rows) ^ ``SCALE_POWER``; tabpfn8_full the S0-7 per-seed guess 30 s + 0.02 s per
    training row used."""
    a = ARMS[arm]
    if a["kind"] == "pfn_full":
        return 30.0 + 0.02 * min(n_full(stem), PFN_FULL_CAP)
    return unit_seconds(a["parent"], stem) * size_ratio(stem) ** SCALE_POWER[a["family"]]


def full_timing_task() -> str:
    """The binding task with the most uncapped training rows (the costliest case base)."""
    return max(binding_tasks(), key=n_full)


def pfn_full_job_lines(study=sg.STUDY, tasks=None, timing=False) -> list[dict]:
    """One sequential --device cuda line (as S0-7): at most one TabPFN process on the shared H100."""
    m = tsg()
    py, cwd, logs = m.R760["python"], m.R760["cwd"], m.R760["logs"]
    if timing:
        t = full_timing_task()
        return [dict(name="s2_timing_tabpfn8_full_cuda", cwd=cwd,
                     argv=[py, "tools/t1_sota_gap.py", "timing", "--arm", "tabpfn8_full", "--study", study,
                           "--device", "cuda"], log=f"{logs}/{study}/s2_timing_tabpfn8_full_cuda.log",
                     est_seconds=int(60 + full_unit_seconds("tabpfn8_full", t)),
                     mem_gb=int(math.ceil(max(4.0, 2 * (m._sizes(t)[4] + full_extra_gb(t))))))]
    tasks = list(tasks) if tasks else list(arm_tasks("tabpfn8_full"))
    tag = f"seq{len(tasks)}_{hashlib.sha256(' '.join(tasks).encode()).hexdigest()[:8]}"
    argv = [py, "tools/t1_sota_gap.py", "run", "--arm", "tabpfn8_full", "--study", study, "--tasks", *tasks,
            "--seeds", *map(str, sg.EVAL_SEEDS), "--device", "cuda"]
    return [dict(name=f"s2_tabpfn8_full_{tag}", cwd=cwd, argv=argv, log=f"{logs}/{study}/s2_tabpfn8_full__{tag}.log",
                 est_seconds=int(sum(full_unit_seconds("tabpfn8_full", t) for t in tasks) * len(sg.EVAL_SEEDS)),
                 mem_gb=int(math.ceil(max(4.0, max(2 * (m._sizes(t)[4] + full_extra_gb(t)) for t in tasks)))))]


def full_timing_key(study, arm, task, cid, device, epochs):
    return records.key(study, "s2timing", task, arm, f"{cid}_{device}_e{int(epochs)}", f"s{s1.TIMING_SEED}")


def run_full_timing(study, arm, device="cpu", epochs=s1.TIMING_EPOCHS, root=None, data=None, task=None) -> list[dict]:
    """Timing units of a round-7 arm (recorded; read back when present) on the uncapped split of ``task`` (default
    the largest binding task), development seed 20 (no evaluation seed, no test row), half A for early stopping:
    be and ModernNCA-q / TabM ``epochs`` epochs without early stop (unit = s/epoch x 110 x 1.2 + 10 s, as round 5),
    CatBoost one whole fit at its budget, TabPFN one fit on the PFN_RULE rows plus the validation prediction. Rows
    carry the peak GPU memory (cuda) and the process peak RSS: the memory check of the larger case base."""
    import resource
    from model.t1 import native_baselines as nb
    from tools import t1_grid_search as gs
    m = tsg()
    a = ARMS[arm]
    family, kind = a["family"], a["kind"]
    task = task or full_timing_task()
    seed = s1.TIMING_SEED
    if a["device"] == "cpu":
        device = "cpu"
    elif kind == "pfn_full":
        device = str(sg.resolve_device(device))
    else:
        from model.t1 import nnknn_wide as nw
        device = str(nw.resolve_device(device))
    data = data if data is not None else load_full(task, seed)
    rec = full_record(task, seed, data)
    if kind == "pfn_full":
        entries = [("pfn8", {})]
    elif is_native(arm):
        entries = native_timing_entries(arm)
    else:
        entries = s1.timing_entries(a["source_arm"])
    raw = native_raw(arm, data, seed) if is_native(arm) else None
    whole = family == "catboost_native" or kind == "pfn_full"
    rows = []
    for cid, params in entries:
        ep = NATIVE_EPOCHS if family == "catboost_native" else 1 if kind == "pfn_full" else int(epochs)
        config = dict(kind="t1_sota_stage2_timing", protocol=PROTOCOL_STAGE2_R7, arm=arm, family=family, task=task,
                      candidate_id=cid, parameters=records.jsonable(params), seed=seed, epochs=ep,
                      device=device.split(":")[0], data=dict(m.task_info(task)["data"], splits=full_splits(task)),
                      uncapped=rec, early_stop_rows=s1.EARLY_STOP_ROWS)

        def compute(run, cid=cid, params=params, ep=ep):
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            model, info, ep_run = None, {}, 1
            if kind == "pfn_full":
                keep = pfn_rows(data.y_train.numpy(), data.task_type, seed)
                _, info = pfn_fit_predict(data, seed, device, keep, parts=("validation",))
                info = dict(info, n_used=int(len(keep)))
            elif is_native(arm):
                d = native_fit_data(arm, data, seed, raw)
                model, info = nb.fit(family, params, d, seed, ep, NATIVE_PATIENCE if family == "catboost_native"
                                     else ep, gs.numeric_metrics)
                ep_run = int(info.get("epochs_run") or len(native_history(model, info)) or 1)
            else:
                d = s1.grid_data(a["source_arm"], data, seed, params)
                model, info = s1.fit_family(family, params, d, seed, ep, ep, device)
                ep_run = int(info.get("epochs_run") or ep)
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            total = time.perf_counter() - t0
            per = total / max(ep_run, 1)
            row = dict(arm=arm, family=family, candidate_id=cid, device=device, task=task,
                       n_train=int(len(data.y_train)), n_train_used=info.get("n_used", int(len(data.y_train))),
                       epochs_run=ep_run, fit_seconds=total, seconds_per_epoch=per,
                       unit_seconds=total if whole else 1.2 * NATIVE_UNIT_EPOCHS * per + 10.0,
                       peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else None,
                       peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                       params=records.jsonable(params))
            if model is not None:
                if is_native(arm):
                    run.save_state("model", {"format": "joblib", "bytes": nb.to_bytes(model)})
                else:
                    model = model.cpu() if hasattr(model, "cpu") else model
                    run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
            run.log_record("row", records.jsonable(row))
            run.log_final(records.numeric({k: v for k, v in row.items() if k != "params"}))
        u = m.ensure(full_timing_key(study, arm, task, cid, device.split(":")[0], ep), config, compute, root)
        rows.append(records.unordered(u.record("row")))
    return rows


def cmd_timing_full(a) -> int:
    arm = a.arm
    torch.set_num_threads(NATIVE_THREADS if ARMS[arm]["device"] == "cpu" else a.threads)
    rows = run_full_timing(a.study, arm, a.device, a.epochs, a.root)
    for r in rows:
        gpu = f", peak GPU {r['peak_gpu_gb']:.2f} GB" if r.get("peak_gpu_gb") is not None else ""
        print(f"{arm} {r['candidate_id']} on {r['device']} ({r['task']}, {r['n_train_used']} training rows): "
              f"{r['seconds_per_epoch']:.3f} s per epoch (fit) over {r['epochs_run']}, {r['unit_seconds']:.1f} s per "
              f"unit{gpu}, process peak RSS {r['peak_rss_gb']:.2f} GB", flush=True)
    task = rows[0]["task"]
    measured = float(np.mean([r["unit_seconds"] for r in rows]))
    formula = full_unit_seconds(arm, task)
    n_cfg = max(1, len(declared(arm)))
    total = sum(full_unit_seconds(arm, t) for t in arm_tasks(arm)) * len(sg.EVAL_SEEDS) * n_cfg
    unit = "CPU-h" if ARMS[arm]["device"] == "cpu" else "GPU-h"
    print(f"{arm}: measured {measured:.1f} s per unit on {task} vs the formula's {formula:.1f} s (ratio "
          f"{measured / formula:.2f}); the arm's formula total {total / 3600:.1f} {unit}, scaled "
          f"{total * measured / formula / 3600:.1f} {unit}", flush=True)
    return 0


# ---- summary


def line_arm(line: str) -> str:
    return next(x for x in ROUND7_ARMS if line == x or line in lines_of(x))


def round7(study, tasks, cells, parent_split, choice_rows, missing, split_rows, root=None) -> dict:
    """Round-7 cells, comparison rows, per-task and cell rows (reads runs/ only). Uncapped cells exist on the binding
    tasks; a line enters the 9-task and 29-task scopes only when it is complete on every binding task it applies to,
    and then takes the parent's recorded cells on the other tasks (identical split there). Cap-effect rows compare
    on the capped units' target scale (regression errors x sd_uncapped / sd_capped). Rows are written only when a
    round-7 unit exists; all rows are references (no decision rule)."""
    full_tasks = [t for t in tasks if t in binding_tasks()]
    capped = [t for t in tasks if t in capped_tasks()]
    present = [x for x in ROUND7_ARMS if x != "tabpfn8_full" and arm_present(study, x, full_tasks, root)]
    pfn_present = bool(full_tasks) and records.unit_tree(study, PFN_FULL_PROBE, root=root).is_dir()
    out = dict(present=present + (["tabpfn8_full"] if pfn_present else []), comps=[], per_task=[], cells=[],
               full_tasks=full_tasks, capped=capped, complete={})
    if not out["present"]:
        return out
    own, capscale, ref = {}, {}, {}

    def check(name, stem, s, grid, n, test, capped_sha):
        got = (grid, test, capped_sha, int(n))
        if ref.setdefault((stem, s), got) != got:
            raise ValueError(f"{name} {stem} s{s}: uncapped split {got} differs from {ref[(stem, s)]}")
        par = parent_split.get((stem, s))
        if par is not None and (par["grid"] != capped_sha or int(par["n"]) != int(n)):
            raise ValueError(f"{name} {stem} s{s}: its capped split {str(capped_sha)[:12]} / n_test {n} is not the "
                             f"capped units' {str(par['grid'])[:12]} / {par['n']}")
        split_rows.append(dict(baseline=name, task=stem, seed=s, split_kind="uncapped", split=grid, n_test=n,
                               check="test rows equal the capped split's (checked at run time); capped digest "
                                     + ("equal to the capped units'" if par else "recorded (no capped unit read)")))

    def add(line, stem, s, score, task, ratio):
        own.setdefault((line, stem), {})[s] = test_cell(score, task)
        cs = dict(score, err=float(score["err"]) * ratio) if task == "regression" else score
        capscale.setdefault((line, stem), {})[s] = test_cell(cs, task)

    for stem in full_tasks:
        task = sg.task_type_of(stem)
        for x in present:
            if stem not in arm_tasks(x):
                continue
            for s in sg.EVAL_SEEDS:
                view, miss = load_eval_seed(study, x, stem, s, root)
                if view is None:
                    missing.append(dict(miss, kind=x))
                    continue
                fu = view.get("full")
                if fu is None:
                    raise ValueError(f"{x} {stem} s{s}: units without the uncapped record")
                check(x, stem, s, view["split"]["grid"], view["split"]["n"], fu["test"], fu["capped"])
                for line, v in select_cells(view, task, x).items():
                    add(line, stem, s, v, task, fu["y_sd_ratio"])
                    choice_rows.append(dict(arm=line, task=stem, seed=s, members="+".join(v["members"]),
                                            n_members=len(v["members"]), test_error=v["err"], n=v["n"],
                                            ranked_on=f"{s}:A+{s}:B", early_stop_rows=s1.EARLY_STOP_ROWS, cap="off",
                                            n_train=fu["n_train"]))
        if pfn_present:
            for s in sg.EVAL_SEEDS:
                got = read_tabpfn8_full(study, stem, s, root)
                if got is None:
                    missing.append(dict(arm="tabpfn8_full", task=stem, seed=s, unit=f"{PFN_FULL_PROBE} pfn8",
                                        kind="tabpfn8_full"))
                    continue
                check("tabpfn8_full", stem, s, got["split"], got["n"], got["test"], got["capped"])
                add("tabpfn8_full", stem, s, got, task, got["y_sd_ratio"])
    own = {k: v for k, v in own.items() if all(s in v for s in sg.EVAL_SEEDS)}
    capscale = {k: v for k, v in capscale.items() if k in own}
    comb = {}
    for line, parent in FULL_LINES.items():
        need = [t for t in full_tasks if t in arm_tasks(line_arm(line))]
        out["complete"][line] = ok = bool(need) and all((line, t) in own for t in need)
        if not ok:
            continue
        for t in tasks:
            src = own.get((line, t)) if t in full_tasks else cells.get((parent, t))
            if src is not None:
                comb[(line, t)] = src
    by_type = {k: [t for t in tasks if sg.task_type_of(t) == k] for k in ("classification", "regression")}
    sc7 = {f"capped tasks, cap off ({len(capped)})": capped, f"cap binds ({len(full_tasks)})": full_tasks,
           f"all ({len(tasks)})": tasks, f"all, classification ({len(by_type['classification'])})":
           by_type["classification"], f"all, regression ({len(by_type['regression'])})": by_type["regression"]}
    for b in COMPARE7:
        out["comps"] += [comparison_row(comb, "be_eval_full_top5", b, tl, scope, False) for scope, tl in sc7.items()]
    capcells = {**cells, **{k: v for k, v in capscale.items() if out["complete"].get(k[0])}}
    eff = {"cap effect, cap binds, capped scale": full_tasks,
           "cap effect, cap binds, classification": [t for t in full_tasks if t in by_type["classification"]],
           "cap effect, cap binds, regression, capped scale": [t for t in full_tasks if t in by_type["regression"]]}
    for a7, b7 in CAP_EFFECT:
        out["comps"] += [comparison_row(capcells, a7, b7, tl, scope, False) for scope, tl in eff.items()]
    for (line, stem), by in sorted(own.items()):
        errs = [by[s]["test_error"] for s in sg.EVAL_SEEDS]
        cs = [capscale[(line, stem)][s]["test_error"] for s in sg.EVAL_SEEDS]
        out["per_task"].append(dict(arm=line, task=stem, task_type=sg.task_type_of(stem),
                                    used_in_development=stem in sg.FOCUS_GUARD, test_error_mean=float(np.mean(errs)),
                                    test_error_mean_capped_scale=float(np.mean(cs)), cap="off"))
        out["cells"] += [dict(arm=line, task=stem, seed=s, **by[s]) for s in sg.EVAL_SEEDS]
    return out


def round7_md(r7, missing, fmt) -> list[str]:
    md = ["", "## Round 7 (DECLARATION section 17): the 3000-row training cap off", "",
          f"Capped tasks: {len(r7['capped'])}; the cap binds (uncapped training rows > 3000) on {len(r7['full_tasks'])}"
          f" ({', '.join(r7['full_tasks'])}); on the other capped tasks the uncapped split is the capped split and the "
          "recorded units are used. The `_full` arms differ from their parents only in the cap (same configurations, "
          "seeds, training, early stopping on half A, selection). tabpfn8_full: TabPFN v2, 8 estimators, no tuning, "
          f"on the uncapped training rows, at most {PFN_FULL_CAP} ({PFN_RULE}). A `_full` line enters the 9-task and "
          "29-task scopes only when it is complete on every binding task, and there takes the capped parent's cells "
          "on the tasks where the cap does not bind or which have no cap. Cap-effect rows compare each `_full` line "
          "with its capped parent on the binding tasks, regression errors put on the capped units' target scale "
          "(x sd_uncapped / sd_capped). One pass, exploratory, 3 seeds; every row is a descriptive reference, no "
          "decision rule. Test rows: every uncapped unit checked at run time that its validation and test rows equal "
          "the capped split's; the summary checks that the uncapped units agree and that the recorded capped digest "
          "equals the capped units' (splits.csv, split_kind uncapped)."]
    if not r7["present"]:
        return md + ["", "No round-7 unit yet: no rows."]
    for x in ROUND7_ARMS:
        n_miss = sum(1 for r in missing if r["kind"] == x)
        top = x if x == "tabpfn8_full" else lines_of(x)[0]
        state = ("no unit yet" if x not in r7["present"] else
                 f"read, {n_miss} (task, seed) cells missing, {'complete' if r7['complete'].get(top) else 'incomplete'}")
        md.append(f"- {x} ({ARMS[x]['device'].upper()} arm): {state}")
    md += ["", "| A | vs B | scope | tasks | W/T/L | GMR (A/B) | finite |", "|---|---|---|---:|---|---:|---:|"]
    md += [f"| {c['A']} | {c['B']} | {c['scope']} | {c['tasks']} | {c['wtl']} | {fmt(c['gmr'])} | {c['finite_tasks']} |"
           for c in r7["comps"]]
    return md
