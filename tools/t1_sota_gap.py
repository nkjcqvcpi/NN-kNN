"""Stage 0 diagnostic probes of the 2026-12-13 SOTA-gap plan (study sota_gap_20261213_r760).

Exploratory, our choice, not a PI decision (configs/t1/sota_gap_20261213/DECLARATION.md; plan
reports/2026-12-13-nnknn-vs-sota-diagnosis.md, section 4.1). Pure functions: model/t1/sota_gap.py. Every unit is
recorded under runs/t1/<study>/<probe>/<task>/<unit>/s<seed> (TensorBoard event files through model.common.tracking);
a complete unit with the same config is read back, never recomputed; the summary reads runs/ only and writes
results/t1/<study>/. Sub-commands, in the order a runner uses them:

    configs [--check]
        write (or compare) configs/t1/sota_gap_20261213/plan.json: tasks per probe, seeds, option grids, constants.
    run --probe PROBE --study S --tasks .. --seeds .. [--device auto|cuda|cpu]
        one job. PROBE is one of
          s0_7   TabPFN v2, 8 estimators, raw columns (--device cuda in the job line; cpu only on request), every task,
                 development seeds 20, 21 and evaluation seeds 50-52; validation and test predictions recorded.
          base   development seeds only: the all-case core nnknn_ac (the task's fixed allcase_fix_20261206 winner,
                 300 / 40, new units: the recorded cores exist on seeds 50-52 only) trained with the per-epoch
                 validation error and log loss recorded (S0-11); its adapter context (K = 128); the two local pair
                 random forests (leaf 5 / 20) on its K = 10 training retrievals; validation predictions and scores of
                 the 4 adapter options (leaf x res/ren) and of "none" (S0-9).
          s0_12  exact duplicates, noise floor, target skew per split (no training).
          s0_3   local linear correction on the base core's top-k cases (regression), with and without pair RF.
          s0_4   case replacement test of the base pair RF (random cases, deranged cases; 5 repeats each) and the
                 difference-only forest pairrf_diff.
          s0_10  cross-fitted pair RF: 5 fold cores (new units), forests on out-of-fold retrievals; and forests on
                 validation-half-A retrievals (scored on half B).
          s0_2   pair RF on ModernNCA-q's retrieval: the recorded native_baselines_20261208 winner refitted on the
                 development seeds (the refit units of that study kept no weights), its context, forests, scores.
          s0_6   TabPFN v2 (8 estimators, raw columns) on the base core's top-k cases per query, k in {32, 128,
                 512}, on at most 500 validation rows per split; the S0-7 TabPFN scored on the same rows.
        Probes after base read the base units and fail when they are missing (nothing of base is trained there).
    jobs --probe PROBE|summary --out FILE.jsonl [--study S] [--tasks ..]
        job lines for the r760 supervisor queue (name, cwd, argv, log, est_seconds, mem_gb). CPU probes: one line per
        (task, seed). s0_7 and s0_6: one sequential line over all their tasks and seeds with --device cuda (one
        TabPFN process on the shared GPU at a time; no GPU fails at start; a failing (task, seed) is reported and
        skipped, exit 1). Time one s0_6 task first (run --probe s0_6 --tasks tabarena_363681 --seeds 20) before
        queueing it. No dependencies: base before s0_3 / s0_4 / s0_6 / s0_10; s0_7 before s0_6; one file per probe.
    curves --study S [--tasks ..]
        S0-11 alone for the named tasks (default the three H10 tasks), read-only on runs/.
    summarize --study S
        reads runs/ only; writes results/t1/<study>/ (one csv and one md table per probe, summary.md, missing.csv).
        Every decision uses development-seed scoring rows; evaluation-seed numbers (S0-7 only) are written to their
        own reference file and enter no rule.

Stage 1 (tools/t1_sota_stage1.py; DECLARATION section 9) uses the same entry point; see the epilogue below.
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
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model.common import tracking  # noqa: E402
from model.t1 import records  # noqa: E402
from model.t1 import sota_gap as sg  # noqa: E402

DEFAULT_STUDY = sg.STUDY
PACK = REPO / "configs" / "t1" / "sota_gap_20261213"
DECLARATION = "configs/t1/sota_gap_20261213/DECLARATION.md"
STATUS = sg.STATUS
MNCA_STUDY = "native_baselines_20261208"   # recorded modernnca_q winners (seeds 50-52 evaluation units)
R760 = dict(cwd="/mnt/largedata/NN-KNN/neural-cbr", python="/mnt/largedata/NN-KNN/.venv/bin/python",
            logs="/mnt/largedata/NN-KNN/logs")
PROTOCOL = dict(version=1, declaration=DECLARATION, status="exploratory_our_choice_not_a_PI_decision")
K_RF = 10            # the pair forest's K (insert_clean / audit_ablate: unchanged)
K_CTX = 128          # base context: the largest local linear k
PFN_ESTIMATORS = 8
PFNRET_KS = (32, 128, 512)
PFNRET_CAP = 500
CKPT_SECONDS = 120.0
FORESTS = ("l0", "l1")
MODES = ("res", "ren")
RF_OPTIONS = tuple(f"{c}_{m}" for c in FORESTS for m in MODES)   # declared order = tie order
NONE = "none"
PROBES = ("s0_7", "base", "s0_12", "s0_3", "s0_4", "s0_10", "s0_2", "s0_6")
ROWS = ("all", "A", "B")
STAGE1_HELP = """Stage 1 arms (development seeds 20 and 21 only, 300 / 40, cross-seed selection; no evaluation seed):
    configs [--check] [--arm ARM ..]      stage1/<arm>.json: the declared configuration lists (ac and acd: the ac grid,
                                          32; ac_hyg: 100 random; wide: 32 random; wide_fact: 8 cells x 8 paired)
    timing --arm ARM --study S --device cpu|cuda
                                          3 configurations on tabarena_363681, 5 epochs: seconds per epoch, peak memory
    run --arm ARM --study S [--tasks ..] [--seeds ..] [--configs lo:hi] [--device cuda] [--finalist I]
                                          screen arms ac, acd, ac_hyg (CPU), wide, wide_fact (GPU); pair-RF arms ac_rf,
                                          wide_rf on the screen finalists (after the screen)
                                          round 2 (DECLARATION section 10): wide2, be (GPU), wide2_par (GPU, the
                                          recorded ModernNCA-q winner only; --source-runs), mnca_s1 (CPU); pair-RF arms
                                          wide2_rf, be_rf
                                          round 3 (DECLARATION section 13): be_pfn (GPU; TabPFN v2 on the top-k
                                          cases of the recorded be pick's retrieval, S0-6 mechanics; timing --arm
                                          be_pfn --device cuda times 20 rows of tabarena_363681 first)
                                          round 6 (DECLARATION section 16): bea (GPU; nnknn_bea = be plus a jointly
                                          trained adaptation step, the 32 be draws paired)
    jobs --arm ARM [--timing] --out FILE.jsonl
    summarize --stage 1 --study S         results/t1/<study>/stage1/ (choices, comparisons with the decision rules,
                                          timing, missing, screen_spread)
Stage 2 (tools/t1_sota_stage2.py; DECLARATION section 14; evaluation seeds 50-52, test rows):
    run --arm be_eval --study S [--tasks ..] [--seeds 50 51 52] [--configs lo:hi] --device cuda
                                          the 32 be configurations on all 29 tasks, trained as be screen units, with
                                          test predictions recorded
    timing --arm be_eval                  the be timing units (read back when recorded)
    jobs --arm be_eval [--timing] --out FILE.jsonl
    summarize --stage 2 --study S [--baselines ..]
                                          results/t1/<study>/stage2/ (be_eval_top5 / be_eval_pick1 vs the recorded
                                          evaluation-seed baselines on the test rows, split digests checked)
    round 5 (DECLARATION section 15; CPU arms, one thread):
    run --arm mnca_eval|tabm_eval|catboost_eval --study S [--tasks ..] [--seeds 50 51 52] [--configs lo:hi]
                                          the method's own 32-point native grid, fitted as native_baselines_20261208
                                          fits a trial, early stopping on validation half A of the seed
    timing --arm mnca_eval|tabm_eval|catboost_eval --study S
                                          timing units (mnca_eval: the mnca_s1 ones) and the scaled cost estimate
    jobs --arm mnca_eval|tabm_eval|catboost_eval [--timing] --out FILE.jsonl
                                          supervisor-queue CPU lines (task x seed x chunk of at most about 3 h)
    summarize --stage 2                   adds <arm>_top5 / <arm>_pick1 rows; an arm without units gives absent rows
    round 7 (DECLARATION section 17; the 3000-row training cap off, on the 5 tasks where it binds):
    run --arm be_eval_full|tabpfn8_full --study S [--tasks ..] [--seeds 50 51 52] --device cuda
    run --arm mnca_eval_full|tabm_eval_full|catboost_eval_full --study S [--tasks ..] [--seeds ..] [--configs lo:hi]
                                          the parent arm with the cap off (same configurations, seeds, training,
                                          selection); tabpfn8_full: TabPFN v2, 8 estimators, at most 10,000 rows
    timing --arm <arm>_full --study S [--device cuda]
                                          timing units on the largest uncapped task (seed 20), peak memory recorded
    jobs --arm <arm>_full [--timing] --out FILE.jsonl
    summarize --stage 2                   adds the round-7 rows (references only) when a round-7 unit exists
    round 9 (DECLARATION section 19; the matched all-case retest; CPU arms, one thread):
    run --arm ac_eval|aca_eval|ac_lt|aca_lt|aca_cut|aca_s1|aca_s4|aca_s8|aca_s16|aca_s32 --study S [--tasks ..]
        [--seeds 50 51 52] [--configs lo:hi]
                                          the arm's grid (aca_*: plus the task's audit penalties) under be_eval's
                                          protocol; tasks: all 29 (ac_eval, aca_eval), the 18 with at most 1,100
                                          training rows (ac_lt, aca_lt, aca_s*) or the two Zebra tasks (aca_cut)
    run --arm acv_s1|acv_s8|acv_s16|acu_s8|acu_s16 ...
                                          section 19.7 (F8): one vote per weight set (nnknn_aa_vote) or the uniform
                                          mixture (nnknn_aa_umix), the aca_sK grid and penalties, the 18 small tasks
    timing --arm <round-9 arm> --study S  3 ordinary units of the arm on one task (seed 50) and the scaled estimate
    jobs --arm <round-9 arm> [--timing] --out FILE.jsonl
                                          supervisor-queue CPU lines (task x seed x chunk of at most about 3 h)
    summarize --stage 2                   adds r9_*.csv and a round-9 section when a round-9 unit exists"""


def ll_options():
    return tuple(f"ll_k{k}_r{r:g}" for k in sg.LL_KS for r in sg.LL_RIDGES)


def llrf_options():
    return tuple(f"llrf_{o}_k{k}_r{r:g}" for o in RF_OPTIONS for k in sg.LL_KS for r in sg.LL_RIDGES)


# ============================================================================ tasks, data, units


def stems() -> tuple[str, ...]:
    from tools import t1_insert_clean as itc
    return itc.TASKS


def resolve_task(arg: str) -> str:
    from tools import t1_insert_clean as itc
    return itc.resolve_task(arg)


def task_type_of(stem: str) -> str:
    return sg.task_type_of(stem)


def task_info(stem: str) -> dict:
    """The task's fixed all-case winner (configs/t1/allcase_fix_20261206/<task>.yaml, family nnknn_ac)."""
    from tools import t1_insert_clean as itc
    c = itc.task_config(stem)
    return dict(task_type=task_type_of(stem), params=dict(c["params"]), cid=c["candidate_id"], epochs=c["epochs"],
                patience=c["patience"], torch_threads=c["torch_threads"],
                data=records.jsonable(dict(dataset=c["dataset"], splits=c["splits"])))


def load_data(stem: str, seed: int):
    from tools import t1_insert_clean as itc
    return itc.load_data(stem, int(seed))


def split_sha(data) -> str:
    from tools import t1_insert_clean as itc
    return itc.split_sha(data)


def probe_tasks(probe: str) -> tuple[str, ...]:
    """The declared task set of a probe (plan section 4.1)."""
    allt = stems()
    if probe in ("s0_3",):
        return tuple(t for t in allt if task_type_of(t) == "regression")
    if probe in ("s0_10",):
        return tuple(t for t in sg.FOCUS_GUARD if t in allt)
    if probe == "s0_2":
        return tuple(t for t in sg.FOCUS_GUARD if t in allt and t != "classification__tabarena_363702")
    return allt


def probe_seeds(probe: str) -> tuple[int, ...]:
    return sg.DEV_SEEDS + sg.EVAL_SEEDS if probe == "s0_7" else sg.DEV_SEEDS


def ukey(study, probe, stem, unit, seed):
    return records.key(study, probe, stem, unit, f"s{int(seed)}")


def identity(unit) -> dict:
    return dict(unit=unit.info.run_id, identity=tracking.config_identity(unit.config))


def numpy_state(value):
    if isinstance(value, torch.Tensor):
        return value.cpu().numpy()
    if isinstance(value, dict):
        return {k: numpy_state(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [numpy_state(v) for v in value]
    return value


def ensure(key, config, compute, root=None, checkpoint_seconds=None):
    """The complete unit ``key`` with ``config``: read back when recorded, else computed by ``compute(run)``."""
    unit = tracking.load_unit(key, config=config, root=root, arrays=False)
    if unit is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return unit
    started = time.perf_counter()
    kw = dict(checkpoint_every_seconds=checkpoint_seconds) if checkpoint_seconds else {}
    with tracking.open_run(key, config=config, root=root, **kw) as run:
        compute(run)
    print(f"[done] {key.run_id} ({time.perf_counter() - started:.1f}s)", flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


def require(key, root=None, what=""):
    """A complete unit of an earlier phase (any config); SystemExit when it is missing (never computed here)."""
    try:
        unit = tracking.load_unit(key, config=None, root=root, arrays=False)
    except tracking.TrackingError:
        unit = None
    if unit is None:
        raise SystemExit(f"missing unit {key.run_id}{': ' + what if what else ''}")
    return unit


def try_unit(key, root=None):
    try:
        return tracking.load_unit(key, config=None, root=root, arrays=False)
    except (FileNotFoundError, tracking.TrackingError):
        return None


def halves(data, seed):
    return sg.val_halves(data.y_val, data.task_type, seed)


def scores_of(pred, y, task, rows_sets: dict, base=None) -> dict:
    return {name: sg.score_rows(pred, y, task, rows, base) for name, rows in rows_sets.items()}


def row_sets(data, seed) -> dict:
    a, b = halves(data, seed)
    return {"all": None, "A": a, "B": b}


# ============================================================================ S0-7: TabPFN v2, raw columns


def run_s0_7(study, stem, seed, device, root=None):
    from model.t1 import native_baselines as nb
    data = load_data(stem, seed)
    task = data.task_type
    config = dict(probe="s0_7", role="tabpfn_raw", protocol=PROTOCOL, task=stem, seed=int(seed),
                  n_estimators=PFN_ESTIMATORS, inputs="raw_columns_ordinal_categoricals",
                  data=task_info(stem)["data"], max_train=sg.PFN_MAX_TRAIN)

    def compute(run):
        run.load_resume()
        view = nb.raw_view(data, seed)
        Xtr, Xva, Xte, cat_idx, enc = sg.raw_matrices(view)
        classes = data.num_classes if task == "classification" else None
        reason = sg.pfn_in_regime(len(Xtr), Xtr.shape[1], classes)
        if reason:
            raise ValueError(f"{stem} s{seed}: outside the TabPFN v2 regime: {reason}")
        dev = sg.resolve_device(device)
        t0 = time.perf_counter()
        model, info = sg.tabpfn_estimator(task, PFN_ESTIMATORS, seed, dev, cat_idx)
        model.fit(Xtr, data.y_train.numpy())
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pv = sg.tabpfn_predict(model, Xva, task, classes)
        pt = sg.tabpfn_predict(model, Xte, task, classes)
        rows = row_sets(data, seed)
        row = dict(task=stem, task_type=task, seed=int(seed), split_sha256=split_sha(data), n_train=len(Xtr),
                   n_val=len(Xva), n_test=len(Xte), n_features=int(Xtr.shape[1]), encoding=enc, fit_seconds=fit_s,
                   predict_seconds=time.perf_counter() - t0, **info,
                   val=scores_of(pv, data.y_val, task, rows), test=sg.score_rows(pt, data.y_test, task),
                   eval_seed=int(seed) in sg.EVAL_SEEDS)
        run.save_state("predictions", records.storable(dict(val=pv, test=pt, y_val=data.y_val.numpy(),
                                                            y_test=data.y_test.numpy())))
        run.log_record("row", records.jsonable(row))
        run.log_final(records.numeric(dict(val_error=row["val"]["all"]["err"], test_error=row["test"]["err"],
                                           fit_seconds=fit_s)))
    return ensure(ukey(study, "s0_7", stem, "pfn8", seed), config, compute, root)


# ============================================================================ base: core, context, forests, preds


def core_config(stem, seed, info):
    return dict(probe="base", role="core_with_curves", protocol=PROTOCOL, task=stem, seed=int(seed),
                family="nnknn_ac", candidate_id=info["cid"], parameters=records.jsonable(info["params"]),
                epochs=info["epochs"], patience=info["patience"], data=info["data"],
                torch_threads=info["torch_threads"])


def fit_core_unit(key, config, info, d, seed, root=None):
    """A recorded nnknn_ac core of ``d`` (dict of the grid: train / validation only) with its curves."""
    from tools import t1_grid_search as gs

    def compute(run):
        model, fit_info, _ = sg.fit_core_with_curves(info["params"], d, int(seed), info["epochs"], info["patience"],
                                                     gs.nnknn_core_settings, run)
        from model.t1 import insert_clean as ic
        val = ic.score(ic.predict(model, d["X_val"]), d["y_val"], d["task"])
        row = dict(n_train=int(len(d["y_train"])), n_val=int(len(d["y_val"])), best_epoch=fit_info["best_epoch"],
                   epochs_run=fit_info["epochs_run"], best_val_loss=fit_info["best_val"],
                   **{f"val_{k}": v for k, v in val.items()})
        run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=fit_info)))
        run.log_record("history", records.jsonable(fit_info["history"]))
        run.log_record("row", records.jsonable(row))
        run.log_final(records.numeric({k: v for k, v in row.items() if not isinstance(v, bool)}))
    return ensure(key, config, compute, root, checkpoint_seconds=CKPT_SECONDS)


def core_model(unit):
    from model.t1 import allcase_fix as acf
    return acf.from_state(unit.load_state("model"))


@torch.no_grad()
def topk_retrieval(model, X: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(top-k weights [B, k] float64, their case indices [B, k], total weight [B]) of an AllCaseFix core's
    retrieval of the rows ``X``, in row chunks of ``allcase_fix.eval_rows`` (the [B, N, D] distance tensor of one
    chunk stays within ``ELEMENT_BUDGET``; only the top k of each chunk is kept). Same weights as one
    ``retrieve(X)`` call; case indices are training rows in order."""
    from model.t1 import allcase_fix as acf
    base = model.base
    was = base.training
    base.eval()
    step = acf.eval_rows(model.case_count(), base.feature_dim)
    kk = min(int(k), model.case_count())
    wk, ik, tot = [], [], []
    for s in range(0, X.shape[0], step):
        w = model.retrieve(X[s:s + step])["weights"]
        v, i = w.topk(kk, dim=1)
        wk.append(v.double().cpu())
        ik.append(i.cpu())
        tot.append(w.double().sum(1).cpu())
    base.train(was)
    return torch.cat(wk).numpy(), torch.cat(ik).numpy(), torch.cat(tot).numpy()


def grid_dict(data, rows=None):
    sel = slice(None) if rows is None else torch.as_tensor(rows)
    return dict(X_train=data.X_train[sel], y_train=data.y_train[sel], X_val=data.X_val, y_val=data.y_val,
                task=data.task_type, classes=data.num_classes)


def run_core(study, stem, seed, root=None):
    info = task_info(stem)
    data = load_data(stem, seed)
    config = dict(core_config(stem, seed, info), split_sha256=split_sha(data))
    unit = fit_core_unit(ukey(study, "base", stem, "core", seed), config, info, grid_dict(data), seed, root)
    return unit, data


def ctx_unit(study, probe, stem, seed, name, retriever_of, data, K, source, root=None):
    """The adapter context (``allcase_pair_adapter.build_context``) of a retriever; unavailable (e.g. a class absent
    from the cases) is recorded as such."""
    from model.t1 import allcase_pair_adapter as adapter
    config = dict(probe=probe, role="context", protocol=PROTOCOL, task=stem, seed=int(seed), K=int(K), source=source)

    def compute(run):
        run.load_resume()
        try:
            context, reason = adapter.build_context(retriever_of(), data, K), None
        except ValueError as exc:
            context, reason = None, str(exc)
        if context is None:
            run.log_record("context", dict(available=False, reason=reason))
            return
        run.save_state("context", records.storable(context))
        run.log_record("context", dict(available=True, K=int(context["K"]), n_train=len(context["train"]["target"]),
                                       n_val=len(context["val"]["target"]),
                                       feature_dim=int(context["case_z"].shape[1]),
                                       val_topk_mass_mean=float(np.mean(context["val"]["mass"]))))
    return ensure(ukey(study, probe, stem, name, seed), config, compute, root)


def load_context(unit):
    if not records.record(unit, "context")["available"]:
        return None
    return numpy_state(unit.load_state("context"))


@functools.cache
def heuzi_pair():
    from tools import t1_insert_clean as itc
    return itc.heuzi_pair()


def forest_unit(study, probe, stem, seed, name, cid, ctx10, pairs, source, root=None):
    """One local pair random forest (Heuzi's settings ``cid``) on ``pairs`` (``fit_forest``, resumable)."""
    from model.t1.pairwise_training import fit_forest
    config = dict(probe=probe, role="pair_forest", protocol=PROTOCOL, task=stem, seed=int(seed), candidate=cid,
                  settings=heuzi_pair()[cid], source=source)

    def compute(run):
        model, info = fit_forest(ctx10, pairs(), heuzi_pair()[cid], seed=int(seed), run=run)
        run.save_state("model", records.pack(model))
        run.log_record("row", dict(n_pairs=int(len(pairs()["a"])), epochs_run=info["epochs_run"]))
    return ensure(ukey(study, probe, stem, name, seed), config, compute, root)


def rf_predictions(forests: dict, ctx10, part) -> dict:
    """{l0_res, l0_ren, l1_res, l1_ren}: the predictions of the forests in both modes on ``part``."""
    out = {}
    for cid, forest in forests.items():
        values = sg.case_values(forest, ctx10, part)
        for mode in MODES:
            out[f"{cid}_{mode}"] = sg.combine(ctx10, part, values, mode)
    return out


def preds_unit(study, probe, stem, seed, ctx_u, ctx10, forest_units, data, root=None, name="preds"):
    """Validation predictions and scores (rows all / A / B) of the 4 adapter options and of 'none' (the retrieval
    prediction p0_all)."""
    config = dict(probe=probe, role="option_predictions", protocol=PROTOCOL, task=stem, seed=int(seed),
                  context=identity(ctx_u), forests={c: identity(u) for c, u in forest_units.items()},
                  options=list(RF_OPTIONS) + [NONE])

    def compute(run):
        run.load_resume()
        forests = {c: records.unpack(u.load_state("model")) for c, u in forest_units.items()}
        part = ctx10["val"]
        preds = rf_predictions(forests, ctx10, part)
        preds[NONE] = np.asarray(part["p0_all"], dtype=np.float64)
        rows = row_sets(data, seed)
        task = data.task_type
        sc = {o: scores_of(p, part["target"], task, rows, part["p0_all"]) for o, p in preds.items()}
        run.save_state("val_predictions", records.storable(preds))
        run.save_state("halves", records.storable(dict(A=rows["A"], B=rows["B"])))
        run.log_record("scores", records.jsonable(sc))
    return ensure(ukey(study, probe, stem, name, seed), config, compute, root)


def adapter_stage(study, probe, stem, seed, retriever_of, data, source, root=None, K=K_CTX):
    """context (K) -> 2 forests on its K_RF truncation -> option predictions. Returns (ctx unit, preds unit) or
    (ctx unit, None) when the context is unavailable."""
    from model.t1.alternative_adaptation import retrieved_pairs
    cu = ctx_unit(study, probe, stem, seed, "ctx", retriever_of, data, K, source, root)
    ctx = load_context(cu)
    if ctx is None:
        return cu, None
    ctx10 = sg.truncate_context(ctx, min(K_RF, ctx["K"]))
    pairs = functools.cache(lambda: retrieved_pairs(ctx10))
    fus = {cid: forest_unit(study, probe, stem, seed, f"rf_{cid}", cid, ctx10, pairs, identity(cu), root)
           for cid in FORESTS}
    pu = preds_unit(study, probe, stem, seed, cu, ctx10, fus, data, root)
    return cu, pu


def run_base(study, stem, seed, root=None):
    from model.t1 import insert_clean as ic
    core_u, data = run_core(study, stem, seed, root)
    get = functools.cache(lambda: ic.Retriever(core_model(core_u)))
    adapter_stage(study, "base", stem, seed, get, data, dict(core=identity(core_u)), root)


def base_units(study, stem, seed, root=None):
    """(data, core unit, ctx unit, context, ctx10, forests {cid: unit}, preds unit) of a finished base job."""
    data = load_data(stem, seed)
    core_u = require(ukey(study, "base", stem, "core", seed), root, "run --probe base first")
    cu = require(ukey(study, "base", stem, "ctx", seed), root, "run --probe base first")
    ctx = load_context(cu)
    if ctx is None:
        return data, core_u, cu, None, None, {}, None
    ctx10 = sg.truncate_context(ctx, min(K_RF, ctx["K"]))
    fus = {c: require(ukey(study, "base", stem, f"rf_{c}", seed), root, "run --probe base first") for c in FORESTS}
    pu = require(ukey(study, "base", stem, "preds", seed), root, "run --probe base first")
    if records.record(core_u, "row").get("n_val") != len(data.y_val):
        raise AssertionError(f"{stem} s{seed}: the base core was trained on another split")
    return data, core_u, cu, ctx, ctx10, fus, pu


# ============================================================================ S0-12: duplicates, floor, skew


def run_s0_12(study, stem, seed, root=None):
    data = load_data(stem, seed)
    config = dict(probe="s0_12", role="duplicates", protocol=PROTOCOL, task=stem, seed=int(seed),
                  data=task_info(stem)["data"], split_sha256=split_sha(data))

    def compute(run):
        run.load_resume()
        task = data.task_type
        Xtr, ytr = data.X_train.numpy(), data.y_train.numpy()
        val = sg.duplicate_stats(Xtr, ytr, data.X_val.numpy(), data.y_val.numpy(), task)
        test = sg.duplicate_stats(Xtr, ytr, data.X_test.numpy(), data.y_test.numpy(), task)
        row = dict(task=stem, task_type=task, seed=int(seed), **{f"val_{k}": v for k, v in val.items()},
                   test_dup_share=test["test_dup_share"], test_dup_label_disagree=test["test_dup_label_disagree"],
                   y_skew=sg.skewness(ytr) if task == "regression" else None,
                   majority_share=float(np.bincount(ytr.astype(np.int64)).max() / len(ytr))
                   if task == "classification" else None)
        run.log_record("row", records.jsonable(row))
        run.log_final(records.numeric({k: v for k, v in row.items() if v is not None and not isinstance(v, bool)}))
    return ensure(ukey(study, "s0_12", stem, "dup", seed), config, compute, root)


# ============================================================================ S0-3: local linear


def run_s0_3(study, stem, seed, root=None):
    if task_type_of(stem) != "regression":
        raise SystemExit(f"s0_3 is for regression tasks; {stem} is not")
    data, core_u, cu, ctx, ctx10, fus, pu = base_units(study, stem, seed, root)
    if ctx is None:
        raise SystemExit(f"{stem} s{seed}: the base context is unavailable")
    config = dict(probe="s0_3", role="local_linear", protocol=PROTOCOL, task=stem, seed=int(seed),
                  context=identity(cu), preds=identity(pu), ks=list(sg.LL_KS), ridges=list(sg.LL_RIDGES))

    def compute(run):
        run.load_resume()
        rf = numpy_state(pu.load_state("val_predictions"))
        part = ctx["val"]
        y, task = part["target"], data.task_type
        rows = row_sets(data, seed)
        preds, sc = {}, {}
        for k in sg.LL_KS:
            if k > ctx["K"]:
                continue
            for r in sg.LL_RIDGES:
                p0k, corr = sg.local_linear(ctx, part, k, r)
                preds[f"ll_k{k}_r{r:g}"] = p0k + corr
                for o in RF_OPTIONS:
                    preds[f"llrf_{o}_k{k}_r{r:g}"] = np.asarray(rf[o], dtype=np.float64) + corr
        for o, p in preds.items():
            sc[o] = scores_of(p, y, task, rows, part["p0_all"])
        run.save_state("val_predictions", records.storable({k: v.astype(np.float32) for k, v in preds.items()}))
        run.log_record("scores", records.jsonable(sc))
    return ensure(ukey(study, "s0_3", stem, "ll", seed), config, compute, root)


# ============================================================================ S0-4: replacement test, diff forest


def run_s0_4(study, stem, seed, root=None):
    from model.t1.alternative_adaptation import retrieved_pairs
    data, core_u, cu, ctx, ctx10, fus, pu = base_units(study, stem, seed, root)
    if ctx is None:
        raise SystemExit(f"{stem} s{seed}: the base context is unavailable")
    task = data.task_type
    config = dict(probe="s0_4", role="case_replacement", protocol=PROTOCOL, task=stem, seed=int(seed),
                  context=identity(cu), forests={c: identity(u) for c, u in fus.items()}, K=int(ctx10["K"]),
                  repeats=sg.PERM_REPEATS, kinds=["rand", "der"])

    def perm(run):
        run.load_resume()
        forests = {c: records.unpack(u.load_state("model")) for c, u in fus.items()}
        part = ctx10["val"]
        n_cases = len(ctx10["case_z"])
        rows = row_sets(data, seed)
        sc = {}
        for r in range(sg.PERM_REPEATS):
            for kind in ("rand", "der"):
                new = sg.random_cases(len(part["indices"]), ctx10["K"], n_cases, seed, r) if kind == "rand" else \
                    sg.deranged_cases(part["indices"], seed, r)
                swapped = sg.replace_cases(ctx10, part, new)
                sc[f"{NONE}__{kind}{r}"] = scores_of(swapped["p0_all"], part["target"], task, rows)
                for o, p in rf_predictions(forests, ctx10, swapped).items():
                    sc[f"{o}__{kind}{r}"] = scores_of(p, part["target"], task, rows)
        run.log_record("scores", records.jsonable(sc))
    pu4 = ensure(ukey(study, "s0_4", stem, "perm", seed), config, perm, root)

    dconfig = dict(probe="s0_4", role="pairrf_diff", protocol=PROTOCOL, task=stem, seed=int(seed),
                   context=identity(cu), settings={c: heuzi_pair()[c] for c in FORESTS}, features="[a-b, y_c]")

    def diff(run):
        run.load_resume()
        pairs = retrieved_pairs(ctx10)
        part = ctx10["val"]
        rows = row_sets(data, seed)
        sc, models = {}, {}
        for cid in FORESTS:
            forest = sg.fit_diff_forest(ctx10, pairs, heuzi_pair()[cid], int(seed))
            models[cid] = forest
            values = sg.diff_values(forest, ctx10, part)
            for mode in MODES:
                p = sg.combine(ctx10, part, values, mode)
                sc[f"diff_{cid}_{mode}"] = scores_of(p, part["target"], task, rows, part["p0_all"])
        run.save_state("model", records.pack(models))
        run.log_record("scores", records.jsonable(sc))
    du = ensure(ukey(study, "s0_4", stem, "diff", seed), dconfig, diff, root)
    return pu4, du


# ============================================================================ S0-10: cross-fitting


def run_s0_10(study, stem, seed, root=None):
    data, core_u, cu, ctx, ctx10, fus, pu = base_units(study, stem, seed, root)
    if ctx is None:
        raise SystemExit(f"{stem} s{seed}: the base context is unavailable")
    info = task_info(stem)
    task = data.task_type
    fold = sg.folds(data.y_train, task, seed)
    per_fold = {}
    for j in range(sg.N_FOLDS):
        keep = np.flatnonzero(fold != j)
        q = np.flatnonzero(fold == j)
        config = dict(core_config(stem, seed, info), probe="s0_10", role=f"fold_core_{j}", fold=j,
                      n_folds=sg.N_FOLDS, fold_salt=sg.FOLD_SALT, split_sha256=split_sha(data))
        u = fit_core_unit(ukey(study, "s0_10", stem, f"core_f{j}", seed), config, info, grid_dict(data, keep), seed,
                          root)
        per_fold[j] = (u, keep, q)

    oconfig = dict(probe="s0_10", role="oof_retrieval", protocol=PROTOCOL, task=stem, seed=int(seed), K=K_RF,
                   folds={j: identity(u) for j, (u, _, _) in per_fold.items()}, context=identity(cu))

    def oof(run):
        run.load_resume()
        got = {}
        for j, (u, keep, q) in per_fold.items():
            wk, ik, total = topk_retrieval(core_model(u), data.X_train[torch.as_tensor(q)], K_RF)
            got[j] = dict(rows=q, subset=keep, indices=ik, w_raw=wk, total=total)
        part = sg.oof_part(ctx10["train"], fold, got)
        run.save_state("train_part", records.storable({k: part[k] for k in ("indices", "w_raw", "total", "weights",
                                                                              "mass")}))
        run.log_record("row", dict(oof_topk_mass_mean=float(np.mean(part["mass"])),
                                   in_sample_topk_mass_mean=float(np.mean(ctx10["train"]["mass"]))))
    ou = ensure(ukey(study, "s0_10", stem, "oof", seed), oconfig, oof, root)
    oof_part = dict(ctx10["train"], **numpy_state(ou.load_state("train_part")))
    ctx_oof = dict(ctx10, train=oof_part)
    a, b = halves(data, seed)
    pairs_cf = functools.cache(lambda: sg.part_pairs(ctx_oof, oof_part))
    pairs_va = functools.cache(lambda: sg.part_pairs(ctx10, ctx10["val"], a))
    fu = {}
    for cid in FORESTS:
        fu[f"cf_{cid}"] = forest_unit(study, "s0_10", stem, seed, f"cf_{cid}", cid, ctx10, pairs_cf, identity(ou),
                                      root)
        fu[f"va_{cid}"] = forest_unit(study, "s0_10", stem, seed, f"va_{cid}", cid, ctx10, pairs_va,
                                      dict(context=identity(cu), rows="val_half_A"), root)
    pconfig = dict(probe="s0_10", role="option_predictions", protocol=PROTOCOL, task=stem, seed=int(seed),
                   forests={k: identity(u) for k, u in fu.items()}, context=identity(cu))

    def preds(run):
        run.load_resume()
        part = ctx10["val"]
        rows = row_sets(data, seed)
        sc = {}
        for arm in ("cf", "va"):
            forests = {cid: records.unpack(fu[f"{arm}_{cid}"].load_state("model")) for cid in FORESTS}
            for o, p in rf_predictions(forests, ctx10, part).items():
                sc[f"{arm}_{o}"] = scores_of(p, part["target"], task, rows, part["p0_all"])
        run.log_record("scores", records.jsonable(sc))
    return ensure(ukey(study, "s0_10", stem, "preds", seed), pconfig, preds, root)


# ============================================================================ S0-2: pair RF on ModernNCA-q


def mnca_winner(stem: str, root=None) -> tuple[str, dict]:
    """(candidate id, parameters) of the recorded modernnca_q winner: the single candidate directory of the task's
    evaluation stage in study native_baselines_20261208 (one directory listed, not a recursive scan), its trial."""
    base = records.unit_tree(MNCA_STUDY, stem, "modernnca_q", "evaluation", root=root)
    if not base.is_dir():
        raise FileNotFoundError(f"no recorded modernnca_q evaluation of {stem} under {base}")
    cids = sorted(p.name for p in base.iterdir() if p.is_dir())
    if len(cids) != 1:
        raise AssertionError(f"{stem}: expected one modernnca_q evaluation candidate, found {cids}")
    for s in sg.EVAL_SEEDS:  # the winner's config only; no test number is read
        path = records.trial_unit(MNCA_STUDY, stem, "modernnca_q", "evaluation", cids[0], s, root)
        try:
            trial = records.unordered(tracking.load_run(path, arrays=False).record("trial"))
        except tracking.TrackingError:
            continue
        return cids[0], dict(trial["parameters"])
    raise FileNotFoundError(f"{stem}: no complete modernnca_q evaluation unit to read the winner from")


def run_s0_2(study, stem, seed, root=None, mnca_root=None):
    from model.t1 import native_baselines as nb
    from tools import t1_grid_search as gs
    data = load_data(stem, seed)
    cid, params = mnca_winner(stem, mnca_root or root)
    info = task_info(stem)
    epochs, patience = info["epochs"], info["patience"]
    config = dict(probe="s0_2", role="modernnca_q_dev_refit", protocol=PROTOCOL, task=stem, seed=int(seed),
                  family="modernnca_q", source_study=MNCA_STUDY, candidate_id=cid,
                  parameters=records.jsonable(params), epochs=epochs, patience=patience, data=info["data"],
                  split_sha256=split_sha(data))

    def fit(run):
        run.load_resume()
        allowed = dict(grid_dict(data), numeric_columns=gs.numeric_column_count(data, seed))
        if allowed["numeric_columns"] == 0:
            raise SystemExit(f"{stem}: no numeric column (modernnca_q equals modernnca; declared not applicable)")
        model, fi = nb.fit("modernnca_q", params, allowed, int(seed), epochs, patience, gs.numeric_metrics)
        pred = nb.predict(model, data.X_val)
        val = sg.score_rows(pred, data.y_val, data.task_type)
        run.save_state("model", records.pack(model))
        run.log_record("row", records.jsonable(dict(best_epoch=fi.get("best_epoch"), epochs_run=fi.get("epochs_run"),
                                                    val=val)))
    mu = ensure(ukey(study, "s0_2", stem, "mnca", seed), config, fit, root, checkpoint_seconds=None)

    def retriever():
        model = records.unpack(mu.load_state("model"))
        return sg.MncaRetriever(model, data.X_train, data.y_train, data.task_type, data.num_classes)
    return adapter_stage(study, "s0_2", stem, seed, retriever, data, dict(mnca=identity(mu)), root, K=K_RF)


# ============================================================================ S0-6: TabPFN on retrieved cases


def run_s0_6(study, stem, seed, device, root=None):
    from model.t1 import native_baselines as nb
    data = load_data(stem, seed)
    core_u = require(ukey(study, "base", stem, "core", seed), root, "run --probe base first")
    pfn_u = require(ukey(study, "s0_7", stem, "pfn8", seed), root, "run --probe s0_7 first")
    task = data.task_type
    rows = sg.query_subsample(len(data.y_val), seed, PFNRET_CAP)
    config = dict(probe="s0_6", role="tabpfn_on_retrieved", protocol=PROTOCOL, task=stem, seed=int(seed),
                  core=identity(core_u), s0_7=identity(pfn_u), ks=list(PFNRET_KS), query_cap=PFNRET_CAP,
                  n_estimators=PFN_ESTIMATORS, query_salt=sg.QUERY_SALT)

    def compute(run):
        resumed = run.load_resume()
        done = numpy_state(dict(resumed.state["done"])) if resumed is not None else {}
        view = nb.raw_view(data, seed)
        Xtr, Xva, _, cat_idx, _ = sg.raw_matrices(view)
        ytr = data.y_train.numpy()
        classes = data.num_classes if task == "classification" else None
        _, order, _ = topk_retrieval(core_model(core_u), data.X_val[torch.as_tensor(rows)], max(PFNRET_KS))
        kmax = order.shape[1]
        dev = sg.resolve_device(device)
        model, info = sg.tabpfn_estimator(task, PFN_ESTIMATORS, seed, dev, cat_idx)
        for step, k in enumerate(PFNRET_KS):
            if str(k) in done:
                continue
            kk = min(k, kmax)
            out = []
            t0 = time.perf_counter()
            for qi, q in enumerate(rows):
                idx = order[qi, :kk]
                const = sg.constant_context(ytr[idx], task, classes)
                if const is not None:
                    out.append(const.reshape(1, -1))
                    continue
                model.fit(Xtr[idx], ytr[idx])
                out.append(sg.tabpfn_predict(model, Xva[q:q + 1], task, classes))
            done[str(k)] = dict(pred=np.concatenate(out), seconds=time.perf_counter() - t0, k_used=kk)
            run.save_resume(dict(done=records.storable(done)), step=step)
        full = numpy_state(pfn_u.load_state("predictions"))["val"]
        y = data.y_val.numpy()
        sub = {"sub": rows}
        sc = {f"pfnret_k{k}": scores_of(done[str(k)]["pred"], y[rows], task, {"sub": None}) for k in PFNRET_KS}
        sc["pfn_full"] = scores_of(full, y, task, sub)
        run.save_state("predictions", records.storable(dict(rows=rows, **{f"k{k}": done[str(k)]["pred"]
                                                                            for k in PFNRET_KS})))
        run.log_record("scores", records.jsonable(sc))
        run.log_record("row", records.jsonable(dict(n_rows=len(rows), device=dev, **{
            f"seconds_k{k}": done[str(k)]["seconds"] for k in PFNRET_KS}, **{
            f"k_used_{k}": done[str(k)]["k_used"] for k in PFNRET_KS})))
    return ensure(ukey(study, "s0_6", stem, "pfnret", seed), config, compute, root)


# ============================================================================ run


def planned_units(probe):
    if probe == "s0_7":
        return [("s0_7", "pfn8")]
    if probe == "base":
        return [("base", u) for u in ("core", "ctx", "rf_l0", "rf_l1", "preds")]
    if probe == "s0_12":
        return [("s0_12", "dup")]
    if probe == "s0_3":
        return [("s0_3", "ll")]
    if probe == "s0_4":
        return [("s0_4", "perm"), ("s0_4", "diff")]
    if probe == "s0_10":
        return [("s0_10", u) for u in [f"core_f{j}" for j in range(sg.N_FOLDS)] + ["oof", "cf_l0", "cf_l1", "va_l0",
                                                                                     "va_l1", "preds"]]
    if probe == "s0_2":
        return [("s0_2", u) for u in ("mnca", "ctx", "rf_l0", "rf_l1", "preds")]
    if probe == "s0_6":
        return [("s0_6", "pfnret")]
    raise ValueError(probe)


def cmd_run(a) -> int:
    tasks = list(dict.fromkeys(resolve_task(t) for t in a.tasks)) if a.tasks else list(probe_tasks(a.probe))
    seeds = [int(s) for s in a.seeds] if a.seeds else list(probe_seeds(a.probe))
    if a.probe != "s0_7":
        bad = [s for s in seeds if s not in sg.DEV_SEEDS]
        if bad:
            raise SystemExit(f"{a.probe} runs on the development seeds {sg.DEV_SEEDS} only (declared); got {bad}")
    outside = [t for t in tasks if t not in probe_tasks(a.probe)]
    if outside:
        raise SystemExit(f"{a.probe}: tasks outside its declared set: {outside}")
    records.check_study(a.study, a.root)
    records.check_unit_paths(a.study, [(p, t, u, f"s{s}") for t in tasks for p, u in planned_units(a.probe)
                                       for s in seeds], a.root)
    torch.set_num_threads(a.threads)
    if a.probe in GPU_PROBES:
        sg.resolve_device(a.device)   # --device cuda without a visible GPU stops here, before any unit
    failed = []
    for stem in tasks:
        for seed in seeds:
            if a.probe in GPU_PROBES and len(tasks) * len(seeds) > 1:
                # the sequential TabPFN job: one failing (task, seed) (e.g. CUDA out of memory on the shared GPU)
                # leaves its unit unfinished and the job goes on; finished units are read back on a rerun
                try:
                    (run_s0_7 if a.probe == "s0_7" else run_s0_6)(a.study, stem, seed, a.device, a.root)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    failed.append(f"{stem} s{seed}: {type(exc).__name__}: {exc}")
                continue
            if a.probe == "s0_7":
                run_s0_7(a.study, stem, seed, a.device, a.root)
            elif a.probe == "base":
                run_base(a.study, stem, seed, a.root)
            elif a.probe == "s0_12":
                run_s0_12(a.study, stem, seed, a.root)
            elif a.probe == "s0_3":
                run_s0_3(a.study, stem, seed, a.root)
            elif a.probe == "s0_4":
                run_s0_4(a.study, stem, seed, a.root)
            elif a.probe == "s0_10":
                run_s0_10(a.study, stem, seed, a.root)
            elif a.probe == "s0_2":
                run_s0_2(a.study, stem, seed, a.root, a.source_runs)
            elif a.probe == "s0_6":
                run_s0_6(a.study, stem, seed, a.device, a.root)
    for f in failed:
        print(f"[failed] {f}", file=sys.stderr, flush=True)
    return 1 if failed else 0


# ============================================================================ configs (plan.json)


def plan() -> dict:
    return dict(study=DEFAULT_STUDY, status=STATUS, declaration=DECLARATION,
                plan="reports/2026-12-13-nnknn-vs-sota-diagnosis.md",
                dev_seeds=list(sg.DEV_SEEDS), eval_seeds=list(sg.EVAL_SEEDS),
                eval_seed_arms=["s0_7 (TabPFN v2, 8 estimators, raw columns)"],
                tasks={p: list(probe_tasks(p)) for p in PROBES},
                focus12=list(sg.FOCUS12), guard4=list(sg.GUARD4), family_A=list(sg.FAMILY_A),
                family_B=list(sg.FAMILY_B), family_C=list(sg.FAMILY_C), h10_tasks=list(sg.H10_TASKS),
                selection=dict(rule="cross_seed", select="seed s' rows", score="seed s rows", seeds=list(sg.DEV_SEEDS),
                               tie_order="error, loss, declared option order", halves_salt=sg.HALF_SALT),
                options=dict(rf4=list(RF_OPTIONS), rf5=list(RF_OPTIONS) + [NONE], ll=list(ll_options()) + [NONE],
                             ll_rf=list(llrf_options()) + [NONE], pfnret=[f"pfnret_k{k}" for k in PFNRET_KS]),
                constants=dict(K_rf=K_RF, K_ctx=K_CTX, ll_ks=list(sg.LL_KS), ll_ridges=list(sg.LL_RIDGES),
                               perm_repeats=sg.PERM_REPEATS, n_folds=sg.N_FOLDS, pfn_estimators=PFN_ESTIMATORS,
                               pfn_max_train=sg.PFN_MAX_TRAIN, pfnret_ks=list(PFNRET_KS), pfnret_query_cap=PFNRET_CAP,
                               pair_forest=dict(heuzi_pair())),
                thresholds=THRESHOLDS)


THRESHOLDS = dict(s0_2=dict(helps=0.97, no_gain=0.99), s0_3=dict(holds=0.95, not_main=0.99),
                  s0_4=dict(bypass=1.02, cases_matter=1.10), s0_6=dict(route=1.00, abandon=1.05),
                  s0_9=dict(gmr=0.99, worse_sd=1.0), s0_10=dict(gmr=0.97, dir_drop_pp=5.0),
                  s0_11=dict(tasks_needed=2), s0_12=dict(rho=0.5, near_floor=1.10, min_groups=20))


def cmd_configs(a) -> int:
    path = PACK / "plan.json"
    text = json.dumps(plan(), indent=1, default=float) + "\n"
    if a.check:
        if not path.is_file() or path.read_text() != text:
            print(f"{path} differs from the generated plan", file=sys.stderr)
            return 1
        print(f"{path} is current", file=sys.stderr)
        return 0
    PACK.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path}", file=sys.stderr)
    return 0


# ============================================================================ jobs


def _sizes(stem):
    from tools import t1_audit_ablate as aa
    return aa.SIZES.get(stem, (1000, 20, 120, 20, 1.5))


def _nval(stem):
    from tools import t1_native_baselines as nbt
    return nbt.SIZES.get(stem, (1000, 300, 10, 0, 1))[1]


def _rf_seconds(stem):
    """Two local pair forests on K = 10 retrievals (the audit tool's estimate)."""
    n, D, _, ev, _ = _sizes(stem)
    Dc = D if task_info(stem)["params"]["representation"] == "raw" else 16
    return 1.1 * 5.5e-5 * 3 * Dc * 2 * 10 * 2 * n


def job_estimate(probe, stem) -> tuple[int, float]:
    """(est_seconds, mem_gb) of one job: an estimate, not measured (fit seconds of nnknn_ac recorded on r760 in
    allcase_fix_20261206_r760; the rest scaled from them)."""
    n, D, fit, ev, rss = _sizes(stem)
    nv = _nval(stem)
    rf = _rf_seconds(stem)
    if probe == "s0_7":
        return int(5 * (30 + 0.02 * n)), max(4.0, 2 * rss)
    if probe == "base":  # core (+30%: the per-epoch validation pass) + context + forests + options
        return int(round(1.5 * (1.3 * fit + 2 * ev + rf + 30), -1)), max(2.0, 1.5 * (rss + 128 * nv * 8 * 3 / 1e9))
    if probe == "s0_12":
        return 60, max(2.0, rss)
    if probe == "s0_3":
        return int(round(60 + 1.5 * nv * 12 * 3e-3, -1)), max(2.0, 1.5 * rss)
    if probe == "s0_4":  # 2 diff forests + 2 x 5 replacements x 2 forests x (n_val x K x 2) pair predictions
        passes = 2 * sg.PERM_REPEATS * 2 * nv * K_RF * 2 / 1e5   # about 1e5 pair predictions per second (assumed)
        return int(round(1.5 * (2 * rf + passes + 60), -1)), max(2.0, 1.5 * rss)
    if probe == "s0_10":
        return int(round(1.5 * (5 * 0.8 * 1.3 * fit + 5 * ev + 2 * rf + 60), -1)), max(2.0, 1.5 * rss)
    if probe == "s0_2":
        from tools import t1_native_baselines as nbt
        hours = nbt.MODERNNCA_ACCEL_HOURS.get(stem, 0.8)
        one_fit = hours * 3600 * nbt.ACCEL_TO_R760 * 110 / nbt.EPOCHS_PER_JOB
        return int(round(1.5 * (one_fit + rf + 60), -1)), max(2.0, 1.5 * rss)
    if probe == "s0_6":
        return int(round(60 + min(PFNRET_CAP, nv) * len(PFNRET_KS) * 0.3, -1)), max(4.0, 2 * rss)
    raise ValueError(probe)


GPU_PROBES = ("s0_7", "s0_6")


def job_lines(probe, study=DEFAULT_STUDY, tasks=None) -> list[dict]:
    """Job lines of a probe. CPU probes: one line per (task, seed). TabPFN probes (GPU_PROBES): ONE sequential line
    over all the tasks and seeds with ``--device cuda``, so at most one TabPFN process uses the shared H100 at a time
    (the supervisor's budget counts CPUs, not GPU memory) and a missing GPU fails at start instead of falling back to
    a one-thread CPU run."""
    py, cwd, logs = R760["python"], R760["cwd"], R760["logs"]
    if probe == "summary":
        return [dict(name="sg_summary", cwd=cwd, argv=[py, "tools/t1_sota_gap.py", "summarize", "--study", study],
                     log=f"{logs}/{study}/summary.log", est_seconds=1800, mem_gb=8)]
    tasks = list(tasks) if tasks else list(probe_tasks(probe))
    seeds = probe_seeds(probe)
    if probe in GPU_PROBES:
        per = 1 if probe == "s0_7" else len(seeds)   # job_estimate of s0_7 covers its 5 seeds, of s0_6 one seed
        est = [(per * e, m) for e, m in (job_estimate(probe, stem) for stem in tasks)]
        tag = f"seq{len(tasks)}"
        argv = [py, "tools/t1_sota_gap.py", "run", "--probe", probe, "--study", study, "--tasks", *tasks,
                "--seeds", *map(str, seeds), "--device", "cuda"]
        return [dict(name=f"sg_{probe}_{tag}", cwd=cwd, argv=argv, log=f"{logs}/{study}/{probe}__{tag}.log",
                     est_seconds=int(sum(e for e, _ in est)), mem_gb=int(math.ceil(max(m for _, m in est))))]
    out = []
    for stem in tasks:
        est, mem = job_estimate(probe, stem)
        for s in seeds:
            argv = [py, "tools/t1_sota_gap.py", "run", "--probe", probe, "--study", study, "--tasks", stem,
                    "--seeds", str(s)]
            out.append(dict(name=f"sg_{probe}_{stem}_s{s}", cwd=cwd, argv=argv,
                            log=f"{logs}/{study}/{probe}__{stem}__s{s}.log", est_seconds=int(est),
                            mem_gb=int(math.ceil(mem))))
    out.sort(key=lambda j: (-j["est_seconds"], j["name"]))
    return out


def cmd_jobs(a) -> int:
    tasks = [resolve_task(t) for t in a.tasks] if a.tasks else None
    lines = job_lines(a.probe, a.study, tasks)
    names = [j["name"] for j in lines]
    if len(names) != len(set(names)):
        raise AssertionError("duplicate job names")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(j) + "\n" for j in lines))
    hours = sum(j["est_seconds"] for j in lines) / 3600
    kind = "GPU-h, one sequential job" if a.probe in GPU_PROBES else "CPU-h"
    print(f"{len(lines)} jobs, {hours:.1f} {kind} estimated (not measured), peak "
          f"{max((j['mem_gb'] for j in lines), default=0)} GB per job -> {a.out}", file=sys.stderr)
    return 0


# ============================================================================ summarize


def unit_scores(study, probe, stem, unit, seeds, root=None, record="scores"):
    """{seed: scores record} of the complete units, and the missing (task, unit, seed)."""
    got, missing = {}, []
    for s in seeds:
        u = try_unit(ukey(study, probe, stem, unit, s), root)
        if u is None:
            missing.append(dict(probe=probe, task=stem, unit=unit, seed=s))
            continue
        got[s] = records.unordered(u.record(record))
    return got, missing


def cell(score) -> dict:
    # the key is "test_error" because tools/t1_pair_gate.compare reads that name; the value here is the
    # VALIDATION error of the scoring rows (development seeds), never a test-set number
    return dict(test_error=float(score["err"]), n=int(score["n"]), wrong=score.get("wrong"))


def gmr_wtl(cells, a, b, tasks, seeds=sg.DEV_SEEDS) -> dict:
    """W/T/L and GMR of arm a vs arm b (``tools/t1_pair_gate.compare``: classification ties exact on wrong counts,
    the 0.5/n offset; regression ties |d| <= 1e-9). A GMR < 1 means a is better. On the scoring rows."""
    from tools.t1_pair_gate import compare
    c = compare(cells, task_type_of, a, b, tasks, tuple(seeds))
    return {k: v for k, v in c.items() if k != "per_task"} | dict(per_task=c["per_task"])


def arm_cells(cells, arm, stem, chosen: dict):
    cells.setdefault((arm, stem), {}).update({s: cell(v) for s, v in chosen.items()})


def _f(x, d=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return format(x, f".{d}f") if isinstance(x, float) else str(x)


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def comparison_md(title, comps):
    md = [f"### {title}", "", "| A | vs B | scope | tasks | W/T/L | GMR (A/B) |", "|---|---|---|---:|---|---:|"]
    md += [f"| {c['A']} | {c['B']} | {c['scope']} | {c['tasks']} | {c['wtl']} | {_f(c['gmr'])} |" for c in comps]
    return md + [""]


def selections(cells_scores, options, rows="all", score_rows=None):
    """cross_seed per task: {task: {seed: chosen}} for the tasks with both seeds."""
    out = {}
    for stem, by_seed in cells_scores.items():
        if all(s in by_seed for s in sg.DEV_SEEDS):
            try:
                out[stem] = sg.cross_seed(by_seed, options, rows, score_rows or rows)
            except ValueError:
                continue
    return out


def merged(*dicts_by_seed):
    """Merge {seed: {option: rows}} dicts (later ones add options)."""
    out = {}
    for d in dicts_by_seed:
        for s, v in d.items():
            out.setdefault(s, {}).update(v)
    return out


def s0_11_rows(study, tasks, root=None, seeds=sg.DEV_SEEDS):
    """S0-11 per unit (read-only): the base cores' recorded curves (TensorBoard steps val_loss, val_error,
    val_wrong) -> ``stopping_mismatch``. Returns (rows, {task: [drops_after per seed]}, missing)."""
    rows, mism, missing = [], {}, []
    for stem in tasks:
        for s in seeds:
            u = try_unit(ukey(study, "base", stem, "core", s), root)
            if u is None:
                missing.append(dict(probe="s0_11", task=stem, unit="core", seed=s))
                continue
            curves = {k: dict(u.series(k)) for k in ("val_loss", "val_error", "val_wrong")}
            ep = sorted(set(curves["val_loss"]) & set(curves["val_error"]))
            if not ep:
                missing.append(dict(probe="s0_11", task=stem, unit="core curves", seed=s))
                continue
            best = records.record(u, "row").get("best_epoch")
            m = sg.stopping_mismatch(ep, [curves["val_loss"][e] for e in ep], [curves["val_error"][e] for e in ep],
                                     [curves["val_wrong"][e] for e in ep] if curves["val_wrong"] else None, best)
            rows.append(dict(task=stem, seed=s, h10_task=stem in sg.H10_TASKS, **m))
            mism.setdefault(stem, []).append(m["drops_after"])
    return rows, mism, missing


def cmd_curves(a) -> int:
    """S0-11 for the named tasks only (read-only on runs/): prints the table, writes results/t1/<study>/s0_11_<n>.csv."""
    tasks = list(dict.fromkeys(resolve_task(t) for t in a.tasks)) if a.tasks else list(sg.H10_TASKS)
    records.check_study(a.study, a.root)
    rows, _, missing = s0_11_rows(a.study, tasks, a.root)
    out = Path(a.out) if a.out else records.RESULTS / "t1" / a.study
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / f"s0_11_{len(tasks)}tasks.csv", rows)
    for r in rows:
        print(f"{r['task']} s{r['seed']}: loss min @ {r['epoch_loss_min']} (error {r['err_at_loss_min']:.4f}), error "
              f"min @ {r['epoch_err_min']} ({r['err_min']:.4f}), error falls after the loss minimum: "
              f"{r['drops_after']}", flush=True)
    for m in missing:
        print(f"missing: {m}", flush=True)
    return 2 if missing else 0


def summarize(study, out_dir=None, root=None) -> int:
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = []
    md = [f"# {study}: Stage 0 diagnostic probes of the SOTA-gap plan", "",
          f"Status: {STATUS} ({DECLARATION}). Generated by `tools/t1_sota_gap.py summarize` from runs/ only. "
          "Every number below is on development seeds 20 and 21, validation rows; an option is chosen on one seed's "
          "rows and scored on the other seed's rows (cross-seed rule), so selection and scoring rows never coincide. "
          "GMR = geometric mean over tasks of error A / error B (0.5/n offset for classification; > 1: A is worse); "
          "W/T/L on the 2-seed mean (classification ties exact on wrong counts). No significance test: exploratory.",
          ""]
    dev = sg.DEV_SEEDS

    # ---------------------------------------------------------------- base scores (S0-9 and parents)
    base, base_missing = {}, []
    for stem in stems():
        got, miss = unit_scores(study, "base", stem, "preds", dev, root)
        base_missing += miss
        if got:
            base[stem] = got
    missing += base_missing
    cells = {}
    rf4 = selections(base, RF_OPTIONS)
    rf5 = selections(base, RF_OPTIONS + (NONE,))
    none = selections(base, (NONE,))
    for stem, ch in rf4.items():
        arm_cells(cells, "rf4", stem, ch)
    for stem, ch in rf5.items():
        arm_cells(cells, "rf5", stem, ch)
    for stem, ch in none.items():
        arm_cells(cells, "ret", stem, ch)

    # ---------------------------------------------------------------- S0-7
    pfn_rows, pfn_eval, pfn_missing = [], [], []
    pfn_dev = {}
    for stem in stems():
        for s in sg.DEV_SEEDS + sg.EVAL_SEEDS:
            u = try_unit(ukey(study, "s0_7", stem, "pfn8", s), root)
            if u is None:
                pfn_missing.append(dict(probe="s0_7", task=stem, unit="pfn8", seed=s))
                continue
            r = records.record(u, "row")
            if s in sg.EVAL_SEEDS:  # reference only: no rule reads these
                pfn_eval.append(dict(task=stem, seed=s, test_error=r["test"]["err"], n_test=r["test"]["n"],
                                     device=r.get("device")))
            else:
                pfn_dev.setdefault(stem, {})[s] = r["val"]["all"]
    missing += pfn_missing
    for stem, by in pfn_dev.items():
        if all(s in by for s in dev):
            cells[("tabpfn8", stem)] = {s: cell(by[s]) for s in dev}
    for stem in stems():
        row = dict(task=stem, task_type=task_type_of(stem))
        for arm in ("tabpfn8", "rf4", "ret"):
            c = cells.get((arm, stem))
            row[f"{arm}_dev_val_err"] = float(np.mean([c[s]["test_error"] for s in dev])) if c else None
        pfn_rows.append(row)
    write_csv(out_dir / "s0_7.csv", pfn_rows)
    write_csv(out_dir / "s0_7_eval_seeds_reference.csv", pfn_eval)
    s07 = [dict(gmr_wtl(cells, "rf4", "tabpfn8", sc, dev), scope=name) for name, sc in
           (("all", stems()), ("regression", [t for t in stems() if task_type_of(t) == "regression"]),
            ("classification", [t for t in stems() if task_type_of(t) == "classification"]),
            ("focus12", sg.FOCUS12))]
    md += ["## S0-7 TabPFN v2 (8 estimators, raw columns): the target line", "",
           "No keep / drop rule (plan): it defines the TabPFN line every later TabPFN-referenced rule uses. "
           "`s0_7.csv`: development validation error per task (2-seed mean) of TabPFN, of ac + pair RF (4 options, "
           "cross-seed) and of ac retrieval only. Evaluation-seed test errors of this declared arm are in "
           "`s0_7_eval_seeds_reference.csv` (reference only; no rule reads them). The units also hold test "
           "predictions of the development seeds; they are descriptive only and enter no table or rule.", ""]
    md += comparison_md("ac + pair RF (rf4) vs TabPFN v2, development validation", s07)

    # ---------------------------------------------------------------- S0-9
    s09 = []
    worse = []
    tasks9 = [t for t in stems() if ("rf5", t) in cells and ("rf4", t) in cells]
    for t in tasks9:
        a = [cells[("rf5", t)][s]["test_error"] for s in dev]
        b = [cells[("rf4", t)][s]["test_error"] for s in dev]
        sd = float(np.std(b, ddof=1))
        d = float(np.mean(a) - np.mean(b))
        chose_none = sum(rf5[t][s]["option"] == NONE for s in dev)
        s09.append(dict(task=t, rf5=float(np.mean(a)), rf4=float(np.mean(b)), diff=d, rf4_seed_sd=sd,
                        worse_than_1sd=d > THRESHOLDS["s0_9"]["worse_sd"] * sd, rf5_chose_none_seeds=chose_none))
        if d > THRESHOLDS["s0_9"]["worse_sd"] * sd:
            worse.append(t)
    write_csv(out_dir / "s0_9.csv", s09)
    c9 = dict(gmr_wtl(cells, "rf5", "rf4", tasks9, dev), scope="all")
    ok9 = math.isfinite(c9["gmr"]) and c9["gmr"] <= THRESHOLDS["s0_9"]["gmr"] and not worse
    md += ["## S0-9 adapter selection with 'no adapter' (5 options vs 4)", "",
           f"Rule: rf5 vs rf4 GMR <= {THRESHOLDS['s0_9']['gmr']} and no task worse by more than one seed SD of rf4 "
           "(SD over the two scored development seeds) -> use 5 options from now on.", ""]
    md += comparison_md("rf5 vs rf4", [c9])
    md += [f"Tasks worse by more than 1 SD: {', '.join(worse) or 'none'}.", "",
           f"**Verdict:** {'H6b: use the 5-option selection' if ok9 else 'keep the 4-option selection'} "
           f"({len(tasks9)} tasks).", ""]

    # ---------------------------------------------------------------- S0-3
    ll = {}
    for stem in probe_tasks("s0_3"):
        got, miss = unit_scores(study, "s0_3", stem, "ll", dev, root)
        missing += miss
        if got and stem in base:
            ll[stem] = merged(base[stem], got)
    for arm, opts in (("ll", ll_options() + (NONE,)), ("ll_rf", llrf_options() + (NONE,))):
        for stem, ch in selections(ll, opts).items():
            arm_cells(cells, arm, stem, ch)
    reg = [t for t in probe_tasks("s0_3")]
    famA = [t for t in sg.FAMILY_A if t in reg]
    c3 = [dict(gmr_wtl(cells, a, "rf4", sc, dev), scope=name) for a in ("ll", "ll_rf") for name, sc in
          (("family A (decision)", famA), ("all regression (descriptive)", reg))]
    s03 = []
    for t in reg:
        r = dict(task=t, family_A=t in sg.FAMILY_A)
        for arm in ("rf4", "ret", "ll", "ll_rf"):
            c = cells.get((arm, t))
            r[arm] = float(np.mean([c[s]["test_error"] for s in dev])) if c else None
        for arm, opts in (("ll", ll_options() + (NONE,)), ("ll_rf", llrf_options() + (NONE,))):
            sel = selections({t: ll[t]}, opts) if t in ll else {}
            if t in sel:
                r[f"{arm}_chosen"] = "/".join(sel[t][s]["option"] for s in dev)
        s03.append(r)
    write_csv(out_dir / "s0_3.csv", s03)
    gA = [c["gmr"] for c in c3 if c["scope"].startswith("family A") and math.isfinite(c["gmr"])]
    th = THRESHOLDS["s0_3"]
    v3 = "not computable" if not gA else ("H2 holds: nnknn_val first" if min(gA) <= th["holds"] else
                                          "local-constant bias is not the main cause" if min(gA) > th["not_main"]
                                          else "inconclusive (between the declared thresholds)")
    md += ["## S0-3 local linear correction (regression; decision on family A)", "",
           f"Arms: `ll` = p0_k + gamma^T (q - xbar) over k in {list(sg.LL_KS)} x ridge {list(sg.LL_RIDGES)} plus "
           "'none'; `ll_rf` = the pair-RF option + the same correction, plus 'none'; parent `rf4` = ac + pair RF "
           f"(4 options). Rule: either version vs rf4 on family A GMR <= {th['holds']} -> H2 holds; both > "
           f"{th['not_main']} -> not the main cause.", ""]
    md += comparison_md("local linear vs ac + pair RF", c3) + [
        f"**Verdict:** {v3}. `ll` is case-based (gamma comes only from the cases); `ll_rf` adds the correction to the "
        "pair-RF output, which sees the query directly ([a, b, a - b]), so `ll_rf` is not bypass-free until S0-4 "
        "passes. Search sizes differ: `ll` 13 options, `ll_rf` 49, parent `rf4` 4 (declared deviation, "
        "DECLARATION.md section 4).", ""]

    # ---------------------------------------------------------------- S0-4
    s04, logs_rand, logs_der, logs_ret = [], [], [], []
    diff_scores = {}
    for stem in stems():
        got, miss = unit_scores(study, "s0_4", stem, "perm", dev, root)
        gd, missd = unit_scores(study, "s0_4", stem, "diff", dev, root)
        missing += miss + missd
        if gd and stem in base:
            diff_scores[stem] = merged(base[stem], gd)
        if stem not in rf4 or not all(s in got for s in dev):
            continue
        r = dict(task=stem, task_type=task_type_of(stem))
        cls = task_type_of(stem) == "classification"
        per = {"rand": [], "der": [], "ret": []}
        for s in dev:
            o = rf4[stem][s]["option"]
            n = rf4[stem][s]["n"]
            eps = 0.5 / n if cls else 0.0
            orig = rf4[stem][s]["err"]
            ret = base[stem][s][NONE]["all"]["err"]
            for kind in ("rand", "der"):
                perm = np.mean([got[s][f"{o}__{kind}{i}"]["all"]["err"] for i in range(sg.PERM_REPEATS)])
                per[kind].append(math.log((perm + eps) / (orig + eps)) if orig + eps > 0 else float("nan"))
            pr = np.mean([got[s][f"{NONE}__rand{i}"]["all"]["err"] for i in range(sg.PERM_REPEATS)])
            per["ret"].append(math.log((pr + eps) / (ret + eps)) if ret + eps > 0 else float("nan"))
        for kind, store in (("rand", logs_rand), ("der", logs_der), ("ret", logs_ret)):
            v = float(np.mean(per[kind]))
            r[f"ratio_{kind}"] = math.exp(v)
            store.append(v)
        s04.append(r)
    for arm, opts in (("diff", tuple(f"diff_{c}_{m}" for c in FORESTS for m in MODES)),):
        for stem, ch in selections(diff_scores, opts).items():
            arm_cells(cells, arm, stem, ch)
    write_csv(out_dir / "s0_4.csv", s04)
    gm = lambda v: math.exp(float(np.mean([x for x in v if math.isfinite(x)]))) if v else float("nan")  # noqa: E731
    th = THRESHOLDS["s0_4"]
    g_rand, g_der, g_ret = gm(logs_rand), gm(logs_der), gm(logs_ret)
    v4 = "not computable" if not math.isfinite(g_rand) else (
        "bypass: the output hardly depends on the named cases (must be stated in the paper)"
        if g_rand <= th["bypass"] else "the cases matter" if g_rand >= th["cases_matter"] else
        "inconclusive (between the declared thresholds)")
    c4 = [dict(gmr_wtl(cells, "diff", "rf4", stems(), dev), scope="all (reference only)")]
    md += ["## S0-4 case-bypass test of the pair RF", "",
           "Primary (replacement): the trained forest and the attention weights are kept; each validation query's "
           f"top-{K_RF} cases are replaced by {K_RF} uniformly drawn training cases (`rand`) or by another query's "
           f"cases rank for rank (`der`), {sg.PERM_REPEATS} repeats each; ratio = replaced error / original error "
           "(option chosen cross-seed, scored on the other seed). `ret` = the same replacement on retrieval only "
           f"(sanity: retrieval depends on its cases). Rule: GMR of the rand ratio <= {th['bypass']} -> bypass; >= "
           f"{th['cases_matter']} -> the cases matter.", "",
           "| replacement | tasks | GMR of the ratio |", "|---|---:|---:|",
           f"| rand (primary) | {len(logs_rand)} | {_f(g_rand)} |", f"| der | {len(logs_der)} | {_f(g_der)} |",
           f"| retrieval only, rand | {len(logs_ret)} | {_f(g_ret)} |", "", f"**Verdict:** {v4}.", "",
           "Secondary arm `pairrf_diff` (inputs [a - b, y_c]); it cannot separate bypass from lost position "
           "information, reference only:", ""]
    md += comparison_md("pairrf_diff vs pair RF", c4)

    # ---------------------------------------------------------------- S0-10
    s10 = {}
    for stem in probe_tasks("s0_10"):
        got, miss = unit_scores(study, "s0_10", stem, "preds", dev, root)
        missing += miss
        if got and stem in base:
            s10[stem] = merged(base[stem], got)
    cf_opts = tuple(f"cf_{o}" for o in RF_OPTIONS)
    va_opts = tuple(f"va_{o}" for o in RF_OPTIONS)
    sel_cf, sel_rf_all, sel_va, sel_rf_b = (selections(s10, cf_opts), selections(s10, RF_OPTIONS),
                                            selections(s10, va_opts, "B"), selections(s10, RF_OPTIONS, "B"))
    for arm, sel in (("cf", sel_cf), ("rf4_s10", sel_rf_all), ("va_B", sel_va), ("rf4_B", sel_rf_b)):
        for stem, ch in sel.items():
            arm_cells(cells, arm, stem, ch)
    t10 = list(s10)
    c10 = [dict(gmr_wtl(cells, "cf", "rf4_s10", t10, dev), scope="focus + guard, all rows"),
           dict(gmr_wtl(cells, "va_B", "rf4_B", t10, dev), scope="focus + guard, half B rows")]

    def dir_rate(sel, tasks):
        v = [sel[t][s]["dir_wrong"] for t in tasks if t in sel for s in dev
             if sel[t][s].get("dir_wrong") is not None and math.isfinite(sel[t][s]["dir_wrong"])]
        return float(np.mean(v)) * 100 if v else float("nan")
    reg10 = [t for t in t10 if task_type_of(t) == "regression"]
    dr = dict(cf=dir_rate(sel_cf, reg10), rf4=dir_rate(sel_rf_all, reg10), va_B=dir_rate(sel_va, reg10),
              rf4_B=dir_rate(sel_rf_b, reg10))
    th = THRESHOLDS["s0_10"]
    holds = any((math.isfinite(c["gmr"]) and c["gmr"] <= th["gmr"]) for c in c10) or \
        (math.isfinite(dr["cf"]) and dr["rf4"] - dr["cf"] >= th["dir_drop_pp"]) or \
        (math.isfinite(dr["va_B"]) and dr["rf4_B"] - dr["va_B"] >= th["dir_drop_pp"])
    write_csv(out_dir / "s0_10.csv", [dict(task=t, **{arm: float(np.mean([cells[(arm, t)][s]["test_error"]
                                                                            for s in dev]))
                                                      for arm in ("cf", "rf4_s10", "va_B", "rf4_B")
                                                      if (arm, t) in cells}) for t in t10])
    md += ["## S0-10 in-sample adapter: cross-fitted pair RF", "",
           f"`cf`: forests trained on pairs from {sg.N_FOLDS}-fold out-of-fold retrieval (fold cores are new units; "
           "features in the full core's representation), scored on all validation rows against `rf4_s10` (the same "
           "rows). `va_B`: forests trained on pairs of the validation half A's retrievals, selected and scored on half "
           f"B (cross-seed), against `rf4_B` on half B. Rule: GMR <= {th['gmr']}, or a regression wrong-direction "
           f"rate lower by >= {th['dir_drop_pp']} points -> H6c holds, all new cores use cross-fitting. `cf` tests "
           "H6c only in part: its neighbour sets are out-of-fold, but the query features come from the full core, "
           "which was trained on the query (in-sample representation); `va_B` covers that case.", ""]
    md += comparison_md("cross-fitted vs in-sample pair RF", c10)
    md += ["| regression wrong-direction rate (%) | cf | rf4 (all rows) | va_B | rf4 (half B) |", "|---|---:|---:|---:|---:|",
           f"| mean over tasks and seeds | {_f(dr['cf'], 1)} | {_f(dr['rf4'], 1)} | {_f(dr['va_B'], 1)} | "
           f"{_f(dr['rf4_B'], 1)} |", "", f"**Verdict:** {'H6c holds' if holds else 'H6c not supported'} "
           f"({len(t10)} tasks).", ""]

    # ---------------------------------------------------------------- S0-2
    s2 = {}
    for stem in probe_tasks("s0_2"):
        got, miss = unit_scores(study, "s0_2", stem, "preds", dev, root)
        missing += miss
        if got:
            s2[stem] = got
    for arm, opts in (("mnca_pairrf", RF_OPTIONS), ("mnca_q", (NONE,))):
        for stem, ch in selections(s2, opts).items():
            arm_cells(cells, arm, stem, ch)
    c2 = [dict(gmr_wtl(cells, "mnca_pairrf", "mnca_q", list(s2), dev), scope="focus + guard (not 363702)")]
    th = THRESHOLDS["s0_2"]
    g2 = c2[0]["gmr"]
    v2 = sg.verdict_low_high(g2, th["helps"], th["no_gain"], "our reuse still helps on a strong encoder",
                             "reuse gives no gain on a strong encoder")
    write_csv(out_dir / "s0_2.csv", [dict(task=t, **{arm: float(np.mean([cells[(arm, t)][s]["test_error"]
                                                                           for s in dev]))
                                                     for arm in ("mnca_pairrf", "mnca_q", "rf4") if (arm, t) in cells})
                                     for t in s2])
    md += ["## S0-2 pair RF on ModernNCA-q's retrieval", "",
           f"`mnca_pairrf` (4 options, cross-seed) vs `mnca_q` (the refitted winner, its own prediction). Rule: GMR <= "
           f"{th['helps']} -> reuse helps on a good encoder; > {th['no_gain']} -> no gain.", ""]
    md += comparison_md("mnca_pairrf vs ModernNCA-q", c2) + [f"**Verdict:** {v2}.", ""]

    # ---------------------------------------------------------------- S0-6
    s6 = {}
    for stem in stems():
        got, miss = unit_scores(study, "s0_6", stem, "pfnret", dev, root)
        missing += miss
        if got:
            s6[stem] = got
    for arm, opts in (("pfnret", tuple(f"pfnret_k{k}" for k in PFNRET_KS)), ("pfn_full_sub", ("pfn_full",))):
        for stem, ch in selections(s6, opts, "sub").items():
            arm_cells(cells, arm, stem, ch)
    c6 = [dict(gmr_wtl(cells, "pfnret", "pfn_full_sub", list(s6), dev), scope="tasks with S0-7 (subsampled rows)")]
    th = THRESHOLDS["s0_6"]
    g6 = c6[0]["gmr"]
    v6 = "not computable" if not math.isfinite(g6) else (
        "a route to TabPFN exists (faithful to the support set only)" if g6 <= th["route"] else
        "drop beating TabPFN before the deadline; state it honestly" if g6 >= th["abandon"] else
        "inconclusive (between the declared thresholds)")
    md += ["## S0-6 TabPFN v2 on the core's retrieved cases", "",
           f"`pfnret` (k in {list(PFNRET_KS)}, cross-seed) vs the S0-7 full-context TabPFN on the same rows (at most "
           f"{PFNRET_CAP} validation rows per split). Rule: GMR <= {th['route']} -> route; >= {th['abandon']} -> drop.",
           ""]
    md += comparison_md("pfnret vs full-context TabPFN", c6) + [f"**Verdict:** {v6}.", ""]

    # ---------------------------------------------------------------- S0-11
    s11, mism, miss11 = s0_11_rows(study, [t for t in stems() if task_type_of(t) == "classification"], root)
    missing += miss11
    write_csv(out_dir / "s0_11.csv", s11)
    per_task = {t: ("yes" if all(v) and len(v) == len(dev) else "mixed" if any(v) else "no") for t, v in mism.items()}
    yes = sum(per_task.get(t) == "yes" for t in sg.H10_TASKS)
    have = sum(t in per_task for t in sg.H10_TASKS)
    v11 = "not computable" if have < len(sg.H10_TASKS) else (
        "H10 before H5: add early stopping on the error / a learned temperature to S1-4"
        if yes >= THRESHOLDS["s0_11"]["tasks_needed"] else "H5 stays")
    md += ["## S0-11 early stopping on the loss vs the error (classification)", "",
           "From the base cores' recorded curves (TensorBoard steps `val_loss`, `val_error`, `val_wrong`): per unit, "
           "the epoch of minimum validation loss (the restored one) and of minimum validation error, and whether the "
           "error still falls (at least one fewer wrong row) after the loss minimum. A task counts 'yes' when that "
           f"holds on both development seeds. Rule: 'yes' on >= {THRESHOLDS['s0_11']['tasks_needed']} of "
           f"{', '.join(sg.H10_TASKS)} -> H10 before H5.", "",
           "| task | per task | e(loss min) by seed | e(error min) by seed | error at loss min -> min after |",
           "|---|---|---|---|---|"]
    for t in sorted(mism, key=lambda x: (x not in sg.H10_TASKS, x)):
        rows_t = [r for r in s11 if r["task"] == t]
        md.append(f"| {t}{' (H10)' if t in sg.H10_TASKS else ''} | {per_task[t]} | "
                  f"{'/'.join(str(r['epoch_loss_min']) for r in rows_t)} | "
                  f"{'/'.join(str(r['epoch_err_min']) for r in rows_t)} | "
                  + " ; ".join(f"{_f(r['err_at_loss_min'])} -> {_f(r['err_min_after_loss_min'])}" for r in rows_t)
                  + " |")
    md += ["", f"**Verdict:** {v11}.", ""]

    # ---------------------------------------------------------------- S0-12
    s12, dup_by = [], {}
    for stem in stems():
        for s in dev:
            u = try_unit(ukey(study, "s0_12", stem, "dup", s), root)
            if u is None:
                missing.append(dict(probe="s0_12", task=stem, unit="dup", seed=s))
                continue
            dup_by.setdefault(stem, []).append(records.record(u, "row"))
    th = THRESHOLDS["s0_12"]
    skews, ells = [], []
    for stem, rs in dup_by.items():
        cls = task_type_of(stem) == "classification"
        fk = "val_floor_err" if cls else "val_floor_rmse"
        floor = sg.mean(r.get(fk) for r in rs)
        best = [cells[(a, stem)] for a in ("tabpfn8", "rf4", "ret") if (a, stem) in cells]
        best_err = min((float(np.mean([c[s]["test_error"] for s in dev])) for c in best), default=float("nan"))
        near = math.isfinite(floor) and floor > 0 and math.isfinite(best_err) and best_err <= th["near_floor"] * floor
        skew = sg.mean(r.get("y_skew") for r in rs) if not cls else None
        ell = None
        if ("rf4", stem) in cells and ("tabpfn8", stem) in cells:
            ell = float(np.mean([math.log((cells[("rf4", stem)][s]["test_error"] + (0.5 / cells[("rf4", stem)][s]["n"]
                                                                                      if cls else 0)) /
                                          (cells[("tabpfn8", stem)][s]["test_error"] +
                                           (0.5 / cells[("tabpfn8", stem)][s]["n"] if cls else 0))) for s in dev]))
        if not cls and skew is not None and ell is not None:
            skews.append(skew)
            ells.append(ell)
        s12.append(dict(task=stem, task_type=task_type_of(stem), floor=floor, best_dev_err=best_err, near_floor=near,
                        dup_groups=sg.mean(r.get("val_dup_groups") for r in rs),
                        dup_rows_share=sg.mean(r.get("val_dup_rows_share") for r in rs),
                        val_dup_share=sg.mean(r.get("val_test_dup_share") for r in rs),
                        val_dup_label_disagree=sg.mean(r.get("val_test_dup_label_disagree") for r in rs),
                        test_dup_share_descriptive_no_rule=sg.mean(r.get("test_dup_share") for r in rs),
                        test_dup_label_disagree_descriptive_no_rule=sg.mean(r.get("test_dup_label_disagree")
                                                                            for r in rs),
                        y_skew=skew, ell_rf4_vs_tabpfn=ell))
    write_csv(out_dir / "s0_12.csv", s12)
    rho, p, n_rho = sg.spearman(np.abs(skews), ells) if skews else (float("nan"), float("nan"), 0)
    rho_s, p_s, _ = sg.spearman(skews, ells) if skews else (float("nan"), float("nan"), 0)
    move = [r["task"] for r in s12 if r["near_floor"] and r["task"] in sg.FOCUS12]
    v12b = "not computable" if not math.isfinite(rho) else (
        "add a target-transform arm to Stage 1" if abs(rho) >= th["rho"] else "no target-transform arm")
    md += ["## S0-12 noise floor, duplicates, target skew", "",
           f"(a) floor from exact-duplicate training groups (defined with >= {th['min_groups']} groups): "
           "classification leave-one-out majority error, regression pooled within-group RMSE (standardised). A "
           f"task is near its floor when its best development error (TabPFN, rf4, retrieval) <= {th['near_floor']} x "
           "floor; such focus tasks move to the guard set.", "",
           f"Focus tasks near the floor: {', '.join(move) or 'none'}.", "",
           "The `test_dup_*_descriptive_no_rule` columns of `s0_12.csv` (test rows of the development seeds) are "
           "descriptive only: no rule reads them.", "",
           f"(b) regression: Spearman rho of |skew(y_train)| vs l = log(rf4 / TabPFN) (dev): {_f(rho, 3)} "
           f"(p {_f(p, 3)}, n {n_rho}); signed skew: {_f(rho_s, 3)} (p {_f(p_s, 3)}). Rule: |rho| >= {th['rho']} -> "
           f"target-transform arm. **Verdict:** {v12b}.", ""]

    # ---------------------------------------------------------------- completeness
    write_csv(out_dir / "missing.csv", missing)
    all_comp = [dict(c, probe=p) for p, cs in (("s0_7", s07), ("s0_9", [c9]), ("s0_3", c3), ("s0_4", c4),
                                              ("s0_10", c10), ("s0_2", c2), ("s0_6", c6)) for c in cs]
    write_csv(out_dir / "comparisons.csv", [{k: v for k, v in c.items() if k != "per_task"} for c in all_comp])
    md += ["## Completeness", "", f"Missing units: {len(missing)} (`missing.csv`).", ""]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(dict(study=study, status=STATUS, missing=len(missing), verdicts=dict(
        s0_9=ok9, s0_3=v3, s0_4=v4, s0_10=holds, s0_2=v2, s0_6=v6, s0_11=v11, s0_12b=v12b, s0_12a_move=move),
        comparisons=[{k: v for k, v in c.items() if k != "per_task"} for c in all_comp]), indent=1, default=str))
    print(f"[summary] {len(missing)} missing -> {out_dir}", flush=True)
    return 2 if missing else 0


def cmd_summarize(a) -> int:
    records.check_study(a.study, a.root)
    return summarize(a.study, a.out, a.root)


# ============================================================================ main


def stage1():
    from tools import t1_sota_stage1 as s1
    return s1


def stage2():
    from tools import t1_sota_stage2 as s2
    return s2


def cmd_configs_all(a) -> int:
    """No --arm: the Stage 0 plan.json and every Stage 1 and Stage 2 file; --arm: those arms' files (Stage 1 arms also
    stage1/plan.json)."""
    if a.arm:
        s2 = stage2()
        one = [x for x in a.arm if x not in s2.ARMS]
        two = [x for x in a.arm if x in s2.ARMS]
        rc = stage1().write_or_check(a.check, one) if one else 0
        return max(rc, s2.write_or_check(a.check, two) if two else 0)
    rc = cmd_configs(a)
    return max(rc, stage1().write_or_check(a.check), stage2().write_or_check(a.check))


def cmd_run_any(a) -> int:
    if a.arm in stage2().ARMS:
        return stage2().cmd_run(a)
    if a.arm:
        return stage1().cmd_run(a)
    if a.configs or a.finalist is not None:
        raise SystemExit("--configs and --finalist belong to --arm")
    return cmd_run(a)


def cmd_jobs_any(a) -> int:
    if a.arm in stage2().ARMS:
        return stage2().cmd_jobs(a)
    if a.arm:
        return stage1().cmd_jobs(a)
    if a.timing:
        raise SystemExit("--timing belongs to --arm")
    return cmd_jobs(a)


def cmd_timing_any(a) -> int:
    if a.arm in stage2().ARMS:
        return stage2().cmd_timing(a)
    return stage1().cmd_timing(a)


def cmd_summarize_any(a) -> int:
    if a.stage == 2:
        records.check_study(a.study, a.root)
        out = Path(a.out) / "stage2" if a.out else None
        return stage2().summarize(a.study, out, a.root, [resolve_task(t) for t in a.tasks] if a.tasks else None,
                                  a.baselines)
    if a.baselines:
        raise SystemExit("--baselines belongs to --stage 2")
    if a.stage == 1:
        records.check_study(a.study, a.root)
        out = Path(a.out) / "stage1" if a.out else None
        return stage1().summarize(a.study, out, a.root, [resolve_task(t) for t in a.tasks] if a.tasks else None)
    return cmd_summarize(a)


def main(argv=None) -> int:
    s1, s2 = stage1(), stage2()
    p = argparse.ArgumentParser(description=__doc__ + "\n" + STAGE1_HELP,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--check", action="store_true")
    c.add_argument("--arm", nargs="+", choices=s1.SCREEN_ARMS + s1.PFN_ARMS + tuple(s2.ARMS), default=None,
                   help="write (or check) configs/t1/sota_gap_20261213/stage1/<arm>.json (stage2/ for Stage 2 arms) only")
    r = sub.add_parser("run")
    which = r.add_mutually_exclusive_group(required=True)
    which.add_argument("--probe", choices=PROBES)
    which.add_argument("--arm", choices=tuple(s1.ARMS) + tuple(s2.ARMS),
                       help="Stage 1 arm (development seeds only) or Stage 2 arm (evaluation seeds only)")
    r.add_argument("--configs", default=None, help="Stage 1 screen arms: configuration index range lo:hi of the "
                   "arm's declared list (default all)")
    r.add_argument("--finalist", type=int, default=None, help="Stage 1 rf arms: only the finalist with this index")
    r.add_argument("--study", required=True, help=f"run study (the declared one is {DEFAULT_STUDY})")
    r.add_argument("--tasks", nargs="+", default=None, help="config stems or bare dataset names (default: the "
                   "probe's declared set)")
    r.add_argument("--seeds", nargs="+", type=int, default=None)
    r.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto",
                   help="TabPFN probes (s0_7, s0_6), the GPU arms (nnknn_wide, nnknn_wide2, nnknn_be, nnknn_bea) "
                        "and be_pfn")
    r.add_argument("--threads", type=int, default=1, help="torch threads (CPU)")
    r.add_argument("--root", default=None, help="run root (default $NNKNN_RUNS)")
    r.add_argument("--source-runs", default=None, help=f"run root holding {MNCA_STUDY} (default: --root)")
    j = sub.add_parser("jobs")
    jw = j.add_mutually_exclusive_group(required=True)
    jw.add_argument("--probe", choices=PROBES + ("summary",))
    jw.add_argument("--arm", choices=tuple(s1.ARMS) + tuple(s2.ARMS), help="Stage 1 or Stage 2 arm")
    j.add_argument("--timing", action="store_true", help="Stage 1: the timing lines of --arm (run these first)")
    j.add_argument("--out", required=True)
    j.add_argument("--study", default=DEFAULT_STUDY)
    j.add_argument("--tasks", nargs="+", default=None)
    t = sub.add_parser("timing", help="Stage 1: time the arm's configurations on tabarena_363681 (recorded)")
    t.add_argument("--arm", required=True, choices=s1.SCREEN_ARMS + s1.PFN_ARMS + tuple(s2.ARMS))
    t.add_argument("--study", required=True)
    t.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cpu")
    t.add_argument("--epochs", type=int, default=s1.TIMING_EPOCHS)
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--root", default=None)
    cv = sub.add_parser("curves", help="S0-11 for given tasks (read-only)")
    cv.add_argument("--study", required=True)
    cv.add_argument("--tasks", nargs="+", default=None, help=f"default: {', '.join(sg.H10_TASKS)}")
    cv.add_argument("--root", default=None)
    cv.add_argument("--out", default=None)
    s = sub.add_parser("summarize")
    s.add_argument("--study", required=True)
    s.add_argument("--root", default=None)
    s.add_argument("--out", default=None, help="default results/t1/<study> (Stage 1: <out>/stage1)")
    s.add_argument("--stage", type=int, choices=(0, 1, 2), default=0)
    s.add_argument("--tasks", nargs="+", default=None, help="Stage 1: the tasks summarised (default focus 12 + guard 4); "
                   "Stage 2: default all 29")
    s.add_argument("--baselines", nargs="+", default=None, help="Stage 2: the baselines read (default all of "
                   "t1_sota_stage2.BASELINES)")
    a = p.parse_args(argv)
    return {"configs": cmd_configs_all, "run": cmd_run_any, "jobs": cmd_jobs_any, "curves": cmd_curves,
            "timing": cmd_timing_any, "summarize": cmd_summarize_any}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
