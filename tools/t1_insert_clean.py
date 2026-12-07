"""Clean case insertion: train the all-case NN-kNN on 70% of the training rows, insert the other 30% without retraining.

Exploratory, our choice, not a PI decision (configs/t1/insert_clean_20261207_r760/DECLARATION.md).

Per (task, seed), on the unchanged splits of study allcase_fix_20261206_r760 (dataset entries and splits of
configs/t1/allcase_fix_20261206/<task>.yaml): the training rows are split 70/30 (``model/t1/insert_clean.split_core``),
the task's all-case winner (family ``nnknn_ac``, the same fixed hyper-parameters, epochs and patience as that study) is
trained on the 70% only, with the usual validation rows and early stopping, then scored on the unchanged test split:

    (a) core70           the 70% core as is
    (b) ins_mean         + the 30% rows inserted as new cases, no retraining, rule ``mean``
    (c) ins_nearest      the same with rule ``nearest`` (mean over the tied set at the minimum learned distance)
    (d) remove           the 70% core with floor(n/3) random cases removed (5 seeded repeats; same scale control)
    (e) full             the recorded full-data core (study allcase_fix_20261206_r760, family nnknn_ac, same task,
                         seed and test split), read from runs/ only

each retrieval-only and with the pair random-forest adapter (Heuzi's ``local_pair_random_forest``, K=10,
model/t1/allcase_pair_adapter.py): fitted on the 70% core's leave-one-out training retrievals, leaf and res/ren mode
chosen on validation, then applied unchanged to the enlarged / reduced case bases; for (e) fitted the same way on the
recorded full-data core (its training retrievals).

Units (run root ``$NNKNN_RUNS``): ``runs/t1/<study>/insclean_v1/<task>/<unit>/s<seed>`` with units ``core70``
(training, resumable from checkpoints), ``ins`` (retrieval-only scores), ``ctx_c70``, ``c70_l0``, ``c70_l1``,
``c70_eval`` (adapter on the core) and ``ctx_full``, ``full_l0``, ``full_l1``, ``full_eval`` (adapter on the recorded
full-data core). A complete unit is never recomputed; an interrupted one resumes (training: from its last checkpoint;
the others are deterministic and restart in place).

Run:        tools/t1_insert_clean.py --study insert_clean_20261207_r760 --tasks classification__iris --seeds 50
Summarize:  tools/t1_insert_clean.py --study insert_clean_20261207_r760 --mode summarize
            (reads runs/ only: this study's units and the recorded nnknn_ac trial units; writes results/t1/<study>/)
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
from types import SimpleNamespace

os.environ.setdefault("NNKNN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from model.common import tracking  # noqa: E402
from model.t1 import records  # noqa: E402
from model.t1 import allcase_fix as acf  # noqa: E402
from model.t1 import allcase_pair_adapter as adapter  # noqa: E402
from model.t1 import insert_clean as ic  # noqa: E402

EXPERIMENT = "insclean_v1"
DEFAULT_STUDY = "insert_clean_20261207_r760"
SOURCE_STUDY = "allcase_fix_20261206_r760"
CONFIG_DIR = REPO / "configs" / "t1" / "allcase_fix_20261206"
FAMILY = ic.FAMILY
TASKS = tuple(sorted(p.stem for p in CONFIG_DIR.glob("*.yaml") if not p.stem.endswith("__acft")))
SEEDS = (50, 51, 52)
ARMS = ("c70", "full")
K = 10
CKPT_SECONDS = 120.0
REPRO_ACC, REPRO_RMSE = 1e-6, 1e-5  # recomputed vs recorded test metric of the full-data core (rel. for RMSE)
PARITY_TOL = 1e-6  # adapter context retrieval error vs the ins unit's retrieval error
REG_TIE = 1e-9
STATUS = "exploratory, our choice, not a PI decision"
PROTOCOL = dict(version=1, declaration="configs/t1/insert_clean_20261207_r760/DECLARATION.md",
                status="exploratory_our_choice_not_a_PI_decision", family=FAMILY, source_study=SOURCE_STUDY,
                core_split=f"train_rows_{ic.CORE_FRAC}_core_stratified_when_possible_random_state_seed_plus_"
                           f"{ic.CORE_SALT}",
                insertion="rules_mean_nearest_tied_set_mean_tol1e-12_no_retraining",
                removal=f"floor(n/3)_capped_n//3_{ic.REMOVE_REPEATS}_repeats_rng_seed_{ic.REMOVE_SALT}_r",
                adapter="heuzi_local_pair_random_forest_K10_leaf_and_res_ren_mode_on_validation_applied_unchanged",
                test="scored_once_per_unit_after_selection")
METHODS = ("core70", "ins_mean", "ins_nearest", "remove", "full")
PIPELINES = {"retrieval": "", "pair_rf": "rf_"}


# ----------------------------------------------------------------------------- tasks and data


def resolve_task(arg: str) -> str:
    """A config stem from the stem or the bare dataset name; SystemExit when unknown or ambiguous."""
    if arg in TASKS:
        return arg
    hits = [t for t in TASKS if t.split("__", 1)[1] == arg]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise SystemExit(f"task {arg!r} is ambiguous ({', '.join(hits)}): give the prefixed form")
    raise SystemExit(f"unknown task {arg!r}: it matches none of the {len(TASKS)} tasks of {CONFIG_DIR.name} "
                     f"({', '.join(TASKS)})")


def task_type_of(stem: str) -> str:
    return stem.split("__", 1)[0]


@functools.cache
def task_config(stem: str) -> dict:
    """The study config of the task: dataset entry, make_splits options, the single nnknn_ac candidate, epochs."""
    from tools import t1_grid_search as gs
    from model.common.artifacts import config_id
    cfg = yaml.safe_load((CONFIG_DIR / f"{stem}.yaml").read_text())
    if cfg.get("selection") != "fixed" or len(cfg["datasets"]) != 1:
        raise ValueError(f"{stem}: expected a fixed-selection config with one dataset")
    ds = cfg["datasets"][0]
    if gs.task_key(ds) != stem:
        raise ValueError(f"{stem}: the config's dataset is {gs.task_key(ds)}")
    grid = gs.expand_grid(cfg["grids"][FAMILY])
    if len(grid) != 1:
        raise ValueError(f"{stem}: {FAMILY} must have exactly one candidate")
    params = grid[0]
    return dict(dataset=ds, splits=gs.dataset_splits(cfg, ds), params=params, candidate_id=config_id(params),
                epochs=int(cfg["refit_epochs"]), patience=int(cfg["refit_patience"]),
                torch_threads=int(cfg.get("torch_threads", 1)))


@functools.cache
def load_data(stem: str, seed: int):
    from model.t1.data import make_splits
    c = task_config(stem)
    return make_splits(c["dataset"]["name"], c["dataset"]["task_type"], int(seed), **c["splits"])


def split_sha(data) -> str:
    from tools import t1_grid_search as gs
    return gs.split_digest(data.meta["split_indices"])


def ukey(study, stem, unit, seed):
    return records.key(study, EXPERIMENT, stem, unit, f"s{seed}")


def planned_units(arms):
    out = ["core70", "ins"]
    for arm in arms:
        out += [f"ctx_{arm}"] + [f"{arm}_{c}" for c in candidates()] + [f"{arm}_eval"]
    return out


@functools.cache
def heuzi_pair():
    """Heuzi's local pair random-forest candidates (leaf 5 / 20), imported lazily."""
    from tools import t1_pair_random_forest as rf
    return dict(rf.CANDIDATES["local_pair_random_forest"])


def candidates():
    return ("l0", "l1")


def identity(unit):
    return dict(unit=unit.info.run_id, identity=tracking.config_identity(unit.config))


def numpy_state(value):
    if isinstance(value, torch.Tensor):
        return value.cpu().numpy()
    if isinstance(value, dict):
        return {k: numpy_state(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [numpy_state(v) for v in value]
    return value


def finished(key, config, root):
    unit = tracking.load_unit(key, config=config, root=root, arrays=False)
    if unit is not None:
        print(f"[recorded] {key.run_id}", flush=True)
    return unit


# ----------------------------------------------------------------------------- core70


def core_config(stem, seed):
    c = task_config(stem)
    return dict(experiment=EXPERIMENT, role="core70", protocol=PROTOCOL, task=stem, seed=int(seed), family=FAMILY,
                candidate_id=c["candidate_id"], parameters=records.jsonable(c["params"]), epochs=c["epochs"],
                patience=c["patience"], data=records.jsonable(dict(dataset=c["dataset"], splits=c["splits"])),
                core_frac=ic.CORE_FRAC, core_salt=ic.CORE_SALT, torch_threads=c["torch_threads"])


def run_core(study, stem, seed, root=None):
    """The 70% core: (unit, model, core indices, insert indices). Trained once; resumable."""
    from tools import t1_grid_search as gs
    key, config = ukey(study, stem, "core70", seed), core_config(stem, seed)
    data = load_data(stem, seed)
    unit = finished(key, config, root)
    if unit is None:
        c = task_config(stem)
        kind = data.task_type
        core, ins, stratified = ic.split_core(data.y_train, kind, seed)
        started = time.perf_counter()
        with tracking.open_run(key, config=config, root=root, checkpoint_every_seconds=CKPT_SECONDS) as run:
            d70 = dict(X_train=data.X_train[core], y_train=data.y_train[core], X_val=data.X_val, y_val=data.y_val,
                       task=kind, classes=data.num_classes)
            model, info = ic.fit_core(c["params"], d70, seed, c["epochs"], c["patience"], gs.nnknn_core_settings,
                                      run=run)
            fit_s = time.perf_counter() - started
            val = ic.score(ic.predict(model, data.X_val), data.y_val, kind)
            test = ic.score(ic.predict(model, data.X_test), data.y_test, kind)
            row = dict(task=stem, task_type=kind, seed=int(seed), n_train=len(data.y_train), n_core=len(core),
                       n_ins=len(ins), n_val=len(data.y_val), n_test=len(data.y_test), stratified=stratified,
                       full_split_sha256=split_sha(data), best_epoch=info["best_epoch"], epochs_run=info["epochs_run"],
                       best_val_loss=info["best_val"], fit_seconds=fit_s,
                       **{f"val_{k}": v for k, v in val.items()}, **{f"test_{k}": v for k, v in test.items()})
            run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
            run.save_state("split", records.storable(dict(core=core, ins=ins)))
            run.log_record("history", info["history"])
            run.log_record("row", row)
            run.log_final(records.numeric({k: v for k, v in row.items() if not isinstance(v, bool)}))
        print(f"[core70] {stem} s{seed}: n_core {len(core)} best epoch {info['best_epoch']}/{info['epochs_run']} "
              f"test err {test['err']:.6f} ({fit_s:.1f}s)", flush=True)
        unit = tracking.load_unit(key, config=config, root=root, arrays=False)
    model = acf.from_state(unit.load_state("model"))
    split = numpy_state(unit.load_state("split"))
    row = records.record(unit, "row")
    if row["full_split_sha256"] != split_sha(data):
        raise AssertionError(f"{stem} s{seed}: the rebuilt split differs from the core70 unit's")
    return unit, model, np.asarray(split["core"]), np.asarray(split["ins"]), data


# ----------------------------------------------------------------------------- variants


def variants(model, data, core, ins, seed):
    """{name: model} of the case bases scored on test: core70, ins_mean, ins_nearest, remove_r0..r4, and the info
    (insertion diagnostics, identity checks, sizes)."""
    X_new, y_new = data.X_train[ins], data.y_train[ins]
    n, k = model.case_count(), len(ins)
    out, info = {"core70": model}, {}
    probe = data.X_test[:256]
    for rule in ic.RULES:
        bias, g, rinfo = ic.new_case_params(model, X_new, y_new, rule)
        enlarged = ic.with_inserted(model, X_new, y_new, bias, g)
        diff = ic.stored_scores_diff(model, enlarged, probe)
        if diff > ic.IDENTITY_TOL:
            raise AssertionError(f"insertion ({rule}) changed the stored cases' scores by {diff:.3g}")
        out[f"ins_{rule}"] = enlarged
        info.update({f"ins_{rule}_{x}": v for x, v in rinfo.items()}, **{f"ins_{rule}_identity_diff": diff})
    m = ic.removal_count(n)
    for r, keep in enumerate(ic.removal_masks(n, m, seed)):
        out[f"remove_r{r}"] = ic.without_cases(model, keep)
    info.update(n_cases=n, n_inserted=k, n_removed=m, insert_ratio=k / n, remove_ratio=m / n)
    return out, info


def ins_config(stem, seed, core_unit):
    return dict(experiment=EXPERIMENT, role="ins", protocol=PROTOCOL, task=stem, seed=int(seed),
                core70=identity(core_unit), rules=list(ic.RULES), remove_repeats=ic.REMOVE_REPEATS)


def run_ins(study, stem, seed, core_unit, model, data, core, ins, root=None):
    key, config = ukey(study, stem, "ins", seed), ins_config(stem, seed, core_unit)
    unit = finished(key, config, root)
    if unit is not None:
        return unit
    kind = data.task_type
    started = time.perf_counter()
    with tracking.open_run(key, config=config, root=root) as run:
        run.load_resume()  # deterministic: an interrupted session computes everything again
        models, info = variants(model, data, core, ins, seed)
        row = dict(task=stem, task_type=kind, seed=int(seed), n_test=len(data.y_test), **info)
        preds = {}
        for name, m in models.items():
            out = ic.predict(m, data.X_test)
            s = ic.score(out, data.y_test, kind)
            if name.startswith("remove_r"):
                for x, v in s.items():
                    row.setdefault(f"remove_{x}_reps", []).append(v)
            else:
                row.update({f"{name}_{x}": v for x, v in s.items()})
                preds[name] = out.astype(np.float32)
        core_row = records.record(core_unit, "row")
        if abs(row["core70_err"] - core_row["test_err"]) > 1e-9:
            raise AssertionError(f"core70 rebuilt from its unit scores {row['core70_err']} on test, the unit recorded "
                                 f"{core_row['test_err']}")
        for x in ("err", "wrong", "nll"):
            if f"remove_{x}_reps" in row:
                row[f"remove_{x}"] = float(np.mean(row[f"remove_{x}_reps"]))
        row["elapsed_seconds"] = time.perf_counter() - started
        run.save_state("test_predictions", records.storable(dict(preds, target=data.y_test.numpy())))
        run.log_record("row", row)
        run.log_final(records.numeric({k: v for k, v in row.items() if not isinstance(v, (bool, list))}))
    print(f"[ins] {stem} s{seed}: core70 {row['core70_err']:.6f} mean {row['ins_mean_err']:.6f} nearest "
          f"{row['ins_nearest_err']:.6f} remove {row['remove_err']:.6f} ({row['elapsed_seconds']:.1f}s)", flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


# ----------------------------------------------------------------------------- pair random-forest adapter


def full_source(stem, seed, source_root=None):
    """The recorded full-data core (study allcase_fix_20261206_r760, nnknn_ac evaluation trial): (unit, model, trial
    row). Raises FileNotFoundError when the unit is not in the run root."""
    c = task_config(stem)
    path = records.trial_unit(SOURCE_STUDY, stem, FAMILY, "evaluation", c["candidate_id"], int(seed), source_root)
    try:
        unit = tracking.load_run(path, arrays=False)
    except tracking.TrackingError as exc:
        raise FileNotFoundError(f"recorded full-data core {path} is missing or incomplete (it is never trained "
                                f"here): {exc}") from exc
    return unit, records.unordered(unit.record("trial"))


def check_full_trial(trial, data, stem, seed):
    """The recorded trial must be this task, seed, candidate and split; returns its test error and wrong count."""
    c = task_config(stem)
    if trial.get("status") != "completed" or trial.get("candidate_id") != c["candidate_id"] or \
            int(trial.get("seed")) != int(seed) or trial.get("family") != FAMILY:
        raise AssertionError(f"{stem} s{seed}: the recorded trial is not the {FAMILY} evaluation of this seed")
    sha = (trial.get("dataset") or {}).get("split_indices_sha256")
    if sha != split_sha(data):
        raise AssertionError(f"{stem} s{seed}: the recorded full-data core used another split ({sha})")
    tm, n = trial["test_metrics"], len(data.y_test)
    if data.task_type == "classification":
        err = 1.0 - float(tm["accuracy"])
        wrong = int(round(err * n))
        if abs(err * n - wrong) > 1e-3:
            raise AssertionError(f"{stem} s{seed}: recorded accuracy is not a multiple of 1/{n}")
        return dict(err=wrong / n, wrong=wrong, nll=float(tm["loss"]), n=n)
    return dict(err=float(tm["rmse_standardized"]), n=n)


def ctx_config(stem, seed, arm, source):
    return dict(experiment=EXPERIMENT, role="context", protocol=PROTOCOL, task=stem, seed=int(seed), arm=arm, K=K,
                source=source)


def run_context(study, stem, seed, arm, source, get_model, data_ns, root=None):
    """The adapter context of one arm (``adapter.build_context`` through ``insert_clean.Retriever``); a context that
    cannot be built (e.g. a class missing from the case base) is recorded as unavailable."""
    key, config = ukey(study, stem, f"ctx_{arm}", seed), ctx_config(stem, seed, arm, source)
    unit = finished(key, config, root)
    if unit is None:
        with tracking.open_run(key, config=config, root=root) as run:
            run.load_resume()
            model = get_model()
            try:
                context = adapter.build_context(ic.Retriever(model), data_ns, K)
                reason = None
            except ValueError as exc:
                context, reason = None, str(exc)
            if context is None:
                run.log_record("context", dict(available=False, reason=reason))
            else:
                run.save_state("context", records.storable(context))
                info = dict(available=True, K=context["K"], n_train=len(context["train"]["target"]),
                            n_val=len(context["val"]["target"]), n_test=len(context["test"]["target"]),
                            feature_dim=int(context["case_z"].shape[1]),
                            test_topk_mass_mean=float(np.mean(context["test"]["mass"])))
                run.log_record("context", info)
                run.log_final(records.numeric({k: v for k, v in info.items() if not isinstance(v, bool)}))
        print(f"[context] {stem} s{seed} {arm}: " + ("ok" if context is not None else f"unavailable ({reason})"),
              flush=True)
        unit = tracking.load_unit(key, config=config, root=root, arrays=False)
    if not records.record(unit, "context")["available"]:
        return unit, None
    return unit, numpy_state(unit.load_state("context"))


def run_candidate(study, stem, seed, arm, cid, ctx_unit, context, pairs, root=None):
    from model.t1.pairwise_adaptation import metrics
    from model.t1.pairwise_training import fit_forest
    key = ukey(study, stem, f"{arm}_{cid}", seed)
    config = dict(experiment=EXPERIMENT, role="candidate", protocol=PROTOCOL, task=stem, seed=int(seed), arm=arm,
                  candidate=cid, settings=heuzi_pair()[cid], context=identity(ctx_unit))
    unit = finished(key, config, root)
    if unit is not None:
        return unit
    kind, part = context["task_type"], context["val"]
    started = time.perf_counter()
    with tracking.open_run(key, config=config, root=root) as run:
        model, info = fit_forest(context, pairs(), heuzi_pair()[cid], seed=int(seed), run=run)
        prediction = adapter.predict_modes(model, context, part)
        row = dict(task=stem, seed=int(seed), arm=arm, candidate=cid, n_pairs=len(pairs()["a"]),
                   selected_epoch=info["selected_epoch"], epochs_run=info["epochs_run"])
        for mode in adapter.MODES:
            row.update({f"val_{k}_{mode}": v for k, v in
                        metrics(prediction[mode], part["target"], kind, part["p0_all"]).items()})
        row["elapsed_seconds"] = time.perf_counter() - started
        run.save_state("model", records.pack(model))
        run.log_record("row", row)
        run.log_record("history", info["history"])
        run.log_final(records.numeric({k: v for k, v in row.items() if not isinstance(v, bool)}))
    scores = ", ".join(f"{k}={v:.6f}" for k, v in row.items() if k.startswith("val_error"))
    print(f"[candidate] {key.run_id}: {scores}", flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


def select(cands):
    rows = [records.record(u, "row") for u in cands]
    options = [dict(candidate=r["candidate"], mode=m, val_error=r[f"val_error_{m}"],
                    val_task_loss=r[f"val_task_loss_{m}"]) for r in rows for m in adapter.MODES]
    return min(options, key=adapter.selection_key), options


def wrong_of(pred, target, kind):
    if kind != "classification":
        return None
    return int((np.asarray(pred).argmax(1) != np.asarray(target).astype(int)).sum())


def run_eval(study, stem, seed, arm, ctx_unit, context, cands, test_sets, reference, root=None):
    """Selection on validation (frozen first), then test once for each case base in ``test_sets`` ({name: callable
    returning the context with that case base's test part}); ``reference`` {name: retrieval error} of the same case
    bases, which the recomputed contexts must reproduce."""
    from model.t1.pairwise_adaptation import metrics
    chosen, options = select(cands)
    key = ukey(study, stem, f"{arm}_eval", seed)
    config = dict(experiment=EXPERIMENT, role="selected", protocol=PROTOCOL, task=stem, seed=int(seed), arm=arm,
                  candidates=[identity(u) for u in cands], selected_candidate=chosen["candidate"],
                  selected_mode=chosen["mode"], context=identity(ctx_unit), test_sets=sorted(test_sets))
    unit = finished(key, config, root)
    if unit is not None:
        return unit
    kind, mode = context["task_type"], chosen["mode"]
    started = time.perf_counter()
    with tracking.open_run(key, config=config, root=root) as run:
        run.load_resume()
        run.log_record("selection", dict(chosen=chosen, options=options))  # frozen before any test prediction
        sel = next(u for u in cands if records.record(u, "row")["candidate"] == chosen["candidate"])
        forest = records.unpack(sel.load_state("model"))
        rows, preds = [], {}
        for name in sorted(test_sets):
            ctx = test_sets[name]()
            part = ctx["test"]
            final = adapter.predict_modes(forest, ctx, part)[mode]
            m = metrics(final, part["target"], kind, part["p0_all"])
            base = metrics(part["p0_all"], part["target"], kind)
            ref = reference.get(name)
            if ref is not None and abs(base["error"] - ref) > PARITY_TOL * max(1.0, abs(ref)):
                raise AssertionError(f"{stem} s{seed} {arm}/{name}: context retrieval error {base['error']} differs "
                                     f"from the recorded {ref}")
            rows.append(dict(task=stem, task_type=kind, seed=int(seed), arm=arm, case_base=name,
                             selected_candidate=chosen["candidate"], selected_mode=mode,
                             selected_leaf=heuzi_pair()[chosen["candidate"]]["min_samples_leaf"],
                             val_error=chosen["val_error"], test_error=m["error"], test_task_loss=m["task_loss"],
                             n=m["n"], wrong=wrong_of(final, part["target"], kind), helped=m["helped"],
                             harmed=m["harmed"], retrieval_error=base["error"],
                             retrieval_wrong=wrong_of(part["p0_all"], part["target"], kind),
                             test_topk_mass_mean=float(np.mean(part["mass"]))))
            if not name.startswith("remove_r"):
                preds[name] = np.asarray(final, dtype=np.float32)
        run.save_state("test_predictions", records.storable(preds))
        run.log_record("rows", rows)
        run.log_final({f"{r['case_base']}/test_error": r["test_error"] for r in rows})
    shown = ", ".join(f"{r['case_base']}={r['test_error']:.6f}" for r in rows
                      if not r["case_base"].startswith("remove_r"))
    print(f"[selected] {key.run_id}: {chosen['candidate']}/{mode} {shown} ({time.perf_counter() - started:.1f}s)",
          flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


def adapter_arm(study, stem, seed, arm, source, get_model, data_ns, test_sets_of, reference, root=None):
    from model.t1.alternative_adaptation import retrieved_pairs
    ctx_unit, context = run_context(study, stem, seed, arm, source, get_model, data_ns, root)
    if context is None:
        return None
    pairs = functools.cache(lambda: retrieved_pairs(context))
    cands = [run_candidate(study, stem, seed, arm, cid, ctx_unit, context, pairs, root) for cid in candidates()]
    return run_eval(study, stem, seed, arm, ctx_unit, context, cands, test_sets_of(context), reference, root)


# ----------------------------------------------------------------------------- one job


def run_split(study, stem, seed, arms=ARMS, root=None, source_root=None):
    core_unit, model, core, ins, data = run_core(study, stem, seed, root)
    ins_unit = run_ins(study, stem, seed, core_unit, model, data, core, ins, root)
    ins_row = records.record(ins_unit, "row")
    kind = data.task_type
    failures = []
    if "c70" in arms:
        cache = {}

        def models():
            if not cache:
                cache.update(variants(model, data, core, ins, seed)[0])
            return cache

        def test_sets_of(context):
            return {name: functools.partial(ic.extend_context, context, m, data.X_test, data.y_test)
                    for name, m in models().items()}

        reference = {"core70": ins_row["core70_err"], "ins_mean": ins_row["ins_mean_err"],
                     "ins_nearest": ins_row["ins_nearest_err"],
                     **{f"remove_r{r}": e for r, e in enumerate(ins_row["remove_err_reps"])}}
        ns = SimpleNamespace(task_type=kind, X_train=data.X_train[core], y_train=data.y_train[core], X_val=data.X_val,
                             y_val=data.y_val, X_test=data.X_test, y_test=data.y_test)
        adapter_arm(study, stem, seed, "c70", dict(core70=identity(core_unit)), lambda: model, ns, test_sets_of,
                    reference, root)
    if "full" in arms:
        try:
            src_unit, trial = full_source(stem, seed, source_root)
            rec = check_full_trial(trial, data, stem, seed)

            def get_full():
                full = acf.from_state(src_unit.load_state("model"))
                got = ic.score(ic.predict(full, data.X_test), data.y_test, kind)
                tol = REPRO_ACC if kind == "classification" else REPRO_RMSE * max(1.0, abs(rec["err"]))
                if abs(got["err"] - rec["err"]) > tol:
                    raise AssertionError(f"{stem} s{seed}: the recorded full-data core scores {got['err']} on test, "
                                         f"its unit recorded {rec['err']}")
                return full

            def test_sets_full(context):
                return {"full": lambda: context}

            adapter_arm(study, stem, seed, "full", dict(full=identity(src_unit)), get_full, data, test_sets_full,
                        {"full": rec["err"]}, root)
        except FileNotFoundError as exc:
            failures.append(str(exc))
    if failures:
        raise SystemExit("; ".join(failures))


# ----------------------------------------------------------------------------- summary


def try_unit(key, root=None):
    try:
        return tracking.load_unit(key, config=None, root=root, arrays=False)
    except (FileNotFoundError, tracking.TrackingError):
        return None


def cell(err, n, wrong=None):
    return dict(test_error=float(err), n=int(n), wrong=wrong)


def collect(study, tasks, seeds, root=None, source_root=None):
    """Rows (one per task x seed x pipeline x method) from this study's units and the recorded full-data trials;
    and the list of what is missing."""
    rows, missing = [], []
    for stem in tasks:
        kind = task_type_of(stem)
        for seed in seeds:
            ins_unit = try_unit(ukey(study, stem, "ins", seed), root)
            core_unit = try_unit(ukey(study, stem, "core70", seed), root)
            if ins_unit is None or core_unit is None:
                missing.append(f"{stem} s{seed} ins")
                continue
            r = records.record(ins_unit, "row")
            crow = records.record(core_unit, "row")
            base = dict(task=stem, task_type=kind, seed=int(seed), n_core=crow["n_core"], n_ins=crow["n_ins"],
                        n_val=crow["n_val"], n_removed=r["n_removed"])
            n = r["n_test"]
            for name in ("core70", "ins_mean", "ins_nearest", "remove"):
                rows.append(dict(base, pipeline="retrieval", method=name,
                                 **cell(r[f"{name}_err"], n, r.get(f"{name}_wrong"))))
            try:
                src_unit, trial = full_source(stem, seed, source_root)
                if (trial.get("dataset") or {}).get("split_indices_sha256") != crow["full_split_sha256"]:
                    raise AssertionError(f"{stem} s{seed}: the recorded full-data core used another split")
                tm = trial["test_metrics"]
                if kind == "classification":
                    wrong = int(round((1.0 - float(tm["accuracy"])) * n))
                    rows.append(dict(base, pipeline="retrieval", method="full", **cell(wrong / n, n, wrong)))
                else:
                    rows.append(dict(base, pipeline="retrieval", method="full", **cell(tm["rmse_standardized"], n)))
            except FileNotFoundError:
                missing.append(f"{stem} s{seed} full (recorded {SOURCE_STUDY} trial)")
            for arm in ARMS:
                ev = try_unit(ukey(study, stem, f"{arm}_eval", seed), root)
                if ev is None:
                    missing.append(f"{stem} s{seed} {arm}_eval")
                    continue
                reps = []
                for x in records.record(ev, "rows"):
                    if x["case_base"].startswith("remove_r"):
                        reps.append(x)
                        continue
                    rows.append(dict(base, pipeline="pair_rf", method=x["case_base"], mode=x["selected_mode"],
                                     leaf=x["selected_leaf"], **cell(x["test_error"], x["n"], x["wrong"])))
                if reps:
                    w = [x["wrong"] for x in reps]
                    rows.append(dict(base, pipeline="pair_rf", method="remove",
                                     **cell(np.mean([x["test_error"] for x in reps]), reps[0]["n"],
                                            None if w[0] is None else float(np.mean(w)))))
    return rows, missing


def recovery(cells, tasks, seeds, rule):
    """Per task: a = core70, b = ins_<rule>, e = full (seed means); gap = a - e, recovered = a - b,
    R = (a - b) / (a - e) defined when the gap is positive (classification: summed wrong counts a > e; regression:
    mean difference > 1e-9)."""
    out = []
    for t in tasks:
        ca, cb, ce = cells.get(("core70", t)), cells.get((f"ins_{rule}", t)), cells.get(("full", t))
        if not ca or not cb or not ce or any(s not in ca or s not in cb or s not in ce for s in seeds):
            continue
        m = lambda c: float(np.mean([c[s]["test_error"] for s in seeds]))  # noqa: E731
        a, b, e = m(ca), m(cb), m(ce)
        if task_type_of(t) == "classification":
            gap_pos = sum(ca[s]["wrong"] for s in seeds) > sum(ce[s]["wrong"] for s in seeds)
        else:
            gap_pos = a - e > REG_TIE
        out.append(dict(task=t, task_type=task_type_of(t), rule=rule, core70=a, ins=b, full=e, gap=a - e,
                        recovered=a - b, gap_positive=bool(gap_pos), R=(a - b) / (a - e) if gap_pos else float("nan")))
    return out


def pooled_recovery(rec):
    defined = [r for r in rec if r["gap_positive"]]
    R = [r["R"] for r in defined]
    gap = sum(r["gap"] for r in defined)
    return dict(tasks=len(rec), tasks_gap_positive=len(defined),
                median_R=float(np.median(R)) if R else float("nan"),
                aggregate_R=sum(r["recovered"] for r in defined) / gap if defined and gap > 0 else float("nan"),
                tasks_R_ge_1=sum(x >= 1 for x in R), tasks_R_lt_0=sum(x < 0 for x in R))


def summarize(study, tasks, seeds, out_dir=None, root=None, source_root=None):
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import holm
    try:
        from tools.t1_paper_main_table import load_tasks
        groups = {k: v["group"] for k, v in load_tasks().items()}
    except Exception:  # noqa: BLE001  (group scopes are optional)
        groups = {}
    rows, missing = collect(study, tasks, seeds, root, source_root)
    scopes = {"all": list(tasks), "classification": [t for t in tasks if task_type_of(t) == "classification"],
              "regression": [t for t in tasks if task_type_of(t) == "regression"]}
    if groups:
        scopes.update(legacy=[t for t in tasks if groups.get(t) == "legacy"],
                      transfer=[t for t in tasks if groups.get(t) == "transfer"])
    primary = [("ins_mean", "core70"), ("ins_nearest", "core70"), ("core70", "full"), ("ins_mean", "full"),
               ("ins_nearest", "full")]
    reference = [("remove", "core70"), ("ins_mean", "ins_nearest")]
    comparisons, recov, recov_pooled, means = [], [], [], []
    for pipe in PIPELINES:
        cells = {}
        for r in rows:
            if r["pipeline"] == pipe:
                cells.setdefault((r["method"], r["task"]), {})[r["seed"]] = r
        for scope, st in scopes.items():
            fam = [dict(compare(cells, task_type_of, a, b, st, seeds), pipeline=pipe, scope=scope,
                        family=f"{pipe}/{scope}") for a, b in primary]
            adj = holm({i: c["p"] for i, c in enumerate(fam) if math.isfinite(c["p"])})
            for i, c in enumerate(fam):
                c.update(p_holm=adj.get(i, float("nan")), holm_family_size=len(adj))
            comparisons += fam
            for a, b in reference:
                c = compare(cells, task_type_of, a, b, st, seeds)
                comparisons.append(dict(c, pipeline=pipe, scope=scope, family="reference (not corrected)",
                                        p_holm=float("nan"), holm_family_size=0))
            for rule in ic.RULES:
                rec = recovery(cells, st, seeds, rule)
                if scope == "all":
                    recov += [dict(r, pipeline=pipe) for r in rec]
                recov_pooled.append(dict(pipeline=pipe, scope=scope, rule=rule, **pooled_recovery(rec)))
            for method in METHODS:
                vs = [r for r in rows if r["pipeline"] == pipe and r["method"] == method and r["task"] in st]
                if vs:
                    means.append(dict(pipeline=pipe, scope=scope, method=method, n_rows=len(vs),
                                      n_tasks=len({r["task"] for r in vs}),
                                      mean_test_error=float(np.mean([r["test_error"] for r in vs]))))
    per_task = []
    for pipe in PIPELINES:
        for t in tasks:
            d = dict(pipeline=pipe, task=t, task_type=task_type_of(t))
            for method in METHODS:
                vs = [r for r in rows if r["pipeline"] == pipe and r["task"] == t and r["method"] == method]
                d[method] = float(np.mean([r["test_error"] for r in vs])) if vs else None
                d[f"{method}_seeds"] = len(vs)
            sz = [r for r in rows if r["task"] == t and r["pipeline"] == "retrieval" and r["method"] == "core70"]
            if sz:
                d.update(n_core=sz[0]["n_core"], n_ins=sz[0]["n_ins"], n_removed=sz[0]["n_removed"])
            per_task.append(d)
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "rows.csv", rows)
    write_csv(out_dir / "per_task.csv", per_task)
    write_csv(out_dir / "comparisons.csv", [{k: v for k, v in c.items() if k != "per_task"} for c in comparisons])
    write_csv(out_dir / "recovery_per_task.csv", recov)
    write_csv(out_dir / "recovery_pooled.csv", recov_pooled)
    write_csv(out_dir / "means.csv", means)
    (out_dir / "summary.json").write_text(json.dumps(dict(
        study=study, experiment=EXPERIMENT, status=STATUS, n_rows=len(rows), missing=missing, means=means,
        comparisons=comparisons, recovery=recov, recovery_pooled=recov_pooled), indent=1, default=float))
    def f(x, d=4):
        return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, f".{d}f")
    md = [f"# {study}: clean case insertion (train on 70%, insert 30% without retraining)", "",
          f"Status: {STATUS} (configs/t1/insert_clean_20261207_r760/DECLARATION.md). Generated by "
          "`tools/t1_insert_clean.py --mode summarize` from runs/ only.", "",
          "Methods: `core70` = the all-case winner trained on 70% of the training rows; `ins_mean` / `ins_nearest` = "
          "+ the other 30% inserted as cases without retraining (rule mean / nearest); `remove` = core70 with "
          "floor(n/3) random cases removed (5 repeats, mean); `full` = the recorded full-data core "
          f"({SOURCE_STUDY}, {FAMILY}, same seed and test split). Pipelines: `retrieval` (retrieval only) and "
          "`pair_rf` (pair random-forest adapter fitted on that core's training retrievals, selected on validation, "
          "applied unchanged to the enlarged / reduced case base).", "",
          "Errors: classification error, regression RMSE in train-standardised units. W/T/L on the 3-seed mean per "
          "task (A better / tie / worse; classification ties exact on integer wrong counts, regression |d| <= 1e-9); "
          "GMR = geometric mean over tasks of error_A / error_B (0.5/n offset for classification); two-sided "
          "Wilcoxon over the per-task mean log ratios; Holm within the five primary comparisons of each "
          "(pipeline, scope); scopes overlap and are not jointly corrected.", "",
          "Recovery R = (core70 - ins) / (core70 - full) per task (seed means), defined only where the 70% core is "
          "worse than the full-data core (classification: summed wrong counts; regression: by more than 1e-9). "
          "R = 1: insertion without retraining recovers the whole gap; R = 0: nothing; R < 0: insertion hurts. "
          "Pooled: median R over the tasks with a positive gap and the aggregate sum(core70 - ins) / sum(core70 - "
          "full) over them.", "", f"Rows: {len(rows)}; missing: {len(missing)}", ""]
    if missing:
        md += [f"- missing: {m}" for m in missing[:60]] + ([f"- ... {len(missing) - 60} more"] if len(missing) > 60
                                                          else []) + [""]
    for pipe in PIPELINES:
        md += [f"## Pipeline {pipe}", "", "### Recovery of the gap to the full-data core", "",
               "| scope | rule | tasks | tasks with gap > 0 | median R | aggregate R | R >= 1 | R < 0 |",
               "|---|---|---:|---:|---:|---:|---:|---:|"]
        md += [f"| {r['scope']} | {r['rule']} | {r['tasks']} | {r['tasks_gap_positive']} | {f(r['median_R'], 3)} | "
               f"{f(r['aggregate_R'], 3)} | {r['tasks_R_ge_1']} | {r['tasks_R_lt_0']} |"
               for r in recov_pooled if r["pipeline"] == pipe]
        md += ["", "### Pooled comparisons", "", "| scope | A | vs | tasks | W/T/L | GMR | p | p Holm | family |",
               "|---|---|---|---:|---|---:|---:|---:|---|"]
        md += [f"| {c['scope']} | {c['A']} | {c['B']} | {c['tasks']} | {c['wtl']} | {f(c['gmr'])} | {f(c['p'])} | "
               f"{f(c['p_holm'])} | {c['family']} |" for c in comparisons if c["pipeline"] == pipe]
        md += ["", "### Per task (3-seed means)", "",
               "| task | n core / ins / removed | core70 | ins_mean | ins_nearest | remove | full | R mean "
               "| R nearest |",
               "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        rmap = {(r["task"], r["rule"]): r for r in recov if r["pipeline"] == pipe}
        for d in per_task:
            if d["pipeline"] != pipe:
                continue
            sizes = f"{d.get('n_core', '-')} / {d.get('n_ins', '-')} / {d.get('n_removed', '-')}"
            md.append(f"| {d['task']} | {sizes} | " + " | ".join(f(d[m]) for m in METHODS) + " | " +
                      " | ".join(f(rmap[(d['task'], rule)]["R"], 3) if (d["task"], rule) in rmap else "-"
                                 for rule in ic.RULES) + " |")
        md.append("")
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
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
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), help="config stems or bare dataset names")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS),
                        help="adapter arms: c70 (on the 70%% core) and full (on the recorded full-data core)")
    parser.add_argument("--root", default=None, help="run root of this study (default $NNKNN_RUNS)")
    parser.add_argument("--source-runs", default=None, help=f"run root holding {SOURCE_STUDY} (default: --root)")
    parser.add_argument("--out", default=None, help="summary directory (default: results/t1/<study>)")
    args = parser.parse_args(argv)
    tasks = list(dict.fromkeys(resolve_task(t) for t in args.tasks))  # every name checked before anything runs
    records.check_study(args.study, args.root)
    source_root = args.source_runs or args.root
    torch.set_num_threads(1)
    if args.mode == "summarize":
        return summarize(args.study, tasks, args.seeds, args.out, args.root, source_root)
    records.check_unit_paths(args.study, [(EXPERIMENT, t, u, f"s{s}") for t in tasks for u in planned_units(args.arms)
                                          for s in args.seeds], args.root)
    for stem in tasks:
        torch.set_num_threads(task_config(stem)["torch_threads"])
        for seed in args.seeds:
            run_split(args.study, stem, int(seed), tuple(args.arms), args.root, source_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
