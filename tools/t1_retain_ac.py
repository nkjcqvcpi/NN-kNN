"""RETAIN (keep/delete at fixed K) on ALL-CASE cores: study retain_ac_20261207_r760, and the masked vs all-case report.

Exploratory, our choice, not a PI decision (configs/t1/retain_ac_20261207/DECLARATION.md).

The recorded RETAIN tables (results/t1/retain_20261204_full: plan_full_r760, handoff_newpol_r760, retain_transfer_r760,
retain_ecpaper_r760) were run by tools/t1_run.py ``type: retention`` on MASKED cores (``pre_topk_mask: true``, the
confirm_final winners). This self-contained driver reruns the same protocol on the all-case core of the paper's current
retrieval model, the ``nnknn_ac`` control of configs/t1/allcase_fix_20261206 (softmax over every eligible case), with the
same tasks, seeds (30-32), K values (0.2/0.5/0.75), policies and settings, so that the two tables pair per (task, seed).
It does not import tools/t1_run.py; it reuses the importable pure functions it is built on (model/common/core.py,
model/t1/provenance.py, maintenance.py, retention.py, baselines.py via run_maintenance, candidates.py, data.py).

Per (task, seed) one job (energy_compress, cubic in n on an all-case core, runs as separate jobs per K on large
tasks, ``--policies energy_compress --K <k> --wait-core S``; they wait for the core the main job trains):
  1. core stage unit ``runs/t1/<study>/retac__<task_type>/<dataset>/_core/s<seed>``: build_model + train_retrieval with
     the nnknn_ac winner (= tools/t1_grid_search.nnknn_core_settings, 300/40 epochs); resumable (resume checkpoints of
     train_retrieval), complete -> loaded, never retrained. Holds the model and Adam state, the bias warm start, history,
     full-memory metrics and audit diagnostics (exposure, evidence and bias drift on the training stream).
  2. one audit of the core on the training stream (train_loo, per_checkpoint, no counterfactual), shared by all units.
  3. one unit per policy and K ``.../<policy>_K<k>/s<seed>``: deep copy of the core, run_maintenance at exact capacity
     K = round(k n), test without finetune, finetune 30 epochs at lr x 0.1 continuing the core's Adam state (best
     validation state kept, the start included), test after finetune. Finals use the masked units' names
     (fullmem_*, test_nofinetune_*, test_*, sel_*, n_before, n_cases, K), so tools/t1_retain_table.py reads both.
A complete unit is a no-op on rerun; an incomplete one restarts in place (units do not consume the global RNG: random
and stratified use default_rng(seed), the finetune batch order its own generator seeded with the core seed, so the
order and the subset of units run do not change any number).

    python tools/t1_retain_ac.py run --study retain_ac_20261207_r760 --task classification__iris --seed 30
    python tools/t1_retain_ac.py report --study retain_ac_20261207_r760            # reads runs/ only
    python tools/t1_retain_ac.py revise-check                                          # configs only
    python tools/t1_retain_ac.py jobs --out <jobs.jsonl>                               # loads the 29 datasets
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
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
import numpy as np  # noqa: E402
import yaml  # noqa: E402

STUDY = "retain_ac_20261207_r760"
STATUS = "exploratory, our choice, not a PI decision"
TOOL_VERSION = 1
TASK_DIR = REPO / "configs" / "t1" / "allcase_fix_20261206"
DECLARATION = "configs/t1/retain_ac_20261207/DECLARATION.md"
CONTROL = "nnknn_ac"
SEEDS = (30, 31, 32)
KS = ("0.2", "0.5", "0.75")
# the masked study's order: retention__* (7 policies), then newpol_retention__* (7 external methods)
OURS = ("bias_current", "bias_normalized", "provenance_only")
SIMPLE = ("random", "stratified", "kcenter", "coverage_reachability")
EXTERNAL = ("rc_cnn", "crr", "bbnr", "enn", "energy_compress", "knn_shapley", "loo_value")
POLICIES = ("random", "stratified", "bias_current", "provenance_only", "bias_normalized", "kcenter",
            "coverage_reachability") + EXTERNAL
TASK_TYPES = ("classification", "regression")
# Declared fallback if the full scope is too expensive (DECLARATION section 4): ours, random, kcenter and the four
# external methods the comparison needs most; K 0.2 and 0.5. Units are the same as in the full scope, so the full
# scope can be completed later without retraining anything.
REDUCED_POLICIES = ("random", "bias_current", "provenance_only", "bias_normalized", "kcenter", "rc_cnn",
                    "energy_compress", "knn_shapley", "loo_value")
REDUCED_KS = ("0.2", "0.5")
# Copied from configs/t1/retain_20261130/transfer_*_<tt>.yaml (= handoff_20261126/p2-retention/newpol_<tt>.yaml)
STATISTICS = {"source": "train_loo", "accumulation": "per_checkpoint", "counterfactual": False, "smoothing": 1.0,
              "min_retrieval_count": 2, "min_activation_mass": 0.1, "bias_normalization": "within_cohort_percentile",
              "bias_source": "current", "regression_success_tolerance": 0.5}
RETENTION = {"min_per_cohort": 2, "protect_rare_cohort_below": 0, "boundary_protect_fraction": 0.0,
             "activation_threshold": 0.05, "zero_reachability": "zero", "cache_activation_threshold": 0.05,
             "allowed_loss_increase": 0.05}
BASELINE_SETTINGS = {"classification": {"fill_policy": "random", "energy_margin": 0.2},
                     "regression": {"fill_policy": "random", "solve_tolerance": 0.5}}
FINETUNE = {"finetune_epochs": 30, "finetune_lr_scale": 0.1}
UNEXPOSED_MASS = 1e-6  # audit probe M4: an all-case case is unexposed when its total training-stream weight < 1e-6
REG_TIE = 1e-9
MASKED_STUDY_NOTE = ("plan_full_r760 (retention__*), handoff_newpol_r760 (newpol_retention__*), retain_transfer_r760; "
                     "masked tuned cores of confirm_final, pre_topk_mask true")


class UnknownTask(ValueError):
    pass


# ----------------------------------------------------------------------------- task registry


def task_registry(task_dir: Path = TASK_DIR) -> dict[str, Path]:
    """The 29 tasks of configs/t1/allcase_fix_20261206 (``<task_type>__<name>.yaml``, the acft grids left out)."""
    found = {p.stem: p for p in sorted(task_dir.glob("*.yaml")) if not p.stem.endswith("__acft")}
    if not found:
        raise FileNotFoundError(f"no task configs under {task_dir}")
    return found


def resolve_tasks(names, registry=None) -> list[str]:
    registry = task_registry() if registry is None else registry
    out = []
    for name in names:
        if name in ("all",):
            out.extend(registry)
            continue
        if name not in registry:
            raise UnknownTask(f"unknown task {name!r}; known: {', '.join(registry)}")
        out.append(name)
    return list(dict.fromkeys(out))


def load_task(task: str, registry=None) -> dict:
    """Dataset entry, splits and the nnknn_ac winner of one task (selection: fixed, one value per key)."""
    registry = task_registry() if registry is None else registry
    if task not in registry:
        raise UnknownTask(f"unknown task {task!r}; known: {', '.join(registry)}")
    cfg = yaml.safe_load(registry[task].read_text())
    if cfg.get("selection") != "fixed" or CONTROL not in cfg.get("grids", {}):
        raise ValueError(f"{registry[task]} is not a selection: fixed config with {CONTROL}")
    (ds,) = cfg["datasets"]
    tt = ds["task_type"]
    if f"{tt}__{ds['name']}" != task:
        raise ValueError(f"{registry[task]}: dataset {ds} does not match the file name")
    params = {}
    for k, v in cfg["grids"][CONTROL].items():
        if not isinstance(v, list) or len(v) != 1:
            raise ValueError(f"{task}: {CONTROL}.{k} must be a one-value list, got {v!r}")
        params[k] = v[0]
    if params.get("pre_topk_mask") is not False:
        raise ValueError(f"{task}: the all-case control must have pre_topk_mask false")
    splits = dict(cfg["splits"])
    if "max_train" in ds:  # as tools/t1_grid_search.dataset_splits
        splits["max_train"] = ds["max_train"]
    return {"task": task, "task_type": tt, "dataset": ds, "dataset_dir": ds["name"], "splits": splits,
            "params": params, "epochs": int(cfg["refit_epochs"]), "patience": int(cfg["refit_patience"]),
            "source": str(registry[task].relative_to(REPO))}


def nnknn_core_settings(params: dict) -> dict:
    """= tools/t1_grid_search.nnknn_core_settings (checked by the tests): the settings the winners were selected with."""
    return {**params, "batch_size": 64, "lr_glocal": params["lr_case"], "lr_feature": params["lr_case"] * .1}


def core_config(td: dict, seed: int, epochs: int | None = None):
    from model.common.core import CoreConfig
    return CoreConfig(task_type=td["task_type"], seed=int(seed), epochs=td["epochs"] if epochs is None else int(epochs),
                      patience=td["patience"], **nnknn_core_settings(td["params"]))


def retention_config(policy: str, task_type: str, seed: int):
    from model.t1.retention import BASELINE_POLICIES, RetentionConfig
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose from {POLICIES}")
    r = dict(RETENTION, policy=policy, seed=int(seed), notes={})
    if policy in BASELINE_POLICIES:
        r.update(BASELINE_SETTINGS[task_type])
    cfg = RetentionConfig(**r)
    cfg.validate()
    return cfg


def score_config():
    from model.t1.provenance import ScoreConfig
    s = STATISTICS
    return ScoreConfig(smoothing=float(s["smoothing"]), min_retrieval_count=float(s["min_retrieval_count"]),
                       min_activation_mass=float(s["min_activation_mass"]),
                       bias_normalization=s["bias_normalization"], bias_source=s["bias_source"])


def resolve_K(k, n: int) -> int:
    """As tools/t1_run.resolve_K for a fraction: max(1, round(k n))."""
    k = float(k)
    if not 0.0 < k <= 1.0:
        raise ValueError(f"K must be a fraction in (0, 1], got {k!r}")
    return max(1, int(round(k * n)))


def experiment(task_type: str) -> str:
    return f"retac__{task_type}"


def unit_label(policy: str, k: str) -> str:
    return f"{policy}_K{k}"


def core_identity(td: dict, seed: int, epochs: int | None = None) -> dict:
    return {"tool": "t1_retain_ac", "tool_version": TOOL_VERSION, "declaration": DECLARATION, "status": STATUS,
            "role": "core", "task": td["task"], "seed": int(seed), "dataset": td["dataset"], "splits": td["splits"],
            "family": CONTROL, "selection_source": td["source"],
            "core": dataclasses.asdict(core_config(td, seed, epochs)), "statistics": STATISTICS}


def unit_identity(td: dict, seed: int, policy: str, k: str, epochs: int | None = None) -> dict:
    rc = retention_config(policy, td["task_type"], seed)
    return {**core_identity(td, seed, epochs), "role": "retention", "policy": policy, "K": k,
            "retention": {f.name: getattr(rc, f.name) for f in dataclasses.fields(rc) if f.name != "notes"},
            "protocol": finetune_protocol(epochs)}


def finetune_protocol(smoke_epochs: int | None = None) -> dict:
    """The masked study's finetune (30 epochs at lr x 0.1); a smoke run caps the epochs at its core budget."""
    if smoke_epochs is None:
        return dict(FINETUNE)
    return {**FINETUNE, "finetune_epochs": min(FINETUNE["finetune_epochs"], int(smoke_epochs))}


def ukey(study: str, td: dict, label: str, seed: int):
    from model.t1 import records
    return records.key(study, experiment(td["task_type"]), td["dataset_dir"], label, f"s{seed}")


# ----------------------------------------------------------------------------- pieces of a job


def load_data(td: dict, seed: int):
    from model.t1.data import make_splits
    return make_splits(td["dataset"]["name"], td["task_type"], int(seed), **td["splits"])


def metrics(model, X, y, prefix: str) -> dict:
    """As tools/t1_run.test_metrics without test groups: core.evaluate's scalars with a prefix."""
    from model.common.core import evaluate
    e = evaluate(model, X, y)
    return {f"{prefix}_{k}": float(v) for k, v in e.items() if not k.startswith(("pred", "prob"))}


def reference(data):
    """The train_loo maintenance reference (tools/t1_run.maintenance_reference without an adapter)."""
    import torch
    from model.t1.candidates import MaintenanceReference
    return MaintenanceReference(data.X_train, data.y_train, torch.arange(len(data.y_train)),
                                STATISTICS["regression_success_tolerance"], None, "train_loo", None)


def run_audit(model, data):
    """tools/t1_run.audit for statistics.source train_loo, per_checkpoint, no counterfactual: (store, info)."""
    from model.t1.provenance import CaseStatisticsStore, audit_provenance
    store = CaseStatisticsStore(data.task_type)
    store.reset_counts()
    ref = reference(data)
    info = audit_provenance(model, data.X_train, data.y_train, store, exclude_identical=True,
                            counterfactual=bool(STATISTICS["counterfactual"]), step=0, reg_bins=data.reg_bins,
                            query_case_ids=ref.query_case_ids, adapter=None,
                            regression_success_tolerance=ref.regression_success_tolerance, query_nominal=None)
    return store, info


def audit_diagnostics(model, store, init_bias: float) -> dict:
    """Exposure, evidence and bias drift of the core on the training stream (the audit probe's M4 view)."""
    from model.t1.provenance import active_cohorts, score_cases
    ids = model.active_case_ids().detach().cpu().numpy()
    biases = model.biases[: len(ids)].detach().cpu().numpy().astype(float)
    sc = score_cases(ids, active_cohorts(model), biases, copy.deepcopy(store), score_config())
    unexposed = sc.A < UNEXPOSED_MASS
    drift = biases - float(init_bias)
    return {"diag_n_cases": int(len(ids)), "diag_unexposed_share": float(unexposed.mean()),
            "diag_evidenced_share": float(np.mean(sc.evidenced)),
            "diag_retrieval_count_median": float(np.median(sc.R)), "diag_activation_mass_min": float(sc.A.min()),
            "diag_bias_mean": float(biases.mean()), "diag_bias_sd": float(biases.std()),
            "diag_bias_drift_mean": float(drift.mean()),
            "diag_bias_drift_mean_unexposed": float(drift[unexposed].mean()) if unexposed.any() else float("nan"),
            "diag_Q_mean": float(sc.Q.mean())}


def train_core(run, td, data, seed, epochs=None):
    """build_model + train_retrieval (resumable inside ``run``); returns the state the units continue from."""
    from model.common.core import build_model, train_retrieval
    cc = core_config(td, seed, epochs)
    t0 = time.perf_counter()
    model = build_model(data.X_train, data.y_train, cc, data.num_classes)
    bias_init = dict(model.t1_bias_init)
    tr = train_retrieval(model, data.X_train, data.y_train, data.X_val, data.y_val, cc, run=run, resumable=True,
                         log_prefix="core/")
    fit_seconds = time.perf_counter() - t0
    state = {"model": model.state_dict(), "optimizer": tr.optimizer.state_dict(),
             "case_default_bias": float(model.case_default_bias), "bias_init": bias_init}
    return model, tr, state, fit_seconds


def rebuild_core(td, data, seed, state, epochs=None):
    """The recorded core and its Adam state, rebuilt from the core unit's state."""
    from model.common.core import build_model, make_optimizer
    cc = core_config(td, seed, epochs)
    model = build_model(data.X_train, data.y_train, cc, data.num_classes)
    model.load_state_dict(state["model"])
    model._invalidate_case_cache()
    model.case_default_bias = state["case_default_bias"]
    model.t1_bias_init = dict(state["bias_init"])
    opt = make_optimizer(model, cc)
    opt.load_state_dict(state["optimizer"])
    return model, opt, cc


def core_stage(study, td, data, seed, epochs=None, root=None, wait_core: float = 0.0, poll: float = 60.0):
    """(model, optimizer, cc, core finals): loaded when the core unit is complete, else trained and recorded.

    ``wait_core`` > 0: when another live process is training this core (UnitBusyError), wait up to that many seconds
    for it to complete and load it (split jobs of one (task, seed) start together; the first one trains the core)."""
    from model.common import tracking
    from model.t1 import records
    key, ident = ukey(study, td, "_core", seed), core_identity(td, seed, epochs)
    deadline = time.monotonic() + float(wait_core)
    while True:
        done = tracking.load_unit(key, config=ident, root=root, arrays=False)
        if done is not None:
            print(f"[recorded] {key.run_id} is complete; loaded, not trained again", flush=True)
            model, opt, cc = rebuild_core(td, data, seed, done.load_state("core"), epochs)
            return model, opt, cc, done.final()
        try:
            run = tracking.open_run(key, config=ident, root=root)
            break
        except tracking.UnitBusyError:
            if time.monotonic() >= deadline:
                raise
            print(f"[wait] {key.run_id} is being trained by another job; waiting", flush=True)
            time.sleep(poll)
    with run:
        model, tr, state, fit_seconds = train_core(run, td, data, seed, epochs)
        run.save_state("core", state)
        run.log_record("history", records.ordered({"core": tr.history}))
        store, info = run_audit(model, data)
        final = {"n_train": int(len(data.y_train)), "n_val": int(len(data.y_val)), "n_test": int(len(data.y_test)),
                 "n_features": int(data.X_train.shape[1]), "epochs_run": int(tr.epochs_run),
                 "best_epoch": int(tr.best_epoch), "fit_seconds": float(fit_seconds),
                 "bias_init_value": float(state["bias_init"]["value"]),
                 "audit_mean_loss_pre": float(info["mean_loss_pre"]), "audit_mean_loss_final": float(info["mean_loss_final"]),
                 **metrics(model, data.X_val, data.y_val, "val"), **metrics(model, data.X_test, data.y_test, "fullmem"),
                 **audit_diagnostics(model, store, state["bias_init"]["value"])}
        run.log_final(final)
    print(f"[stage] {key.run_id} recorded ({fit_seconds:.0f} s, {tr.epochs_run} epochs)", flush=True)
    model, opt, cc = rebuild_core(td, data, seed, state, epochs)  # continue from exactly what was recorded
    return model, opt, cc, final


def retention_unit(base, base_opt, cc, data, store_state, ainfo, policy, k, seed, fullmem, protocol=FINETUNE):
    """One policy at one K on a copy of the core: (finals, records, kept case ids, final model state)."""
    from model.common.core import clone_optimizer, train_retrieval
    from model.t1.maintenance import CaseArchive, run_maintenance
    from model.t1.provenance import CaseStatisticsStore
    model = copy.deepcopy(base)
    n = model.case_count()
    K = resolve_K(k, n)
    rcfg = retention_config(policy, data.task_type, seed)
    opt = clone_optimizer(base_opt, model, cc)  # continue the core's Adam state (as tools/t1_run.run_retention)
    store = CaseStatisticsStore.from_state_dict(copy.deepcopy(store_state))
    t0 = time.perf_counter()
    res = run_maintenance(model, store, CaseArchive(), K, rcfg, score_config(), step=0, run_id=unit_label(policy, k),
                          optimizer=opt, reg_bins=data.reg_bins, reference=reference(data))
    t1 = time.perf_counter()
    m = {"K": int(K), "n_before": int(n), "n_cases": int(model.case_count()), "n_test": int(len(data.y_test)),
         **fullmem, **metrics(model, data.X_test, data.y_test, "test_nofinetune"),
         "audit_mean_loss_pre": float(ainfo["mean_loss_pre"]), "audit_mean_loss_final": float(ainfo["mean_loss_final"])}
    ft = train_retrieval(model, data.X_train, data.y_train, data.X_val, data.y_val, cc,
                         epochs=int(protocol["finetune_epochs"]), optimizer=opt,
                         lr_scale=float(protocol["finetune_lr_scale"]), include_initial=True)
    t2 = time.perf_counter()
    m.update(metrics(model, data.X_test, data.y_test, "test"))
    m.update({f"sel_{a}": b for a, b in res["summary"].items()
              if isinstance(b, (int, float, np.integer, np.floating)) and not isinstance(b, bool)})
    m.update({"finetune_best_epoch": int(ft.best_epoch), "finetune_epochs_run": int(ft.epochs_run),
              "seconds_selection": float(t1 - t0), "seconds_finetune": float(t2 - t1)})
    summary = {a: b for a, b in res["summary"].items() if isinstance(b, (str, int, float, bool)) or b is None}
    return m, {"maintenance_summary": summary, "finetune_history": ft.history}, \
        np.asarray(res["kept_case_ids"], dtype=np.int64), model.state_dict()


def run_job(study, task, seed, policies=POLICIES, ks=KS, *, epochs=None, root=None, wait_core: float = 0.0) -> dict:
    """Every unit of (task, seed); complete units are skipped. Returns counts."""
    import torch
    from model.common import tracking
    from model.t1 import records
    torch.set_num_threads(1)
    td = load_task(task)
    for p in policies:
        retention_config(p, td["task_type"], seed)  # unknown policy or bad setting: fail before any training
    for k in ks:
        resolve_K(k, 10)
    if int(seed) not in SEEDS and epochs is None:
        raise ValueError(f"seed {seed} is not one of the declared seeds {SEEDS}")
    records.check_study(study, root)
    labels = [unit_label(p, k) for p in policies for k in ks]
    records.check_unit_paths(study, [(experiment(td["task_type"]), td["dataset_dir"], lab, f"s{seed}")
                                     for lab in ["_core", *labels]], root)
    todo = [(p, k) for p in policies for k in ks
            if tracking.resolve_unit(ukey(study, td, unit_label(p, k), seed), root=root,
                                     config=unit_identity(td, seed, p, k, epochs)) is None]
    counts = {"units": len(labels), "already_complete": len(labels) - len(todo), "written": 0}
    if not todo:
        print(f"[recorded] {task} s{seed}: all {len(labels)} units complete; nothing to do", flush=True)
        return counts
    data = load_data(td, seed)
    base, base_opt, cc, core_final = core_stage(study, td, data, seed, epochs, root, wait_core)
    fullmem = {a: b for a, b in core_final.items() if a.startswith("fullmem_")}
    store, ainfo = run_audit(base, data)
    store_state = store.state_dict()
    for p, k in todo:
        key, ident = ukey(study, td, unit_label(p, k), seed), unit_identity(td, seed, p, k, epochs)
        if tracking.resolve_unit(key, config=ident, root=root) is not None:  # a concurrent writer
            continue
        m, recs, kept, state = retention_unit(base, base_opt, cc, data, store_state, ainfo, p, k, seed, fullmem,
                                              finetune_protocol(epochs))
        with tracking.open_run(key, config=ident, root=root) as run:
            run.log_final(m)
            for name, obj in recs.items():
                run.log_record(name, records.ordered(obj))
            run.log_array("kept_case_ids", kept)
            run.save_state("checkpoint", state)
        counts["written"] += 1
        metric = m.get("test_accuracy_pre", m.get("test_rmse_pre"))
        print(f"[done] {key.run_id} K={m['K']} metric={metric:.4f} sel={m['seconds_selection']:.1f}s "
              f"ft={m['seconds_finetune']:.1f}s", flush=True)
    return counts


# ----------------------------------------------------------------------------- statistics (pure)


def gmr(pairs) -> tuple[float, int, int]:
    """Geometric mean of b / a over pairs (a, b) with both > 0; (value, pairs used, pairs dropped)."""
    logs = [math.log(b / a) for a, b in pairs if a > 0 and b > 0]
    return (math.exp(sum(logs) / len(logs)) if logs else float("nan")), len(logs), len(pairs) - len(logs)


def wilcoxon(d) -> tuple[float, int]:
    """(two-sided p, n nonzero), zero_method wilcox; NaN with fewer than 2 nonzero differences."""
    from scipy import stats
    d = np.asarray(d, float)
    nz = int(np.count_nonzero(d))
    if nz < 2:
        return float("nan"), nz
    return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue), nz


def holm(pvalues) -> list[float]:
    """Holm-adjusted p-values (NaN stays NaN and is not counted)."""
    p = np.asarray(pvalues, float)
    idx = [i for i in np.argsort(p) if np.isfinite(p[i])]
    m, out, running = len(idx), np.full(len(p), np.nan), 0.0
    for rank, i in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out.tolist()


def wrong_count(accuracy: float, n_test: int) -> int:
    """Integer wrong count of a recorded (float32) accuracy; raises when it is not near an integer."""
    w = (1.0 - float(accuracy)) * int(n_test)
    r = int(round(w))
    if abs(w - r) > 1e-3:
        raise ValueError(f"accuracy {accuracy} on {n_test} test rows is not an integer wrong count ({w})")
    return r


def compare_errors(per_task: list[dict]) -> dict:
    """Pooled comparison of arm b against arm a over tasks.

    ``per_task`` rows: task, err_a, err_b (3-seed means), tie (bool: classification equal summed wrong counts,
    regression |d| <= 1e-9). W = b better (lower error). GMR = geomean(err_b / err_a), < 1 = b better."""
    if not per_task:
        return {"tasks": 0}
    ea = np.array([r["err_a"] for r in per_task], float)
    eb = np.array([r["err_b"] for r in per_task], float)
    tie = np.array([bool(r["tie"]) for r in per_task])
    d = eb - ea
    w, lo = int(((d < 0) & ~tie).sum()), int(((d > 0) & ~tie).sum())
    g, used, dropped = gmr(list(zip(ea, eb)))
    p, nz = wilcoxon(np.where(tie, 0.0, d))
    return {"tasks": len(per_task), "err_a": float(ea.mean()), "err_b": float(eb.mean()), "d_mean": float(d.mean()),
            "W": w, "T": len(d) - w - lo, "L": lo, "gmr": g, "gmr_tasks": used, "gmr_dropped": dropped,
            "wilcoxon_p": p, "wilcoxon_n": nz}


# ----------------------------------------------------------------------------- report (reads runs/ only)


@contextlib.contextmanager
def retain_table_studies(studies: dict):
    """tools/t1_retain_table with its module-level STUDIES temporarily replaced (its functions read the global)."""
    from tools import t1_retain_table as rt
    saved = dict(rt.STUDIES)
    rt.STUDIES.clear()
    rt.STUDIES.update(studies)
    try:
        yield rt
    finally:
        rt.STUDIES.clear()
        rt.STUDIES.update(saved)


def dump_study(study: str, out: Path, root=None) -> int:
    """One JSON line per unit of the all-case study (policy units in tools/t1_retain_table's dump format, plus the
    core units with ``run == "_core"``). Reads only the run root."""
    from model.common.tracking import runs_root
    from tools import t1_retain_table as rt
    base = runs_root(root) / "t1" / study
    lines = []
    if not base.is_dir():
        lines.append({"study": study, "status": "missing_study"})
    else:
        for ed in sorted(p for p in base.iterdir() if p.is_dir() and p.name.startswith("retac__")):
            for dd in sorted(p for p in ed.iterdir() if p.is_dir()):
                for rd in sorted(p for p in dd.iterdir() if p.is_dir() and (p.name == "_core" or rt.RUN_RE.match(p.name))):
                    for u in sorted(p for p in rd.iterdir() if p.is_dir() and p.name.startswith("s")):
                        lines.append({"study": study, "experiment": ed.name, "dataset": dd.name, "run": rd.name,
                                      "seed": u.name, **rt._read_unit(str(u))})
    with open(out, "w") as fh:
        for line in lines:
            fh.write(json.dumps(line) + "\n")
    return len(lines)


def dump_masked(out: Path, workers: int = 8) -> int:
    """tools/t1_retain_table.py dump of the recorded masked studies (its STUDIES), into ``out``."""
    from tools import t1_retain_table as rt
    rt.dump(argparse.Namespace(out=str(out), workers=workers, seeds=list(rt.SEEDS)))
    return sum(1 for _ in open(out))


def _frames(ac_dump: Path, mk_dump: Path, study: str, tasks: list[str]):
    """(all-case frame, masked frame) of tools/t1_retain_table.load_units, deduplicated, restricted to the 29 tasks,
    the 14 policies and the main K values; masked energy_compress_paper and synthetic_diag are left out."""
    from tools import t1_retain_table as rt
    keep = {f"{t.split('__', 1)[0][:3]}:{t.split('__', 1)[1]}" for t in tasks}
    with retain_table_studies({study: None}) as r:
        ac, _ = r.load_units(ac_dump)
        ac, _ = r.dedupe(ac)
    mk, _ = rt.load_units(mk_dump)
    mk, _ = rt.dedupe(mk)
    out = []
    for df in (ac, mk):
        df = df[df.task.isin(keep) & df.policy.isin(POLICIES) & df.K.isin(KS) & df.seed.isin([f"s{s}" for s in SEEDS])]
        out.append(df.copy())
    return out[0], out[1]


def _core_lines(ac_dump: Path) -> dict:
    cores = {}
    for line in open(ac_dump):
        r = json.loads(line)
        if r.get("run") == "_core" and r.get("status") == "complete":
            tt = r["experiment"].rsplit("__", 1)[-1]
            cores[(f"{tt[:3]}:{r['dataset']}", r["seed"])] = r["final"]
    return cores


def _err(row_metric, task_type):
    return 1.0 - row_metric if task_type == "classification" else row_metric


def _per_task(a, b, task_type, n_test, metric):
    """Per-task 3-seed mean errors of two unit frames paired on (task, seed); classification ties on summed wrong
    counts (n_test from the all-case core unit of the same task and seed)."""
    pairs = a.merge(b, on=["task", "seed"], suffixes=("_a", "_b"))
    pairs = pairs[(pairs.n_before_a == pairs.n_before_b)]
    rows = []
    for task, g in pairs.groupby("task"):
        if g.seed.nunique() != len(SEEDS) or any((task, s) not in n_test for s in g.seed):
            continue
        ea = float(np.mean([_err(v, task_type) for v in g[metric + "_a"]]))
        eb = float(np.mean([_err(v, task_type) for v in g[metric + "_b"]]))
        if task_type == "classification":
            wa = sum(wrong_count(v, n_test[(task, s)]) for v, s in zip(g[metric + "_a"], g.seed))
            wb = sum(wrong_count(v, n_test[(task, s)]) for v, s in zip(g[metric + "_b"], g.seed))
            tie = wa == wb
        else:
            tie = abs(eb - ea) <= REG_TIE
        rows.append({"task": task, "err_a": ea, "err_b": eb, "tie": tie})
    return rows


def comparison_tables(ac, mk, cores) -> tuple:
    """(masked vs all-case per policy; within-core policy vs random / energy_compress) as frames."""
    import pandas as pd
    n_test = {k: int(v["n_test"]) for k, v in cores.items()}
    ok_ac = ac[ac.ok & ac.apply(lambda r: (r.task, r.seed) in n_test, axis=1)] if len(ac) else ac
    ok_mk = mk[mk.ok & mk.task.isin(set(ok_ac.task))] if len(mk) else mk
    cross, within = [], []
    for metric in ("m", "m_nofinetune"):
        for tt in TASK_TYPES:
            block = []
            for policy in POLICIES:
                for K in KS:
                    a = ok_mk[(ok_mk.task_type == tt) & (ok_mk.policy == policy) & (ok_mk.K == K)]
                    b = ok_ac[(ok_ac.task_type == tt) & (ok_ac.policy == policy) & (ok_ac.K == K)]
                    rows = _per_task(a, b, tt, n_test, metric)
                    block.append({"metric": metric, "task_type": tt, "policy": policy, "K": K, "a": "masked",
                                  "b": "allcase", **compare_errors(rows)})
            for r, p in zip(block, holm([r.get("wilcoxon_p", float("nan")) for r in block])):
                r["holm_p"] = p
            cross += block
            if metric == "m":  # the full-memory cores themselves (one value per task and seed)
                a = ok_mk[ok_mk.task_type == tt].drop_duplicates(["task", "seed"])
                b = ok_ac[ok_ac.task_type == tt].drop_duplicates(["task", "seed"])
                cross.append({"metric": "m_fullmem", "task_type": tt, "policy": "full_memory(core)", "K": "-",
                              "a": "masked", "b": "allcase", **compare_errors(_per_task(a, b, tt, n_test, "m_fullmem")),
                              "holm_p": float("nan")})
            for core, df in (("masked", ok_mk), ("allcase", ok_ac)):
                for ref in ("random", "energy_compress"):
                    block = []
                    for policy in POLICIES:
                        if policy == ref:
                            continue
                        for K in KS:
                            a = df[(df.task_type == tt) & (df.policy == ref) & (df.K == K)]
                            b = df[(df.task_type == tt) & (df.policy == policy) & (df.K == K)]
                            pa = a.merge(b[["task", "seed", "fullmem_metric_pre", "fullmem_loss_pre"]],
                                         on=["task", "seed"], suffixes=("", "_b"))
                            same = pa[(pa.fullmem_metric_pre == pa.fullmem_metric_pre_b)
                                      & ((pa.fullmem_loss_pre == pa.fullmem_loss_pre_b)
                                         | (pa.fullmem_loss_pre.isna() & pa.fullmem_loss_pre_b.isna()))]
                            keys = set(zip(same.task, same.seed))
                            a = a[np.array([(t, s) in keys for t, s in zip(a.task, a.seed)], dtype=bool)]
                            b = b[np.array([(t, s) in keys for t, s in zip(b.task, b.seed)], dtype=bool)]
                            rows = _per_task(a, b, tt, n_test, metric)
                            block.append({"metric": metric, "task_type": tt, "core": core, "ref": ref,
                                          "policy": policy, "K": K, **compare_errors(rows)})
                    for r, p in zip(block, holm([r.get("wilcoxon_p", float("nan")) for r in block])):
                        r["holm_p"] = p
                    within += block
    return pd.DataFrame(cross), pd.DataFrame(within)


def _cell(r) -> str:
    if not r.get("tasks"):
        return "-"
    hp = r.get("holm_p")
    star = "*" if isinstance(hp, float) and np.isfinite(hp) and hp < 0.05 else ""
    return f"{r['W']}/{r['T']}/{r['L']} GMR {r['gmr']:.3f}{star} (n {r['tasks']})"


def write_report(out: Path, study: str, ac_dump: Path, mk_dump: Path, tasks: list[str]) -> Path:
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    # (a) the masked study's own tables, on the all-case units (tools/t1_retain_table.table, unchanged)
    with retain_table_studies({study: None}) as rt:
        rt.table(argparse.Namespace(dump=str(ac_dump), out=str(out / "allcase_tables"), seeds=list(rt.SEEDS),
                                    tie=rt.TIE, exclude_tasks=[], extra_studies=[]))
    ac, mk = _frames(ac_dump, mk_dump, study, tasks)
    cores = _core_lines(ac_dump)
    cross, within = comparison_tables(ac, mk, cores)
    cross.to_csv(out / "masked_vs_allcase.csv", index=False)
    within.to_csv(out / "within_core_vs_refs.csv", index=False)
    core_df = pd.DataFrame([{"task": t, "seed": s, **v} for (t, s), v in sorted(cores.items())])
    core_df.to_csv(out / "allcase_cores.csv", index=False)
    md = [f"# RETAIN on all-case cores ({study}) vs the recorded masked study", "",
          f"**{STATUS}.** Generated by tools/t1_retain_ac.py report from run units only (dumps: `{ac_dump.name}`, "
          f"`{mk_dump.name}`). Definitions: {DECLARATION}.", "",
          f"Masked = {MASKED_STUDY_NOTE}. All-case = {CONTROL} winner of configs/t1/allcase_fix_20261206, same tasks, "
          f"splits and seeds {', '.join(map(str, SEEDS))}, K {'/'.join(KS)}. Error = 1 - accuracy / RMSE (standardised "
          "target). Pairing per (task, seed) with equal n_before; a task enters a cell with all 3 seeds. "
          "Ties: classification equal summed wrong counts, regression |d| <= 1e-9. W = b better; GMR = geomean of "
          "err_b / err_a over tasks (< 1: b better); * = Holm-adjusted Wilcoxon p < 0.05 (Holm over the cells of one "
          "table row block: 14 policies x 3 K, or 13 x 3 within a core).", "",
          "The same tables as the masked study (same-K table, direct W/T/L, curve) on the all-case units: "
          "`allcase_tables/` (tools/t1_retain_table.py table).", ""]
    if len(core_df):
        md += ["## All-case cores: exposure, evidence and bias (training stream, leave-one-out)", ""]
        g = core_df.assign(task_type=core_df.task.str[:3]).groupby("task_type")
        spec = {"units": ("seed", "size"), "unexposed_share": ("diag_unexposed_share", "mean"),
                "evidenced_share": ("diag_evidenced_share", "mean"), "bias_drift": ("diag_bias_drift_mean", "mean"),
                "epochs": ("epochs_run", "mean"), "fit_h": ("fit_seconds", lambda s: s.sum() / 3600)}
        summ = g.agg(**{k: v for k, v in spec.items() if v[0] in core_df.columns}).reset_index()
        md += [_frame_md(summ), ""]
    for metric, label in (("m", "after finetune"), ("m_nofinetune", "without finetune")):
        md += [f"## Masked (a) vs all-case (b), test error {label}", ""]
        fm = cross[cross.metric == "m_fullmem"] if len(cross) else cross
        if metric == "m" and len(fm):
            md += ["Full-memory cores (no retention): " + "; ".join(
                f"{r['task_type']}: masked {r['err_a']:.4f} vs all-case {r['err_b']:.4f}, {_cell(r)}"
                for r in fm.to_dict("records") if r.get("tasks")), ""]
        for tt in TASK_TYPES:
            s = cross[(cross.metric == metric) & (cross.task_type == tt)] if len(cross) else cross
            if not len(s):
                continue
            rows = []
            for policy in POLICIES:
                row = {"policy": policy}
                for K in KS:
                    r = s[(s.policy == policy) & (s.K == K)]
                    if len(r):
                        r = r.iloc[0].to_dict()
                        row[f"K{K} err masked"] = f"{r['err_a']:.4f}" if r.get("tasks") else "-"
                        row[f"K{K} err allcase"] = f"{r['err_b']:.4f}" if r.get("tasks") else "-"
                        row[f"K{K} W/T/L"] = _cell(r)
                rows.append(row)
            md += [f"### {tt}", "", _frame_md(pd.DataFrame(rows)), ""]
        for ref in ("random", "energy_compress"):
            md += [f"## Each policy vs {ref} inside each core, test error {label} (a = {ref}, b = policy)", ""]
            for tt in TASK_TYPES:
                s = within[(within.metric == metric) & (within.task_type == tt) & (within.ref == ref)] \
                    if len(within) else within
                if not len(s):
                    continue
                rows = []
                for policy in POLICIES:
                    if policy == ref:
                        continue
                    row = {"policy": policy}
                    for core in ("masked", "allcase"):
                        for K in KS:
                            r = s[(s.core == core) & (s.policy == policy) & (s.K == K)]
                            row[f"{core} K{K}"] = _cell(r.iloc[0].to_dict()) if len(r) else "-"
                    rows.append(row)
                md += [f"### {tt}", "", _frame_md(pd.DataFrame(rows)), ""]
    path = out / "report.md"
    path.write_text("\n".join(md) + "\n")
    return path


def _frame_md(df) -> str:
    def f(v):
        return format(v, ".4f") if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(f(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- revise check (configs only)


REVNOISE_DIR = REPO / "configs" / "t1" / "revnoise_20261130"


def revise_check(registry=None) -> list[dict]:
    """Is the recorded revise study (revnoise_20261130_r760) already on the all-case nnknn_ac core? Compares, per
    classification task and noise rate, the revnoise config's core (template + core_by_dataset) with the nnknn_ac
    CoreConfig of configs/t1/allcase_fix_20261206. Reads configs only."""
    from model.common.core import CoreConfig
    rows = []
    registry = task_registry() if registry is None else registry
    for path in sorted(REVNOISE_DIR.glob("classification__*__n*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        (ds,) = cfg["datasets"]
        task = f"classification__{ds['name']}"
        td = load_task(task, registry)
        core = {**cfg["core"], **cfg["core_by_dataset"][task]}
        want = dataclasses.asdict(core_config(td, 50))
        keys = sorted(set(core) & set(want) - {"task_type", "seed"})
        diff = {k: (core[k], want[k]) for k in keys if core[k] != want[k]}
        missing = sorted(set(want) - set(core) - {"task_type", "seed"})
        defaults = dataclasses.asdict(CoreConfig(task_type="classification"))
        default_ok = all(defaults[k] == want[k] for k in missing)  # tools/t1_run.core_cfg_for leaves them to defaults
        rows.append({"config": path.name, "task": task, "rate": ds["label_noise"]["rate"], "seeds": cfg["seeds"],
                     "pre_topk_mask": core["pre_topk_mask"], "differences": diff,
                     "keys_left_to_defaults": missing, "defaults_equal": default_ok,
                     "same_as_nnknn_ac": not diff and default_ok and core["pre_topk_mask"] is False})
    return rows


# ----------------------------------------------------------------------------- jobs (cost model)


# Measured on accel (configs/t1/allcase_fix_20261206/DECLARATION.md, "Cost"; confirmed by the accel smoke on
# tabarena_363681): 3000 training rows, one thread, s/epoch raw D=20: 7.1, D=100: 25.0, mlp (100 inputs): 8.6.
# Linear in D for raw, quadratic in n.
RAW_A, RAW_B, MLP_S = 2.62, 0.2238, 8.6
CORE_EPOCHS_EST = 200  # nnknn_ac: mean 146 epochs run, 13 of 87 units at the 300 budget (allcase_fix summary sec. 6)
# energy_compress on an all-case core: every deletion recomputes the removal deltas of ALL reference queries against
# ALL cases (baselines._energy_compress: aff = every row when the engine has no top-k), [n, n, C] float64 arrays.
# Measured on accel (one ActivationEngine.removal_rows call, n = 3000): 3.6 s per step per output column (C = 1
# regression, C = classes). Steps = n - K, every step at full width.
EC_STEP_S = 3.6
EC_SPLIT_SECONDS = 1200  # calibrated r760 seconds above which energy_compress runs as its own jobs, one per K


def epoch_seconds(n_train: int, n_features: int, representation: str) -> float:
    scale = (n_train / 3000.0) ** 2
    return scale * (MLP_S if representation == "mlp" else RAW_A + RAW_B * n_features)


def ec_seconds(n_train: int, n_outputs: int, k: str) -> float:
    """accel seconds of energy_compress selection at K = k (sequential deletion, full recompute per step)."""
    steps = n_train - resolve_K(k, n_train)
    return steps * EC_STEP_S * max(1, int(n_outputs)) * (n_train / 3000.0) ** 2


def job_estimate(n_train: int, n_features: int, representation: str, policies=POLICIES, ks=KS,
                 calibration: float = 1.0, n_outputs: int = 1, core: bool = True) -> dict:
    """Seconds and GB of one job. Epoch equivalents: core (CORE_EPOCHS_EST, when ``core``) + audit (1) + per unit the
    finetune (31 epochs on K/n of the cases) + 3 for evaluation and selection; energy_compress adds its own
    selection model (``ec_seconds``)."""
    e = epoch_seconds(n_train, n_features, representation)
    units = len(policies) * len(ks)
    eq = (CORE_EPOCHS_EST if core else 0) + 1 + sum((FINETUNE["finetune_epochs"] + 1) * float(k) for k in ks) * \
        len(policies) + 3 * units
    seconds = eq * e
    if "energy_compress" in policies:
        seconds += sum(ec_seconds(n_train, n_outputs, k) for k in ks)
    seconds = 60 + seconds * calibration
    d = 16 if representation == "mlp" else n_features
    # evaluate(): [512, n, D] float32, ~4 alive; activation engine: [n, n] float64 arrays, energy_compress
    # [n, n, C] float64 (~8 alive); torch/python ~1 GB; x1.5 margin
    gb = 1.0 + 4 * 512 * n_train * d * 4 / 1e9 + 12 * n_train ** 2 * 8 / 1e9 + 8 * n_train ** 2 * max(1, n_outputs) * 8 / 1e9
    return {"est_seconds": int(math.ceil(seconds)), "mem_gb": float(math.ceil(gb * 1.5))}


def task_jobs(task: str, seed: int, shape: tuple, *, study: str, cwd: str, python: str, logs: str,
              calibration: float, policies=POLICIES, ks=KS) -> list[dict]:
    """The jobs of one (task, seed): one job for the core and every policy; when energy_compress is estimated above
    EC_SPLIT_SECONDS it gets one job per K that waits for the core (``--wait-core``)."""
    td = load_task(task)
    n, dims, outputs = shape
    rep = td["params"]["representation"]
    ec_total = sum(ec_seconds(n, outputs, k) for k in ks) * calibration if "energy_compress" in policies else 0.0
    split = ec_total > EC_SPLIT_SECONDS
    main_pol = [p for p in policies if not (split and p == "energy_compress")]

    def job(name, pols, kk, core, extra=()):
        argv = [python, "tools/t1_retain_ac.py", "run", "--study", study, "--task", task, "--seed", str(seed)]
        if list(pols) != list(POLICIES):
            argv += ["--policies", *pols]
        if list(kk) != list(KS):
            argv += ["--K", *kk]
        est = job_estimate(n, dims, rep, tuple(pols), tuple(kk), calibration, outputs, core)
        return {"name": name, "cwd": cwd, "argv": argv + list(extra), "log": f"{logs}/{study}/{name}.log", **est}

    out = [job(f"retac_{task}_s{seed}", main_pol, ks, True)]
    if split:
        for k in ks:
            j = job(f"retac_{task}_s{seed}_ec{k}", ["energy_compress"], [k], False, ["--wait-core", "21600"])
            j["est_seconds"] += out[0]["est_seconds"] // 4  # may wait for the core (about a quarter of the main job)
            out.append(j)
    return out


def write_jobs(out: Path, study: str, tasks, seeds, shapes: dict, *, cwd: str, python: str, logs: str,
               calibration: float, policies=POLICIES, ks=KS) -> list[dict]:
    jobs = []
    for task in tasks:
        shape = shapes[task] if len(shapes[task]) == 3 else (*shapes[task], 1)
        for seed in seeds:
            jobs += task_jobs(task, seed, shape, study=study, cwd=cwd, python=python, logs=logs,
                              calibration=calibration, policies=policies, ks=ks)
    # longest first, but every main (core-training) job before the energy_compress jobs that wait for it
    jobs.sort(key=lambda j: ("--wait-core" in j["argv"], -j["est_seconds"]))
    with open(out, "w") as fh:
        for j in jobs:
            fh.write(json.dumps(j) + "\n")
    return jobs


def calibration_factor(shapes: dict, tasks) -> float:
    """Scale the accel per-epoch model so that 146 epochs per nnknn_ac unit (3 seeds per task) sum to the recorded
    5.114 fit hours of allcase_fix_20261206_r760 (r760, 87 units). Applied to the energy_compress model too
    (assumption: numpy and torch per-thread speed ratios r760/accel are similar)."""
    total = sum(3 * 146 * epoch_seconds(*shapes[t][:2], load_task(t)["params"]["representation"]) for t in tasks)
    return 5.114 * 3600 / total if total > 0 else 1.0


# ----------------------------------------------------------------------------- CLI


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="train/load the all-case core of one (task, seed) and record every policy unit")
    r.add_argument("--study", required=True)
    r.add_argument("--task", required=True, nargs="+")
    r.add_argument("--seed", required=True, type=int, nargs="+")
    r.add_argument("--policies", nargs="+", default=list(POLICIES))
    r.add_argument("--K", nargs="+", default=list(KS), dest="ks")
    r.add_argument("--smoke-epochs", type=int, default=None,
                   help="smoke only: core epoch budget (part of the unit config; use a smoke study)")
    r.add_argument("--root", default=None, help="run root (default $NNKNN_RUNS / NN-KNN/runs)")
    r.add_argument("--wait-core", type=float, default=0.0,
                   help="seconds to wait while another job trains the same core (split jobs); 0 = fail at once")
    p = sub.add_parser("report", help="dump the all-case and masked units from runs/, write results/t1/<study>/")
    p.add_argument("--study", default=STUDY)
    p.add_argument("--out", default=None)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--tables-only", action="store_true", help="reuse the dumps already in --out (no runs/ read)")
    c = sub.add_parser("revise-check", help="is revnoise_20261130 already on the all-case nnknn_ac core? (configs)")
    c.add_argument("--json", action="store_true")
    j = sub.add_parser("jobs", help="write the supervisor job list (loads every task's split once for its shape)")
    j.add_argument("--out", required=True)
    j.add_argument("--study", default=STUDY)
    j.add_argument("--tasks", nargs="+", default=["all"])
    j.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    j.add_argument("--cwd", default="/mnt/largedata/NN-KNN/neural-cbr")
    j.add_argument("--python", default="/mnt/largedata/NN-KNN/.venv/bin/python")
    j.add_argument("--logs", default="/mnt/largedata/NN-KNN/logs")
    j.add_argument("--policies", nargs="+", default=list(POLICIES))
    j.add_argument("--K", nargs="+", default=list(KS), dest="ks")
    j.add_argument("--reduced", action="store_true",
                   help=f"the declared reduced scope: policies {' '.join(REDUCED_POLICIES)}, K {' '.join(REDUCED_KS)}")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if a.smoke_epochs is not None and not a.study.startswith("smoke"):
            ap.error("--smoke-epochs needs a study name starting with 'smoke'")
        tasks = resolve_tasks(a.task)
        for task in tasks:
            for seed in a.seed:
                print(json.dumps({"task": task, "seed": seed,
                                  **run_job(a.study, task, seed, tuple(a.policies), tuple(a.ks),
                                            epochs=a.smoke_epochs, root=a.root, wait_core=a.wait_core)}), flush=True)
    elif a.cmd == "report":
        out = Path(a.out) if a.out else REPO / "results" / "t1" / a.study
        out.mkdir(parents=True, exist_ok=True)
        ac_dump, mk_dump = out / "units_allcase.jsonl", out / "units_masked.jsonl"
        if not a.tables_only:
            print(dump_study(a.study, ac_dump), "all-case lines ->", ac_dump, flush=True)
            print(dump_masked(mk_dump, a.workers), "masked lines ->", mk_dump, flush=True)
        print("wrote", write_report(out, a.study, ac_dump, mk_dump, list(task_registry())))
    elif a.cmd == "revise-check":
        rows = revise_check()
        if a.json:
            print(json.dumps(rows, indent=1))
        else:
            for row in rows:
                print(f"{row['config']:45s} same_as_nnknn_ac={row['same_as_nnknn_ac']} "
                      f"pre_topk_mask={row['pre_topk_mask']} diff={row['differences']}")
            print(f"{sum(r['same_as_nnknn_ac'] for r in rows)} of {len(rows)} revnoise configs use the nnknn_ac core")
    elif a.cmd == "jobs":
        tasks = resolve_tasks(a.tasks)
        shapes = {}
        for task in tasks:
            data = load_data(load_task(task), SEEDS[0])
            shapes[task] = (int(len(data.y_train)), int(data.X_train.shape[1]),
                            int(data.num_classes) if data.task_type == "classification" else 1)
            print(task, shapes[task], flush=True)
        cal = calibration_factor(shapes, tasks)
        pols, ks = (REDUCED_POLICIES, REDUCED_KS) if a.reduced else (tuple(a.policies), tuple(a.ks))
        for pol in pols:
            retention_config(pol, "classification", SEEDS[0])
        jobs = write_jobs(Path(a.out), a.study, tasks, a.seeds, shapes, cwd=a.cwd, python=a.python, logs=a.logs,
                          calibration=cal, policies=pols, ks=ks)
        total = sum(j["est_seconds"] for j in jobs) / 3600
        print(f"{len(jobs)} jobs -> {a.out}; calibration x{cal:.3f}; total {total:.1f} CPU-h (calibrated); "
              f"longest {max(j['est_seconds'] for j in jobs) / 3600:.2f} h; max mem {max(j['mem_gb'] for j in jobs)} GB; "
              f"uncalibrated (accel speed) {total / cal:.1f} CPU-h")


if __name__ == "__main__":
    main()
