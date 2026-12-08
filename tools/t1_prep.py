"""CatBoost- and TabM-style input preprocessing in front of the all-case NN-kNN (study prep_20261208_r760).

Exploratory, our choice, not a PI decision (configs/t1/prep_20261208/DECLARATION.md). Three sub-commands:

    python tools/t1_prep.py configs [--check]
        write (or compare) configs/t1/prep_20261208/<task>.yaml (selection: fixed, arms q / ple / plet / cb / cbq where
        they apply, the task's all-case nnknn_ac winner) and <task>__tau.yaml (q_tau / ple_tau: tau re-selected on
        development seeds 20, 21). The retrieval arms are TRAINED by tools/t1_grid_search.py with these configs.
    python tools/t1_prep.py pairrf --study prep_20261208_r760 --tasks <task> --seeds <seed> [--arms ARM..]
        the pair random-forest adapter on each recorded arm unit, through tools/t1_insert_clean.adapter_arm unchanged
        (the recipe that fitted it on the control nnknn_ac in study insert_clean_20261207_r760, arm 'full'); the
        adapter sees the arm's ENCODED inputs (stored cases = the unit's cases, queries encoded by the unit's
        preprocessor). Nothing is (re)trained except the adapter's forests; a missing arm unit fails loudly.
    python tools/t1_prep.py summarize --study prep_20261208_r760 [--units results/t1/paper_main_table/units.jsonl]
        reads runs/ only (this study's grid and adapter units, the control's allcase_fix_20261206_r760 nnknn_ac units
        and insert_clean_20261207_r760 'full' adapter units) and the main-table dump for the baselines' ranks; writes
        results/t1/<study>/.

Control: the recorded ``nnknn_ac`` units (retrieval only) and insert_clean ``full`` adapter units (+ pair RF); never
retrained. An arm that does not apply to a task (no numeric column for q / ple / plet / *_tau, no categorical column
for cb / cbq, cbq on a task without numeric columns) is identical to the control (q, cb) or to another arm (cbq = cb):
it is not configured, compared only where it applies, and takes the control's numbers in the rank tables.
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
import yaml  # noqa: E402

from model.common import tracking  # noqa: E402
from model.t1 import records  # noqa: E402
from model.t1 import prep_variants as pv  # noqa: E402

DEFAULT_STUDY = "prep_20261208_r760"
PACK = REPO / "configs" / "t1" / "prep_20261208"
CONTROL_STUDY = "allcase_fix_20261206_r760"  # recorded nnknn_ac units (retrieval only)
INS_STUDY = "insert_clean_20261207_r760"  # recorded nnknn_ac + pair RF (arm 'full')
CONTROL_FAMILY = "nnknn_ac"
STATUS = "exploratory, our choice, not a PI decision"
SEEDS = (50, 51, 52)
DEV_SEEDS = (20, 21)
TAU_GRID = (0.25, 0.5, 1.0, 2.0)
FAMILY = {"q": "nnknn_q", "ple": "nnknn_ple", "plet": "nnknn_plet", "cb": "nnknn_cb", "cbq": "nnknn_cbq",
          "q_tau": "nnknn_q_tau", "ple_tau": "nnknn_ple_tau"}
FIXED_ARMS = ("q", "ple", "plet", "cb", "cbq")
TAU_ARMS = ("q_tau", "ple_tau")
ARMS = FIXED_ARMS + TAU_ARMS
NUMERIC_ARMS = ("q", "ple", "plet", "q_tau", "ple_tau")
# The 11 tasks with a categorical column and the one without a numeric column (counts recorded in
# configs/t1/nnknn_variants_20261201/DECLARATION.md and configs/t1/baselines_20261130/DECLARATION.md at seed 20; the
# summary checks them against every recorded unit's encoder summary).
CATEGORICAL = frozenset({
    "classification__tabarena_363614", "classification__tabarena_363626", "regression__student_performance",
    "regression__tabarena_363675", "classification__tabarena_363702", "classification__tabarena_363704",
    "classification__tabarena_363681", "classification__tabarena_363623", "classification__tabarena_363711",
    "regression__tabarena_363686", "regression__tabarena_363631"})
NO_NUMERIC = frozenset({"classification__tabarena_363702"})
ZEBRA = ("classification__zebra", "classification__zebra_special")
PIPES = ("ret", "rf")
REG_TIE = 1e-9
REPRO_ACC, REPRO_RMSE = 1e-9, 1e-5  # a reloaded arm must reproduce its recorded test error


def arms_of(stem: str) -> tuple[str, ...]:
    """The arms configured on a task."""
    out = []
    for arm in ARMS:
        if arm in NUMERIC_ARMS and stem in NO_NUMERIC:
            continue
        if arm in ("cb", "cbq") and stem not in CATEGORICAL:
            continue
        if arm == "cbq" and stem in NO_NUMERIC:
            continue
        out.append(arm)
    return tuple(out)


def stems() -> tuple[str, ...]:
    from tools import t1_insert_clean as itc
    return itc.TASKS


def resolve_task(arg: str) -> str:
    from tools import t1_insert_clean as itc
    return itc.resolve_task(arg)


def task_type_of(stem: str) -> str:
    return stem.split("__", 1)[0]


# ============================================================================ configs


def _render(group, src, ds, tau: bool) -> str | None:
    from tools import t1_allcase_fix_configs as acc
    from tools.t1_grid_search import task_key
    key = task_key(ds)
    params, source = acc.winner(key)
    fams = [FAMILY[a] for a in arms_of(key) if (a in TAU_ARMS) == tau]
    if not fams:
        return None
    head = [
        f"# Preprocessing arms 2026-12-08 for {key}{' (tau re-selected)' if tau else ''}, exploratory, our choice, "
        "not a PI decision (see DECLARATION.md).",
        "# Generated by tools/t1_prep.py configs; do not edit by hand.",
        "# Every candidate is the task's all-case nnknn_ac winner (configs/t1/handoff_20261126/p1-allcase/"
        f"allcase_grid_selection.json, grid selection: {source})" + (", tau over {0.25, 0.5, 1.0, 2.0}." if tau else "."),
        f"# Dataset entry and splits copied verbatim from {acc.SOURCES[group]} (as configs/t1/allcase_fix_20261206). "
        f"Study {DEFAULT_STUDY}.",
        "status: exploratory_prep_20261208",
        f"experiment: prep_20261208_{key}{'__tau' if tau else ''}",
    ]
    if tau:
        head += [f"development_seeds: {acc._seeds(DEV_SEEDS)}", f"evaluation_seeds: {acc._seeds(SEEDS)}",
                 f"screen_epochs: {src['screen_epochs']}", f"screen_patience: {src['screen_patience']}",
                 f"refit_epochs: {src['refit_epochs']}", f"refit_patience: {src['refit_patience']}",
                 f"finalists: {src['finalists']}"]
    else:
        head += ["selection: fixed", "development_seeds: []", f"evaluation_seeds: {acc._seeds(SEEDS)}",
                 f"refit_epochs: {src['refit_epochs']}", f"refit_patience: {src['refit_patience']}"]
    head += [f"torch_threads: {src['torch_threads']}", f"splits: {acc.flow(src['splits'])}",
             f"families: [{', '.join(fams)}]", "datasets:", f"- {acc.flow(ds)}", "grids:"]
    for fam in fams:
        head.append(f"  {fam}:")
        for k, v in params.items():
            values = list(TAU_GRID) if (tau and k == "tau") else [v]
            head.append(f"    {k}: [{', '.join('false' if x is False else str(x) for x in values)}]")
    return "\n".join(head) + "\n"


def config_outputs():
    from tools import t1_allcase_fix_configs as acc
    for group, src, ds in acc.tasks():
        if src["development_seeds"] != list(DEV_SEEDS) or src["torch_threads"] != 1:
            raise ValueError(f"{acc.SOURCES[group]}: unexpected development seeds or threads")
        from tools.t1_grid_search import task_key
        key = task_key(ds)
        for tau, name in ((False, f"{key}.yaml"), (True, f"{key}__tau.yaml")):
            text = _render(group, src, ds, tau)
            if text is not None:
                yield PACK / name, text


def cmd_configs(args) -> int:
    bad = []
    outs = list(config_outputs())
    names = {p.name for p, _ in outs}
    for path, text in outs:
        if args.check:
            if not path.exists() or path.read_text() != text:
                bad.append(path.name)
        else:
            PACK.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if args.check and PACK.is_dir():
        bad += sorted(p.name for p in PACK.glob("*.yaml") if p.name not in names)
    if bad:
        print("differs:", *bad)
        return 1
    return 0


@functools.cache
def arm_config(stem: str, arm: str) -> dict:
    """The arm's grid in its config: candidates by config id; checked to use the control's dataset entry and splits
    and the control winner's parameters (tau aside for the *_tau arms)."""
    from tools import t1_grid_search as gs
    from tools import t1_insert_clean as itc
    from model.common.artifacts import config_id
    path = PACK / (f"{stem}__tau.yaml" if arm in TAU_ARMS else f"{stem}.yaml")
    if arm not in arms_of(stem):
        raise ValueError(f"arm {arm!r} is not configured on {stem} (it does not apply there)")
    cfg = yaml.safe_load(path.read_text())
    ac = itc.task_config(stem)
    ds = cfg["datasets"][0]
    if len(cfg["datasets"]) != 1 or gs.task_key(ds) != stem or ds != ac["dataset"] or gs.dataset_splits(cfg, ds) != ac["splits"]:
        raise ValueError(f"{path.name}: dataset entry or splits differ from the {CONTROL_FAMILY} config")
    grid = gs.expand_grid(cfg["grids"][FAMILY[arm]])
    for p in grid:
        same = {k: v for k, v in p.items() if not (arm in TAU_ARMS and k == "tau")}
        want = {k: v for k, v in ac["params"].items() if not (arm in TAU_ARMS and k == "tau")}
        if same != want:
            raise ValueError(f"{path.name}: a {FAMILY[arm]} candidate differs from the control winner: {p}")
    return dict(candidates={config_id(p): p for p in grid})


# ============================================================================ pair RF on the recorded arms


def trial_error(trial: dict) -> dict:
    """err (classification wrong / n, regression standardised RMSE), wrong, n from a grid trial row."""
    tm, n = trial["test_metrics"], int(trial["dataset"]["n_test"])
    if trial["dataset"]["task_type"] == "classification":
        err = 1.0 - float(tm["accuracy"])
        wrong = int(round(err * n))
        if abs(err * n - wrong) > 1e-3:
            raise AssertionError("recorded accuracy is not a multiple of 1/n")
        return dict(err=wrong / n, wrong=wrong, n=n)
    return dict(err=float(tm["rmse_standardized"]), wrong=None, n=n)


def split_sha_of(trial: dict) -> str | None:
    return (trial.get("dataset") or {}).get("split_indices_sha256")


def arm_source(stem: str, seed: int, arm: str, study: str = DEFAULT_STUDY, root=None):
    """(unit, trial, candidate id) of the arm's recorded evaluation unit: exactly one candidate of the arm's grid must
    have a complete evaluation unit (FileNotFoundError when none: it is never trained here)."""
    found = []
    for cid in arm_config(stem, arm)["candidates"]:
        path = records.trial_unit(study, stem, FAMILY[arm], "evaluation", cid, int(seed), root)
        if not path.is_dir():
            continue
        try:
            unit = tracking.load_run(path, arrays=False)
        except tracking.TrackingError:
            continue
        found.append((unit, records.unordered(unit.record("trial")), cid))
    if not found:
        raise FileNotFoundError(f"no complete recorded {FAMILY[arm]} evaluation unit of {stem} s{seed} (train it with "
                                "tools/t1_grid_search.py first; it is never trained here)")
    if len(found) > 1:
        raise AssertionError(f"{stem} s{seed}: several {FAMILY[arm]} evaluation units ({[c for *_, c in found]})")
    return found[0]


class EncodedData:
    """``build_context``'s data view of one arm: stored cases = the unit's cases (the training encoding), validation
    and test rows encoded by the unit's preprocessor, targets unchanged. Built on first use."""

    def __init__(self, data, get_model):
        self._data, self._get = data, get_model
        self.task_type = data.task_type
        self.y_train, self.y_val, self.y_test = data.y_train, data.y_val, data.y_test
        self._x = {}

    def __getattr__(self, name):
        if name in ("X_train", "X_val", "X_test"):
            if name not in self._x:
                model = self._get()
                if name == "X_train":
                    self._x[name] = model.core.base.cases[: model.case_count()].clone()
                else:
                    self._x[name] = model.encode(getattr(self._data, name))
            return self._x[name]
        raise AttributeError(name)


def load_arm(unit, rec, data, stem, seed, arm):
    """Cached loader of the recorded arm: reproduces the recorded test error, and its preprocessor refitted on the
    training rows reproduces the stored cases exactly."""
    from model.t1 import insert_clean as ic

    @functools.cache
    def get():
        model = pv.from_state(unit.load_state("model"))
        got = ic.score(np.asarray(pv.predict(model, data.X_test), dtype=np.float64), data.y_test, data.task_type)
        tol = REPRO_ACC if data.task_type == "classification" else REPRO_RMSE * max(1.0, abs(rec["err"]))
        if abs(got["err"] - rec["err"]) > tol:
            raise AssertionError(f"{stem} s{seed} {arm}: the recorded unit scores {got['err']} on test, recorded {rec['err']}")
        pre = model.pre
        again = pv.Preprocessor(pre.spec, pre.d_num, pre.groups, pre.task, pre.classes, pre.seed).fit(data.X_train,
                                                                                                        data.y_train)
        if not torch.equal(again.train_rows(), model.core.base.cases[: model.case_count()]):
            raise AssertionError(f"{stem} s{seed} {arm}: the preprocessor does not reproduce the stored cases")
        return model
    return get


def run_pairrf(study, stem, seed, arms, root=None, arm_root=None):
    """The pair-RF adapter on every requested arm of one task and seed (insert_clean's adapter_arm, unchanged)."""
    from tools import t1_insert_clean as itc
    data = itc.load_data(stem, seed)
    for arm in arms:
        unit, trial, cid = arm_source(stem, seed, arm, study, arm_root)
        if trial.get("status") != "completed" or trial.get("family") != FAMILY[arm] or int(trial["seed"]) != int(seed):
            raise AssertionError(f"{stem} s{seed}: the recorded trial is not the {FAMILY[arm]} evaluation of this seed")
        if split_sha_of(trial) != itc.split_sha(data):
            raise AssertionError(f"{stem} s{seed} {arm}: the recorded unit used another split")
        rec = trial_error(trial)
        get = load_arm(unit, rec, data, stem, seed, arm)
        itc.adapter_arm(study, stem, int(seed), arm, {arm: itc.identity(unit)}, lambda g=get: g().core,
                        EncodedData(data, get), lambda context, a=arm: {a: lambda: context}, {arm: rec["err"]}, root)


def planned_units(arms):
    from tools import t1_insert_clean as itc
    return [u for a in arms for u in [f"ctx_{a}", *(f"{a}_{c}" for c in itc.candidates()), f"{a}_eval"]]


def cmd_pairrf(args) -> int:
    from tools import t1_insert_clean as itc
    tasks = list(dict.fromkeys(resolve_task(t) for t in args.tasks))
    records.check_study(args.study, args.root)
    plan = {}
    for stem in tasks:
        arms = tuple(args.arms) if args.arms else arms_of(stem)
        unknown = [a for a in arms if a not in ARMS]
        if unknown:
            raise SystemExit(f"unknown arm(s) {unknown}; arms are {', '.join(ARMS)}")
        bad = [a for a in arms if a not in arms_of(stem)]
        if bad:
            raise SystemExit(f"arm(s) {bad} do not apply to {stem} (configured: {', '.join(arms_of(stem))})")
        plan[stem] = arms
    records.check_unit_paths(args.study, [(itc.EXPERIMENT, t, u, f"s{s}") for t, arms in plan.items()
                                          for u in planned_units(arms) for s in args.seeds], args.root)
    torch.set_num_threads(1)
    for stem, arms in plan.items():
        for seed in args.seeds:
            run_pairrf(args.study, stem, int(seed), arms, args.root, args.arm_runs or args.root)
    return 0


# ============================================================================ summary


def scopes_of(tasks) -> dict[str, list[str]]:
    from tools.t1_paper_main_table import load_tasks
    groups = {k: v["group"] for k, v in load_tasks().items()}
    lost = sorted(set(tasks) - set(groups))
    if lost:
        raise ValueError(f"tasks without a legacy / transfer group in the prereg: {lost}")
    return {"all": list(tasks),
            "classification": [t for t in tasks if task_type_of(t) == "classification"],
            "regression": [t for t in tasks if task_type_of(t) == "regression"],
            "legacy": [t for t in tasks if groups[t] == "legacy"],
            "transfer": [t for t in tasks if groups[t] == "transfer"],
            "no_zebra": [t for t in tasks if t not in ZEBRA],
            "categorical": [t for t in tasks if t in CATEGORICAL],
            "numeric_only": [t for t in tasks if t not in CATEGORICAL]}


def _try(key, root):
    try:
        return tracking.load_unit(key, config=None, root=root, arrays=False)
    except (FileNotFoundError, tracking.TrackingError):
        return None


def collect(study, tasks, seeds, root=None, source_root=None, ins_root=None):
    """cells {(method, task): {seed: {test_error, err, n, wrong}}} for methods ac_ret, ac_rf, <arm>_ret, <arm>_rf;
    diagnostics rows; encoder summaries; missing list. Split digests must agree per (task, seed)."""
    from tools import t1_insert_clean as itc
    cells, diag, enc, missing = {}, [], [], []

    def put(method, task, seed, err, n, wrong):
        cells.setdefault((method, task), {})[seed] = dict(test_error=float(err), err=float(err), raw=float(err), n=int(n),
                                                         wrong=wrong)

    for stem in tasks:
        for seed in seeds:
            shas = {}
            try:
                unit, trial = itc.full_source(stem, seed, source_root)
                rec = trial_error(trial)
                put("ac_ret", stem, seed, rec["err"], rec["n"], rec["wrong"])
                shas["ac"] = split_sha_of(trial)
                diag.append(dict(task=stem, seed=seed, arm="ac", **_diag(trial)))
            except FileNotFoundError:
                missing.append(f"{stem} s{seed} ac_ret ({CONTROL_STUDY} {CONTROL_FAMILY})")
            ev = _try(itc.ukey(INS_STUDY, stem, "full_eval", seed), ins_root)
            if ev is None:
                missing.append(f"{stem} s{seed} ac_rf ({INS_STUDY} full_eval)")
            else:
                r = next(x for x in records.record(ev, "rows") if x["case_base"] == "full")
                put("ac_rf", stem, seed, r["test_error"], r["n"], r["wrong"])
            for arm in arms_of(stem):
                try:
                    unit, trial, cid = arm_source(stem, seed, arm, study, root)
                except FileNotFoundError:
                    missing.append(f"{stem} s{seed} {arm}_ret ({FAMILY[arm]} evaluation unit)")
                    continue
                rec = trial_error(trial)
                put(f"{arm}_ret", stem, seed, rec["err"], rec["n"], rec["wrong"])
                shas[arm] = split_sha_of(trial)
                d = _diag(trial)
                diag.append(dict(task=stem, seed=seed, arm=arm, tau=(trial.get("parameters") or {}).get("tau"), **d))
                prep = (trial.get("allcase_fix_diagnostics") or {}).get("prep") or {}
                enc.append(dict(task=stem, seed=seed, arm=arm, **{k: prep.get(k) for k in (
                    "d_num", "n_groups", "input_features", "encoded_features", "identity", "ple_bins_target",
                    "ts_groups", "one_hot_kept_groups", "qt_n_quantiles")}))
                ev = _try(itc.ukey(study, stem, f"{arm}_eval", seed), root)
                if ev is None:
                    missing.append(f"{stem} s{seed} {arm}_rf ({arm}_eval)")
                    continue
                r = next(x for x in records.record(ev, "rows") if x["case_base"] == arm)
                if abs(r["retrieval_error"] - rec["err"]) > 1e-6 * max(1.0, abs(rec["err"])):
                    raise AssertionError(f"{stem} s{seed} {arm}: adapter context retrieval error {r['retrieval_error']} "
                                         f"!= recorded unit {rec['err']}")
                put(f"{arm}_rf", stem, seed, r["test_error"], r["n"], r["wrong"])
            if len({s for s in shas.values()}) > 1:
                raise AssertionError(f"{stem} s{seed}: split digests differ between units: {shas}")
    return cells, diag, enc, missing


def _diag(trial):
    d = trial.get("allcase_fix_diagnostics") or {}
    return {k: d.get(k) for k in ("w_neg_entry_share", "w_cases_any_neg_share", "test_top1_collapsed",
                                  "test_top1_collapsed_share", "test_neff_median", "n_queries", "n_cases")}


def filled(cells, tasks, seeds):
    """Cells where a non-applicable arm takes the control's numbers (identical by construction: q/ple/plet/*_tau
    without numeric columns and cb without categorical columns are the control; cbq without numeric columns is cb)."""
    out = dict(cells)
    for t in tasks:
        for arm in ARMS:
            if arm in arms_of(t):
                continue
            src = "cb" if (arm == "cbq" and t in CATEGORICAL) else "ac"
            for pipe in PIPES:
                if (f"{src}_{pipe}", t) in cells:
                    out[(f"{arm}_{pipe}", t)] = cells[(f"{src}_{pipe}", t)]
    return out


def comparisons(cells, tasks, seeds, inert=frozenset()):
    """Each arm vs the control (retrieval only and + pair RF) over the tasks where the arm applies, per scope; Holm
    within (scope, pipeline) over the 7 arms. Reference rows (not corrected): tau effect, adapter gain per arm, arm +
    pair RF vs control retrieval. `inert` = {(arm, task)} where a cb/cbq unit recorded no target-statistic group
    (cb = control, cbq = q there): excluded from the primary rows and the cbq-vs-cb / cbq-vs-q reference rows."""
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import holm
    rows = []
    for scope, st in scopes_of(tasks).items():
        for pipe in PIPES:
            block = []
            for arm in ARMS:
                tl = [t for t in st if arm in arms_of(t) and (arm, t) not in inert]
                c = compare(cells, task_type_of, f"{arm}_{pipe}", f"ac_{pipe}", tl, seeds)
                block.append(dict(scope=scope, pipeline=pipe, kind="primary", A=f"{arm}_{pipe}", B=f"ac_{pipe}",
                                  tasks_applicable=len(tl), **{k: v for k, v in c.items() if k not in ("A", "B", "per_task")}))
            adj = holm({i: r["p"] for i, r in enumerate(block) if math.isfinite(r["p"])})
            for i, r in enumerate(block):
                r["p_holm"] = adj.get(i, float("nan"))
                r["holm_family_size"] = len(adj)
            rows += block
            for a, b in (("q_tau", "q"), ("ple_tau", "ple"), ("cbq", "cb"), ("cbq", "q")):
                tl = [t for t in st if a in arms_of(t) and b in arms_of(t) and (a, t) not in inert
                      and (b, t) not in inert]
                c = compare(cells, task_type_of, f"{a}_{pipe}", f"{b}_{pipe}", tl, seeds)
                rows.append(dict(scope=scope, pipeline=pipe, kind="reference", A=f"{a}_{pipe}", B=f"{b}_{pipe}",
                                 tasks_applicable=len(tl), **{k: v for k, v in c.items() if k not in ("A", "B", "per_task")},
                                 p_holm=float("nan"), holm_family_size=0))
        for arm in ("ac",) + ARMS:
            tl = st if arm == "ac" else [t for t in st if arm in arms_of(t)]
            c = compare(cells, task_type_of, f"{arm}_rf", f"{arm}_ret", tl, seeds)
            rows.append(dict(scope=scope, pipeline="gain", kind="reference", A=f"{arm}_rf", B=f"{arm}_ret",
                             tasks_applicable=len(tl), **{k: v for k, v in c.items() if k not in ("A", "B", "per_task")},
                             p_holm=float("nan"), holm_family_size=0))
    return rows


def per_task_rows(cells, tasks, seeds):
    out = []
    for t in tasks:
        row = dict(task=t, task_type=task_type_of(t), categorical=t in CATEGORICAL, arms=" ".join(arms_of(t)))
        for m in ["ac"] + list(ARMS):
            for pipe in PIPES:
                c = cells.get((f"{m}_{pipe}", t))
                ok = c is not None and all(s in c for s in seeds)
                row[f"{m}_{pipe}"] = float(np.mean([c[s]["test_error"] for s in seeds])) if ok else None
        out.append(row)
    return out


def rank_tables(cells, tasks, seeds, units: Path | None):
    """Mean ranks against the recorded baselines of the main table (tools/t1_paper_main_table dump, read as
    tools/t1_small_checks.py maintable does): rank set R29_F=<method>: <method> in place of NN-kNN (F) next to kNN,
    MLP, CatBoost, TabM, RF, Linear, ModernNCA; also every arm + pair RF together with the control."""
    from tools import t1_paper_main_table as tpm
    if units is None or not Path(units).is_file():
        return [], f"main-table dump {units} missing: no rank table"
    lines = tpm.load_lines(Path(units))
    task_map = tpm.load_tasks()
    base, _, _, _ = tpm.build(lines, task_map, seeds)
    allc = dict(base)
    for (m, t), c in filled(cells, tasks, seeds).items():
        allc[(m, t)] = c
    others = [m for m in tpm.MAIN if m not in ("F", "tabpfn")]
    for m in ["ac"] + list(ARMS):
        for pipe in PIPES:
            tpm.LABEL.setdefault(f"{m}_{pipe}", f"NN-kNN {m} ({'+ pair-RF' if pipe == 'rf' else 'retrieval only'})")
    sets = {}
    for m in ["ac"] + list(ARMS):
        for pipe in PIPES:
            sets[f"R29_F={m}_{pipe}"] = ([f"{m}_{pipe}"] + others, list(tasks))
    if any(k[0] == "pairrf_F" for k in base):
        sets["R29_F=pairrf (main table)"] = (["pairrf_F"] + others, list(tasks))
    sets["R29_all_rf"] = ([f"{m}_rf" for m in ["ac"] + list(ARMS)] + others, list(tasks))
    return tpm.ranks(allc, task_map, sets, seeds), None


def diag_rows(diag):
    out = []
    for arm in ["ac"] + list(ARMS):
        sub = [d for d in diag if d["arm"] == arm]
        if not sub:
            continue
        q = sum(d["n_queries"] or 0 for d in sub)
        out.append(dict(arm=arm, units=len(sub),
                        mean_w_neg_entry_share=_mean([d["w_neg_entry_share"] for d in sub]),
                        mean_w_cases_any_neg_share=_mean([d["w_cases_any_neg_share"] for d in sub]),
                        pooled_top1_collapsed_share=(sum(d["test_top1_collapsed"] or 0 for d in sub) / q) if q else None,
                        mean_test_neff_median=_mean([d["test_neff_median"] for d in sub]),
                        units_with_collapsed_top1=sum(1 for d in sub if (d["test_top1_collapsed"] or 0) > 0)))
    return out


def _mean(xs):
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    return float(np.mean(xs)) if xs else None


def check_encoders(enc):
    """Declared applicability against the recorded encoder summaries: a numeric arm must see d_num > 0, a cb arm a
    categorical group; an arm recorded as 'identity' (equal to its input) is listed."""
    problems = []
    for e in enc:
        if e["arm"] in NUMERIC_ARMS and not e.get("d_num"):
            problems.append(f"{e['task']} s{e['seed']} {e['arm']}: no numeric column recorded")
        if e["arm"] in ("cb", "cbq") and not e.get("n_groups"):
            problems.append(f"{e['task']} s{e['seed']} {e['arm']}: no categorical group recorded")
        if e["task"] not in CATEGORICAL and e.get("n_groups"):
            problems.append(f"{e['task']} s{e['seed']} {e['arm']}: {e['n_groups']} categorical group(s) recorded on a "
                            "task declared numeric-only (cb / cbq were not run here)")
        if e.get("identity"):
            problems.append(f"{e['task']} s{e['seed']} {e['arm']}: encoder recorded as identity (arm = control here)")
    return problems


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _f(x, d=4):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def inert_units(enc):
    """{(arm, task)} for cb / cbq where every recorded unit used no target-statistic group (all groups had <= 2
    categories and stayed one-hot): cb is then bit-identical to the control and cbq to q."""
    by = {}
    for e in enc:
        if e["arm"] in ("cb", "cbq"):
            by.setdefault((e["arm"], e["task"]), []).append(e.get("ts_groups"))
    return frozenset(k for k, v in by.items() if v and all(x == 0 for x in v))


def summarize(study, tasks, seeds, out_dir=None, root=None, source_root=None, ins_root=None, units=None):
    from tools.t1_pair_gate import compare
    out = Path(out_dir) if out_dir else REPO / "results" / "t1" / study
    out.mkdir(parents=True, exist_ok=True)
    cells, diag, enc, missing = collect(study, tasks, seeds, root, source_root, ins_root)
    inert = inert_units(enc)
    comp = comparisons(cells, tasks, seeds, inert)
    fc = filled(cells, tasks, seeds)
    for arm in ARMS:  # all 29 tasks, non-applicable = control (descriptive only; no arm is selected on test)
        c = compare(fc, task_type_of, f"{arm}_rf", "ac_rf", list(tasks), seeds)
        comp.append(dict(scope="all_filled", pipeline="rf", kind="descriptive", A=f"{arm}_rf", B="ac_rf",
                         tasks_applicable=len(tasks), **{k: v for k, v in c.items() if k not in ("A", "B", "per_task")},
                         p_holm=float("nan"), holm_family_size=0))
    pt = per_task_rows(cells, tasks, seeds)
    rk, rank_note = rank_tables(cells, tasks, seeds, units)
    dg = diag_rows(diag)
    problems = check_encoders(enc)
    write_csv(out / "comparisons.csv", comp)
    write_csv(out / "per_task.csv", pt)
    write_csv(out / "diagnostics.csv", dg)
    write_csv(out / "encoders.csv", enc)
    write_csv(out / "ranks.csv", rk)
    write_csv(out / "completeness.csv", [dict(item=m, status="missing") for m in missing] +
              [dict(item=p, status="encoder_check") for p in problems] +
              [dict(item=f"{t} {a}", status="inert_excluded_from_primary") for a, t in sorted(inert)])
    summary = dict(study=study, status=STATUS, seeds=list(seeds), tasks=len(tasks), missing=len(missing),
                   encoder_problems=problems, inert_excluded=sorted(f"{t} {a}" for a, t in inert),
                   arm_selection="none on test: every arm has its own rank set; only q_tau / ple_tau select (tau, "
                                 "on development seeds 20/21)", rank_note=rank_note, generated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    md = [f"# Preprocessing arms in front of the all-case NN-kNN ({study})", "",
          f"**{STATUS[0].upper() + STATUS[1:]}.** Definitions: configs/t1/prep_20261208/DECLARATION.md. Seeds "
          f"{', '.join(map(str, seeds))}. Control: {CONTROL_STUDY} nnknn_ac (retrieval only) and {INS_STUDY} arm full "
          "(+ pair RF), never retrained. Error: classification wrong / n, regression standardised RMSE. W/T/L on "
          "the 3-seed mean (classification ties exact on wrong counts, regression |d| <= 1e-9), GMR (0.5/n "
          "classification offset), two-sided Wilcoxon over per-task mean log ratios, Holm within scope x pipeline "
          "over the 7 arms. An arm is compared only on the tasks where it applies.", "",
          f"Missing units: {len(missing)}{' (INCOMPLETE STUDY: numbers below are partial)' if missing else ''}. "
          f"Encoder checks: {len(problems)} note(s). Inert cb/cbq units excluded from the primary rows "
          f"(no target-statistic group recorded): {len(inert)}.", "",
          "No arm is selected on the evaluation seeds: there is no 'best arm'. Each arm is reported against the "
          "control and has its own rank set below; the only selection inside the study is tau for q_tau / ple_tau, "
          "made on development seeds 20/21. The control + pair RF here (ac_rf) is insert_clean_20261207_r760 "
          "full_eval, not the main table's pairrf_F (both rank sets are printed; say which one a claim uses).", ""]
    md += ["## Arm vs control", "", "| scope | pipeline | A | B | tasks | W/T/L | GMR | p | p Holm |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in comp:
        if r["kind"] == "primary":
            md.append(f"| {r['scope']} | {r['pipeline']} | {r['A']} | {r['B']} | {r['tasks']}/{r['tasks_applicable']} | "
                      f"{r['wtl']} | {_f(r['gmr'])} | {_f(r['p'])} | {_f(r['p_holm'])} |")
    md += ["", "## Reference comparisons (not corrected)", "", "| scope | pipeline | A | B | tasks | W/T/L | GMR | p |",
           "|---|---|---|---|---|---|---|---|"]
    for r in comp:
        if r["kind"] != "primary":
            md.append(f"| {r['scope']} | {r['pipeline']} | {r['A']} | {r['B']} | {r['tasks']}/{r['tasks_applicable']} | "
                      f"{r['wtl']} | {_f(r['gmr'])} | {_f(r['p'])} |")
    md += ["", "## Mean ranks against the recorded baselines (main-table dump)", ""]
    if rank_note:
        md.append(rank_note)
    else:
        for name in dict.fromkeys(r["rank_set"] for r in rk):
            sub = [r for r in rk if r["rank_set"] == name]
            md.append(f"- **{name}** ({sub[0]['tasks_used']}/{sub[0]['tasks_in_scope']} tasks, Friedman p "
                      f"{_f(sub[0]['friedman_p'])}): " + ", ".join(f"{r['method']} {r['mean_rank']:.2f}" for r in sub))
    md += ["", "## Retrieval diagnostics per arm (test stream, encoded inputs)", "",
           "| arm | units | mean negative-entry share | mean cases with a negative entry | pooled collapsed top-1 share | "
           "mean median neff | units with a collapsed top-1 |", "|---|---|---|---|---|---|---|"]
    for r in dg:
        md.append(f"| {r['arm']} | {r['units']} | {_f(r['mean_w_neg_entry_share'])} | {_f(r['mean_w_cases_any_neg_share'])} | "
                  f"{_f(r['pooled_top1_collapsed_share'])} | {_f(r['mean_test_neff_median'], 2)} | "
                  f"{r['units_with_collapsed_top1']} |")
    md += ["", "## Per task, + pair RF (3-seed mean test error; blank = arm not applicable or missing)", "",
           "| task | ac | " + " | ".join(ARMS) + " |", "|---|" + "---|" * (len(ARMS) + 1)]
    for r in pt:
        md.append(f"| {r['task']} | {_f(r['ac_rf'])} | " + " | ".join(_f(r.get(f"{a}_rf")) for a in ARMS) + " |")
    md += ["", "Full per-task numbers: per_task.csv; encoder widths per unit: encoders.csv."]
    if missing:
        md += ["", "## Missing", ""] + [f"- {m}" for m in missing]
    if problems:
        md += ["", "## Encoder notes", ""] + [f"- {p}" for p in problems]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out}/summary.md ({len(missing)} missing)", flush=True)
    if missing:  # an incomplete study (or a mistyped --study) must not look like a finished summary
        print(f"ERROR: {len(missing)} unit(s) missing; see {out}/completeness.csv", file=sys.stderr, flush=True)
        return 2
    return 0


def cmd_summarize(args) -> int:
    tasks = list(dict.fromkeys(resolve_task(t) for t in args.tasks))
    return summarize(args.study, tasks, args.seeds, args.out, args.root, args.source_runs or args.root,
                     args.ins_runs or args.root, Path(args.units) if args.units else None)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("configs")
    p.add_argument("--check", action="store_true")
    for name in ("pairrf", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--study", required=True)
        p.add_argument("--tasks", nargs="+", default=None, help="config stems or bare dataset names (default: all 29)")
        p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
        p.add_argument("--root", default=None, help="run root of this study (default $NNKNN_RUNS)")
        if name == "pairrf":
            p.add_argument("--arms", nargs="+", default=None, help=f"default: every arm configured on the task ({', '.join(ARMS)})")
            p.add_argument("--arm-runs", default=None, help="run root holding the arm units (default: --root)")
        else:
            p.add_argument("--source-runs", default=None, help=f"run root holding {CONTROL_STUDY} (default: --root)")
            p.add_argument("--ins-runs", default=None, help=f"run root holding {INS_STUDY} (default: --root)")
            p.add_argument("--units", default=str(REPO / "results/t1/paper_main_table/units.jsonl"),
                           help="main-table dump (tools/t1_paper_main_table.py dump) for the baselines' ranks")
            p.add_argument("--out", default=None, help="summary directory (default: results/t1/<study>)")
    args = parser.parse_args(argv)
    if args.cmd == "configs":
        return cmd_configs(args)
    if args.tasks is None:
        args.tasks = list(stems())
    if args.cmd == "pairrf":
        return cmd_pairrf(args)
    return cmd_summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
