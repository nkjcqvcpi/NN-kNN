"""Per-case design ablation of the all-case NN-kNN core (study ablate_20261208_r760).

Exploratory, our choice, not a PI decision (configs/t1/ablate_20261208/DECLARATION.md). Question for the paper: do the
per-case bias and the per-case feature weights earn their place, or is the model a weighted kNN? Three sub-commands:

    python tools/t1_ablate_core.py configs [--check]
        write (or compare) configs/t1/ablate_20261208/<task>.yaml: selection: fixed, families nnknn_abl_nob,
        nnknn_abl_shw, nnknn_abl_wknn (the task's all-case nnknn_ac winner) and nnknn_abl_knn (the winner with
        representation raw), evaluation seeds 50, 51, 52. The arms are TRAINED by tools/t1_grid_search.py with these
        configs (model/t1/ablate_core.py).
    python tools/t1_ablate_core.py pairrf --study ablate_20261208_r760 --tasks <task> --seeds <seed> [--arms ARM..]
        the pair random-forest adapter on each recorded arm unit, through tools/t1_insert_clean.adapter_arm unchanged
        (the recipe that fitted it on the control nnknn_ac in study insert_clean_20261207_r760, arm 'full', and on
        nnknn_acft in tools/t1_fix_pairrf.py). Nothing is (re)trained except the adapter's forests; a missing arm unit
        fails loudly.
    python tools/t1_ablate_core.py summarize --study ablate_20261208_r760 [--units <main-table dump>]
        reads runs/ only (this study's grid and adapter units, the control's allcase_fix_20261206_r760 nnknn_ac units
        and insert_clean_20261207_r760 'full' adapter units); writes results/t1/<study>/; exits 2 when a unit is
        missing (an adapter context recorded as unavailable is not missing: declared rule in collect()). The rank
        table against the recorded baselines is opt-in: only with --units (a units.jsonl written by
        tools/t1_paper_main_table.py dump, a derived file, so it is outside the 'summaries read only runs/' rule and
        is named in the output when used).

Arms (every one is the nnknn_ac code path with parameters frozen): nob = no per-case bias (b = 0, not trained);
shw = shared feature weights (per-case mixing G frozen at its uniform initial value: one weight vector for all cases);
wknn = both (a learned-metric soft kNN with temperature); knn = plain soft kNN (identity weights, raw inputs, b = 0,
the winner's tau; nothing learned). Control = the recorded nnknn_ac units (retrieval only) and insert_clean 'full'
adapter units (+ pair RF); never retrained.
"""
from __future__ import annotations

import argparse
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
from model.t1 import ablate_core as abl  # noqa: E402

DEFAULT_STUDY = "ablate_20261208_r760"
PACK = REPO / "configs" / "t1" / "ablate_20261208"
CONTROL_STUDY = "allcase_fix_20261206_r760"  # recorded nnknn_ac units (retrieval only)
INS_STUDY = "insert_clean_20261207_r760"  # recorded nnknn_ac + pair RF (arm 'full')
CONTROL_FAMILY = "nnknn_ac"
STATUS = "exploratory, our choice, not a PI decision"
SEEDS = (50, 51, 52)
ARMS = ("nob", "shw", "wknn", "knn")
FAMILY = dict(abl.FAMILY)
LABEL = {"ac": "control nnknn_ac (per-case bias + per-case weights)", "nob": "no per-case bias",
         "shw": "shared feature weights", "wknn": "no bias + shared weights (learned-metric soft kNN)",
         "knn": "plain soft kNN (identity weights, raw inputs)"}
ZEBRA = ("classification__zebra", "classification__zebra_special")
PIPES = ("ret", "rf")
REPRO_ACC, REPRO_RMSE = 1e-9, 1e-5  # a reloaded arm must reproduce its recorded test error
ALPHA = 0.05
REFERENCE = (("wknn", "knn"), ("wknn", "nob"), ("wknn", "shw"), ("nob", "shw"))


def stems() -> tuple[str, ...]:
    from tools import t1_insert_clean as itc
    return itc.TASKS


def resolve_task(arg: str) -> str:
    from tools import t1_insert_clean as itc
    return itc.resolve_task(arg)


def task_type_of(stem: str) -> str:
    return stem.split("__", 1)[0]


def arm_params(arm: str, winner: dict) -> dict:
    """The arm's single candidate: the control winner; plain soft kNN takes the inputs as they are (raw)."""
    return dict(winner, representation="raw") if arm == "knn" else dict(winner)


# ============================================================================ configs


def _render(group, src, ds) -> str:
    from tools import t1_allcase_fix_configs as acc
    from tools.t1_grid_search import task_key
    key = task_key(ds)
    params, source = acc.winner(key)
    lines = [
        f"# Per-case design ablation 2026-12-08 for {key}, exploratory, our choice, not a PI decision (see DECLARATION.md).",
        "# Generated by tools/t1_ablate_core.py configs; do not edit by hand.",
        "# Every candidate is the task's all-case nnknn_ac winner (configs/t1/handoff_20261126/p1-allcase/"
        f"allcase_grid_selection.json, grid selection: {source}); nnknn_abl_knn with representation raw.",
        f"# Dataset entry and splits copied verbatim from {acc.SOURCES[group]} (as configs/t1/allcase_fix_20261206). "
        f"Study {DEFAULT_STUDY}.",
        "status: exploratory_ablate_20261208",
        f"experiment: ablate_20261208_{key}",
        "selection: fixed",
        "development_seeds: []",
        f"evaluation_seeds: {acc._seeds(SEEDS)}",
        f"refit_epochs: {src['refit_epochs']}",
        f"refit_patience: {src['refit_patience']}",
        f"torch_threads: {src['torch_threads']}",
        f"splits: {acc.flow(src['splits'])}",
        f"families: [{', '.join(FAMILY[a] for a in ARMS)}]",
        "datasets:",
        f"- {acc.flow(ds)}",
        "grids:",
    ]
    for arm in ARMS:
        lines.append(f"  {FAMILY[arm]}:")
        lines += [f"    {k}: [{'false' if v is False else v}]" for k, v in arm_params(arm, params).items()]
    return "\n".join(lines) + "\n"


def config_outputs():
    from tools import t1_allcase_fix_configs as acc
    from tools.t1_grid_search import task_key
    for group, src, ds in acc.tasks():
        if src["torch_threads"] != 1:
            raise ValueError(f"{acc.SOURCES[group]}: unexpected threads")
        yield PACK / f"{task_key(ds)}.yaml", _render(group, src, ds)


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
    """The arm's grid in its config: candidates by config id; checked to use the control's dataset entry, splits,
    epochs and the control winner's parameters (representation raw for knn)."""
    from tools import t1_grid_search as gs
    from tools import t1_insert_clean as itc
    from model.common.artifacts import config_id
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    path = PACK / f"{stem}.yaml"
    cfg = yaml.safe_load(path.read_text())
    ac = itc.task_config(stem)
    ds = cfg["datasets"][0]
    if (len(cfg["datasets"]) != 1 or gs.task_key(ds) != stem or ds != ac["dataset"]
            or gs.dataset_splits(cfg, ds) != ac["splits"] or cfg.get("selection") != "fixed"
            or int(cfg["refit_epochs"]) != ac["epochs"] or int(cfg["refit_patience"]) != ac["patience"]):
        raise ValueError(f"{path.name}: dataset entry, splits or budget differ from the {CONTROL_FAMILY} config")
    grid = gs.expand_grid(cfg["grids"][FAMILY[arm]])
    if len(grid) != 1 or grid[0] != arm_params(arm, ac["params"]):
        raise ValueError(f"{path.name}: the {FAMILY[arm]} candidate is not the control winner: {grid}")
    return dict(candidates={config_id(p): p for p in grid})


# ============================================================================ pair RF on the recorded arms


def trial_error(trial: dict) -> dict:
    from tools.t1_prep import trial_error as te
    return te(trial)


def split_sha_of(trial: dict) -> str | None:
    return (trial.get("dataset") or {}).get("split_indices_sha256")


def arm_source(stem: str, seed: int, arm: str, study: str = DEFAULT_STUDY, root=None):
    """(unit, trial, candidate id) of the arm's recorded evaluation unit (FileNotFoundError when none: it is never
    trained here)."""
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


def load_arm(unit, rec, data, stem, seed, arm):
    """Cached loader of the recorded arm; it must reproduce its recorded test error and carry the arm's spec."""
    from model.t1 import insert_clean as ic

    @functools.cache
    def get():
        model = abl.from_state(unit.load_state("model"))
        if (model.spec.get("ablation") or {}) != abl.SPECS[FAMILY[arm]]:
            raise AssertionError(f"{stem} s{seed} {arm}: the recorded unit's ablation spec is {model.spec.get('ablation')}")
        got = ic.score(np.asarray(abl.predict(model, data.X_test), dtype=np.float64), data.y_test, data.task_type)
        tol = REPRO_ACC if data.task_type == "classification" else REPRO_RMSE * max(1.0, abs(rec["err"]))
        if abs(got["err"] - rec["err"]) > tol:
            raise AssertionError(f"{stem} s{seed} {arm}: the recorded unit scores {got['err']} on test, recorded {rec['err']}")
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
        itc.adapter_arm(study, stem, int(seed), arm, {arm: itc.identity(unit)}, get, data,
                        lambda context, a=arm: {a: lambda: context}, {arm: rec["err"]}, root)


def planned_units(arms):
    from tools import t1_insert_clean as itc
    return [u for a in arms for u in [f"ctx_{a}", *(f"{a}_{c}" for c in itc.candidates()), f"{a}_eval"]]


def cmd_pairrf(args) -> int:
    from tools import t1_insert_clean as itc
    tasks = list(dict.fromkeys(resolve_task(t) for t in args.tasks))
    arms = tuple(args.arms) if args.arms else ARMS
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; arms are {', '.join(ARMS)}")
    records.check_study(args.study, args.root)
    records.check_unit_paths(args.study, [(itc.EXPERIMENT, t, u, f"s{s}") for t in tasks for u in planned_units(arms)
                                          for s in args.seeds], args.root)
    torch.set_num_threads(1)
    for stem in tasks:
        for seed in args.seeds:
            run_pairrf(args.study, stem, int(seed), arms, args.root, args.arm_runs or args.root)
    return 0


# ============================================================================ summary


def scopes_of(tasks, representation) -> dict[str, list[str]]:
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
            "repr_raw": [t for t in tasks if representation.get(t) == "raw"],
            "repr_mlp": [t for t in tasks if representation.get(t) == "mlp"]}


def _try(key, root):
    try:
        return tracking.load_unit(key, config=None, root=root, arrays=False)
    except (FileNotFoundError, tracking.TrackingError):
        return None


def control_counts(unit) -> dict:
    """Learned-parameter counts of a recorded control nnknn_ac unit (everything learned)."""
    model = abl.from_state(unit.load_state("model"))
    return abl.parameter_counts(model, abl.CONTROL_SPEC)


def context_unavailable(study, stem, arm, seed, root) -> str | None:
    """The reason recorded by insert_clean.run_context when the adapter context of (arm, seed) could not be built
    (e.g. a class missing from the case base), or None (no context unit, or the context is available)."""
    from tools import t1_insert_clean as itc
    ctx = _try(itc.ukey(study, stem, f"ctx_{arm}", seed), root)
    if ctx is None:
        return None
    rec = records.record(ctx, "context")
    return None if rec.get("available", True) else str(rec.get("reason") or "context unavailable")


def collect(study, tasks, seeds, root=None, source_root=None, ins_root=None, counts_of=control_counts):
    """cells {(method, task): {seed: cell}} for ac_ret, ac_rf, <arm>_ret, <arm>_rf; diagnostics rows; parameter
    counts {(arm, task): counts} (first seed found); missing list; unavailable list. Split digests must agree per
    (task, seed). Declared rule for an adapter context recorded as unavailable (insert_clean.run_context): the cell
    stays empty, so that task drops out of that pipeline's comparisons (compare() needs every seed; the table shows
    tasks used / in scope), and it is listed as unavailable, not missing (it can never be produced)."""
    from tools import t1_insert_clean as itc
    cells, diag, counts, missing, unavailable = {}, [], {}, [], []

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
                if ("ac", stem) not in counts:
                    counts[("ac", stem)] = counts_of(unit)
            except FileNotFoundError:
                missing.append(f"{stem} s{seed} ac_ret ({CONTROL_STUDY} {CONTROL_FAMILY})")
            ev = _try(itc.ukey(INS_STUDY, stem, "full_eval", seed), ins_root)
            if ev is None:
                why = context_unavailable(INS_STUDY, stem, "full", seed, ins_root)
                if why:
                    unavailable.append(f"{stem} s{seed} ac_rf ({INS_STUDY} ctx_full: {why})")
                else:
                    missing.append(f"{stem} s{seed} ac_rf ({INS_STUDY} full_eval)")
            else:
                r = next(x for x in records.record(ev, "rows") if x["case_base"] == "full")
                put("ac_rf", stem, seed, r["test_error"], r["n"], r["wrong"])
            for arm in ARMS:
                try:
                    unit, trial, cid = arm_source(stem, seed, arm, study, root)
                except FileNotFoundError:
                    missing.append(f"{stem} s{seed} {arm}_ret ({FAMILY[arm]} evaluation unit)")
                    continue
                rec = trial_error(trial)
                put(f"{arm}_ret", stem, seed, rec["err"], rec["n"], rec["wrong"])
                shas[arm] = split_sha_of(trial)
                diag.append(dict(task=stem, seed=seed, arm=arm, **_diag(trial)))
                ab = (trial.get("allcase_fix_diagnostics") or {}).get("ablation") or {}
                if ab.get("spec") != abl.SPECS[FAMILY[arm]]:
                    raise AssertionError(f"{stem} s{seed} {arm}: recorded ablation spec {ab.get('spec')}")
                counts.setdefault((arm, stem), ab.get("counts"))
                ev = _try(itc.ukey(study, stem, f"{arm}_eval", seed), root)
                if ev is None:
                    why = context_unavailable(study, stem, arm, seed, root)
                    if why:
                        unavailable.append(f"{stem} s{seed} {arm}_rf (ctx_{arm}: {why})")
                    else:
                        missing.append(f"{stem} s{seed} {arm}_rf ({arm}_eval)")
                    continue
                r = next(x for x in records.record(ev, "rows") if x["case_base"] == arm)
                if abs(r["retrieval_error"] - rec["err"]) > 1e-6 * max(1.0, abs(rec["err"])):
                    raise AssertionError(f"{stem} s{seed} {arm}: adapter context retrieval error {r['retrieval_error']} "
                                         f"!= recorded unit {rec['err']}")
                put(f"{arm}_rf", stem, seed, r["test_error"], r["n"], r["wrong"])
            if len(set(shas.values())) > 1:
                raise AssertionError(f"{stem} s{seed}: split digests differ between units: {shas}")
    return cells, diag, counts, missing, unavailable


def _diag(trial):
    d = trial.get("allcase_fix_diagnostics") or {}
    return {k: d.get(k) for k in ("w_neg_entry_share", "w_cases_any_neg_share", "test_top1_collapsed",
                                  "test_top1_collapsed_share", "test_neff_median", "n_queries", "n_cases", "test_nll")}


def representation_of(tasks) -> dict:
    from tools import t1_insert_clean as itc
    return {t: itc.task_config(t)["params"]["representation"] for t in tasks}


def comparisons(cells, tasks, seeds, representation):
    """Each arm vs the control (retrieval only and + pair RF) per scope; Holm within (scope, pipeline) over the 4
    arms. Reference rows (not corrected): wknn vs knn / nob / shw, nob vs shw, and the adapter gain per arm."""
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import holm
    rows = []
    for scope, st in scopes_of(tasks, representation).items():
        for pipe in PIPES:
            block = []
            for arm in ARMS:
                c = compare(cells, task_type_of, f"{arm}_{pipe}", f"ac_{pipe}", st, seeds)
                block.append(dict(scope=scope, pipeline=pipe, kind="primary", A=f"{arm}_{pipe}", B=f"ac_{pipe}",
                                  tasks_in_scope=len(st), **{k: v for k, v in c.items() if k not in ("A", "B", "per_task")}))
            adj = holm({i: r["p"] for i, r in enumerate(block) if math.isfinite(r["p"])})
            for i, r in enumerate(block):
                r["p_holm"] = adj.get(i, float("nan"))
                r["holm_family_size"] = len(adj)
            rows += block
            for a, b in REFERENCE:
                c = compare(cells, task_type_of, f"{a}_{pipe}", f"{b}_{pipe}", st, seeds)
                rows.append(dict(scope=scope, pipeline=pipe, kind="reference", A=f"{a}_{pipe}", B=f"{b}_{pipe}",
                                 tasks_in_scope=len(st), **{k: v for k, v in c.items() if k not in ("A", "B", "per_task")},
                                 p_holm=float("nan"), holm_family_size=0))
        for arm in ("ac",) + ARMS:
            c = compare(cells, task_type_of, f"{arm}_rf", f"{arm}_ret", st, seeds)
            rows.append(dict(scope=scope, pipeline="gain", kind="reference", A=f"{arm}_rf", B=f"{arm}_ret",
                             tasks_in_scope=len(st), **{k: v for k, v in c.items() if k not in ("A", "B", "per_task")},
                             p_holm=float("nan"), holm_family_size=0))
    return rows


def reading(row) -> str:
    """Declared reading of one primary row (arm A vs control B): removing the component costs accuracy (Holm p <
    0.05, GMR > 1), helps (Holm p < 0.05, GMR < 1), or no detectable difference."""
    p, g = row.get("p_holm"), row.get("gmr")
    if p is None or not math.isfinite(p) or g is None or not math.isfinite(g):
        return "not computable"
    if p < ALPHA:
        return "worse than the control (component earns its place)" if g > 1 else "better than the control"
    return "no detectable difference from the control"


def per_task_rows(cells, tasks, seeds, counts, representation):
    out = []
    for t in tasks:
        row = dict(task=t, task_type=task_type_of(t), representation=representation.get(t))
        for m in ("ac",) + ARMS:
            for pipe in PIPES:
                c = cells.get((f"{m}_{pipe}", t))
                ok = c is not None and all(s in c for s in seeds)
                row[f"{m}_{pipe}"] = float(np.mean([c[s]["test_error"] for s in seeds])) if ok else None
        for m in ("ac",) + ARMS:
            c = counts.get((m, t)) or {}
            row[f"{m}_params"] = c.get("total")
        out.append(row)
    return out


def count_rows(counts, tasks):
    out = []
    for t in tasks:
        for m in ("ac",) + ARMS:
            c = counts.get((m, t))
            if c:
                out.append(dict(task=t, arm=m, **c))
    return out


def rank_tables(cells, tasks, seeds, units: Path | None):
    """Mean ranks against the recorded baselines of the main table (as tools/t1_prep.rank_tables): rank set
    R29_F=<method> puts the method in place of NN-kNN (F) next to kNN, MLP, CatBoost, TabM, RF, Linear, ModernNCA."""
    from tools import t1_paper_main_table as tpm
    if units is None:
        return [], "no rank table (opt-in: --units <main-table dump>; the default summary reads runs/ only)"
    if not Path(units).is_file():
        raise FileNotFoundError(f"--units {units}: no such main-table dump")
    lines = tpm.load_lines(Path(units))
    task_map = tpm.load_tasks()
    base, _, _, _ = tpm.build(lines, task_map, seeds)
    allc = dict(base)
    allc.update(cells)
    others = [m for m in tpm.MAIN if m not in ("F", "tabpfn")]
    for m in ("ac",) + ARMS:
        for pipe in PIPES:
            tpm.LABEL.setdefault(f"{m}_{pipe}", f"NN-kNN {m} ({'+ pair-RF' if pipe == 'rf' else 'retrieval only'})")
    sets = {f"R29_F={m}_{pipe}": ([f"{m}_{pipe}"] + others, list(tasks)) for m in ("ac",) + ARMS for pipe in PIPES}
    if any(k[0] == "pairrf_F" for k in base):
        sets["R29_F=pairrf (main table)"] = (["pairrf_F"] + others, list(tasks))
    return tpm.ranks(allc, task_map, sets, seeds), None


def diag_rows(diag):
    from tools.t1_prep import _mean
    out = []
    for arm in ("ac",) + ARMS:
        sub = [d for d in diag if d["arm"] == arm]
        if not sub:
            continue
        q = sum(d["n_queries"] or 0 for d in sub)
        out.append(dict(arm=arm, units=len(sub),
                        mean_w_neg_entry_share=_mean([d["w_neg_entry_share"] for d in sub]),
                        pooled_top1_collapsed_share=(sum(d["test_top1_collapsed"] or 0 for d in sub) / q) if q else None,
                        mean_test_neff_median=_mean([d["test_neff_median"] for d in sub]),
                        units_with_collapsed_top1=sum(1 for d in sub if (d["test_top1_collapsed"] or 0) > 0)))
    return out


def summarize(study, tasks, seeds, out_dir=None, root=None, source_root=None, ins_root=None, units=None,
              counts_of=control_counts):
    from tools.t1_prep import write_csv, _f
    out = Path(out_dir) if out_dir else REPO / "results" / "t1" / study
    out.mkdir(parents=True, exist_ok=True)
    representation = representation_of(tasks)
    cells, diag, counts, missing, unavailable = collect(study, tasks, seeds, root, source_root, ins_root, counts_of)
    comp = comparisons(cells, tasks, seeds, representation)
    for r in comp:
        r["reading"] = reading(r) if r["kind"] == "primary" else ""
    pt = per_task_rows(cells, tasks, seeds, counts, representation)
    rk, rank_note = rank_tables(cells, tasks, seeds, units)
    dg = diag_rows(diag)
    cr = count_rows(counts, tasks)
    write_csv(out / "comparisons.csv", comp)
    write_csv(out / "per_task.csv", pt)
    write_csv(out / "parameters.csv", cr)
    write_csv(out / "diagnostics.csv", dg)
    write_csv(out / "ranks.csv", rk)
    write_csv(out / "completeness.csv", [dict(item=m, status="missing") for m in missing]
              + [dict(item=m, status="unavailable (recorded; task drops from that pipeline)") for m in unavailable])
    prim_all = {(r["A"], r["pipeline"]): r for r in comp if r["kind"] == "primary" and r["scope"] == "all"}
    summary = dict(study=study, status=STATUS, seeds=list(seeds), tasks=len(tasks), missing=len(missing),
                   unavailable=unavailable,
                   readings={f"{a}_{p}": prim_all[(f"{a}_{p}", p)]["reading"] for a in ARMS for p in PIPES
                             if (f"{a}_{p}", p) in prim_all},
                   rank_note=rank_note, generated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    md = [f"# Per-case design ablation of the all-case NN-kNN core ({study})", "",
          f"**{STATUS[0].upper() + STATUS[1:]}.** Definitions: configs/t1/ablate_20261208/DECLARATION.md. Seeds "
          f"{', '.join(map(str, seeds))}, {len(tasks)} tasks. Control: {CONTROL_STUDY} nnknn_ac (retrieval only) and "
          f"{INS_STUDY} arm full (+ pair RF), never retrained. Error: classification wrong / n, regression "
          "standardised RMSE. W/T/L on the 3-seed mean (classification ties exact on wrong counts, regression |d| <= "
          "1e-9), GMR of arm / control (0.5/n classification offset; > 1 = the arm is worse), two-sided Wilcoxon over "
          "per-task mean log ratios, Holm within scope x pipeline over the 4 arms.", "",
          "Arms: " + "; ".join(f"`{a}` = {LABEL[a]}" for a in ("ac",) + ARMS) + ".", "",
          f"Missing units: {len(missing)}{' (INCOMPLETE STUDY: numbers below are partial)' if missing else ''}. "
          f"Adapter contexts recorded as unavailable: {len(unavailable)} (declared rule: that task drops out of that "
          "pipeline's comparisons; see the tasks column).", ""]
    md += ["## Reading (declared rule: Holm p < 0.05 and GMR > 1 = the removed component earns its place)", ""]
    for a in ARMS:
        for p in PIPES:
            r = prim_all.get((f"{a}_{p}", p))
            if r:
                md.append(f"- {LABEL[a]}, {'+ pair RF' if p == 'rf' else 'retrieval only'}: {r['wtl']}, GMR "
                          f"{_f(r['gmr'], 3)}, Holm p {_f(r['p_holm'])}: {r['reading']}.")
    md += ["", "## Arm vs control", "", "| scope | pipeline | A | B | tasks | W/T/L | GMR | p | p Holm |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in comp:
        if r["kind"] == "primary":
            md.append(f"| {r['scope']} | {r['pipeline']} | {r['A']} | {r['B']} | {r['tasks']}/{r['tasks_in_scope']} | "
                      f"{r['wtl']} | {_f(r['gmr'])} | {_f(r['p'])} | {_f(r['p_holm'])} |")
    md += ["", "## Reference comparisons (not corrected)", "", "| scope | pipeline | A | B | tasks | W/T/L | GMR | p |",
           "|---|---|---|---|---|---|---|---|"]
    for r in comp:
        if r["kind"] != "primary":
            md.append(f"| {r['scope']} | {r['pipeline']} | {r['A']} | {r['B']} | {r['tasks']}/{r['tasks_in_scope']} | "
                      f"{r['wtl']} | {_f(r['gmr'])} | {_f(r['p'])} |")
    md += ["", "## Mean ranks against the recorded baselines (main-table dump)", ""]
    if rank_note:
        md.append(rank_note)
    else:
        md.append(f"Baseline cells from {units} (derived dump of tools/t1_paper_main_table.py, not read from runs/).")
        md.append("")
        for name in dict.fromkeys(r["rank_set"] for r in rk):
            sub = [r for r in rk if r["rank_set"] == name]
            md.append(f"- **{name}** ({sub[0]['tasks_used']}/{sub[0]['tasks_in_scope']} tasks, Friedman p "
                      f"{_f(sub[0]['friedman_p'])}): " + ", ".join(f"{r['method']} {r['mean_rank']:.2f}" for r in sub))
    md += ["", "## Learned parameters per task (first recorded seed; tau is selected, not counted)", "",
           "| task | repr | N | S | D' | ac | nob | shw | wknn | knn | ac per-case share |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        c = counts.get(("ac", t)) or {}
        share = (c["per_case"] / c["total"]) if c.get("total") else None
        md.append(f"| {t} | {representation.get(t)} | {c.get('n_cases', '')} | {c.get('patterns_S', '')} | "
                  f"{c.get('feature_dim', '')} | " + " | ".join(str((counts.get((m, t)) or {}).get('total', ''))
                                                                for m in ("ac",) + ARMS) + f" | {_f(share, 3)} |")
    md += ["", "## Retrieval diagnostics per arm (test stream)", "",
           "| arm | units | mean negative-entry share | pooled collapsed top-1 share | mean median neff | units with a collapsed top-1 |",
           "|---|---|---|---|---|---|"]
    for r in dg:
        md.append(f"| {r['arm']} | {r['units']} | {_f(r['mean_w_neg_entry_share'])} | {_f(r['pooled_top1_collapsed_share'])} | "
                  f"{_f(r['mean_test_neff_median'], 2)} | {r['units_with_collapsed_top1']} |")
    for pipe, title in (("ret", "retrieval only"), ("rf", "+ pair RF")):
        md += ["", f"## Per task, {title} (3-seed mean test error)", "",
               "| task | ac | " + " | ".join(ARMS) + " |", "|---|" + "---|" * (len(ARMS) + 1)]
        for r in pt:
            md.append(f"| {r['task']} | {_f(r['ac_' + pipe])} | " + " | ".join(_f(r.get(f"{a}_{pipe}")) for a in ARMS) + " |")
    md += ["", "Full numbers: per_task.csv, parameters.csv, comparisons.csv, diagnostics.csv, ranks.csv."]
    if missing:
        md += ["", "## Missing", ""] + [f"- {m}" for m in missing]
    if unavailable:
        md += ["", "## Unavailable adapter contexts (recorded)", ""] + [f"- {m}" for m in unavailable]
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
            p.add_argument("--arms", nargs="+", default=None, help=f"default: every arm ({', '.join(ARMS)})")
            p.add_argument("--arm-runs", default=None, help="run root holding the arm units (default: --root)")
        else:
            p.add_argument("--source-runs", default=None, help=f"run root holding {CONTROL_STUDY} (default: --root)")
            p.add_argument("--ins-runs", default=None, help=f"run root holding {INS_STUDY} (default: --root)")
            p.add_argument("--units", default=None,
                           help="opt-in: main-table dump (tools/t1_paper_main_table.py dump) for the baselines' "
                                "ranks; a derived file, not runs/ (default: no rank table)")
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
