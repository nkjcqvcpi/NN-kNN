"""Baselines with their native input handling (study native_baselines_20261208).

Exploratory, our choice, not a PI decision (configs/t1/native_baselines_20261208/DECLARATION.md). Four sub-commands:

    python tools/t1_native_baselines.py configs [--check]
        write (or compare) configs/t1/native_baselines_20261208/<config>.yaml: the datasets, splits, seeds and budget of
        configs/t1/baselines_20261130/<config>.yaml (themselves verbatim copies of the source grids), the recorded
        CatBoost / TabM grids of the source grid and the recorded ModernNCA grid, under the native family names.
    python tools/t1_native_baselines.py run CONFIG --only-dataset NAME --only-family FAMILY --study S --out DIR
        one (task, family) job: screen the 32 candidates on development seeds 20, 21, refit the 3 finalists, freeze the
        winner (selection.json, before any test row is predicted), evaluate it on seeds 50, 51, 52: the recorded
        protocol of tools/t1_grid_search.py. Every trial is the run unit
        runs/t1/S/<task>/<family>/<stage>/<candidate>/s<seed> (the grid's layout and trial record); a complete unit
        with the same config is read back, never refitted.
    python tools/t1_native_baselines.py summarize --study S [--units results/t1/paper_main_table/units.jsonl]
        reads this study's units from runs/ and the recorded methods from the main-table dump (every used dump line
        checked against runs/); writes results/t1/S/summary/. Exit 2 when a unit is missing.
    python tools/t1_native_baselines.py jobs --out FILE [--phase 1|2]
        the supervisor job list (one JSON object per line: name, cwd, argv, log, est_seconds, mem_gb).

Families (model/t1/native_baselines.py): catboost_native, tabm_native, modernnca_q (not on tabarena_363702: no
numeric column, so it would equal the recorded modernnca; the rank tables take the recorded cell there).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from model.t1 import native_baselines as nb  # noqa: E402
from model.t1 import records  # noqa: E402

STATUS = "exploratory, our choice, not a PI decision"
TOOL_VERSION = 1
DEFAULT_STUDY = "native_baselines_20261208"
PACK = REPO / "configs" / "t1" / "native_baselines_20261208"
SOURCE_PACK = REPO / "configs" / "t1" / "baselines_20261130"
SOURCE_GRID = {"legacy": REPO / "configs" / "t1" / "grid_search_20261009.yaml",
               "transfer": REPO / "configs" / "t1" / "grid_transfer_20261013.yaml"}
CONFIGS = ("legacy_classification", "legacy_regression", "transfer_classification", "transfer_regression")
SEEDS = (50, 51, 52)
DEV_SEEDS = (20, 21)
ZEBRA = ("classification__zebra", "classification__zebra_special")
NOT_APPLICABLE = {("modernnca_q", "classification__tabarena_363702")}  # no numeric column: modernnca_q == modernnca
# the 11 tasks with a categorical column (configs/t1/baselines_20261130/DECLARATION.md, d_num per task); the summary
# checks this list against the units' own record
DECLARED_CATEGORICAL = frozenset({
    "classification__tabarena_363614", "classification__tabarena_363626", "regression__student_performance",
    "regression__tabarena_363675", "classification__tabarena_363702", "classification__tabarena_363704",
    "classification__tabarena_363681", "classification__tabarena_363623", "classification__tabarena_363711",
    "regression__tabarena_363686", "regression__tabarena_363631"})
RECORDED = ("knn", "mlp", "catboost", "tabm", "rf", "linear", "modernnca")
PAIRRF = "pairrf_F"
LABEL = {"catboost_native": "CatBoost (native)", "tabm_native": "TabM (native)", "modernnca_q": "ModernNCA (quantile)"}


# ============================================================================ configs


def build_configs() -> dict[str, dict]:
    out = {}
    for name in CONFIGS:
        src = yaml.safe_load((SOURCE_PACK / f"{name}.yaml").read_text())
        grid = yaml.safe_load(SOURCE_GRID[name.split("_")[0]].read_text())
        out[name] = {
            "status": "exploratory_native_baselines_20261208",
            "experiment": f"native_baselines_20261208_{name}",
            **{k: src[k] for k in ("development_seeds", "evaluation_seeds", "screen_epochs", "screen_patience",
                                   "refit_epochs", "refit_patience", "finalists", "torch_threads", "splits")},
            "families": list(nb.FAMILIES),
            "datasets": src["datasets"],
            "grids": {"catboost_native": grid["grids"]["catboost"], "tabm_native": grid["grids"]["tabm"],
                      "modernnca_q": src["grids"]["modernnca"]},
        }
    return out


HEADER = ("# Native-input baselines 2026-12-08, exploratory, our choice, not a PI decision (DECLARATION.md in this folder).\n"
          "# Generated by tools/t1_native_baselines.py configs: datasets, splits, seeds and budget of "
          "configs/t1/baselines_20261130/{name}.yaml;\n# grids catboost_native / tabm_native = the recorded catboost / tabm "
          "grids of {grid}, modernnca_q = the recorded modernnca grid.\n")


def cmd_configs(a) -> int:
    bad = []
    for name, cfg in build_configs().items():
        text = HEADER.format(name=name, grid=SOURCE_GRID[name.split("_")[0]].name) + yaml.safe_dump(cfg, sort_keys=False)
        path = PACK / f"{name}.yaml"
        if a.check:
            if not path.exists() or yaml.safe_load(path.read_text()) != cfg:
                bad.append(str(path))
        else:
            PACK.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if bad:
        print("differs from the generator: " + ", ".join(bad), file=sys.stderr)
        return 1
    return 0


def all_tasks() -> dict[str, dict]:
    """task key -> {config, dataset entry, group, task_type} over the four configs (29 tasks)."""
    out = {}
    for name, cfg in build_configs().items():
        for ds in cfg["datasets"]:
            out[f"{ds['task_type']}__{ds['name']}"] = {"config": name, "dataset": ds, "group": name.split("_")[0],
                                                     "task_type": ds["task_type"]}
    return out


# ============================================================================ run


def native_loader(cfg: dict, ds: dict, need_raw: bool):
    """seed -> (make_splits bundle, RawView or None), memoised; carries the grid's data definition."""
    from tools import t1_grid_search as gs
    base = gs.split_loader(cfg, ds)
    cache = {}

    def data(seed):
        if seed not in cache:
            full = base(seed)
            cache[seed] = (full, nb.raw_view(full, seed) if need_raw else None)
        return cache[seed]
    data.definition = base.definition
    return data


def trial_config(job, family, cid, params, stage, loader, seed, epochs, patience, test):
    from tools import t1_grid_search as gs
    return {**gs.trial_config(job, family, cid, params, stage, loader, seed, epochs, patience, test),
            "native_recipe": nb.RECIPE}


def fit_trial(unit, family, cid, params, stage, loader, seed, epochs, patience, test) -> dict:
    """tools/t1_grid_search.fit_trial for a native family: the fit sees training and validation rows only."""
    from tools import t1_grid_search as gs
    started = time.perf_counter()
    try:
        full, raw = loader(seed)
        allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val,
                       task=full.task_type, classes=full.num_classes)
        if raw is not None:
            allowed["raw"] = dataclasses.replace(raw, test=None)  # never the test rows
        if family == "modernnca_q":
            allowed["numeric_columns"] = gs.numeric_column_count(full, seed)
        model, info = nb.fit(family, params, allowed, seed, epochs, patience, gs.numeric_metrics)
        val_prediction = nb.predict(model, full.X_val, None if raw is None else raw.val)
        metrics = gs.numeric_metrics(val_prediction, full.y_val.numpy(), full.task_type, full.y_scale)
        inputs = {**(raw.summary if raw is not None else {"d_num": allowed.get("numeric_columns")}), **nb.describe(model)}
        row = gs.compact_row(dict(status="completed", family=family, candidate_id=cid, parameters=params, seed=seed,
            stage=stage, validation_error=1. - metrics["accuracy"] if full.num_classes else metrics["rmse_standardized"],
            validation_loss=metrics["loss"], validation_metrics=metrics, test_stream_evaluated=test,
            training_seconds=time.perf_counter() - started, source_sha256=gs.current_source(), dataset=full.describe(),
            native_recipe=nb.RECIPE, native_inputs=inputs,
            best_epoch=info.get("best_epoch"), epochs_run=info.get("epochs_run")))
        if torch.are_deterministic_algorithms_enabled():
            row["deterministic_algorithms"] = True
        if test:  # the winner was frozen before this branch can execute
            t0 = time.perf_counter()
            pred = nb.predict(model, full.X_test, None if raw is None else raw.test)
            row["inference_seconds"] = time.perf_counter() - t0
            row["inference_queries"] = len(full.y_test)
            row["training_case_count"] = len(full.y_train)
            row["active_case_count"] = len(full.y_train) if family == "modernnca_q" else None
            row["test_metrics"] = gs.numeric_metrics(pred, full.y_test.numpy(), full.task_type, full.y_scale)
            unit.predictions("test", pred, full.y_test)
            unit.data(gs.tensorize(dataclasses.asdict(full)))
            unit.run.save_state("model", {"format": "joblib", "bytes": nb.to_bytes(model)})
        unit.predictions("validation", val_prediction, full.y_val)
        unit.receipt(row)
        print(json.dumps(dict(stage=stage, seed=seed, candidate=cid, error=row["validation_error"])), flush=True)
        return row
    except Exception as exc:
        failure = dict(status="failed", stage=stage, candidate_id=cid, seed=seed, error=traceback.format_exc())
        unit.failure(failure, exc)
        print(failure["error"], flush=True)
        return failure


def run_trial(job, family, cid, params, stage, loader, seed, epochs, patience, test, *, study):
    from model.common.tracking import load_run, open_run, resolve_unit
    from tools import t1_grid_search as gs
    key = records.key(study, Path(job).parent.name, Path(job).name, stage, cid, f"s{seed}")
    config = trial_config(job, family, cid, params, stage, loader, seed, epochs, patience, test)
    info = resolve_unit(key, config=config)
    if info is not None:  # complete with the same config: read back, never refitted
        return gs.compact_row(records.unordered(load_run(info.path, arrays=False).record("trial")))
    run = open_run(key, config=config)
    row = fit_trial(gs.TrialUnit(run), family, cid, params, stage, loader, seed, epochs, patience, test)
    if row["status"] == "completed":
        run.complete()
    return row


def load_config(path) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if cfg.get("status") != "exploratory_native_baselines_20261208":
        raise SystemExit(f"{path} is not a native_baselines_20261208 config")
    return cfg


def run_job(config_path, dataset, family, study, out) -> dict:
    """One (task, family): screen, refit, select (development seeds only), evaluate; tools/t1_grid_search.dataset_family."""
    from model.common.artifacts import config_id, git_state, write_json
    from tools import t1_grid_search as gs
    cfg = load_config(config_path)
    matches = [ds for ds in cfg["datasets"] if ds["name"] == dataset]
    if len(matches) != 1:
        raise SystemExit(f"--only-dataset {dataset!r}: {len(matches)} matches in {config_path}")
    if family not in cfg["families"] or family not in nb.FAMILIES:
        raise SystemExit(f"--only-family {family!r} is not a family of {config_path}")
    ds = matches[0]
    tkey = gs.task_key(ds)
    if (family, tkey) in NOT_APPLICABLE:
        raise SystemExit(f"{family} does not apply to {tkey} (declared: it would equal the recorded family)")
    records.check_study(study)
    records.check_unit_paths(study, [(tkey, family, "evaluation", "0" * 16, f"s{max(cfg['evaluation_seeds'])}")])
    out = Path(out)
    job = out / tkey / family
    job.mkdir(parents=True, exist_ok=True)
    record = dict(configuration=cfg, configuration_id=config_id(cfg), dataset=ds, family=family, study=study,
                  recipe=nb.RECIPE, tool_version=TOOL_VERSION, status=STATUS)
    jpath = job / "job.json"
    if jpath.exists():
        old = json.loads(jpath.read_text())
        if (old["configuration_id"], old["study"], old["family"], old["recipe"]) != (
                record["configuration_id"], study, family, nb.RECIPE):
            raise SystemExit(f"{jpath}: another configuration, study, family or recipe; use a fresh --out")
    else:
        import importlib.metadata as im
        env = gs.baseline_environment(["modernnca"] if family == "modernnca_q" else [])
        env["baseline_packages"]["rtdl_num_embeddings"] = im.version("rtdl_num_embeddings")
        write_json(jpath, {**record, "source_sha256": gs.current_source(), "environment": env, "git": git_state(REPO)})
    if (job / "completed.json").exists():
        return json.loads((job / "completed.json").read_text())
    gs.apply_determinism()
    torch.set_num_threads(cfg["torch_threads"])
    grid = {config_id(p): p for p in gs.expand_grid(cfg["grids"][family])}
    loader = native_loader(cfg, ds, need_raw=family != "modernnca_q")
    if family == "modernnca_q":
        full, _ = loader(cfg["development_seeds"][0])
        if gs.numeric_column_count(full, cfg["development_seeds"][0]) == 0:
            raise SystemExit(f"{tkey}: no numeric column, modernnca_q would equal modernnca")
    rows = []
    with (job / "training.log").open("a", encoding="utf-8") as log, contextlib.redirect_stdout(log):
        def trial(stage, cid, seed, epochs, patience, test=False):
            return run_trial(job, family, cid, grid[cid], stage, loader, seed, epochs, patience, test, study=study)
        for cid in grid:
            for seed in cfg["development_seeds"]:
                rows.append(trial("screen", cid, seed, cfg["screen_epochs"], cfg["screen_patience"]))
        ranked = gs.rank_candidates(rows, grid, cfg["development_seeds"])
        finalists = ranked[:cfg["finalists"]]
        write_json(job / "shortlist.json", dict(candidate_ids=finalists, selection_stream="development_validation_only"))
        final_rows = [trial("refit", cid, seed, cfg["refit_epochs"], cfg["refit_patience"])
                      for cid in finalists for seed in cfg["development_seeds"]]
        ranked = gs.rank_candidates(final_rows, finalists, cfg["development_seeds"])
        if not ranked:
            write_json(job / "failed.json", dict(reason="No candidate completed on every development seed"))
            raise SystemExit(f"{tkey} {family}: no candidate completed on every development seed")
        winner = ranked[0]
        write_json(job / "selection.json", dict(candidate_id=winner, parameters=grid[winner],
                   development_seeds=cfg["development_seeds"], test_stream_used=False))
        evaluations = [trial("evaluation", winner, seed, cfg["refit_epochs"], cfg["refit_patience"], test=True)
                       for seed in cfg["evaluation_seeds"]]
    complete = all(r["status"] == "completed" for r in rows + final_rows + evaluations)
    result = dict(dataset=ds, family=family, status="completed" if complete else "partial", winner=winner,
                  parameters=grid[winner], screen_successes=sum(r["status"] == "completed" for r in rows),
                  screen_expected=len(grid) * len(cfg["development_seeds"]),
                  evaluation=[records.pointer(r) for r in evaluations])
    write_json(job / ("completed.json" if complete else "failed.json"), result)
    if not complete:
        raise SystemExit(f"{tkey} {family}: some trials failed (see {job}/training.log); rerun to refit them")
    return result


def cmd_run(a) -> int:
    run_job(a.config, a.only_dataset, a.only_family, a.study, a.out)
    return 0


# ============================================================================ summarize


def unit_lines(study: str, tasks: dict, root=None) -> tuple[list[dict], list[dict], dict]:
    """Dump-format lines (tools/t1_paper_main_table.read_unit) of this study's evaluation units, the completeness rows
    and the per-task native input records (from the catboost_native / tabm_native evaluation trials)."""
    from model.common.tracking import load_run, runs_root
    from tools import t1_grid_search as gs
    from tools import t1_paper_main_table as tpm
    t1 = runs_root(root) / "t1"
    lines, comp, inputs = [], [], {}
    for task in sorted(tasks):
        for family in nb.FAMILIES:
            if (family, task) in NOT_APPLICABLE:
                comp.append(dict(task=task, family=family, status="not_applicable", detail="recorded cell used"))
                continue
            base = t1 / study / task / family
            ev = sorted(p for p in (base / "evaluation").glob("*") if p.is_dir()) if (base / "evaluation").is_dir() else []
            if len(ev) != 1:
                comp.append(dict(task=task, family=family, status="missing_unit" if not ev else "several_winners",
                                 detail=f"{len(ev)} evaluation candidates under {base}"))
                continue
            cid = ev[0].name
            for s in SEEDS:
                path = ev[0] / f"s{s}"
                rel = f"{study}/{task}/{family}/evaluation/{cid}/s{s}"
                if not path.is_dir():
                    comp.append(dict(task=task, family=family, status="missing_unit", detail=rel))
                    continue
                line = tpm.read_unit({"path": str(path), "method": family, "role": "test", "rel": rel})
                if line.get("status") != "complete":
                    comp.append(dict(task=task, family=family, status=f"unit_{line.get('status')}", detail=rel))
                    continue
                lines.append(line)
                if s == SEEDS[0]:
                    tr = records.unordered(load_run(path, arrays=False).record("trial"))
                    inputs.setdefault(task, {})[family] = tr.get("native_inputs") or {}
            # the evaluated candidate must be the refit ranking's winner over the development seeds (runs only)
            refit = []
            for p in sorted((base / "refit").glob("*/s*")) if (base / "refit").is_dir() else []:
                try:
                    refit.append(records.unordered(load_run(p, arrays=False).record("trial")))
                except Exception:  # noqa: BLE001 - an unreadable refit unit makes the check incomplete
                    pass
            ranked = gs.rank_candidates(refit, sorted({r["candidate_id"] for r in refit}), list(DEV_SEEDS))
            check = "refit_incomplete" if len(refit) < 6 else ("match" if ranked and ranked[0] == cid else "MISMATCH")
            comp.append(dict(task=task, family=family, status="ok" if check == "match" else check,
                             detail=f"winner {cid}; refit units {len(refit)}"))
    return lines, comp, inputs


def verify_dump(lines: list[dict], t1: Path) -> list[dict]:
    from tools import t1_paper_main_table as tpm
    bad = []
    for x in lines:
        if x.get("kind") in ("selection", "meta") or not x.get("cache_key"):
            continue
        path = t1 / x["rel"]
        if not path.is_dir():
            bad.append(dict(task=x.get("task", ""), family=x["method"], status="dump_missing_in_runs", detail=x["rel"]))
        elif tpm.cache_key(path, x["rel"]) != x["cache_key"]:
            bad.append(dict(task=x.get("task", ""), family=x["method"], status="dump_stale", detail=x["rel"]))
    return bad


def scopes(tasks: dict, categorical: set) -> dict[str, list[str]]:
    keys = sorted(tasks)
    sc = {"all": keys,
          "classification": [t for t in keys if tasks[t]["task_type"] == "classification"],
          "regression": [t for t in keys if tasks[t]["task_type"] == "regression"],
          "legacy": [t for t in keys if tasks[t]["group"] == "legacy"],
          "transfer": [t for t in keys if tasks[t]["group"] == "transfer"],
          "categorical": [t for t in keys if t in categorical],
          "numeric_only": [t for t in keys if t not in categorical]}
    for name in ("all", "classification", "categorical"):
        sc[f"{name}_no_zebra"] = [t for t in sc[name] if t not in ZEBRA]
    return sc


def fill_not_applicable(cells: dict) -> list[str]:
    """A native family that does not apply to a task takes the recorded family's cell there (declared)."""
    filled = []
    for family, task in sorted(NOT_APPLICABLE):
        src = cells.get((nb.SOURCE_FAMILY[family], task))
        if src:
            cells[family, task] = {s: {**c, "filled_from": nb.SOURCE_FAMILY[family]} for s, c in src.items()}
            filled.append(f"{family} {task} = {nb.SOURCE_FAMILY[family]}")
    return filled


def rank_sets(sc: dict) -> dict:
    recorded = [PAIRRF, *RECORDED]
    swap = {"catboost": "catboost_native", "tabm": "tabm_native", "modernnca": "modernnca_q"}
    native = [swap.get(m, m) for m in recorded]
    cb_tabm = [m if m == "modernnca" else swap.get(m, m) for m in recorded]
    out = {}
    for suffix, key in (("", "all"), ("_no_zebra", "all_no_zebra")):
        out.update({f"R29_F=pairrf{suffix}": (recorded, sc[key]),
                    f"R29_F=pairrf_native{suffix}": (native, sc[key]),
                    f"R29_F=pairrf_native_cb_tabm{suffix}": (cb_tabm, sc[key]),
                    f"R29_F=pairrf_both{suffix}": (recorded + list(nb.FAMILIES), sc[key])})
    return out


def analyse(cells: dict, tasks: dict, categorical: set, seeds=SEEDS) -> dict:
    """Primary (native vs recorded, Holm over the 3 families within each scope), secondary (pair-RF NN-kNN vs each
    method of the native rank set, Holm within scope) and the rank sets."""
    from tools import t1_paper_main_table as tpm
    for k, v in LABEL.items():
        tpm.LABEL.setdefault(k, v)
    sc = scopes(tasks, categorical)
    primary, secondary = [], []
    for scope, tl in sc.items():
        for fam_name, pairs, sink in (
                ("native_vs_recorded", [(f, nb.SOURCE_FAMILY[f]) for f in nb.FAMILIES], primary),
                ("pairrf_vs_native", [(PAIRRF, m) for m in ("knn", "mlp", "catboost_native", "tabm_native", "rf",
                                                            "linear", "modernnca_q")], secondary)):
            rows = [tpm.compare(cells, tasks, a, b, tl, seeds) for a, b in pairs]
            adj = tpm.holm({i: r["p"] for i, r in enumerate(rows) if math.isfinite(r["p"])})
            for i, r in enumerate(rows):
                sink.append({"scope": scope, "family": fam_name, **{k: v for k, v in r.items() if k != "per_task"},
                             "p_holm": adj.get(i, float("nan")), "holm_family_size": len(adj)})
    rk = tpm.ranks(cells, tasks, rank_sets(sc), seeds)
    return dict(primary=primary, secondary=secondary, ranks=rk, scopes={k: len(v) for k, v in sc.items()})


def _fmt(x, d=4) -> str:
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def cmd_summarize(a) -> int:
    from model.common.tracking import runs_root
    from tools import t1_paper_main_table as tpm
    tasks = tpm.load_tasks()
    mine = all_tasks()
    if set(mine) != set(tasks):
        raise SystemExit(f"config tasks differ from the prereg 29: {sorted(set(mine) ^ set(tasks))}")
    out = Path(a.out or REPO / "results" / "t1" / a.study) / "summary"
    out.mkdir(parents=True, exist_ok=True)
    t1 = runs_root(a.runs) / "t1"
    units = Path(a.units)
    if not units.is_file():
        raise SystemExit(f"{units} is missing: run tools/t1_paper_main_table.py dump --include-pairrf where the units are")
    wanted = set(RECORDED) | {PAIRRF, "pairrf_core"}
    dump = [x for x in tpm.load_lines(units) if x.get("kind") == "meta" or x.get("method") in wanted]
    comp = verify_dump(dump, t1)
    native_lines, ncomp, inputs = unit_lines(a.study, tasks, a.runs)
    comp += ncomp
    if any(r["status"].startswith("dump_") for r in comp):
        write_csv(out / "completeness.csv", comp)
        print("the main-table dump is stale or points at missing units: rerun its dump", file=sys.stderr)
        return 2
    cells, not_complete, _, _ = tpm.build(dump + native_lines, tasks, SEEDS)  # raises when splits disagree
    filled = fill_not_applicable(cells)
    for m in [PAIRRF, *RECORDED]:
        for t in tasks:
            if not tpm.complete(cells.get((m, t)), SEEDS):
                comp.append(dict(task=t, family=m, status="recorded_cell_incomplete", detail="main-table dump"))
    observed = {t for t, v in inputs.items() if any((x.get("n_categorical") or 0) > 0 or x.get("cat_cardinalities")
                                                     for x in v.values())}
    have_inputs = {t for t, v in inputs.items() if "catboost_native" in v}
    categorical = set(DECLARED_CATEGORICAL)
    disagree = sorted(t for t in have_inputs if (t in observed) != (t in DECLARED_CATEGORICAL))
    for t in disagree:
        comp.append(dict(task=t, family="catboost_native", status="categorical_mismatch",
                         detail="units disagree with the declared categorical task list"))
    res = analyse(cells, tasks, categorical)
    write_csv(out / "pairwise_primary.csv", res["primary"])
    write_csv(out / "pairwise_pairrf.csv", res["secondary"])
    write_csv(out / "ranks.csv", res["ranks"])
    write_csv(out / "completeness.csv", comp)
    in_rows = []
    for t in sorted(tasks):
        for fam, v in sorted(inputs.get(t, {}).items()):
            in_rows.append({"task": t, "family": fam, **{k: json.dumps(x) if isinstance(x, (list, dict)) else x
                                                         for k, x in v.items()}})
    write_csv(out / "inputs.csv", in_rows)
    methods = [PAIRRF, *RECORDED, *nb.FAMILIES]
    cell_rows = []
    for t in sorted(tasks):
        row = {"task": t, "group": tasks[t]["group"], "task_type": tasks[t]["task_type"],
               "categorical": t in categorical}
        for m in methods:
            c = cells.get((m, t), {})
            errs = [c[s]["err"] for s in SEEDS if s in c]
            row[m] = float(np.mean(errs)) if len(errs) == len(SEEDS) else (f"n={len(errs)}" if errs else "")
        cell_rows.append(row)
    write_csv(out / "cells.csv", cell_rows)
    incomplete = [r for r in comp if r["status"] not in ("ok", "not_applicable")]
    md = []
    if incomplete:
        md += [f"**INCOMPLETE STUDY: {len(incomplete)} problem rows in completeness.csv.**", ""]
    md += [f"# Native-input baselines vs recorded baselines ({a.study})", "",
           f"**Exploratory, our choice, not a PI decision.** tools/t1_native_baselines.py (tool version {TOOL_VERSION}); "
           "definitions: configs/t1/native_baselines_20261208/DECLARATION.md. Recorded methods and NN-kNN + pair-RF "
           f"(F retrieval, handoff_pairrf_r760) from `{units}` (each used line checked against `{t1}`); native "
           "families from runs/t1/" + a.study + ". Seeds 50, 51, 52. Ties: classification exact on wrong counts, "
           "regression |d| <= 1e-9. GMR with eps 0.5 / n_test (classification). Wilcoxon two-sided over per-task mean "
           "log ratios.", "",
           "Not applicable, recorded cell used: " + ("; ".join(filled) or "none") + ".", "",
           "## Native vs recorded counterpart (Holm over the 3 families within each scope)", "",
           "| scope | A | B | tasks | W/T/L | GMR | p | p Holm |", "|---|---|---|---|---|---|---|---|"]
    for r in res["primary"]:
        md.append(f"| {r['scope']} | {tpm.LABEL[r['A']]} | {tpm.LABEL[r['B']]} | {r['tasks_paired']}/{r['tasks_in_scope']} "
                  f"| {r['wtl']} | {_fmt(r['gmr'])} | {_fmt(r['p'])} | {_fmt(r['p_holm'])} |")
    md += ["", "## Mean rank (1 = best), NN-kNN + pair-RF (recorded) against the baselines", "",
           "| rank set | tasks | " + " | ".join(tpm.LABEL[m] for m in methods) + " | Friedman p |",
           "|---|---|" + "---|" * len(methods) + "---|"]
    for name in dict.fromkeys(r["rank_set"] for r in res["ranks"]):
        rr = {r["method"]: r for r in res["ranks"] if r["rank_set"] == name}
        any_r = next(iter(rr.values()))
        md.append(f"| {name} | {any_r['tasks_used']}/{any_r['tasks_in_scope']} | "
                  + " | ".join(_fmt(rr[m]["mean_rank"], 2) if m in rr else "" for m in methods)
                  + f" | {_fmt(any_r['friedman_p'])} |")
    md += ["", "## NN-kNN + pair-RF (recorded) vs the native rank set (Holm within scope)", "",
           "| scope | B | tasks | W/T/L | GMR | p | p Holm |", "|---|---|---|---|---|---|---|"]
    for r in res["secondary"]:
        if r["scope"] in ("all", "all_no_zebra", "classification", "regression", "categorical"):
            md.append(f"| {r['scope']} | {tpm.LABEL[r['B']]} | {r['tasks_paired']}/{r['tasks_in_scope']} | {r['wtl']} | "
                      f"{_fmt(r['gmr'])} | {_fmt(r['p'])} | {_fmt(r['p_holm'])} |")
    md += ["", "## Per task (3-seed mean error)", "",
           "| task | cat | CatBoost | CatBoost (native) | TabM | TabM (native) | ModernNCA | ModernNCA (quantile) | "
           "NN-kNN + pair-RF |", "|---|---|---|---|---|---|---|---|---|"]
    for r in cell_rows:
        md.append(f"| {r['task']} | {'y' if r['categorical'] else ''} | " + " | ".join(
            _fmt(r[m]) if isinstance(r[m], float) else str(r[m]) for m in
            ("catboost", "catboost_native", "tabm", "tabm_native", "modernnca", "modernnca_q", PAIRRF)) + " |")
    md += ["", "Rank set names: `R29_F=pairrf` = the main table's set (NN-kNN + pair-RF in place of F, recorded "
           "baselines); `_native` = CatBoost, TabM and ModernNCA replaced by their native families; `_native_cb_tabm` = "
           "only CatBoost and TabM replaced; `_both` = recorded and native side by side; `_no_zebra` = without zebra and "
           "zebra_special. Other scopes in pairwise_primary.csv / pairwise_pairrf.csv."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(status=STATUS, tool_version=TOOL_VERSION, study=a.study,
        units=str(units), filled=filled, categorical=sorted(categorical), categorical_disagreements=disagree,
        not_complete=not_complete, completeness=comp, **res, cells=cell_rows), indent=1, default=str))
    print(f"wrote {out}/summary.md", file=sys.stderr)
    return 2 if incomplete else 0


# ============================================================================ jobs

R760 = dict(cwd="/mnt/largedata/NN-KNN/neural-cbr", python="/mnt/largedata/NN-KNN/.venv/bin/python",
            logs="/mnt/largedata/NN-KNN/logs")
ACCEL_TO_R760 = 1 / 3.0  # r760 per thread vs accel (Xeon E5620): earlier accel-based estimates ran 3-10x high on r760
# (n_train, n_val, raw numeric columns, one-hot width of the categorical columns, classes or 1) per task: legacy array
# tasks measured on accel (seed 20); TabArena tasks from the recorded d_num / widths (baselines_20261130 declaration)
# and dataset sizes, training capped at 3000 rows (transfer): approximate, for the estimate only
SIZES = {
    "classification__iris": (90, 30, 4, 0, 3), "classification__wine": (106, 36, 13, 0, 3),
    "classification__breast_cancer": (341, 114, 30, 0, 2), "classification__balance": (375, 125, 4, 0, 3),
    "classification__digits": (1077, 360, 64, 0, 10), "classification__zebra": (66, 22, 2, 0, 2),
    "classification__zebra_special": (132, 44, 2, 0, 2), "classification__tabarena_363614": (575, 180, 6, 77, 5),
    "classification__tabarena_363626": (640, 200, 7, 54, 2), "regression__energy_efficiency": (460, 154, 8, 0, 1),
    "regression__yacht": (184, 62, 6, 0, 1), "regression__airfoil": (901, 301, 5, 0, 1),
    "regression__student_performance": (389, 130, 15, 43, 1), "regression__abalone": (2505, 836, 10, 0, 1),
    "regression__body_fat": (150, 51, 10, 0, 1), "regression__diabets": (264, 89, 10, 0, 1),
    "regression__car": (3977, 1326, 7, 0, 1), "regression__wine": (3897, 1300, 11, 0, 1),
    "regression__tabarena_363625": (659, 206, 8, 0, 1), "regression__tabarena_363675": (856, 268, 3, 8, 1),
    "classification__tabarena_363702": (2041, 680, 0, 248, 3), "classification__tabarena_363704": (2212, 737, 19, 210, 3),
    "classification__tabarena_363681": (3000, 2800, 2, 118, 2), "classification__tabarena_363623": (3000, 1100, 15, 58, 2),
    "classification__tabarena_363711": (1100, 360, 17, 329, 4), "regression__tabarena_363705": (3000, 4700, 81, 0, 1),
    "regression__tabarena_363686": (3000, 3000, 14, 2, 1), "regression__tabarena_363631": (3000, 8990, 6, 20, 1),
    "regression__tabarena_363693": (3000, 7600, 9, 0, 1)}
# ModernNCA job hours on accel at the central ratios (configs/t1/baselines_20261130/DECLARATION.md, "Scheduling");
# the other tasks share the rest of its central 65 CPU-h: about 0.8 h each. modernnca_q adds only a quantile transform.
MODERNNCA_ACCEL_HOURS = {"regression__tabarena_363705": 18.0, "regression__tabarena_363631": 7.5,
                         "regression__car": 7.5, "regression__tabarena_363686": 4.5,
                         "regression__tabarena_363693": 4.5, "regression__wine": 4.5}
EPOCHS_PER_JOB = 64 * 45 + 9 * 110  # 64 screens (60/15, about 45 epochs) + 6 refits + 3 evaluations (best + 41)


def job_estimate(task: str, family: str) -> tuple[int, float]:
    """(est_seconds on r760, peak GB) of one (task, family) job. Accel probes 2026-12-08 (one thread, screen trial):
    tabm_native car 118 s / 60 epochs (3977 rows, 7 numeric), digits 90 s / 56 epochs (1077 rows, 61 numeric),
    student_performance 18 s / 46 epochs; catboost_native (depth 8, 600 iterations, the grid's most expensive point)
    car 2.1 s, digits 28.7 s, student_performance 2.9 s; peak RSS of a probe 1.05 GB. Fitted: tabm epoch seconds =
    (n_train + n_val / 3) / 1000 x (0.4 + 0.018 x (numeric + one-hot / 16)); catboost trial seconds (grid mean = half
    the most expensive point) = n_train / 1000 x (0.5 + 0.02 x columns) x max(1, classes - 1) x (2 with categorical
    columns) / 2; then x ACCEL_TO_R760."""
    n, nv, d, oh, c = SIZES[task]
    if family == "catboost_native":
        cols = d + (oh // 4 if oh else 0)
        accel = 73 * n / 1000 * (0.5 + 0.02 * cols) * max(1, c - 1) * (2 if oh else 1) / 2
    elif family == "tabm_native":
        accel = EPOCHS_PER_JOB * (n + nv / 3) / 1000 * (0.4 + 0.018 * (d + oh / 16))
    else:
        accel = MODERNNCA_ACCEL_HOURS.get(task, 0.8) * 3600
    mem = 4.0 if n >= 2000 or nv >= 2000 else 2.0
    return max(60, int(accel * ACCEL_TO_R760)), mem


def job_lines(study: str = DEFAULT_STUDY, phase: int = 1) -> list[dict]:
    py, cwd = R760["python"], R760["cwd"]
    log = f"{R760['logs']}/{study}"
    if phase == 2:
        return [dict(name=f"{study}__summarize", cwd=cwd, argv=[py, "tools/t1_native_baselines.py", "summarize",
                     "--study", study], log=f"{log}/summarize.log", est_seconds=1800, mem_gb=6.0)]
    out = []
    for task, info in sorted(all_tasks().items()):
        for family in nb.FAMILIES:
            if (family, task) in NOT_APPLICABLE:
                continue
            est, mem = job_estimate(task, family)
            out.append(dict(name=f"{study}__{task}__{family}", cwd=cwd,
                            argv=[py, "tools/t1_native_baselines.py", "run",
                                  f"configs/t1/native_baselines_20261208/{info['config']}.yaml",
                                  "--only-dataset", info["dataset"]["name"], "--only-family", family, "--study", study,
                                  "--out", f"results/t1/{study}/grid"],
                            log=f"{log}/{task}__{family}.log", est_seconds=est, mem_gb=mem))
    return sorted(out, key=lambda j: -j["est_seconds"])


def cmd_jobs(a) -> int:
    lines = job_lines(a.study, a.phase)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(j) + "\n" for j in lines))
    print(f"{len(lines)} jobs, {sum(j['est_seconds'] for j in lines) / 3600:.1f} CPU-h estimated, peak "
          f"{max(j['mem_gb'] for j in lines)} GB per job -> {a.out}", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--check", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("config")
    r.add_argument("--only-dataset", required=True)
    r.add_argument("--only-family", required=True)
    r.add_argument("--study", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("summarize")
    s.add_argument("--study", required=True)
    s.add_argument("--units", default=str(REPO / "results" / "t1" / "paper_main_table" / "units.jsonl"))
    s.add_argument("--runs", default=None, help="run root (default $NNKNN_RUNS or <NN-KNN>/runs)")
    s.add_argument("--out", default=None, help="default results/t1/<study>")
    j = sub.add_parser("jobs")
    j.add_argument("--out", required=True)
    j.add_argument("--study", default=DEFAULT_STUDY)
    j.add_argument("--phase", type=int, choices=(1, 2), default=1)
    a = p.parse_args(argv)
    return {"configs": cmd_configs, "run": cmd_run, "summarize": cmd_summarize, "jobs": cmd_jobs}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
