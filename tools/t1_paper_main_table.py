"""IJCAI-27 main table of T1 (29 tasks, test seeds 50-52): every method's test error, read only from run units.

Exploratory, our choice, not a PI decision. Two read-only steps:

  dump    python tools/t1_paper_main_table.py dump [--runs <NN-KNN/runs>] [--out DIR] [--workers N]
                 [--include-masked] [--include-ro] [--include-pairrf] [--tasks T ...] [--methods M ...]
          walks ``<runs>/t1`` (TensorBoard event files, through ``model.common.tracking``) and writes one JSON line per
          unit to ``<out>/units.jsonl``, plus one ``selection`` line per (study, task, family) of the grid baselines.
          A line whose cache key (unit path, event-file names, sizes and mtimes) is unchanged in an earlier
          ``units.jsonl`` (or ``units.jsonl.partial`` of an interrupted dump) is reused without reading the unit again.
          The NN-kNN F units hold about 33 GB of events: run the full dump where the units are and RAM is plenty (r760),
          biggest units first. ``--tasks`` / ``--methods`` restrict the dump to a subset (smoke runs).
  report  python tools/t1_paper_main_table.py report [--out DIR] [--seeds 50 51 52] [--include-pairrf]
                 [--exclude-tasks T ...] [--exclude-tag TAG]
          reads ``<out>/units.jsonl`` and writes cells.csv, main_table.md, pairwise.csv, ranks.csv, coverage.csv,
          units_not_complete.csv and summary.json to ``<out>`` (default ``results/t1/paper_main_table``).
          ``--exclude-tasks`` recomputes every cell table, rank set and pairwise family without those tasks and writes
          to ``<out>/excl_<tag>/`` (tag: ``--exclude-tag``, else the bare task names joined by '+').
          Without ``--include-pairrf`` the report ignores pair-RF lines, so its outputs equal those of a dump without them.

Error (prereg docs/T1_PREREG_20261013.md): classification 1 - test accuracy, regression the RMSE of the
train-standardised target. NN-kNN F and the diabetes reuse arm (its declared F) use the adapted output (``*_post``), the
retrieval-only arm the pre output; grid trials use ``test_metrics`` (accuracy, rmse_standardized). Classification
accuracies are turned into integer wrong counts (``round((1 - acc) * n_test)``) so that a float32 accuracy and a float64
one of the same predictions tie exactly.

Our choices (exploratory, our choice, not a PI decision):
- A cell (method, task) is complete with every requested seed; partial cells are shown with (n=k) and kept out of every
  paired statistic and rank.
- A vs B per task: d = mean over seeds of e_A - e_B; classification ties exactly (equal summed wrong counts), regression
  ties when |d| <= 1e-9; A wins when d < 0. ``wtl_p1compat`` repeats the p1 rule (float errors, |d| < 1e-9 a tie).
- GMR = exp(mean over tasks of mean over seeds of log((e_A + eps) / (e_B + eps))), eps = 0.5 / n_test (classification)
  or 0 (regression); a non-finite task log ratio is left out and counted. Wilcoxon signed-rank (two-sided,
  zero_method wilcox) over the finite per-task log ratios; Holm within each (scope, reference) family. The families
  kNN and F hold the main methods only; masked F and retrieval-only (ablations, behind dump flags) form their own
  family ``F_ablation`` (F vs each of them), so a dump flag never changes the p_holm of a main comparison.
- Scopes all / classification / regression / legacy / transfer leave TabPFN out; scope tabpfn24 (the 24 tasks TabPFN was
  run on by design) holds every comparison, TabPFN's included. References: kNN (A = each method, B = kNN) and NN-kNN F
  (A = F, B = each method).
- Average rank: per task ``scipy.stats.rankdata`` of the cell means (1 = lowest error, ties averaged) over the tasks where
  every method of the set is complete; R29 = every main method but TabPFN, R29_core = R29 without ModernNCA, R24 = all
  main methods on the TabPFN tasks; R29_handoff5 / R24_handoff6 = F, kNN, MLP, CatBoost, TabM (+ TabPFN on its 24
  tasks), usable while RF / Linear / ModernNCA are still running; Friedman p over those tasks. Masked F and retrieval-only are never ranked.
- The grid winner is the single candidate under ``evaluation/``; when the grid's refit units are in runs (same study,
  else ``baselines_r760`` for ``handoff_allcaseF_r760``, which evaluated the frozen winners of that grid) the refit
  ranking (tools/t1_grid_search.rank_candidates over the development seeds 20, 21 of every grid config) must pick it:
  match / MISMATCH / refit_incomplete / not_in_runs / fixed. Refit units at other seeds are left out and counted.
- Every method's split (sha256 of split_indices) and n_test must agree per (task, seed), else ValueError; a row's
  test_n must equal its manifest n_test. Test units without a split digest are counted (summary.json, main_table.md).
- Pair-RF columns (``--include-pairrf``; study handoff_pairrf_r760, experiment pairrf_v1, tools/t1_allcase_pair_rf.py):
  the ``row`` record of ``<arm>_eval`` (pair RF, leaf x mode chosen on validation only) and ``<arm>_deval`` (direct
  ExtraTrees on the arm's frozen representation, leaf chosen on validation only), field ``test_error`` (1 - accuracy as
  a float64 mean of wrong predictions, or RMSE of the train-standardised target), ``test_n`` its n_test. Columns:
  pair-RF F retrieval = ``F_eval`` (diabets: ``core_eval``, its F is the frozen-core reuse arm), pair-RF core retrieval
  = ``core_eval``, direct control = ``F_deval`` (diabets ``core_deval``). Their split digest uses another encoding
  (train/validation/test only), so it is checked only between the pair-RF units of a (task, seed) and the units count as
  without a split digest; n_test is checked against every other method. Rank sets R29_pairrf / R24_pairrf are R29 / R24
  with F replaced by pair-RF (F retrieval); family ``pairrf`` (pair-RF F vs every main method, TabPFN in tabpfn24) and
  ``pairrf_ablation`` (pair-RF F vs pair-RF core, the direct control and retrieval-only) are Holm-adjusted on their own.
- A dump with --tasks / --methods into the default --out is refused unless --force-subset: the dump writes only the
  current job set, so a subset would replace the full units.jsonl.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

DEFAULT_OUT = REPO / "results" / "t1" / "paper_main_table"
PREREG = REPO / "configs" / "t1" / "prereg_20261013.json"
SEEDS = (50, 51, 52)
DEV_SEEDS = (20, 21)  # development_seeds of every grid config behind the evaluated winners (configs/t1/*.yaml)
SCHEMA = 2  # version of a dump line; part of the cache key, so lines of an older tool version are read again
TIE = 1e-9  # regression tie and the p1-compatible rule (tools/t1_handoff1126_p1_summary.py)
EMBARGO = ("sel_fresh", "held_out")
DROPPED = {"regression__tabarena_363697"}  # not in the main table (no allcaseF/handoff units)
SMALL7 = {"classification__iris", "classification__wine", "classification__zebra", "classification__zebra_special",
          "regression__body_fat", "regression__diabets", "regression__yacht"}
REUSE_IS_F = {"regression__diabets"}  # DECLARATION: diabetes keeps its frozen F, the frozen-core reuse arm
TABPFN_EXCLUDED = {"regression__car", "regression__wine", "classification__tabarena_363681",
                   "regression__tabarena_363705", "regression__tabarena_363631"}
CHOICE = "exploratory, our choice, not a PI decision"

MAIN = ("F", "knn", "mlp", "catboost", "tabm", "rf", "linear", "modernnca", "tabpfn")
EXTRA = ("maskedF", "retrieval_only")
LABEL = {"F": "NN-kNN (F)", "knn": "kNN", "mlp": "MLP", "catboost": "CatBoost", "tabm": "TabM", "rf": "RF",
         "linear": "Linear", "modernnca": "ModernNCA", "tabpfn": "TabPFN", "maskedF": "NN-kNN (masked F)",
         "retrieval_only": "NN-kNN retrieval-only"}
ROW_METHODS = {"F", "maskedF", "retrieval_only"}
PAIRRF = ("pairrf_F", "pairrf_core", "pairrf_direct")
LABEL.update({"pairrf_F": "NN-kNN + pair-RF (F retrieval)", "pairrf_core": "NN-kNN + pair-RF (core retrieval)",
              "pairrf_direct": "Direct ExtraTrees control (F repr.)"})
PAIRRF_ARM = {"pairrf_F": ("F", "pair"), "pairrf_core": ("core", "pair"), "pairrf_direct": ("F", "direct")}
PAIRRF_ROOT = "handoff_pairrf_r760/pairrf_v1"
DIR_METHODS = ROW_METHODS | set(PAIRRF)  # unit path <study>/<experiment>/<dataset dir>/<unit>/s<seed>
SEED_GLOB = "s*"  # the leaf s<seed>; the dump keeps only its --seeds (default 50-52)

# method -> list of (glob below runs/t1, task filter: None | "small7" | "not_small7")
SOURCES = {
    "F": [("handoff_allcaseF_r760/allcaseF_20261126/*/tuned__F/" + SEED_GLOB, None),
          ("handoff_allcaseF_r760/allcaseF_20261126/diabets/tuned__aggregate_regression_combined/" + SEED_GLOB, None)],
    "maskedF": [("handoff_allcaseF_r760/maskedF_20261126/*/tuned__F/" + SEED_GLOB, None),
                ("handoff_allcaseF_r760/maskedF_20261126/diabets/tuned__aggregate_regression_combined/" + SEED_GLOB, None)],
    "retrieval_only": [("handoff_allcaseF_r760/allcaseF_20261126/*/tuned__retrieval_only/" + SEED_GLOB, None)],
    **{fam: [(f"handoff_allcaseF_r760/*__*/{fam}/evaluation/*/" + SEED_GLOB, "not_small7"),
             (f"baselines_r760/*__*/{fam}/evaluation/*/" + SEED_GLOB, "small7")] for fam in ("knn", "mlp", "catboost", "tabm")},
    "tabpfn": [("handoff_tabpfn_r760/*__*/tabpfn/evaluation/*/" + SEED_GLOB, None)],
    **{fam: [(f"baselines_20261130_r760/*__*/{fam}/evaluation/*/" + SEED_GLOB, None)] for fam in ("rf", "linear", "modernnca")},
    # pairrf_F on diabets is its core_eval, aliased in build() (pairrf_core reads that unit)
    "pairrf_F": [(f"{PAIRRF_ROOT}/*/F_eval/" + SEED_GLOB, None)],
    "pairrf_core": [(f"{PAIRRF_ROOT}/*/core_eval/" + SEED_GLOB, None)],
    "pairrf_direct": [(f"{PAIRRF_ROOT}/*/F_deval/" + SEED_GLOB, None),
                      (f"{PAIRRF_ROOT}/diabets/core_deval/" + SEED_GLOB, None)],
}
REFIT_FALLBACK = {"handoff_allcaseF_r760": "baselines_r760"}  # evaluate run -> the grid study whose winners it froze


# ============================================================================ tasks


def load_tasks(prereg: Path = PREREG) -> dict[str, dict]:
    """task key -> {task_type, group}: the prereg primary legacy (20) and transfer (9, without 363697) tasks."""
    cfg = json.loads(Path(prereg).read_text())["tasks"]
    out = {}
    for group, key in (("legacy", "primary_legacy"), ("transfer", "primary_transfer")):
        for t in cfg[key]:
            k = f"{t['task_type']}__{t['name']}"
            if k not in DROPPED:
                out[k] = {"task_type": t["task_type"], "group": group}
    n = sum(v["group"] == "legacy" for v in out.values()), sum(v["group"] == "transfer" for v in out.values())
    if n != (20, 9):
        raise ValueError(f"expected 20 legacy + 9 transfer tasks, got {n}")
    return out


def _digest(indices) -> str:
    """sha256 of a split_indices mapping as canonical JSON (same encoding as tools/t1_grid_search.split_digest)."""
    return hashlib.sha256(json.dumps(indices, sort_keys=True, separators=(",", ":"), default=int).encode()).hexdigest()


def _embargoed(path: str) -> bool:
    return any(w in path.lower() for w in EMBARGO)


def _dir_matches(dirname: str, tasks: set[str] | None) -> bool:
    """Pre-load filter of a condition unit's dataset dir (bare name, or task key when the bare name is ambiguous)."""
    if tasks is None:
        return True
    return any(dirname == t or dirname == t.split("__", 1)[1] for t in tasks)


# ============================================================================ dump


def _event_files(path: Path) -> list[str]:
    return sorted(f.name for f in path.iterdir() if f.is_file() and "tfevents" in f.name)


def cache_key(path: Path, rel: str) -> str:
    parts = [f"schema={SCHEMA}", rel]
    for name in _event_files(path):
        st = (path / name).stat()
        parts.append(f"{name}:{st.st_size}:{st.st_mtime_ns}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _leaf_seed(rel: str) -> int | None:
    leaf = rel.rsplit("/", 1)[-1]
    return int(leaf[1:]) if leaf[:1] == "s" and leaf[1:].isdigit() else None


def enumerate_units(t1: Path, methods, tasks: set[str] | None, seeds=SEEDS) -> list[dict]:
    """Jobs (one per unit dir holding event files) for the requested methods, embargoed paths skipped."""
    jobs, seen = [], set()
    for method in methods:
        for pattern, filt in SOURCES[method]:
            for p in sorted(glob.glob(str(t1 / pattern))):
                rel = os.path.relpath(p, t1)
                if _embargoed(rel) or rel in seen or _leaf_seed(rel) not in seeds:
                    continue
                parts = rel.split("/")
                if method in DIR_METHODS:
                    if not _dir_matches(parts[2], tasks):
                        continue
                else:
                    task = parts[1]
                    if (tasks is not None and task not in tasks) or (filt == "small7" and task not in SMALL7) \
                            or (filt == "not_small7" and task in SMALL7):
                        continue
                path = Path(p)
                if not path.is_dir() or not _event_files(path):
                    continue
                seen.add(rel)
                jobs.append({"method": method, "role": "test", "rel": rel, "path": str(path)})
    return jobs


def selection_groups(t1: Path, jobs: list[dict]) -> list[dict]:
    """One group per (study, task, family) of the grid evaluation jobs; raises if an evaluation dir holds 2+ cids."""
    groups = {}
    for j in jobs:
        if j["method"] in DIR_METHODS:
            continue
        study, task, fam = j["rel"].split("/")[:3]
        if (study, task, fam) in groups:
            continue
        ev = t1 / study / task / fam / "evaluation"
        cids = sorted(d.name for d in ev.iterdir() if d.is_dir() and not _embargoed(d.name))
        if len(cids) != 1:
            raise ValueError(f"{ev} holds {len(cids)} candidate dirs {cids}: the frozen winner is not unique")
        refit = None
        for st in (study, REFIT_FALLBACK.get(study)):
            if st and (t1 / st / task / fam / "refit").is_dir():
                refit = t1 / st / task / fam / "refit"
                break
        groups[study, task, fam] = {"study": study, "task": task, "family": fam, "method": j["method"],
                                    "eval_cid": cids[0], "refit_dir": None if refit is None else str(refit.relative_to(t1))}
    return list(groups.values())


def refit_jobs(t1: Path, groups: list[dict]) -> list[dict]:
    out, seen = [], set()
    for g in groups:
        if not g["refit_dir"]:
            continue
        for p in sorted(glob.glob(str(t1 / g["refit_dir"] / "*" / "s*"))):
            rel = os.path.relpath(p, t1)
            if _embargoed(rel) or rel in seen or not Path(p).is_dir() or not _event_files(Path(p)):
                continue
            seen.add(rel)
            out.append({"method": g["method"], "role": "refit", "rel": rel, "path": p})
    return out


def _scalars(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) or v is None}


def read_unit(job: dict) -> dict:
    """One unit -> its dump line (status always; the fields the report needs when complete)."""
    from model.common.tracking import load_run, run_status
    from model.t1.records import unordered

    path = Path(job["path"])
    ev = _event_files(path)
    line = {"kind": "unit", "method": job["method"], "role": job["role"], "rel": job["rel"],
            "cache_key": job.get("cache_key") or cache_key(path, job["rel"]),
            "host": (ev[-1].split(".")[4] if ev and len(ev[-1].split(".")) > 4 else ""), "n_event_files": len(ev),
            "event_bytes": sum((path / e).stat().st_size for e in ev)}
    try:
        data = load_run(path, arrays=False, allow_incomplete=True)
        info = data.info
    except Exception:  # invalid: status and reason only
        data, info = None, run_status(path)
    line.update(status=info.status, reason=info.reason)
    if info.status != "complete" or data is None:
        return line
    single = data._single
    if job["method"] in PAIRRF:
        if "row" in single:
            r = unordered(single["row"])
            line.update(kind="pairrf", task=r.get("task"), task_type=r.get("task_type"), seed=int(r["seed"]),
                        arm=r.get("arm"), family=r.get("family"), K=r.get("K"),
                        n_test=None if r.get("test_n") is None else int(r["test_n"]),
                        split_sha256=None, split_sha256_pairrf=r.get("split_indices_sha256"),
                        candidate_id=f"{r.get('selected_candidate')}/{r.get('selected_mode')}",
                        fields={k: v for k, v in _scalars(r).items()
                                if k.startswith("test_") or k in ("val_error", "val_task_loss", "selected_leaf",
                                                                  "method", "core_hash", "unit", "candidate_unit")})
        return line
    if "row" in single:
        r = unordered(single["row"])
        task_info = {}
        if "manifest" in single:
            task_info = dict(unordered(single["manifest"]).get("task") or {})
        split = task_info.get("split_indices")
        line.update(kind="row", task=f"{r['task_type']}__{r.get('dataset_name') or r['dataset']}",
                    task_type=r["task_type"], seed=int(r["seed"]), condition=r["condition"],
                    n_test=int(r["test_n"]) if r.get("test_n") is not None else task_info.get("n_test"),
                    manifest_n_test=task_info.get("n_test"),
                    split_sha256=None if split is None else _digest(split),
                    fields={k: v for k, v in _scalars(r).items()
                            if k.startswith(("test_accuracy_", "test_rmse_", "test_ece_", "test_nll_"))
                            or k in ("dataset", "dataset_name", "experiment", "arm", "name")})
    elif "trial" in single:
        tr = unordered(single["trial"])
        ds = dict(tr.get("dataset") or {})
        split = ds.get("split_indices_sha256") or (_digest(ds["split_indices"]) if "split_indices" in ds else None)
        parts = job["rel"].split("/")
        line.update(kind="trial", task=parts[1], task_type=ds.get("task_type"), dataset_name=ds.get("name"),
                    seed=int(tr["seed"]), stage=tr.get("stage"), trial_status=tr.get("status"),
                    test_stream_evaluated=tr.get("test_stream_evaluated"), candidate_id=tr.get("candidate_id"),
                    family=tr.get("family"), validation_error=tr.get("validation_error"),
                    validation_loss=tr.get("validation_loss"), n_test=ds.get("n_test"), split_sha256=split,
                    test_metrics=_scalars(dict(tr.get("test_metrics") or {})))
    return line


def _read_cache(out: Path) -> dict[str, dict]:
    cache = {}
    for name in ("units.jsonl", "units.jsonl.partial"):
        f = out / name
        if f.is_file():
            for raw in f.open():
                try:
                    x = json.loads(raw)
                except json.JSONDecodeError:  # a torn last line of an interrupted dump
                    continue
                if x.get("kind") not in ("selection", "meta") and x.get("cache_key"):
                    cache[x["rel"]] = x
    return cache


def _selection(g: dict, refit_lines: list[dict]) -> dict:
    line = {"kind": "selection", **{k: g[k] for k in ("study", "task", "family", "method", "eval_cid", "refit_dir")}}
    if g["family"] == "tabpfn":
        return {**line, "selection_check": "fixed"}
    if not g["refit_dir"]:
        return {**line, "selection_check": "not_in_runs"}
    from tools.t1_grid_search import rank_candidates  # imports torch: only after the workers are done
    allmine = [x for x in refit_lines if x["rel"].startswith(g["refit_dir"] + "/")]
    mine = [x for x in allmine if _leaf_seed(x["rel"]) in DEV_SEEDS]
    line["refit_other_seed_units"] = len(allmine) - len(mine)
    if not mine or any(x["status"] != "complete" or x.get("kind") != "trial" for x in mine):
        return {**line, "selection_check": "refit_incomplete", "refit_units": len(mine)}
    rows = [{"candidate_id": x["candidate_id"], "status": x["trial_status"], "seed": x["seed"],
             "validation_error": float("nan") if x["validation_error"] is None else x["validation_error"],
             "validation_loss": float("nan") if x["validation_loss"] is None else x["validation_loss"]} for x in mine]
    cids = sorted({r["candidate_id"] for r in rows})
    seeds = list(DEV_SEEDS)
    ranked = rank_candidates(rows, cids, seeds)
    check = "refit_incomplete" if not ranked else ("match" if ranked[0] == g["eval_cid"] else "MISMATCH")
    return {**line, "selection_check": check, "refit_ranked": ranked, "refit_seeds": seeds, "refit_units": len(mine)}


def dump(runs: Path, out: Path, workers: int = 4, include_masked: bool = False, include_ro: bool = False,
         tasks: list[str] | None = None, methods: list[str] | None = None, seeds=SEEDS,
         force_subset: bool = False, include_pairrf: bool = False) -> dict:
    t1 = Path(runs) / "t1"
    if not t1.is_dir():
        raise FileNotFoundError(f"{t1} does not exist")
    out = Path(out)
    if (tasks or methods) and out.resolve() == DEFAULT_OUT.resolve() and not force_subset:
        raise ValueError(f"--tasks/--methods with the default --out {DEFAULT_OUT} would replace the full units.jsonl "
                         "with a subset; pass another --out (or --force-subset)")
    out.mkdir(parents=True, exist_ok=True)
    want = list(methods) if methods else list(MAIN) + (["maskedF"] if include_masked else []) + (["retrieval_only"] if include_ro else [])
    if include_pairrf and not methods:
        want += list(PAIRRF)
    for m in want:
        if m not in SOURCES:
            raise ValueError(f"unknown method {m!r}; known: {sorted(SOURCES)}")
    task_set = set(tasks) if tasks else None
    jobs = enumerate_units(t1, want, task_set, tuple(int(x) for x in seeds))
    groups = selection_groups(t1, jobs)
    jobs += refit_jobs(t1, groups)
    cache = _read_cache(out)
    fresh, lines = [], []
    for j in jobs:
        j["cache_key"] = cache_key(Path(j["path"]), j["rel"])
        old = cache.get(j["rel"])
        if old is not None and old.get("cache_key") == j["cache_key"]:
            lines.append(old)
        else:
            fresh.append(j)
    # biggest event files first, so the long ones do not finish last
    fresh.sort(key=lambda j: -sum((Path(j["path"]) / e).stat().st_size for e in _event_files(Path(j["path"]))))
    print(f"{len(jobs)} units ({len(lines)} cached, {len(fresh)} to read), {len(groups)} selection groups",
          file=sys.stderr, flush=True)
    partial = out / "units.jsonl.partial"
    meta = {"kind": "meta", "run_root": str(Path(runs).resolve()), "git_head": _git_head(), "methods": want,
            "tasks": sorted(task_set) if task_set else "all", "seeds": list(seeds),
            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    with open(partial, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for x in lines:
            f.write(json.dumps(x, default=str) + "\n")
        f.flush()
        if workers <= 1 or len(fresh) <= 1:
            it = map(read_unit, fresh)
            pool = None
        else:
            from multiprocessing import get_context
            # spawn: workers do not inherit the parent's memory; a fresh worker every 4 units returns the RAM a big
            # event file took (several GB for the largest F units)
            pool = get_context("spawn").Pool(workers, maxtasksperchild=4)
            it = pool.imap_unordered(read_unit, fresh)
        try:
            for i, x in enumerate(it, 1):
                lines.append(x)
                f.write(json.dumps(x, default=str) + "\n")
                f.flush()
                print(f"[{i}/{len(fresh)}] {x['status']} {x['rel']}", file=sys.stderr, flush=True)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        refit_lines = [x for x in lines if x.get("role") == "refit"]
        sel = [_selection(g, refit_lines) for g in groups]
        for x in sel:
            f.write(json.dumps(x, default=str) + "\n")
    os.replace(partial, out / "units.jsonl")
    bad = [x for x in sel if x["selection_check"] == "MISMATCH"]
    for x in bad:
        print(f"SELECTION MISMATCH {x['study']}/{x['task']}/{x['family']}: evaluation {x['eval_cid']} "
              f"refit ranking {x.get('refit_ranked')}", file=sys.stderr)
    summary = {"units": len(jobs), "read": len(fresh), "cached": len(jobs) - len(fresh), "selection_groups": len(groups),
               "selection_mismatch": len(bad)}
    print(json.dumps(summary), file=sys.stderr)
    return summary


# ============================================================================ report: errors


def wrong_count(acc: float, n: int) -> int:
    """Integer wrong count of a classification accuracy; a float32 accuracy is within ~6e-8 * n of it."""
    x = (1.0 - float(acc)) * n
    w = int(round(x))
    if abs(x - w) >= max(1e-3, 1e-7 * n):
        raise ValueError(f"accuracy {acc!r} with n_test {n} is not a whole number of errors ({x})")
    return w


def unit_error(x: dict) -> tuple[float, float, int | None] | None:
    """(error, raw float error, wrong count or None) of a complete test unit line, None if it has no test value."""
    cls = x["task_type"] == "classification"
    n = x.get("n_test")
    if x["kind"] == "pairrf":  # test_error: float64 mean of wrong predictions, or standardised RMSE
        v = x["fields"].get("test_error")
        if v is None:
            return None
        if not cls:
            return float(v), float(v), None
        if not n:
            raise ValueError(f"{x['rel']}: classification unit without n_test")
        w = wrong_count(1.0 - float(v), int(n))
        return w / int(n), float(v), w
    if x["kind"] == "row":
        name = "accuracy" if cls else "rmse"
        out = "pre" if x["condition"].endswith("retrieval_only") else "post"
        v = x["fields"].get(f"test_{name}_{out}")
    else:
        v = (x.get("test_metrics") or {}).get("accuracy" if cls else "rmse_standardized")
    if v is None:
        return None
    if not cls:
        return float(v), float(v), None
    if not n:
        raise ValueError(f"{x['rel']}: classification unit without n_test")
    w = wrong_count(v, int(n))
    return w / int(n), 1.0 - float(v), w


def _valid_test_unit(x: dict) -> str | None:
    """None if the line is a usable test unit, else the reason it is not."""
    if x.get("role", "test") != "test" or x["kind"] == "selection":
        return "not a test unit"
    if x["status"] != "complete":
        return f"status {x['status']}" + (f": {x.get('reason')}" if x.get("reason") else "")
    if x["kind"] == "unit":
        return "complete but neither row nor trial record"
    if x["kind"] == "trial":
        if x.get("stage") != "evaluation" or x.get("test_stream_evaluated") is not True or x.get("trial_status") != "completed":
            return f"trial stage={x.get('stage')} status={x.get('trial_status')} test={x.get('test_stream_evaluated')}"
    return None


def load_lines(path: Path) -> list[dict]:
    return [json.loads(raw) for raw in Path(path).open() if raw.strip()]


def build(lines: list[dict], tasks: dict[str, dict], seeds=SEEDS):
    """Per (method, task): seed -> {err, raw, wrong, n, split}; the units that are not complete; the units of tasks
    outside the 29; the used test units without a split digest (their split is not checked)."""
    cells = defaultdict(dict)
    not_complete, outside, no_split = [], [], []
    split = defaultdict(dict)  # (task, seed) -> {method: (sha, n)}
    split_pairrf = defaultdict(dict)  # (task, seed) -> {method: pair-RF split digest (its own encoding)}
    for x in lines:
        if x["kind"] in ("selection", "meta") or x.get("role", "test") != "test":
            continue
        if _leaf_seed(x["rel"]) not in seeds:
            continue
        why = _valid_test_unit(x)
        if why is not None:
            not_complete.append({"method": x["method"], "rel": x["rel"], "status": x["status"], "kind": x["kind"],
                                 "reason": why, "host": x.get("host", "")})
            continue
        task = x["task"]
        if x["kind"] == "trial":
            if x.get("task_type") and x.get("dataset_name") and f"{x['task_type']}__{x['dataset_name']}" != task:
                raise ValueError(f"{x['rel']}: trial dataset {x['task_type']}__{x['dataset_name']} is not its task dir")
            if x.get("task_type") is None:
                x["task_type"] = task.split("__", 1)[0]
        if task not in tasks:
            outside.append(x["rel"])
            continue
        if x["method"] == "F" and x["kind"] == "row" and not x["condition"].endswith("__F") and task not in REUSE_IS_F:
            continue  # a reuse arm only stands for F on diabetes
        targets = [x["method"]]
        if x["kind"] == "pairrf":
            got = (x.get("arm"), x.get("family"))
            want = PAIRRF_ARM[x["method"]]
            if task in REUSE_IS_F and x["method"] == "pairrf_direct":
                want = ("core", "direct")  # no F arm: the direct control of the core arm (DECLARATION)
            if got != want:
                raise ValueError(f"{x['rel']}: pair-RF unit of arm/family {got} read as {x['method']} (expects {want})")
            if task in REUSE_IS_F and x["method"] == "pairrf_core":
                targets.append("pairrf_F")  # diabetes: its F is the frozen-core reuse arm, so the core arm stands for F
        s = int(x["seed"])
        if s not in seeds:
            continue
        e = unit_error(x)
        if e is None:
            not_complete.append({"method": x["method"], "rel": x["rel"], "status": x["status"], "kind": x["kind"],
                                 "reason": "no test value", "host": x.get("host", "")})
            continue
        err, raw, wrong = e
        if x["kind"] == "row" and x.get("manifest_n_test") is not None and x.get("n_test") is not None \
                and int(x["manifest_n_test"]) != int(x["n_test"]):
            raise ValueError(f"{x['rel']}: row test_n {x['n_test']} != manifest n_test {x['manifest_n_test']}")
        if x.get("split_sha256") is None:
            no_split.append(x["rel"])
        rec = {"err": err, "raw": raw, "wrong": wrong, "n": None if x.get("n_test") is None else int(x["n_test"]),
               "split": x.get("split_sha256"), "rel": x["rel"], "cid": x.get("candidate_id"), "study": x["rel"].split("/")[0]}
        for method in targets:
            old = cells[method, task].get(s)
            if old is not None and old["raw"] != raw:
                raise ValueError(f"two units disagree for {method} {task} s{s}: {old['rel']} vs {x['rel']}")
            cells[method, task][s] = rec
            split[task, s][method] = (rec["split"], rec["n"])
            if x["kind"] == "pairrf":
                split_pairrf[task, s][method] = x.get("split_sha256_pairrf")
    bad = []
    for (task, s), per in sorted(split.items()):
        shas = {v[0] for v in per.values() if v[0] is not None}
        ns = {v[1] for v in per.values() if v[1] is not None}
        if len(shas) > 1 or len(ns) > 1:
            bad.append(f"{task} s{s}: " + ", ".join(f"{m}={v[0] and v[0][:12]}/n={v[1]}" for m, v in sorted(per.items())))
    for (task, s), per in sorted(split_pairrf.items()):
        if len({v for v in per.values() if v is not None}) > 1:
            bad.append(f"{task} s{s} (pair-RF digests): " + ", ".join(f"{m}={v and v[:12]}" for m, v in sorted(per.items())))
    if bad:
        raise ValueError("splits disagree between methods (split_indices sha256 or n_test):\n" + "\n".join(bad))
    return cells, not_complete, outside, no_split


# ============================================================================ report: statistics


def holm(p: dict) -> dict:
    """Holm step-down adjusted p values (copied from tools/t1_confirm_report.py)."""
    keys = sorted(p, key=lambda k: (p[k], k))
    out, run = {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def wilcoxon(x) -> tuple[float, float, int]:
    """(statistic, two-sided p, n_nonzero) of the signed-rank test; NaN when n < 2 or every value is 0."""
    import numpy as np
    from scipy import stats
    x = np.asarray(x, float)
    nz = int(np.count_nonzero(x))
    if len(x) < 2 or nz == 0:
        return float("nan"), float("nan"), nz
    r = stats.wilcoxon(x, alternative="two-sided", zero_method="wilcox")
    return float(r.statistic), float(r.pvalue), nz


def complete(cell: dict | None, seeds) -> bool:
    return cell is not None and all(s in cell for s in seeds)


def compare(cells, tasks: dict, a: str, b: str, task_list, seeds) -> dict:
    """A against B over the tasks of ``task_list`` where both cells are complete."""
    per = []
    for t in task_list:
        ca, cb = cells.get((a, t)), cells.get((b, t))
        if not (complete(ca, seeds) and complete(cb, seeds)):
            continue
        cls = tasks[t]["task_type"] == "classification"
        d = sum(ca[s]["err"] - cb[s]["err"] for s in seeds) / len(seeds)
        if cls:
            exact = sum(Fraction(ca[s]["wrong"] - cb[s]["wrong"], ca[s]["n"]) for s in seeds)
            res = "tie" if exact == 0 else ("win" if exact < 0 else "loss")
        else:
            res = "tie" if abs(d) <= TIE else ("win" if d < 0 else "loss")
        draw = sum(ca[s]["raw"] - cb[s]["raw"] for s in seeds) / len(seeds)
        res_p1 = "win" if draw < -TIE else ("loss" if draw > TIE else "tie")
        logs, logs_p1 = [], []
        for s in seeds:
            eps = 0.5 / ca[s]["n"] if cls else 0.0
            for src, key in ((logs, "err"), (logs_p1, "raw")):
                num, den = ca[s][key] + eps, cb[s][key] + eps
                src.append(math.log(num / den) if num > 0 and den > 0 else float("nan"))
        lr, lr_p1 = sum(logs) / len(logs), sum(logs_p1) / len(logs_p1)
        per.append({"task": t, "d": d, "result": res, "result_p1": res_p1, "log_ratio": lr, "log_ratio_p1": lr_p1})
    finite = [r["log_ratio"] for r in per if math.isfinite(r["log_ratio"])]
    finite_p1 = [r["log_ratio_p1"] for r in per if math.isfinite(r["log_ratio_p1"])]
    w = lambda k, key="result": sum(r[key] == k for r in per)  # noqa: E731
    stat, p, nz = wilcoxon(finite)
    return {"A": a, "B": b, "tasks_paired": len(per), "tasks_in_scope": len(task_list),
            "wins": w("win"), "ties": w("tie"), "losses": w("loss"),
            "wtl": f"{w('win')}/{w('tie')}/{w('loss')}",
            "wtl_p1compat": f"{w('win', 'result_p1')}/{w('tie', 'result_p1')}/{w('loss', 'result_p1')}",
            "gmr": math.exp(sum(finite) / len(finite)) if finite else float("nan"),
            "gmr_p1compat": math.exp(sum(finite_p1) / len(finite_p1)) if finite_p1 else float("nan"),
            "n_nonfinite": len(per) - len(finite), "wilcoxon_stat": stat, "n_nonzero": nz, "p": p,
            "per_task": per}


def scopes(tasks: dict) -> dict[str, list[str]]:
    keys = sorted(tasks)
    return {"all": keys,
            "classification": [t for t in keys if tasks[t]["task_type"] == "classification"],
            "regression": [t for t in keys if tasks[t]["task_type"] == "regression"],
            "legacy": [t for t in keys if tasks[t]["group"] == "legacy"],
            "transfer": [t for t in keys if tasks[t]["group"] == "transfer"],
            "tabpfn24": [t for t in keys if t not in TABPFN_EXCLUDED]}


def pairwise(cells, tasks, methods, seeds) -> list[dict]:
    """Rows per (scope, reference family). Families kNN and F: main methods only; F_ablation: F vs masked F and
    retrieval-only, adjusted on its own; pairrf (pair-RF F vs each main method) and pairrf_ablation (pair-RF F vs
    pair-RF core, the direct control and retrieval-only), each adjusted on its own, when pairrf_F is in methods."""
    rows = []
    for scope, tl in scopes(tasks).items():
        allowed = [m for m in methods if m in MAIN and (scope == "tabpfn24" or m != "tabpfn")]
        extra = [m for m in methods if m in EXTRA]
        families = []
        for ref in ("knn", "F"):
            if ref in allowed:
                # F vs kNN sits in both families
                families.append((ref, [(m, ref) if ref == "knn" else (ref, m) for m in allowed if m != ref]))
        if "F" in methods and extra:
            families.append(("F_ablation", [("F", m) for m in extra]))
        if "pairrf_F" in methods:
            families.append(("pairrf", [("pairrf_F", m) for m in allowed]))
            abl = [m for m in ("pairrf_core", "pairrf_direct", "retrieval_only") if m in methods]
            if abl:
                families.append(("pairrf_ablation", [("pairrf_F", m) for m in abl]))
        for ref, pairs in families:
            fam = [compare(cells, tasks, a, b, tl, seeds) for a, b in pairs]
            adj = holm({i: r["p"] for i, r in enumerate(fam) if math.isfinite(r["p"])})
            for i, r in enumerate(fam):
                rows.append({"scope": scope, "reference": ref, **{k: v for k, v in r.items() if k != "per_task"},
                             "p_holm": adj.get(i, float("nan")), "holm_family_size": len(adj)})
    return rows


def ranks(cells, tasks, rank_sets: dict, seeds) -> list[dict]:
    import numpy as np
    from scipy import stats
    out = []
    for name, (methods, tl) in rank_sets.items():
        used = [t for t in tl if all(complete(cells.get((m, t)), seeds) for m in methods)]
        dropped = [t for t in tl if t not in used]
        table = []
        for t in used:
            means = [round(sum(cells[m, t][s]["err"] for s in seeds) / len(seeds), 12) for m in methods]
            table.append((means, stats.rankdata(means)))
        p = float("nan")
        if len(used) >= 2 and len(methods) >= 3:
            with np.errstate(all="ignore"):
                p = float(stats.friedmanchisquare(*[[row[0][i] for row in table] for i in range(len(methods))]).pvalue)
        for i, m in enumerate(methods):
            out.append({"rank_set": name, "method": m, "label": LABEL[m],
                        "mean_rank": float(np.mean([row[1][i] for row in table])) if table else float("nan"),
                        "tasks_used": len(used), "tasks_in_scope": len(tl), "friedman_p": p,
                        "tasks_dropped": ";".join(dropped)})
    return out


# ============================================================================ report: output


def _git_head() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else ["empty"])
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _fmt(x: float) -> str:
    return "nan" if x is None or not math.isfinite(x) else f"{x:.4g}"


def exclude_tag(excluded) -> str:
    tag = "+".join(sorted(t.split("__", 1)[1] for t in excluded))
    return tag if len(tag) <= 40 else hashlib.sha256("\n".join(sorted(excluded)).encode()).hexdigest()[:12]


def report(out: Path, seeds=SEEDS, prereg: Path = PREREG, units: Path | None = None, include_pairrf: bool = False,
           exclude_tasks=None, exclude_tag_: str | None = None) -> dict:
    import statistics
    out = Path(out)
    seeds = tuple(int(s) for s in seeds)
    tasks = load_tasks(prereg)
    units = Path(units) if units else out / "units.jsonl"
    lines = load_lines(units)
    if not include_pairrf:
        lines = [x for x in lines if x.get("method") not in PAIRRF]
    cells, not_complete, outside, no_split = build(lines, tasks, seeds)  # split checks over all 29 tasks
    excluded = sorted(set(exclude_tasks or ()))
    if excluded:
        unknown = [t for t in excluded if t not in tasks]
        if unknown:
            raise ValueError(f"--exclude-tasks: unknown task keys {unknown}")
        out = out / f"excl_{exclude_tag_ or exclude_tag(excluded)}"
        out.mkdir(parents=True, exist_ok=True)
        tasks = {k: v for k, v in tasks.items() if k not in excluded}
    present = {m for (m, _t) in cells} | {x["method"] for x in lines if x.get("method")}
    methods = [m for m in MAIN + EXTRA if m in present or m in MAIN] + (list(PAIRRF) if include_pairrf else [])
    sel = {(x["study"], x["task"], x["family"]): x for x in lines if x["kind"] == "selection"}
    mism = [x for x in sel.values() if x["selection_check"] == "MISMATCH"]

    # ---- cells
    cell_rows = []
    for t in sorted(tasks):
        for m in methods:
            c = cells.get((m, t), {})
            errs = [c[s]["err"] for s in seeds if s in c]
            raws = [c[s]["raw"] for s in seeds if s in c]
            study_cids = sorted({(c[s]["study"], c[s]["cid"]) for s in c if c[s]["cid"]})
            if m in DIR_METHODS:
                check = "n/a"
            elif study_cids:
                check = ";".join(sel.get((st, t, m), {}).get("selection_check", "unknown") for st, _ in study_cids)
            else:
                check = ""
            row = {"task": t, "group": tasks[t]["group"], "task_type": tasks[t]["task_type"], "method": m,
                   "label": LABEL[m], "n_seeds": len(errs), "complete": len(errs) == len(seeds),
                   "mean": statistics.fmean(errs) if errs else float("nan"),
                   "sd": statistics.stdev(errs) if len(errs) > 1 else float("nan"),
                   "mean_raw": statistics.fmean(raws) if raws else float("nan"),
                   "n_test": ";".join(str(c[s]["n"]) for s in seeds if s in c),
                   "selected_cid": ";".join(cid for _, cid in study_cids), "selection_check": check}
            for s in seeds:
                row[f"err_s{s}"] = c[s]["err"] if s in c else ""
                row[f"wrong_s{s}"] = c[s]["wrong"] if s in c and c[s]["wrong"] is not None else ""
            cell_rows.append(row)
    _write_csv(out / "cells.csv", cell_rows)

    # ---- pairwise, ranks, coverage
    main_present = [m for m in MAIN]
    pw = pairwise(cells, tasks, [m for m in methods], seeds)
    _write_csv(out / "pairwise.csv", pw, ["scope", "reference", "A", "B", "tasks_paired", "tasks_in_scope", "wins",
                                          "ties", "losses", "wtl", "wtl_p1compat", "gmr", "gmr_p1compat", "n_nonfinite",
                                          "wilcoxon_stat", "n_nonzero", "p", "p_holm", "holm_family_size"])
    sc = scopes(tasks)
    r29 = [m for m in main_present if m != "tabpfn"]
    handoff = ["F", "knn", "mlp", "catboost", "tabm"]  # the methods of the 2026-11-26 handoff, complete since then
    rank_sets = {"R29": (r29, sc["all"]), "R29_core": ([m for m in r29 if m != "modernnca"], sc["all"]),
                 "R24": (main_present, sc["tabpfn24"]), "R29_handoff5": (handoff, sc["all"]),
                 "R24_handoff6": (handoff + ["tabpfn"], sc["tabpfn24"])}
    if include_pairrf:
        swap = lambda ms: ["pairrf_F" if m == "F" else m for m in ms]  # noqa: E731
        rank_sets.update({"R29_pairrf": (swap(r29), sc["all"]), "R24_pairrf": (swap(main_present), sc["tabpfn24"])})
    rank_cols = main_present + (["pairrf_F"] if include_pairrf else [])
    rk = ranks(cells, tasks, rank_sets, seeds)
    _write_csv(out / "ranks.csv", rk)
    cov = []
    for scope, tl in sc.items():
        for m in methods:
            tl_m = [t for t in tl if not (m == "tabpfn" and t in TABPFN_EXCLUDED)]
            n_full = sum(complete(cells.get((m, t)), seeds) for t in tl_m)
            n_part = sum(bool(cells.get((m, t))) and not complete(cells.get((m, t)), seeds) for t in tl_m)
            cov.append({"scope": scope, "method": m, "label": LABEL[m], "tasks_in_scope": len(tl_m), "complete": n_full,
                        "partial": n_part, "missing": len(tl_m) - n_full - n_part,
                        "missing_tasks": ";".join(t for t in tl_m if not cells.get((m, t)))})
    _write_csv(out / "coverage.csv", cov)
    _write_csv(out / "units_not_complete.csv", not_complete, ["method", "rel", "status", "kind", "reason", "host"])

    # ---- markdown
    md = [f"# T1 main table (test seeds {', '.join(map(str, seeds))})", "",
          f"Exploratory, our choice, not a PI decision. Generated by tools/t1_paper_main_table.py at git {_git_head()[:12]} "
          "from run units only (units.jsonl).", ""]
    if excluded:
        md += [f"**Tasks excluded: {', '.join(excluded)}** ({len(tasks)} tasks; every table, rank set and pairwise family "
               "below is computed without them; scope sizes and rank-set names keep their full-table meaning).", ""]
    if mism:
        md += ["**SELECTION MISMATCH: the refit ranking does not pick the evaluated candidate for "
               + ", ".join(f"{x['study']}/{x['task']}/{x['family']}" for x in mism) + "**", ""]
    md += ["Error: classification 1 - accuracy (from integer wrong counts), regression RMSE of the train-standardised "
           "target; mean ± sd over seeds, lower is better, best complete main-method cell of a row in bold. "
           "(n=k): only k seeds; -: no unit.", ""]
    md.append("| task | " + " | ".join(LABEL[m] for m in methods) + " |")
    md.append("|---|" + "---|" * len(methods))
    for t in sorted(tasks, key=lambda k: (tasks[k]["group"], tasks[k]["task_type"], k)):
        rowc = {r["method"]: r for r in cell_rows if r["task"] == t}
        full = [round(rowc[m]["mean"], 12) for m in methods if rowc[m]["complete"] and m in MAIN]
        best = min(full) if full else None
        cells_md = []
        for m in methods:
            r = rowc[m]
            if r["n_seeds"] == 0:
                cells_md.append("-")
                continue
            txt = f"{r['mean']:.3f}" + (f"±{r['sd']:.3f}" if math.isfinite(r["sd"]) else "")
            if not r["complete"]:
                txt += f" (n={r['n_seeds']})"
            elif m in MAIN and round(r["mean"], 12) == best:
                txt = f"**{txt}**"
            cells_md.append(txt)
        md.append(f"| {t} ({tasks[t]['group']}) | " + " | ".join(cells_md) + " |")
    md += ["", "## Mean rank", "", "| rank set | tasks used | " + " | ".join(LABEL[m] for m in rank_cols) + " | Friedman p |",
           "|---|---|" + "---|" * len(rank_cols) + "---|"]
    for name in rank_sets:
        rr = {r["method"]: r for r in rk if r["rank_set"] == name}
        any_r = next(iter(rr.values()))
        md.append(f"| {name} | {any_r['tasks_used']}/{any_r['tasks_in_scope']} | "
                  + " | ".join(_fmt(rr[m]["mean_rank"]) if m in rr else "" for m in rank_cols)
                  + f" | {_fmt(any_r['friedman_p'])} |")
    md += ["", "## W/T/L, GMR, Wilcoxon (Holm per scope and reference family; F_ablation: F vs masked F / "
           "retrieval-only, adjusted on its own" + ("; pairrf: pair-RF (F retrieval) vs each main method, and "
           "pairrf_ablation: pair-RF (F retrieval) vs pair-RF (core retrieval) / direct control / retrieval-only, each "
           "adjusted on its own" if include_pairrf else "") + ")", "",
           "| scope | family | A | B | tasks | W/T/L | W/T/L p1 rule | GMR | p | p Holm |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in pw:
        md.append(f"| {r['scope']} | {r['reference']} | {LABEL[r['A']]} | {LABEL[r['B']]} | {r['tasks_paired']}/{r['tasks_in_scope']} | "
                  f"{r['wtl']} | {r['wtl_p1compat']} | {_fmt(r['gmr'])} | {_fmt(r['p'])} | {_fmt(r['p_holm'])} |")
    md += ["", "## Coverage (scope all)", "", "| method | complete | partial | missing |", "|---|---|---|---|"]
    for r in cov:
        if r["scope"] == "all":
            md.append(f"| {r['label']} | {r['complete']}/{r['tasks_in_scope']} | {r['partial']} | {r['missing']} |")
    checks = defaultdict(int)
    for x in sel.values():
        checks[x["selection_check"]] += 1
    md += ["", "## Notes", "",
           f"- Units not complete or unusable: {len(not_complete)} (units_not_complete.csv). Units of tasks outside the "
           f"29: {len(outside)}. Used test units without a split digest (split not checked): {len(no_split)}.",
           "- Grid winners: " + ", ".join(f"{k} {v}" for k, v in sorted(checks.items())) + " (match: the refit ranking in "
           "runs picks the evaluated candidate; not_in_runs: the legacy grid ran without a study, its refit is not in "
           "runs; fixed: TabPFN has one candidate).",
           "- Diabetes: NN-kNN (F) is the frozen-core reuse arm (DECLARATION).",
           "- TabPFN was run on 24 tasks by design (not on " + ", ".join(sorted(TABPFN_EXCLUDED)) + ").",
           "- TabArena tasks: test seeds 50-52 may share test rows with the development seeds 20-22 (ds.md ISSUES); "
           "not checked here.",
           "- Classification ties are exact (equal summed wrong counts); the p1 rule (float errors, |d| < 1e-9) is "
           "reported as 'W/T/L p1 rule'."]
    if include_pairrf:
        md += ["- Pair-RF columns (study handoff_pairrf_r760, pairrf_v1; exploratory): test error of the eval unit "
               "(leaf x mode chosen on validation only, test scored once). Diabetes has no F arm (its F is the "
               "frozen-core reuse arm): NN-kNN + pair-RF (F retrieval) and the direct control use its core arm there, "
               "so pair-RF F and pair-RF core are the same unit on diabetes. The direct control is Heuzi's ar2 "
               "direct_trees (ExtraTrees on the arm's frozen representation, no cases, leaf chosen on validation).",
               "- Pair-RF units record their split digest in another encoding: it is checked only between pair-RF "
               "units, and they count as units without a split digest; their n_test is checked against every method. "
               "Pair-RF columns are never bold (bold marks main methods only)."]
    (out / "main_table.md").write_text("\n".join(md) + "\n")
    (out / "DECLARATION.md").write_text(
        "# T1 paper main table: declaration\n\nExploratory, our choice, not a PI decision. Read-only summary of recorded "
        "run units (no training, no test-based selection: every grid winner was frozen before its test seeds ran). "
        "The tie, GMR, Wilcoxon, Holm, rank and scope rules are the module docstring of tools/t1_paper_main_table.py.\n")

    meta = next((x for x in lines if x["kind"] == "meta"), {})
    summary = {"choice": CHOICE, "git_head": _git_head(), "units": str(units or out / "units.jsonl"), "dump": meta,
               "run_root": meta.get("run_root"), "studies": sorted({x["rel"].split("/")[0] for x in lines if x.get("rel")}),
               "seeds": list(seeds),
               "tasks": tasks, "methods": methods, "cells": cell_rows, "pairwise": pw, "ranks": rk, "coverage": cov,
               "selection": list(sel.values()), "selection_counts": dict(checks), "selection_mismatch": len(mism),
               "units_not_complete": not_complete, "units_outside_tasks": outside,
               "units_without_split_digest": no_split}
    if include_pairrf or excluded:
        summary.update(include_pairrf=include_pairrf, excluded_tasks=excluded)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str, allow_nan=True))
    if mism:
        print("SELECTION MISMATCH in " + ", ".join(f"{x['study']}/{x['task']}/{x['family']}" for x in mism),
              file=sys.stderr)
    print(f"wrote {out}/main_table.md: {sum(r['complete'] for r in cell_rows)} complete cells, "
          f"{len(not_complete)} units not complete, {len(mism)} selection mismatches", file=sys.stderr)
    return summary


# ============================================================================ CLI


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--runs", default=None, help="run root (default: model.common.tracking.runs_root())")
    d.add_argument("--out", default=str(DEFAULT_OUT))
    d.add_argument("--workers", type=int, default=4)
    d.add_argument("--include-masked", action="store_true")
    d.add_argument("--include-ro", action="store_true")
    d.add_argument("--include-pairrf", action="store_true", help="also dump the pair-RF eval units (handoff_pairrf_r760)")
    d.add_argument("--tasks", nargs="*", default=None, help="restrict to these task keys (smoke runs)")
    d.add_argument("--methods", nargs="*", default=None, choices=sorted(SOURCES), help="restrict to these methods")
    d.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    d.add_argument("--force-subset", action="store_true",
                   help="allow --tasks/--methods with the default --out (replaces the full units.jsonl)")
    r = sub.add_parser("report")
    r.add_argument("--out", default=str(DEFAULT_OUT))
    r.add_argument("--units", default=None, help="units.jsonl to read (default <out>/units.jsonl)")
    r.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    r.add_argument("--include-pairrf", action="store_true", help="pair-RF columns, rank sets and families")
    r.add_argument("--exclude-tasks", nargs="+", default=None, help="task keys left out; outputs go to <out>/excl_<tag>/")
    r.add_argument("--exclude-tag", default=None, help="tag of the excl_ subdirectory (default: bare task names)")
    a = ap.parse_args(argv)
    if a.cmd == "dump":
        from model.common.tracking import runs_root
        runs = runs_root(a.runs)
        dump(runs, Path(a.out), a.workers, a.include_masked, a.include_ro, a.tasks, a.methods, a.seeds, a.force_subset,
             a.include_pairrf)
    else:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        report(out, a.seeds, units=Path(a.units) if a.units else None, include_pairrf=a.include_pairrf,
               exclude_tasks=a.exclude_tasks, exclude_tag_=a.exclude_tag)


if __name__ == "__main__":
    main()
