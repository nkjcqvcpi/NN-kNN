"""Zero-compute validity checks for the T1 paper (read-only; exploratory, our choice, not a PI decision).

    python tools/t1_validity_checks.py [--out results/t1/validity_checks_20261208] [--only folds|budget|reconcile]

Reads configs/t1 (every *.yaml / *.json, ``base`` merged), the tools' hard-coded seed constants (tools/t1_*.py, text
only), docs/T1_PREREG_20261013 (configs/t1/prereg_20261013.json), the recorded seed audit
(results/t1/p6_confirmation_revision/seed_audit_confirm_20261018.json: OpenML outer split dimensions read from OpenML
by tools/t1_seed_audit.py on 2026-10-18) and recorded result tables (results/t1/handoff_pairrf_r760/pairrf_rows.csv,
results/t1/paper_main_table_pairrf/cells.csv and main_table.md, results/t1/small_checks_20261207/dedup/comparisons.csv).
It never reads runs/, never trains and needs no network. Writes ``--out``:

(1) folds: fold accounting. How each of the 29 tasks derives its outer test split from the seed
    (model/t1/data.py ``_load_raw`` / ``make_splits``), which seeds every config and tool used and in which role, the
    OpenML outer split each seed selects on the 13 TabArena tasks, which outer splits were never scored on test, the
    expected share of each later seed's test rows that were validation rows of a selection (development) seed, and
    therefore what a fresh-seed confirmation can claim ("test fold never scored", not "never used for selection": a
    selection-clean confirmation needs fresh tasks).
(2) budget: tuning-budget table per method family from the grid / run configs (search-space size, candidates screened
    and refitted, selection seeds, epochs and early stopping).
(3) reconcile: the two reported numbers for "pair-RF vs retrieval only" (17/4/8 GMR 0.811 Holm 0.030 in
    results/t1/small_checks_20261207/dedup/dedup.md; 17/4/8 GMR 0.786 Holm 0.0085 in
    reports/NEURAL_CBR_WEEKLY_2026-12-01.md section 5), recomputed from the recorded tables with
    tools/t1_paper_main_table.compare, and the cause.

Exits 1 when a declared input is missing or a recomputed number does not reproduce its recorded value.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import yaml  # noqa: E402

STATUS = "exploratory, our choice, not a PI decision"
DEFAULT_OUT = REPO / "results" / "t1" / "validity_checks_20261208"
CONFIGS = REPO / "configs" / "t1"
PREREG = CONFIGS / "prereg_20261013.json"
SEED_AUDIT = REPO / "results/t1/p6_confirmation_revision/seed_audit_confirm_20261018.json"
PAIRRF_ROWS = REPO / "results/t1/handoff_pairrf_r760/pairrf_rows.csv"
MAIN_CELLS = REPO / "results/t1/paper_main_table_pairrf/cells.csv"
MAIN_MD = REPO / "results/t1/paper_main_table_pairrf/main_table.md"
DEDUP_COMP = REPO / "results/t1/small_checks_20261207/dedup/comparisons.csv"
EVAL = (50, 51, 52)
# split fractions of every T1 config (splits: {test_frac: 0.2, val_frac: 0.2}); validation = val_frac / (1 - test_frac)
# of the training side, drawn with random_state seed + 1 (model/t1/data.py make_splits), before any max_train cap
TEST_FRAC, VAL_FRAC = 0.2, 0.2
TEST_ROLES = ("evaluation_seeds", "seeds", "tool_default")
ROLE_TEXT = {"development_seeds": "selection (grid screen/refit; validation streams only, test not scored)",
             "evaluation_seeds": "test (grid evaluation stage)",
             "seeds": "test (run config: every run scores its test stream)",
             "tool_default": "test (tool default; task set not in a config: assumed the 29 tasks)",
             "tool_development": "selection (tool's development-seed constant; validation streams only)"}
SEED_KEYS = ("development_seeds", "evaluation_seeds", "seeds")
TOOL_SEEDS = re.compile(r"^([A-Z_]*SEEDS)\s*=\s*[\(\[]([^\)\]]*)[\)\]]", re.M)


# ============================================================================ shared


class Failure(Exception):
    pass


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in r.items()})


def _f(x, d=4):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{d}f}"


def deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path) -> dict | None:
    """A config with its ``base`` chain merged (as tools/t1_run.py reads run configs); None for non-dict files."""
    raw = json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        return None
    if "base" in raw and isinstance(raw["base"], str):
        base = load_config(path.parent / raw["base"]) or {}
        raw = deep_merge(base, {k: v for k, v in raw.items() if k != "base"})
    return raw


def task_keys(cfg: dict) -> list[str]:
    out = []
    for ds in cfg.get("datasets") or []:
        if isinstance(ds, dict) and "name" in ds and "task_type" in ds:
            out.append(f"{ds['task_type']}__{ds['name']}")
    return out


def the_29() -> dict[str, dict]:
    """task key -> {task_type, group, openml}: the 29 tasks of the paper (prereg primary groups without 363697)."""
    from tools.t1_paper_main_table import load_tasks
    tasks = load_tasks()
    if len(tasks) != 29:
        raise Failure(f"expected 29 paper tasks, the prereg gives {len(tasks)}")
    return {k: dict(v, openml=k.split("__", 1)[1].startswith("tabarena_")) for k, v in tasks.items()}


# ============================================================================ (1) fold accounting


def config_seed_usage() -> tuple[list[dict], dict]:
    """One row per (config file, seed key): tasks, seeds, role. Plus counts of what was skipped."""
    rows, skipped = [], {"non_dict": 0, "no_seed_key": 0, "no_datasets": []}
    for path in sorted(p for p in CONFIGS.rglob("*") if p.suffix in (".yaml", ".yml", ".json")):
        if path == PREREG:
            continue
        cfg = load_config(path)
        if cfg is None:
            skipped["non_dict"] += 1
            continue
        keys = [k for k in SEED_KEYS if isinstance(cfg.get(k), list)]
        if not keys:
            skipped["no_seed_key"] += 1
            continue
        tasks = task_keys(cfg)
        if not tasks:
            skipped["no_datasets"].append(str(path.relative_to(REPO)))
        for k in keys:
            seeds = [int(s) for s in cfg[k]]
            if seeds:
                rows.append(dict(source=str(path.relative_to(REPO)), key=k, role=ROLE_TEXT[k], seeds=seeds, tasks=tasks,
                                 selection=cfg.get("selection", "grid" if "grids" in cfg else "run")))
    return rows, skipped


def tool_seed_usage(all_tasks) -> list[dict]:
    rows = []
    for path in sorted((REPO / "tools").glob("t1_*.py")):
        if path.name == Path(__file__).name:
            continue
        for m in TOOL_SEEDS.finditer(path.read_text(encoding="utf-8")):
            seeds = [int(x) for x in re.findall(r"\d+", m.group(2))]
            key = "tool_development" if "DEV" in m.group(1) else "tool_default"
            if seeds:
                rows.append(dict(source=f"{path.relative_to(REPO)}:{m.group(1)}", key=key, role=ROLE_TEXT[key],
                                 seeds=seeds, tasks=list(all_tasks), selection="tool"))
    return rows


def outer_split(seed: int, repeats: int, folds: int) -> tuple[int, int]:
    """model/t1/data.py _load_raw: repeat, fold = (seed // folds) % repeats, seed % folds."""
    return (seed // folds) % repeats, seed % folds


def val_exposure_openml(test_split, sel_splits, folds: int) -> float:
    """Expected share of the rows of outer test fold ``test_split`` that were validation rows (selection signal) of at
    least one selection seed. A selection seed on the same split: 0 (its validation rows are on that split's training
    side); same repeat, other fold: the row is on its training side, validation share rel_val; other repeat: training
    side with probability (folds - 1) / folds. Seeds treated as independent; exact counts need the data (r760)."""
    rel = VAL_FRAC / (1.0 - TEST_FRAC)
    keep = 1.0
    for sp in set(map(tuple, sel_splits)):
        if sp == tuple(test_split):
            p = 0.0
        elif sp[0] == test_split[0]:
            p = rel
        else:
            p = rel * (folds - 1) / folds
        keep *= 1.0 - p
    return 1.0 - keep


def val_exposure_holdout(seed: int, sel_seeds) -> float:
    """Random holdout: the test rows of a new seed and the validation rows (val_frac of all rows) of each selection
    seed are independent partitions, so the expected share is 1 - (1 - val_frac)^k (k selection seeds != seed)."""
    k = len(set(sel_seeds) - {seed})
    return 1.0 - (1.0 - VAL_FRAC) ** k


def fold_accounting(out: Path) -> dict:
    tasks = the_29()
    prereg = json.loads(PREREG.read_text())
    if not SEED_AUDIT.is_file():
        raise Failure(f"{SEED_AUDIT} missing: the OpenML split dimensions need it (or OpenML access on r760)")
    audit = json.loads(SEED_AUDIT.read_text())
    dims = {k: (v["repeats"], v["folds"]) for k, v in audit["openml_tasks"].items()}
    holdout_n = {h["task"]: sorted(set(h["n_test"].values())) for h in audit["holdout_tasks"]}
    usage, skipped = config_seed_usage()
    usage += tool_seed_usage(tasks)
    write_csv(out / "seed_usage.csv", usage)
    # per task: seed -> roles / sources
    per = {t: {} for t in tasks}
    for r in usage:
        for t in r["tasks"]:
            if t in per:
                for s in r["seeds"]:
                    per[t].setdefault(s, set()).add(r["key"])
    task_rows, split_rows = [], []
    used_any = {s for t in per for s in per[t]}
    for t, info in tasks.items():
        test_seeds = sorted(s for s, ks in per[t].items() if ks & set(TEST_ROLES))
        sel_seeds = sorted(s for s, ks in per[t].items() if ks & {"development_seeds", "tool_development"})
        row = dict(task=t, task_type=info["task_type"], group=info["group"],
                   split_rule=("OpenML outer split: repeat, fold = (seed // folds) % repeats, seed % folds "
                               "(model/t1/data.py _load_raw); validation carved from the outer training side with "
                               "random_state seed + 1") if info["openml"] else
                   ("seeded random holdout: train_test_split(test_size=test_frac, random_state=seed, stratify=y for "
                    "classification); validation random_state seed + 1"),
                   selection_seeds=sel_seeds, test_seeds=test_seeds, n_test_seeds=len(test_seeds))
        if info["openml"]:
            if t not in dims:
                raise Failure(f"{t}: no recorded OpenML split dimensions in {SEED_AUDIT.name}")
            R, Fo = dims[t]
            touched = {}
            for s in test_seeds:
                touched.setdefault(outer_split(s, R, Fo), []).append(s)
            sel = {}
            for s in sel_seeds:
                sel.setdefault(outer_split(s, R, Fo), []).append(s)
            for r_ in range(R):
                for f_ in range(Fo):
                    split_rows.append(dict(task=t, repeat=r_, fold=f_, test_seeds=touched.get((r_, f_), []),
                                           selection_seeds=sel.get((r_, f_), []),
                                           test_scored=(r_, f_) in touched))
            untouched = [(r_, f_) for r_ in range(R) for f_ in range(Fo) if (r_, f_) not in touched]
            eval_alias = {s: sorted(x for x in touched.get(outer_split(s, R, Fo), []) if x != s) for s in EVAL}
            row.update(repeats=R, folds=Fo, outer_splits=R * Fo, splits_test_scored=R * Fo - len(untouched),
                       untouched_splits=untouched,
                       eval_seed_same_split_as={str(s): v for s, v in eval_alias.items()},
                       eval_seed_split={str(s): list(outer_split(s, R, Fo)) for s in EVAL},
                       selection_splits=sorted({outer_split(s, R, Fo) for s in sel_seeds}),
                       eval_test_rows_seen_as_selection_validation={
                           str(s): round(val_exposure_openml(outer_split(s, R, Fo),
                                                             [outer_split(x, R, Fo) for x in sel_seeds], Fo), 4)
                           for s in EVAL})
        else:
            frac = 0.2
            n_test = holdout_n.get(t, [None])[0]
            k = len(test_seeds)
            row.update(test_frac=frac, n_test=n_test, n_total_approx=round(n_test / frac) if n_test else None,
                       expected_rows_never_in_a_test_split=round((n_test / frac) * (1 - frac) ** k, 2) if n_test else None,
                       eval_seed_same_split_as={str(s): [] for s in EVAL},
                       eval_test_rows_seen_as_selection_validation={
                           str(s): round(val_exposure_holdout(s, sel_seeds), 4) for s in EVAL})
        task_rows.append(row)
    write_csv(out / "tabarena_splits.csv", split_rows)
    # fresh confirmation seeds: unused by any config or tool for any task, and (TabArena) mapping to an untouched split
    openml = [r for r in task_rows if "untouched_splits" in r]
    common_untouched = set.intersection(*(set(map(tuple, r["untouched_splits"])) for r in openml)) if openml else set()
    fresh = []
    for s in range(0, 200):
        if s in used_any:
            continue
        if all(outer_split(s, r["repeats"], r["folds"]) in common_untouched for r in openml):
            fresh.append(s)
    per_split = {}
    for s in fresh:
        per_split.setdefault(outer_split(s, 10, 3), s)
    fresh_one_per_split = sorted(per_split.values())
    # expected share of a fresh seed's test rows that were selection-validation rows, per task (min / max over seeds)
    fresh_exposure = {}
    for r in task_rows:
        sel = r["selection_seeds"]
        if "untouched_splits" in r:
            vals = [val_exposure_openml(outer_split(s, r["repeats"], r["folds"]),
                                        [outer_split(x, r["repeats"], r["folds"]) for x in sel], r["folds"])
                    for s in fresh_one_per_split]
        else:
            vals = [val_exposure_holdout(s, sel) for s in fresh_one_per_split]
        r["fresh_test_rows_seen_as_selection_validation"] = (
            f"{min(vals):.3f}-{max(vals):.3f}" if vals else "")
        fresh_exposure[r["task"]] = (min(vals), max(vals)) if vals else None
    write_csv(out / "fold_accounting.csv", task_rows)
    summary = dict(prereg_seed_roles=prereg["seeds"], openml_dims=sorted(set(dims.values())),
                   skipped_configs=skipped, n_config_rows=len(usage),
                   seeds_used_anywhere=sorted(used_any),
                   common_untouched_tabarena_splits=sorted(common_untouched),
                   fresh_seeds_one_per_untouched_split=fresh_one_per_split,
                   fresh_seed_selection_validation_share=fresh_exposure,
                   eval_seeds_alias={r["task"]: {k: v for k, v in r["eval_seed_same_split_as"].items() if v}
                                     for r in openml if any(r["eval_seed_same_split_as"].values())})
    write_md_folds(out, task_rows, summary, prereg, skipped)
    return summary


def write_md_folds(out, task_rows, summary, prereg, skipped):
    openml = [r for r in task_rows if "untouched_splits" in r]
    legacy = [r for r in task_rows if "untouched_splits" not in r]
    roles = prereg["seeds"]
    md = ["# (1) Fold accounting of the 29 T1 tasks", "",
          f"**{STATUS[0].upper() + STATUS[1:]}.** Generated by tools/t1_validity_checks.py from configs and recorded "
          "summaries only (no runs/, no network). Seed usage: every configs/t1 file with a `development_seeds`, "
          "`evaluation_seeds` or `seeds` list (`base` merged) and every `*SEEDS = (...)` constant of tools/t1_*.py "
          "(assumed to cover all 29 tasks; conservative). Full lists: seed_usage.csv, fold_accounting.csv, "
          "tabarena_splits.csv.", "",
          "## How the outer test split follows from the seed", "",
          "- **13 TabArena tasks** (`tabarena_<OpenML task id>`): the OpenML task's own outer split, "
          "`repeat, fold = (seed // folds) % repeats, seed % folds` (model/t1/data.py `_load_raw`). Recorded "
          f"dimensions (seed audit of 2026-10-18): {', '.join(f'{r} repeats x {f} folds' for r, f in summary['openml_dims'])} "
          "for all 13, i.e. **30 distinct outer splits; seed s and s + 30 select the same split**. The validation rows "
          "are carved from the outer training side with `random_state = seed + 1`; `max_train` subsamples with seed + 3.",
          "- **16 other tasks**: a fresh seeded random holdout per seed (`train_test_split(test_size=0.2, "
          "random_state=seed, stratify=y)` for classification), so every new seed is a new partition, but no row stays "
          "unseen once many seeds have been scored.", "",
          "## Seed roles", "",
          f"Pre-registration (docs/T1_PREREG_20261013.md): development {roles['development']} (reserve "
          f"{roles['development_reserve']}), evaluation {roles['evaluation']}, extra small-task evaluation "
          f"{roles['evaluation_small_tasks'][0]}-{roles['evaluation_small_tasks'][-1]}, retired {roles['retired']}, "
          f"reserved {roles['reserved']} (\"only for a documented second attempt\").", "",
          "Used since (from the configs): development / selection 20, 21 (every grid since 2026-10-09; Oct step-D "
          "tuning 20-25 as run configs that score test); retained-case studies 30-32; October confirmation 40-49 (+ "
          "50-69 on small legacy tasks); masked-core pilots 70-72; the current paper protocol evaluates on 50-52.", "",
          "## TabArena tasks: which outer splits were already scored on test", "",
          "| task | splits scored on test | untouched splits | eval seed 50 / 51 / 52 -> split (same split as seeds) |",
          "|---|---|---|---|"]
    for r in openml:
        alias = "; ".join(f"{s}->{tuple(r['eval_seed_split'][s])} ({', '.join(map(str, r['eval_seed_same_split_as'][s])) or 'none'})"
                          for s in map(str, EVAL))
        md.append(f"| {r['task']} | {r['splits_test_scored']}/{r['outer_splits']} | "
                  f"{', '.join(str(tuple(x)) for x in r['untouched_splits']) or 'none'} | {alias} |")
    md += ["", "## Other tasks: random holdouts", "",
           "| task | seeds scored on test | n_test | expected rows never in any scored test split |", "|---|---|---|---|"]
    for r in legacy:
        md.append(f"| {r['task']} | {r['n_test_seeds']} | {r['n_test']} | {r['expected_rows_never_in_a_test_split']} |")
    md += ["", "## Selection exposure: test rows that were validation rows of a selection seed", "",
           f"Hyper-parameters were selected on the validation rows of the development seeds (grids: 20, 21; plus any "
           f"tool development constant). Validation = val_frac {VAL_FRAC} of all rows = {VAL_FRAC / (1 - TEST_FRAC):.2f} "
           "of the training side, drawn with seed + 1. Expected share of a later seed's test rows that were such "
           "validation rows (independent-draw approximation; exact row counts need the data on r760):", "",
           f"- random holdout: 1 - (1 - {VAL_FRAC})^k for k selection seeds (k = 2: {val_exposure_holdout(-1, [20, 21]):.2f}), "
           "the same for every new seed, evaluation or fresh;",
           "- TabArena (10 x 3): 0 from a selection seed on the same outer split (its validation rows sit on that "
           f"split's training side), {VAL_FRAC / (1 - TEST_FRAC):.2f} from one in the same repeat, "
           f"{VAL_FRAC / (1 - TEST_FRAC) * 2 / 3:.3f} from one in another repeat.", "",
           "| task | selection seeds | eval seed 50 / 51 / 52: share of test rows seen as selection validation | "
           "fresh seeds (min-max) |", "|---|---|---|---|"]
    for r in task_rows:
        ex = r["eval_test_rows_seen_as_selection_validation"]
        md.append(f"| {r['task']} | {', '.join(map(str, r['selection_seeds'])) or 'none'} | "
                  f"{' / '.join(f'{ex[str(s)]:.3f}' for s in EVAL)} | "
                  f"{r.get('fresh_test_rows_seen_as_selection_validation') or 'n/a'} |")
    alias = summary["eval_seeds_alias"]
    fresh = summary["fresh_seeds_one_per_untouched_split"]
    hold = val_exposure_holdout(-1, [20, 21])
    fx = [v for v in summary["fresh_seed_selection_validation_share"].values() if v]
    frange = f"{min(v[0] for v in fx):.0%}-{max(v[1] for v in fx):.0%}" if fx else "n/a"
    md += ["", "## Consequences", "",
           "1. **Seeds 50, 51, 52 select the same outer splits as seeds 20, 21, 22 on every TabArena task** (30 "
           "splits; s and s + 30 coincide). Where a config scored the test stream of seed 20-22 on that task, the "
           "50-52 test fold was already looked at: "
           + ("; ".join(f"{t}: " + ", ".join(f"{s} = {v}" for s, v in a.items()) for t, a in alias.items()) or "none")
           + ". On the 4 legacy TabArena tasks this comes from the October step-D tuning run configs (seeds 20-25; the "
           "prereg declares the H6 use of dev-seed test streams) and the 20/21 schedule searches, all on the masked "
           "core with the neural adapter. That test-scoring is the only direct TabArena exposure.",
           f"2. **Selection exposure is larger on the random-holdout tasks than on TabArena.** On the 16 random-holdout "
           f"tasks the validation rows of development seeds 20 and 21 were drawn from the whole dataset, so about "
           f"{hold:.0%} of the test rows of every later seed (50-52 and any fresh seed) were validation rows the "
           "hyper-parameters were selected on. Those evaluation seeds are 'fresh partitions', not data unseen by "
           "selection. On TabArena the outer split limits this: seed 20's validation rows lie on the training side of "
           "the split seed 50 tests on (and seed 21's of seed 51's), so only the other development seed contributes "
           "(with selection seeds 20 and 21 only: about 0.17 for 50 and 51, 0.375 for 52, which shares repeat 7 with seed 21); see the table above. The "
           "TabArena evaluation folds are therefore the cleaner ones with respect to selection, apart from the "
           "test-scoring listed in 1.",
           f"3. **TabArena splits never scored on test (all 13 tasks)**: "
           f"{', '.join(str(tuple(x)) for x in summary['common_untouched_tabarena_splits']) or 'none'}. "
           + (f"Seeds unused anywhere that map to them (one per split): {fresh}. A confirmation on these seeds can claim "
              f"only **'test fold never scored'**, not 'never used for selection': on every task an expected {frange} of their "
              "test rows were validation rows of the development seeds (table above), and on the 16 random-holdout tasks "
              "most rows have also been in some earlier test split (column 'expected rows never in any scored test "
              "split')." if fresh else
              "No unused seed maps to an untouched split on the TabArena tasks."),
           "4. **A selection-clean confirmation needs fresh tasks**: no new seed on the 29 tasks avoids rows that "
           "were used for selection.",
           "5. **Fresh tasks**: the repository has no registry of unused TabArena tasks (model/t1/data.py loads any "
           "`tabarena_<id>` by id; configs name 14 ids, 363697 QSAR-TID-11 dropped). TabArena-v0.1 has 51 OpenML "
           "tasks; the unused ids must be listed from the OpenML suite on a machine with OpenML access (r760), e.g. "
           "`openml.study.get_suite('tabarena-v0.1').tasks` minus the 14 ids here, then filtered by size (the "
           "3000-row training cap) before any NN-kNN result on them.", ""]
    if skipped["no_datasets"]:
        md += [f"Configs with seeds but no dataset list (not attributed to tasks): {len(skipped['no_datasets'])}: "
               + ", ".join(skipped["no_datasets"][:20]), ""]
    (out / "fold_accounting.md").write_text("\n".join(md) + "\n")


# ============================================================================ (2) tuning budget


def grid_size(grid: dict) -> int:
    return math.prod(len(v) if isinstance(v, list) else 1 for v in grid.values())


BUDGET_SOURCES = [  # (method family, label, config glob, grid family or None for run configs, note)
    ("NN-kNN masked", "grid 2026-10-09 / transfer 2026-10-13", ["configs/t1/grid_search_20261009.yaml",
                                                                "configs/t1/grid_transfer_20261013.yaml"], "nnknn",
     "core grid (top-k mask); 16 tasks + 10 transfer"),
    ("NN-kNN masked", "step-D tuning H1-H6 2026-10-13", ["configs/t1/tuning_h*_20261013.yaml"], None,
     "greedy adapter/schedule tuning of F on development seeds 20-25 (run configs: conditions x seeds; test streams of "
     "20-25 scored, declared H6 use)"),
    ("NN-kNN masked", "review long grid 2026-11-24", ["configs/t1/review_20261124/grid_masked_long*.yaml"], "nnknn",
     "longer budget re-grid"),
    ("NN-kNN all-case", "review all-case grid 2026-11-24", ["configs/t1/review_20261124/grid_allcase*.yaml"], "nnknn",
     "the winner behind nnknn_ac / main-table F core (allcase_grid_selection.json)"),
    ("NN-kNN all-case", "allcase_fix nnknn_ac evaluation", ["configs/t1/allcase_fix_20261206/*.yaml"], "nnknn_ac",
     "fixed winner, refit at 300/40 (the grid selected it with 600/60 refits)"),
    ("NN-kNN all-case", "allcase_fix nnknn_acft tau", ["configs/t1/allcase_fix_20261206/*__acft.yaml"], "nnknn_acft",
     "tau re-selection of the audit-fixed core"),
    ("kNN", "grid 2026-10-09 / transfer 2026-10-13", ["configs/t1/grid_search_20261009.yaml",
                                                      "configs/t1/grid_transfer_20261013.yaml"], "knn", "no epochs"),
    ("MLP", "grid 2026-10-09 / transfer 2026-10-13", ["configs/t1/grid_search_20261009.yaml",
                                                      "configs/t1/grid_transfer_20261013.yaml"], "mlp", ""),
    ("CatBoost", "grid 2026-10-09 / transfer 2026-10-13", ["configs/t1/grid_search_20261009.yaml",
                                                           "configs/t1/grid_transfer_20261013.yaml"], "catboost",
     "iterations from the grid; early_stopping_rounds = patience on validation"),
    ("TabM", "grid 2026-10-09 / transfer 2026-10-13", ["configs/t1/grid_search_20261009.yaml",
                                                       "configs/t1/grid_transfer_20261013.yaml"], "tabm", ""),
    ("RF", "baselines 2026-11-30", ["configs/t1/baselines_20261130/*.yaml"], "rf", "no epochs"),
    ("Linear", "baselines 2026-11-30", ["configs/t1/baselines_20261130/*.yaml"], "linear", "no epochs"),
    ("ModernNCA", "baselines 2026-11-30", ["configs/t1/baselines_20261130/*.yaml"], "modernnca", ""),
    ("TabPFN", "handoff p4 2026-11-26", ["configs/t1/handoff_20261126/p4-baselines-stress/tabpfn/*.yaml"], "tabpfn",
     "pretrained checkpoint, no tuning"),
]


def budget(out: Path) -> list[dict]:
    rows = []
    for method, label, globs, fam, note in BUDGET_SOURCES:
        paths = sorted({p for g in globs for p in REPO.glob(g)})
        if not paths:
            raise Failure(f"budget source {globs} matches no config")
        cfgs = [(p, load_config(p)) for p in paths]
        if fam is None:  # run configs: conditions x seeds
            conds = [len(c.get("conditions") or []) for _, c in cfgs]
            seeds = sorted({s for _, c in cfgs for s in c.get("seeds", [])})
            tasks = sorted({t for _, c in cfgs for t in task_keys(c)})
            rows.append(dict(method=method, source=label, configs=len(paths), tasks=len(tasks),
                             search_space=f"{sum(conds)} conditions over {len(paths)} greedy steps ({conds})",
                             candidates=sum(conds), selection="greedy, development seeds (validation streams)",
                             selection_seeds=seeds, screen_trials_per_task=None, finalists=None,
                             refit_trials_per_task=None, screen_epochs=None, refit_epochs=None, note=note))
            continue
        cfgs = [(p, c) for p, c in cfgs if fam in (c.get("grids") or {})]
        if not cfgs:
            raise Failure(f"{label}: no config with a {fam} grid")
        sizes = sorted({grid_size(c["grids"][fam]) for _, c in cfgs})
        keys = {k: sorted({json.dumps(v) for _, c in cfgs for v in (c["grids"][fam].get(k) or [])}, key=len)
                for k in dict.fromkeys(k for _, c in cfgs for k in c["grids"][fam])}
        c0 = cfgs[0][1]
        fixed = c0.get("selection") == "fixed"
        dev = c0.get("development_seeds") or []
        fin = c0.get("finalists")
        tasks = sorted({t for _, c in cfgs for t in task_keys(c)})
        same = all((c.get("development_seeds"), c.get("screen_epochs"), c.get("refit_epochs"), c.get("finalists"))
                   == (c0.get("development_seeds"), c0.get("screen_epochs"), c0.get("refit_epochs"), c0.get("finalists"))
                   for _, c in cfgs)
        rows.append(dict(method=method, source=label, configs=len(paths), tasks=len(tasks),
                         search_space="; ".join(f"{k} {len(v)}" for k, v in keys.items()),
                         candidates="/".join(map(str, sizes)), selection="fixed (no search)" if fixed else
                         "screen all, refit finalists, best mean validation error",
                         selection_seeds=dev, screen_trials_per_task=None if fixed else max(sizes) * len(dev),
                         finalists=None if fixed else fin, refit_trials_per_task=None if fixed else (fin or 0) * len(dev),
                         screen_epochs=None if fixed else f"{c0.get('screen_epochs')}/{c0.get('screen_patience')}",
                         refit_epochs=f"{c0.get('refit_epochs')}/{c0.get('refit_patience')}",
                         evaluation_seeds=c0.get("evaluation_seeds"), uniform_settings=same, note=note,
                         grid_values={k: v for k, v in keys.items()}))
    rows.append(dict(method="pair-RF adapter", source="tools/t1_insert_clean.py adapter_arm (Heuzi's local pair RF)",
                     configs=0, tasks=29, search_space="min_samples_leaf {5, 20} x mode {res, ren}", candidates=4,
                     selection="validation of the evaluation seed (frozen before test)", selection_seeds=list(EVAL),
                     screen_trials_per_task=None, finalists=None, refit_trials_per_task=None,
                     screen_epochs=None, refit_epochs="64 trees, depth 12, max_features 0.7",
                     note="selected on the inner validation rows of each evaluation seed, not on development seeds"))
    write_csv(out / "tuning_budget.csv", rows)
    md = ["# (2) Tuning budget per method family (from configs)", "",
          f"**{STATUS[0].upper() + STATUS[1:]}.** Generated by tools/t1_validity_checks.py from configs/t1 only. "
          "Candidates = Cartesian grid size; screen trials = candidates x development seeds; refit trials = finalists "
          "x development seeds; epochs as max epochs / early-stopping patience on the validation loss. Every grid "
          "selects on validation streams of the development seeds only; evaluation seeds score test once.", "",
          "| method | source | tasks | search space (values per key) | candidates | selection seeds | screened / task "
          "| refit / task | screen ep/pat | refit ep/pat | note |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['method']} | {r['source']} | {r['tasks']} | {r['search_space']} | {r['candidates']} | "
                  f"{r['selection_seeds']} | {r['screen_trials_per_task'] or ''} | {r['refit_trials_per_task'] or ''} | "
                  f"{r['screen_epochs'] or ''} | {r['refit_epochs'] or ''} | {r['note']} |")
    md += ["", "Reading:", "",
           "- Every main baseline (kNN, MLP, CatBoost, TabM, RF, Linear, ModernNCA) and the NN-kNN cores searched 32 "
           "candidates on development seeds 20/21 with 3 finalists refitted. Budgets are equal in candidates, not in "
           "epochs: the all-case NN-kNN grid of 2026-11-24 screened at 150/30 and refitted at 600/60 epochs, the "
           "baselines at 60/15 and 300/40 (the nnknn_ac units then refit the frozen winner at 300/40).",
           "- NN-kNN F additionally carries the October step-D tuning (greedy conditions on seeds 20-25), which no "
           "baseline had; the masked core had a further long re-grid. TabPFN is not tuned.",
           "- The pair-RF adapter chooses among 4 options on the validation rows of each evaluation seed (no "
           "development-seed selection), which is a per-seed inner selection, as CatBoost's early stopping is.", ""]
    (out / "tuning_budget.md").write_text("\n".join(md) + "\n")
    return rows


# ============================================================================ (3) reconcile


def _read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        raise Failure(f"{path} missing")
    return list(csv.DictReader(open(path)))


def reconcile(out: Path) -> dict:
    from tools import t1_paper_main_table as tpm
    tasks = tpm.load_tasks()
    rows = _read_csv(PAIRRF_ROWS)
    cells_mt = {(r["method"], r["task"]): r for r in _read_csv(MAIN_CELLS)}
    ntest = {t: [int(x) for x in cells_mt[("F", t)]["n_test"].split(";")] for t in tasks}
    cells = {}
    for r in rows:
        t, s, arm = r["task"], int(r["seed"]), r["arm"]
        if t not in tasks or arm != ("core" if t in tpm.REUSE_IS_F else "F") or s not in EVAL:
            continue
        n = ntest[t][EVAL.index(s)]
        cls = r["task_type"] == "classification"
        for m, col in (("pairrf_F", "rf_test_error"), ("F_retrieval", "base_test_error"),
                       ("retrieval_only", "retrieval_only_test_error"), ("F_pre", "F_pre_test_error")):
            e = float(r[col])
            w = round(e * n) if cls else None
            cells.setdefault((m, t), {})[s] = dict(err=(w / n if cls else e), raw=e, wrong=w, n=n)
    # the RO column of pairrf_rows must be the main table's retrieval-only cells
    bad = [(t, s) for t in tasks for s in EVAL
           if abs(float(cells_mt[("retrieval_only", t)][f"err_s{s}"]) - cells[("retrieval_only", t)][s]["err"]) > 1e-9]
    if bad:
        raise Failure(f"pairrf_rows retrieval_only_test_error differs from the main table's retrieval-only cells: {bad[:5]}")
    keys = sorted(tasks)
    a = tpm.compare(cells, tasks, "pairrf_F", "F_retrieval", keys, list(EVAL))
    b = tpm.compare(cells, tasks, "pairrf_F", "retrieval_only", keys, list(EVAL))
    dd = {(r["subset"], r["scope"], r["family"], r["A"], r["B"]): r for r in _read_csv(DEDUP_COMP)}
    rec_a = dd[("all_test", "all", "main_core", "pairrf_F", "F_retrieval")]
    fam_a = [r for k, r in dd.items() if k[:3] == ("all_test", "all", "main_core")]
    ctl = dd.get(("all_test", "all", "control_core", "ac_pairrf", "ac_retrieval"))
    # the main table's family pairrf_ablation (scope all): its three raw p values from main_table.md
    mt = [line.split("|") for line in MAIN_MD.read_text().splitlines() if line.startswith("| all | pairrf_ablation |")]
    fam_b = {x[4].strip(): float(x[9]) for x in mt}
    holm_b = tpm.holm(fam_b)
    p_b_holm = holm_b.get("NN-kNN retrieval-only")
    checks = {
        "dedup GMR reproduced": abs(a["gmr"] - float(rec_a["gmr"])) < 1e-9 and a["wtl"] == rec_a["wtl"],
        "dedup raw p reproduced": abs(a["p"] - float(rec_a["p"])) < 1e-9,
        "main-table GMR reproduced (0.7859)": abs(b["gmr"] - 0.7859) < 5e-5 and b["wtl"] == "17/4/8",
        "main-table raw p reproduced (0.004273)": abs(b["p"] - fam_b.get("NN-kNN retrieval-only", float("nan"))) < 5e-7,
        "main-table Holm reproduced (0.008546)": p_b_holm is not None and abs(p_b_holm - 0.008546) < 5e-7,
    }
    same_cells = sum(1 for t in tasks for s in EVAL
                     if cells[("F_retrieval", t)][s]["err"] == cells[("retrieval_only", t)][s]["err"])
    fpre_eq = sum(1 for t in tasks for s in EVAL
                  if abs(cells[("F_retrieval", t)][s]["raw"] - cells[("F_pre", t)][s]["raw"]) <= 1e-9)
    diff_tasks = []
    for t in keys:
        fr = sum(cells[("F_retrieval", t)][s]["err"] for s in EVAL) / 3
        ro = sum(cells[("retrieval_only", t)][s]["err"] for s in EVAL) / 3
        if abs(fr - ro) > 1e-12:
            ra = next(x for x in a["per_task"] if x["task"] == t)
            rb = next(x for x in b["per_task"] if x["task"] == t)
            diff_tasks.append(dict(task=t, F_retrieval=fr, retrieval_only=ro, log_ratio_vs_F_retrieval=ra["log_ratio"],
                                   log_ratio_vs_retrieval_only=rb["log_ratio"], result_a=ra["result"],
                                   result_b=rb["result"]))
    write_csv(out / "reconcile_per_task.csv", diff_tasks)
    res = dict(checks=checks,
               dedup=dict(B="F_retrieval = p0_all of the pair-RF F_eval context (F's own jointly trained core, the "
                            "retrieval the adapter was applied to)", wtl=a["wtl"], gmr=a["gmr"], p=a["p"],
                          n_nonzero=a["n_nonzero"], p_holm=float(rec_a["p_holm"]), holm_family_size=len(fam_a),
                          holm_family=[f"{r['A']} vs {r['B']}" for r in fam_a]),
               weekly=dict(B="retrieval_only = the separately trained retrieval-only arm "
                             "(handoff_allcaseF_r760 tuned__retrieval_only, pre output)", wtl=b["wtl"], gmr=b["gmr"],
                           p=b["p"], n_nonzero=b["n_nonzero"], p_holm=p_b_holm, holm_family_size=len(fam_b),
                           holm_family=list(fam_b)),
               cells_identical=same_cells, cells_total=len(tasks) * 3, base_equals_F_pre=fpre_eq,
               tasks_differing=len(diff_tasks),
               control_core=None if ctl is None else dict(wtl=ctl["wtl"], gmr=float(ctl["gmr"]), p=float(ctl["p"]),
                                                          p_holm=float(ctl["p_holm"])))
    (out / "reconcile.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    md = ["# (3) Pair-RF vs retrieval only: why two reports differ", "",
          f"**{STATUS[0].upper() + STATUS[1:]}.** Recomputed by tools/t1_validity_checks.py from "
          "results/t1/handoff_pairrf_r760/pairrf_rows.csv (per task and seed, arm F; diabetes arm core) with "
          "tools/t1_paper_main_table.compare (the function both reports used), checked against "
          "results/t1/small_checks_20261207/dedup/comparisons.csv and results/t1/paper_main_table_pairrf/main_table.md.", "",
          "| report | B (\"retrieval only\") | W/T/L | GMR | raw p | Holm family | p Holm |", "|---|---|---|---|---|---|---|",
          f"| dedup.md (small checks B3) | {res['dedup']['B']} | {a['wtl']} | {_f(a['gmr'])} | {_f(a['p'])} | "
          f"{len(fam_a)} comparisons (main_core) | {_f(float(rec_a['p_holm']))} |",
          f"| weekly 2026-12-01 s5 (= main table pairrf_ablation) | {res['weekly']['B']} | {b['wtl']} | {_f(b['gmr'])} | "
          f"{_f(b['p'])} | {len(fam_b)} comparisons (pairrf_ablation) | {_f(p_b_holm)} |", "",
          "Checks: " + ", ".join(f"{k}: {'ok' if v else 'FAILED'}" for k, v in checks.items()) + ".", "",
          "## Cause", "",
          f"- **Not** the classification offset (both 0.5/n), **not** the tie rule (both exact on wrong counts, "
          "regression |d| <= 1e-9) and **not** the units of A (both read the same pair-RF F_eval test errors).",
          f"- **Different B.** dedup's `F_retrieval` is `p0_all`, the all-case retrieval prediction of the core the "
          f"adapter was fitted on (tools/t1_allcase_pair_rf.py arm F: the retrieval of `tuned__F`, jointly trained "
          f"with its neural adapter, rebuilt from its checkpoint; the F unit's own recorded 'pre' error equals it in "
          f"only {fpre_eq}/{len(tasks) * 3} cells, so it is not the F unit's pre metric either). The weekly / "
          f"main-table `retrieval-only` is a different model: the separately trained arm `tuned__retrieval_only`. The two B columns are identical in {same_cells} of "
          f"{len(tasks) * 3} (task, seed) cells and differ on {len(diff_tasks)} tasks' means (reconcile_per_task.csv); "
          "the W/T/L happens to coincide, the log ratios (GMR, Wilcoxon) do not.",
          f"- **Different Holm family.** dedup adjusts within its 7 main_core comparisons (raw p {_f(a['p'])} -> "
          f"{_f(float(rec_a['p_holm']))}); the main table within its 3 pairrf_ablation comparisons (raw p "
          f"{_f(b['p'])} -> {_f(p_b_holm)}).", "",
          "## Which is right for the paper", "",
          "- To claim **what the adapter adds**, the same-core comparison is the clean ablation: identical frozen "
          "retrieval with and without the adapter, so the paired difference is the adapter alone. That is dedup's "
          f"definition: **{a['wtl']}, GMR {_f(a['gmr'], 3)}, raw p {_f(a['p'])}**, with the Holm family to be "
          "declared for the paper's adapter claims (dedup's 7-comparison family is a family of the duplicate check, "
          "not of the paper). **Caveat before quoting 0.811 for F:** dedup's F_retrieval (p0_all rebuilt from the "
          f"checkpoint) equals the F unit's own recorded 'pre' error in only {fpre_eq}/{len(tasks) * 3} cells; that "
          "discrepancy has to be explained first (which prediction p0_all is, versus the recorded pre metric).",
          "- The weekly / main-table row compares the full pipeline with a separately trained retrieval-only model: "
          "it mixes the adapter's effect with the difference between two trained cores, so it should be labelled "
          "'pair-RF pipeline vs the retrieval-only model', not 'adapter gain'. GMR 0.786 overstates the adapter gain "
          "relative to 0.811.",
          "- The current paper model is nnknn_ac + pair-RF; its own same-core number is dedup's control_core row: "
          + (f"**{ctl['wtl']}, GMR {_f(float(ctl['gmr']), 3)}, raw p {_f(float(ctl['p']))}**. dedup's Holm value "
             f"({_f(float(ctl['p_holm']))}) is within its 7-comparison duplicate-check family, which is not a paper "
             "family, so no significance verdict is drawn here: the paper declares its own family, and the ablation "
             "study's adapter-gain rows (ac_rf vs ac_ret) recompute this comparison." if ctl else
             "not found in dedup comparisons.csv."), ""]
    (out / "reconcile.md").write_text("\n".join(md) + "\n")
    if not all(checks.values()):
        raise Failure(f"reconcile: a recorded number does not reproduce: {checks}")
    return res


# ============================================================================ main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--only", choices=["folds", "budget", "reconcile"])
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    done, errors = {}, []
    for name, fn in (("folds", fold_accounting), ("budget", budget), ("reconcile", reconcile)):
        if a.only and a.only != name:
            continue
        try:
            done[name] = fn(out)
        except Failure as exc:
            errors.append(f"{name}: {exc}")
    index = [f"# Validity checks 2026-12-08 ({STATUS})", "",
             f"Generated by tools/t1_validity_checks.py at {time.strftime('%Y-%m-%dT%H:%M:%S%z')} from configs and "
             "recorded summaries only (no runs/, no network, no training).", "",
             "- (1) fold_accounting.md (+ seed_usage.csv, fold_accounting.csv, tabarena_splits.csv)",
             "- (2) tuning_budget.md (+ tuning_budget.csv)",
             "- (3) reconcile.md (+ reconcile.json, reconcile_per_task.csv)", ""]
    if "folds" in done:
        f = done["folds"]
        index += [f"Folds: eval seeds 50/51/52 select the TabArena outer splits of seeds 20/21/22; test-scored before on "
                  f"{f['eval_seeds_alias']}; "
                  f"TabArena splits never scored on test: {f['common_untouched_tabarena_splits']}; unused seeds mapping "
                  f"to them: {f['fresh_seeds_one_per_untouched_split']} (test fold never scored, NOT selection-clean: "
                  "part of their test rows were development-seed validation rows on every task, about 36% on the "
                  "random-holdout tasks; a selection-clean confirmation needs fresh tasks)."]
    if "reconcile" in done:
        r = done["reconcile"]
        index += [f"Reconcile: dedup B = F's own retrieval (GMR {_f(r['dedup']['gmr'], 3)}, Holm over "
                  f"{r['dedup']['holm_family_size']}); weekly B = separately trained retrieval-only arm (GMR "
                  f"{_f(r['weekly']['gmr'], 3)}, Holm over {r['weekly']['holm_family_size']})."]
    if errors:
        index += ["", "## Errors", ""] + [f"- {e}" for e in errors]
    (out / "index.md").write_text("\n".join(index) + "\n")
    for e in errors:
        print(f"ERROR {e}", file=sys.stderr)
    print(f"wrote {out}", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
