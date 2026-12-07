"""Small remaining T1 checks on ALREADY RECORDED units (nothing is trained or fitted; nothing is written under runs/).

Exploratory, our choice, not a PI decision (configs/t1/small_checks_20261207/DECLARATION.md). Inventory items of
/srv/joker/tmp/nnknn-undone1206/inventory.md: C1, B3, D1, G5/G6, B2. One subcommand per item; each writes
``results/t1/small_checks_20261207/<part>/`` (``--out`` overrides the base), prints a completeness table, and exits
non-zero (after writing what it could) when a study, unit or check is missing or fails.

    python tools/t1_small_checks.py maintable      # C1: CB-CDH and pair-RF columns next to the main table, ranks
    python tools/t1_small_checks.py dedup          # B3: duplicate rows, comparisons without duplicated test queries
    python tools/t1_small_checks.py explain        # D1: worked explanation example(s), markdown for the paper
    python tools/t1_small_checks.py retain-ties    # G6(a): retain W/T/L vs random under tie 0.005 and the exact rule
    python tools/t1_small_checks.py kcenter        # G5: k-center direction check, D vs D^T keep sets
    python tools/t1_small_checks.py b2             # B2: October confirmation pooled on the 14 OpenML tasks only
    python tools/t1_small_checks.py report         # dedup summary from its per-(task, seed) lines + index.md
    python tools/t1_small_checks.py jobs --out <jobs.jsonl>   # supervisor job list (one job per subcommand)

Run root: ``--runs`` (default ``$NNKNN_RUNS`` / NN-KNN/runs, ``model.common.tracking.runs_root``). Task names: the
config stem (``classification__iris``) or the bare dataset name when unique (``iris``; ``wine`` is ambiguous); an
unknown or ambiguous name stops the run before anything is read.

Sources (all read only):
* main table: ``results/t1/paper_main_table/units.jsonl`` (the dump of tools/t1_paper_main_table.py, written from
  runs/ on r760); every unit line's cache key (event-file names, sizes, mtimes) is checked against runs/ first, so the
  numbers are those of the units as they are now (a stale or missing unit stops the part);
* case-based CDH: study ``handoff_cbcdh_r760`` (experiment cbcdh_v1, unit ``<arm>_cb``, record ``rows``, state
  ``test_predictions``); pair-RF on the main-table F: ``handoff_pairrf_r760`` (pairrf_v1, ``F_eval``; diabets
  ``core_eval``); control all-case core: ``allcase_fix_20261206_r760`` (family nnknn_ac, evaluation trial units);
  pair-RF on the control core: ``insert_clean_20261207_r760`` (insclean_v1, ``ctx_full``, ``full_l0/l1``,
  ``full_eval``); retain: ``retain_ac_20261207_r760`` and the masked studies of tools/t1_retain_table.py.
* B2 reads the recorded October confirmation report (``results/t1/p6_confirmation_revision/
  confirmation_report_20261020/report.json``): the October rows were never converted into run units here (the run
  root holds a later reproduction ``confirm_repro_r760``), so this part is a recomputation of recorded per-task
  values, not a read of runs/ (declared deviation).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("NNKNN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402

TOOL_VERSION = 1
STATUS = "exploratory, our choice, not a PI decision"
DECLARATION = "configs/t1/small_checks_20261207/DECLARATION.md"
OUT = REPO / "results" / "t1" / "small_checks_20261207"
TASK_DIR = REPO / "configs" / "t1" / "allcase_fix_20261206"
ALLCASEF_DIR = REPO / "configs" / "t1" / "handoff_20261126" / "p1-allcase" / "allcaseF"
MAIN_UNITS = REPO / "results" / "t1" / "paper_main_table" / "units.jsonl"
OCT_REPORT = REPO / "results" / "t1" / "p6_confirmation_revision" / "confirmation_report_20261020" / "report.json"
PREREG = REPO / "configs" / "t1" / "prereg_20261013.json"
SEEDS = (50, 51, 52)
RETAIN_SEEDS = (30, 31, 32)
ZEBRA = ("classification__zebra", "classification__zebra_special")
NO_F = ("regression__diabets",)  # its F is the frozen-core reuse arm (pair-RF and CB-CDH use the core arm there)
CBCDH_STUDY, PAIRRF_STUDY = "handoff_cbcdh_r760", "handoff_pairrf_r760"
AC_STUDY, IC_STUDY, RETAIN_STUDY = "allcase_fix_20261206_r760", "insert_clean_20261207_r760", "retain_ac_20261207_r760"
REG_TIE = 1e-9
RETAIN_TOL = 0.005  # tools/t1_retain_table.py TIE
RETAIN_POLICIES = ("bias_current", "bias_normalized", "energy_compress", "rc_cnn", "kcenter")
NEEDED_MASKED = ("plan_full_r760", "handoff_newpol_r760", "retain_transfer_r760")  # the masked table's studies
EXPLAIN_TASKS = ("classification__digits", "regression__body_fat")  # declared rule: see DECLARATION section D1
DEDUP_METHODS = ("F_retrieval", "pairrf_F", "cbcdh", "ac_retrieval", "ac_pairrf", "knn", "rf", "catboost")
DEDUP_LABEL = {"F_retrieval": "all-case F retrieval (main-table core)", "pairrf_F": "+ pair-RF (main-table core)",
               "cbcdh": "+ case-based CDH (main-table core)", "ac_retrieval": "all-case retrieval (control core nnknn_ac)",
               "ac_pairrf": "+ pair-RF (control core nnknn_ac)", "knn": "kNN", "rf": "RF", "catboost": "CatBoost"}
# (family, A, B): A vs B on the full test set and on the test queries without an exact duplicate in the training cases
DEDUP_PAIRS = ([("main_core", "pairrf_F", b) for b in ("F_retrieval", "knn", "rf", "catboost")]
               + [("main_core", "F_retrieval", b) for b in ("knn", "rf", "catboost")]
               + [("control_core", "ac_pairrf", b) for b in ("ac_retrieval", "knn", "rf", "catboost")]
               + [("control_core", "ac_retrieval", b) for b in ("knn", "rf", "catboost")]
               + [("cbcdh", "cbcdh", b) for b in ("pairrf_F", "F_retrieval")])


class Missing(Exception):
    """A study, unit or record the part needs is not in the run root."""


# ============================================================================ tasks


def task_registry() -> list[str]:
    """The 29 tasks (configs/t1/allcase_fix_20261206/<task_type>__<name>.yaml, the __acft grids left out)."""
    found = sorted(p.stem for p in TASK_DIR.glob("*.yaml") if not p.stem.endswith("__acft"))
    if len(found) != 29:
        raise ValueError(f"expected 29 task configs under {TASK_DIR}, found {len(found)}")
    return found


def resolve_task(arg: str, registry=None) -> str:
    registry = task_registry() if registry is None else registry
    if any(w in arg.lower() for w in ("sel_fresh", "held_out")):
        raise SystemExit(f"refused task name {arg!r}")
    if arg in registry:
        return arg
    hits = [t for t in registry if t.split("__", 1)[1] == arg]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise SystemExit(f"task {arg!r} is ambiguous ({', '.join(hits)}): give the prefixed form")
    raise SystemExit(f"unknown task {arg!r}: it matches none of the {len(registry)} tasks ({', '.join(registry)})")


def resolve_tasks(args) -> list[str]:
    reg = task_registry()
    out = list(dict.fromkeys(resolve_task(a, reg) for a in args))
    if not out:
        raise SystemExit("no task given")
    return out


def task_type_of(task: str) -> str:
    return task.split("__", 1)[0]


def dataset_dir(task: str) -> str:
    """Unit folder of a task in the handoff studies (tools/t1_run.Runner.dataset_key on the one-dataset allcaseF
    config: the bare name, or ``<task_type>__<name>`` when the entry says ``qualified: true``)."""
    import yaml
    cfg = yaml.safe_load((ALLCASEF_DIR / f"{task}.yaml").read_text())
    (ds,) = cfg["datasets"]
    if f"{ds['task_type']}__{ds['name']}" != task:
        raise ValueError(f"{task}: the allcaseF config names {ds}")
    return f"{ds['task_type']}__{ds['name']}" if ds.get("qualified") else ds["name"]


def cbcdh_arm(task: str) -> str:
    return "core" if task in NO_F else "F"


# ============================================================================ small helpers


def runs_root(root=None) -> Path:
    from model.common.tracking import runs_root as rr
    return rr(root)


def try_unit(key, root=None, arrays=False):
    from model.common import tracking
    try:
        return tracking.load_unit(key, config=None, root=root, arrays=arrays)
    except (FileNotFoundError, tracking.TrackingError):
        return None


def need_unit(key, root=None, arrays=False):
    unit = try_unit(key, root, arrays)
    if unit is None:
        raise Missing(f"unit {key.run_id} is missing or not complete under {runs_root(root)}")
    return unit


def write_csv(path: Path, rows: list[dict], fields=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def fmt(x, d=4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    return format(x, f".{d}f") if isinstance(x, float) else str(x)


def git_head() -> str:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def completeness(out: Path, rows: list[dict], allow_missing: bool = False) -> int:
    """Write and print the completeness table; the exit code is 2 when an item is not ok (unless allowed)."""
    write_csv(out / "completeness.csv", rows, ["part", "item", "status", "detail"])
    bad = [r for r in rows if r["status"] != "ok"]
    counts = defaultdict(int)
    for r in rows:
        counts[(r["part"], r["status"])] += 1
    print("completeness:", file=sys.stderr)
    for (part, status), n in sorted(counts.items()):
        print(f"  {part:24s} {status:28s} {n}", file=sys.stderr)
    for r in bad[:40]:
        print(f"  NOT OK {r['part']} {r['item']}: {r['status']} {r.get('detail', '')}", file=sys.stderr)
    if bad and not allow_missing:
        print(f"{len(bad)} item(s) not ok: see {out / 'completeness.csv'}", file=sys.stderr)
        return 2
    return 0


def header(title: str, extra: str = "") -> list[str]:
    return [f"# {title}", "", f"**{STATUS.capitalize()}.** Generated by tools/t1_small_checks.py (tool version "
            f"{TOOL_VERSION}, git {git_head()[:12]}) at {time.strftime('%Y-%m-%dT%H:%M:%S%z')}. Definitions: "
            f"{DECLARATION}." + (f" {extra}" if extra else ""), ""]


def cell(err, raw, wrong, n) -> dict:
    return {"err": float(err), "raw": float(raw), "wrong": None if wrong is None else int(wrong), "n": int(n)}


# ============================================================================ C1: main table with CB-CDH


def verify_dump(lines: list[dict], t1: Path) -> list[dict]:
    """Every unit line of a tools/t1_paper_main_table.py dump against runs/: problems (missing / stale)."""
    from tools import t1_paper_main_table as tpm
    bad = []
    for x in lines:
        if x.get("kind") in ("selection", "meta") or not x.get("cache_key"):
            continue
        path = t1 / x["rel"]
        if not path.is_dir():
            bad.append({"rel": x["rel"], "status": "missing_in_runs"})
        elif tpm.cache_key(path, x["rel"]) != x["cache_key"]:
            bad.append({"rel": x["rel"], "status": "stale_dump_line"})
    return bad


def pairrf_f_lines(lines: list[dict], seeds) -> dict:
    """(task, seed) -> the pair-RF line that stands for 'NN-kNN + pair-RF (F retrieval)' (diabets: core_eval)."""
    out = {}
    for x in lines:
        if x.get("kind") != "pairrf" or x.get("status") != "complete" or x.get("role", "test") != "test":
            continue
        if x["method"] == "pairrf_F" or (x["method"] == "pairrf_core" and x.get("task") in NO_F):
            if int(x["seed"]) in seeds:
                out[(x["task"], int(x["seed"]))] = x
    return out


def cbcdh_cells(study: str, tasks, seeds, pairrf_lines: dict, root=None):
    """CB-CDH (calibrated, K=10 recorded anchors, F retrieval; diabets: core) cells in the main table's format, and
    the completeness rows. Checks: same task/seed/arm, the pair-RF unit's split digest, core hash, n_test and
    retrieval error (the CB-CDH first tier is the pair-RF context of the same retrieval)."""
    from model.t1 import records
    cells, comp = defaultdict(dict), []
    for task in tasks:
        arm, ddir = cbcdh_arm(task), dataset_dir(task)
        for s in seeds:
            key = records.key(study, "cbcdh_v1", ddir, f"{arm}_cb", f"s{s}")
            item = f"{task} s{s} {arm}_cb"
            unit = try_unit(key, root)
            if unit is None:
                comp.append({"part": "maintable", "item": item, "status": "missing_unit", "detail": key.run_id})
                continue
            rows = records.record(unit, "rows")
            cal = next(r for r in rows if r["method"] == "cbcdh_cal")
            ret = next(r for r in rows if r["method"] == "retrieval")
            if (cal["task"], int(cal["seed"]), cal["arm"]) != (task, s, arm):
                raise ValueError(f"{key.run_id} records {cal['task']} s{cal['seed']} arm {cal['arm']}")
            p = pairrf_lines.get((task, s))
            if p is None:
                comp.append({"part": "maintable", "item": item, "status": "no_pairrf_line",
                             "detail": "no pair-RF F line in the dump"})
                continue
            problems = []
            if cal["split_indices_sha256"] != p.get("split_sha256_pairrf"):
                problems.append("split digest differs from the pair-RF unit")
            if cal["core_hash"] != p["fields"].get("core_hash"):
                problems.append("core hash differs from the pair-RF unit")
            if int(cal["n"]) != int(p["n_test"]):
                problems.append(f"n_test {cal['n']} != {p['n_test']}")
            pr = p["fields"].get("test_retrieval_error")
            if pr is None or abs(float(ret["test_error"]) - float(pr)) > 1e-12:
                problems.append(f"retrieval error {ret['test_error']} != pair-RF's {pr}")
            if problems:
                comp.append({"part": "maintable", "item": item, "status": "check_failed", "detail": "; ".join(problems)})
                continue
            n = int(cal["n"])
            if task_type_of(task) == "classification":
                cells["cbcdh", task][s] = cell(int(cal["wrong"]) / n, cal["test_error"], cal["wrong"], n)
            else:
                cells["cbcdh", task][s] = cell(cal["test_error"], cal["test_error"], None, n)
            cells["cbcdh", task][s].update(split=None, rel=key.run_id, cid=None, study=study)
            comp.append({"part": "maintable", "item": item, "status": "ok", "detail": ""})
    return cells, comp


def task_scopes(tasks: dict) -> dict[str, list[str]]:
    from tools import t1_paper_main_table as tpm
    sc = tpm.scopes(tasks)
    out = {}
    for name, tl in sc.items():
        out[name] = tl
        if name in ("all", "classification", "tabpfn24"):
            out[f"{name}_no_zebra"] = [t for t in tl if t not in ZEBRA]
    return out


def cmd_maintable(a) -> int:
    from tools import t1_paper_main_table as tpm
    out = Path(a.out) / "maintable"
    out.mkdir(parents=True, exist_ok=True)
    root = runs_root(a.runs)
    t1 = root / "t1"
    if not t1.is_dir():
        raise SystemExit(f"{t1} does not exist")
    units = Path(a.units)
    if not units.is_file():
        raise SystemExit(f"{units} is missing: run tools/t1_paper_main_table.py dump --include-masked --include-ro "
                         "--include-pairrf on the host whose run root holds the units")
    lines = tpm.load_lines(units)
    meta = next((x for x in lines if x.get("kind") == "meta"), {})
    comp = []
    if meta.get("run_root") and Path(meta["run_root"]).resolve() != root.resolve():
        comp.append({"part": "maintable", "item": "dump run root", "status": "other_run_root",
                     "detail": f"dump from {meta['run_root']}, runs here {root}"})
    for b in verify_dump(lines, t1):
        comp.append({"part": "maintable", "item": b["rel"], "status": b["status"],
                     "detail": "rerun tools/t1_paper_main_table.py dump (cached lines are reused)"})
    n_checked = sum(1 for x in lines if x.get("cache_key") and x.get("kind") not in ("selection", "meta"))
    comp.append({"part": "maintable", "item": f"dump lines checked against runs/: {n_checked}", "status": "ok",
                 "detail": ""})
    seeds = tuple(int(s) for s in a.seeds)
    tasks = tpm.load_tasks()
    if any(r["status"] != "ok" for r in comp):  # stale numbers: stop before any table is written
        return completeness(out, comp, a.allow_missing) or 2
    cells, not_complete, outside, no_split = tpm.build(lines, tasks, seeds)  # raises on split disagreement
    cb, cb_comp = cbcdh_cells(a.cbcdh_study, sorted(tasks), seeds, pairrf_f_lines(lines, seeds), a.runs)
    comp += cb_comp
    cells.update(cb)
    tpm.LABEL.setdefault("cbcdh", "NN-kNN + case-based CDH (F retrieval)")
    added = ["pairrf_F", "cbcdh"]
    main = list(tpm.MAIN)
    r29 = [m for m in main if m != "tabpfn"]
    sc = task_scopes(tasks)
    rank_sets = {}
    for suffix, key in (("", "all"), ("_no_zebra", "all_no_zebra")):
        t24 = sc["tabpfn24" if not suffix else "tabpfn24_no_zebra"]
        rank_sets.update({
            f"R29{suffix}": (r29, sc[key]),
            f"R29+2{suffix}": (r29 + added, sc[key]),
            f"R29_core+2{suffix}": ([m for m in r29 if m != "modernnca"] + added, sc[key]),
            f"R24+2{suffix}": (main + added, t24),
            f"R29_F=pairrf{suffix}": (["pairrf_F" if m == "F" else m for m in r29], sc[key]),
            f"R29_F=cbcdh{suffix}": (["cbcdh" if m == "F" else m for m in r29], sc[key]),
        })
    rk = tpm.ranks(cells, tasks, rank_sets, seeds)
    write_csv(out / "ranks.csv", rk)
    pw = []
    for scope, tl in sc.items():
        allowed = [m for m in main if scope.startswith("tabpfn24") or m != "tabpfn"]
        for fam, a_m, others in (("cbcdh", "cbcdh", allowed + ["pairrf_F"]), ("pairrf_F", "pairrf_F", allowed + ["cbcdh"])):
            fam_rows = [tpm.compare(cells, tasks, a_m, b, tl, seeds) for b in others]
            adj = tpm.holm({i: r["p"] for i, r in enumerate(fam_rows) if math.isfinite(r["p"])})
            for i, r in enumerate(fam_rows):
                pw.append({"scope": scope, "family": fam, **{k: v for k, v in r.items() if k != "per_task"},
                           "p_holm": adj.get(i, float("nan")), "holm_family_size": len(adj)})
    write_csv(out / "pairwise.csv", pw, ["scope", "family", "A", "B", "tasks_paired", "tasks_in_scope", "wins", "ties",
                                         "losses", "wtl", "wtl_p1compat", "gmr", "n_nonfinite", "n_nonzero", "p",
                                         "p_holm", "holm_family_size"])
    cell_rows = []
    for t in sorted(tasks):
        row = {"task": t, "group": tasks[t]["group"], "task_type": tasks[t]["task_type"]}
        for m in main + added:
            c = cells.get((m, t), {})
            errs = [c[s]["err"] for s in seeds if s in c]
            row[m] = float(np.mean(errs)) if len(errs) == len(seeds) else (f"n={len(errs)}" if errs else "")
        cell_rows.append(row)
    write_csv(out / "cells.csv", cell_rows)
    # split / seed check summary: every (task, seed) of F, pair-RF and CB-CDH holds the same n_test (tpm.build raised
    # otherwise for the main methods and pair-RF; CB-CDH checked against the pair-RF unit above)
    check = []
    for t in sorted(tasks):
        for s in seeds:
            ns = {m: cells[m, t][s]["n"] for m in main + added if (m, t) in cells and s in cells[m, t]}
            check.append({"task": t, "seed": s, "methods": len(ns), "n_test": ";".join(sorted({str(v) for v in ns.values()})),
                          "same_n": len(set(ns.values())) == 1})
    write_csv(out / "split_seed_check.csv", check)
    md = header("T1 main table with the case-based CDH and pair-RF columns (C1)",
                f"Main-table units: `{units}` (dump of {meta.get('written', '?')}, every unit line checked against "
                f"`{t1}`); CB-CDH: study {a.cbcdh_study}.")
    md += ["Columns added next to the recorded main methods: **NN-kNN + pair-RF (F retrieval)** (handoff_pairrf_r760, "
           "already in the main-table dump) and **NN-kNN + case-based CDH (F retrieval)** (handoff_cbcdh_r760, "
           "calibrated policy, K=10 recorded anchors). Diabetes: both use the core arm (its F is the frozen-core reuse "
           "arm). Error: classification 1 - accuracy from integer wrong counts, regression RMSE of the standardised "
           "target; ties classification exact on summed wrong counts, regression |d| <= 1e-9; GMR, Wilcoxon and Holm as "
           "tools/t1_paper_main_table.py (Holm within each scope x family).", "",
           f"Seeds {', '.join(map(str, seeds))}. (task, seed) with one n_test over all methods: "
           f"{sum(r['same_n'] for r in check)}/{len(check)}; units without a split digest in the dump (split not "
           f"checked): {len(no_split)}; dump units not complete: {len(not_complete)}.", "",
           "## Mean rank (1 = best; ties averaged; tasks where every method of the set is complete)", "",
           "| rank set | tasks | " + " | ".join(tpm.LABEL[m] for m in main + added) + " | Friedman p |",
           "|---|---|" + "---|" * (len(main) + len(added)) + "---|"]
    for name in rank_sets:
        rr = {r["method"]: r for r in rk if r["rank_set"] == name}
        any_r = next(iter(rr.values()))
        md.append(f"| {name} | {any_r['tasks_used']}/{any_r['tasks_in_scope']} | "
                  + " | ".join(fmt(rr[m]["mean_rank"], 2) if m in rr else "" for m in main + added)
                  + f" | {fmt(any_r['friedman_p'], 4)} |")
    md += ["", "## W/T/L, GMR, Wilcoxon (Holm within scope x family)", "",
           "| scope | family | A | B | tasks | W/T/L | GMR | p | p Holm |", "|---|---|---|---|---|---|---|---|---|"]
    for r in pw:
        if r["scope"] in ("all", "all_no_zebra", "classification", "regression", "tabpfn24"):
            md.append(f"| {r['scope']} | {r['family']} | {tpm.LABEL[r['A']]} | {tpm.LABEL[r['B']]} | "
                      f"{r['tasks_paired']}/{r['tasks_in_scope']} | {r['wtl']} | {fmt(r['gmr'])} | {fmt(r['p'])} | "
                      f"{fmt(r['p_holm'])} |")
    md += ["", "## Per task (3-seed mean error)", "", "| task | NN-kNN (F) | + pair-RF | + CB-CDH | best other main method |",
           "|---|---|---|---|---|"]
    for r in cell_rows:
        others = {m: r[m] for m in main if m != "F" and isinstance(r[m], float)}
        best = min(others, key=others.get) if others else None
        md.append(f"| {r['task']} | {fmt(r['F'])} | {fmt(r['pairrf_F'])} | {fmt(r['cbcdh'])} | "
                  + (f"{tpm.LABEL[best]} {fmt(others[best])}" if best else "-") + " |")
    md += ["", "Other scopes (legacy, transfer, *_no_zebra) are in pairwise.csv; per-task cells in cells.csv."]
    (out / "maintable.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(dict(status=STATUS, tool_version=TOOL_VERSION, git_head=git_head(),
        units=str(units), dump_meta=meta, seeds=list(seeds), ranks=rk, pairwise=pw, cells=cell_rows,
        units_without_split_digest=len(no_split)), indent=1, default=str))
    print(f"wrote {out}/maintable.md", file=sys.stderr)
    return completeness(out, comp, a.allow_missing)


# ============================================================================ B3: duplicate rows


def _row_keys(X) -> list[bytes]:
    X = np.ascontiguousarray(np.asarray(X, dtype=np.float32) + np.float32(0.0))  # -0.0 -> 0.0
    return [r.tobytes() for r in X]


def dup_stats(X_train, y_train, X_test, y_test, X_val=None) -> tuple[dict, np.ndarray]:
    """Exact duplicate feature rows (after the task's preprocessing): counts and the test mask 'has an exact
    duplicate among the training cases'. Labels/targets are compared exactly (float32)."""
    tr, te = _row_keys(X_train), _row_keys(X_test)
    ytr, yte = np.asarray(y_train).reshape(len(tr), -1), np.asarray(y_test).reshape(len(te), -1)
    groups = defaultdict(list)
    for i, k in enumerate(tr):
        groups[k].append(i)
    dup_groups = [g for g in groups.values() if len(g) > 1]
    conflict_groups = sum(1 for g in dup_groups if len({ytr[i].tobytes() for i in g}) > 1)
    mask = np.array([k in groups for k in te], dtype=bool)
    test_conflict = sum(1 for j, k in enumerate(te) if k in groups
                        and any(ytr[i].tobytes() != yte[j].tobytes() for i in groups[k]))
    te_counts = defaultdict(int)
    for k in te:
        te_counts[k] += 1
    out = {"n_train": len(tr), "n_test": len(te),
           "train_rows_in_dup_groups": sum(len(g) for g in dup_groups), "train_dup_groups": len(dup_groups),
           "train_extra_copies": sum(len(g) - 1 for g in dup_groups), "train_dup_groups_label_conflict": conflict_groups,
           "test_rows_dup_in_train": int(mask.sum()), "test_rows_dup_in_train_share": float(mask.mean()) if len(te) else 0.0,
           "test_rows_dup_in_train_label_conflict": test_conflict,
           "test_rows_dup_within_test": sum(v for v in te_counts.values() if v > 1)}
    if X_val is not None:
        out["val_rows_dup_in_train"] = int(sum(k in groups for k in _row_keys(X_val)))
    return out, mask


def per_query(pred, target, kind) -> np.ndarray:
    """Per-query loss: classification 1 if the argmax (or label) is wrong, regression the squared error."""
    pred, target = np.asarray(pred), np.asarray(target)
    if kind == "classification":
        p = pred.argmax(1) if pred.ndim == 2 else pred.reshape(-1).astype(np.int64)
        y = target.argmax(1) if target.ndim == 2 and target.shape[1] > 1 else target.reshape(-1).astype(np.int64)
        return (p != y).astype(np.int64)
    return (pred.reshape(-1).astype(np.float64) - target.reshape(-1).astype(np.float64)) ** 2


def summarise_losses(loss, mask_keep, kind) -> dict:
    keep = np.asarray(mask_keep, dtype=bool)
    out = {"n": int(len(loss)), "n_nodup": int(keep.sum())}
    if kind == "classification":
        out.update(wrong=int(loss.sum()), wrong_nodup=int(loss[keep].sum()), err=float(loss.mean()),
                   err_nodup=float(loss[keep].mean()) if keep.any() else None)
    else:
        out.update(err=float(np.sqrt(loss.mean())), err_nodup=float(np.sqrt(loss[keep].mean())) if keep.any() else None)
    return out


def reproduces(loss, recorded_err, kind) -> tuple[bool, str]:
    n = len(loss)
    if kind == "classification":
        w = recorded_err * n
        ok = abs(w - round(w)) < 1e-3 and int(round(w)) == int(loss.sum())
        return ok, f"wrong {int(loss.sum())} vs recorded {w:.4f}"
    rmse = float(np.sqrt(loss.mean()))
    return abs(rmse - recorded_err) <= 1e-5 * max(1.0, abs(recorded_err)), f"rmse {rmse:.8g} vs recorded {recorded_err:.8g}"


def _targets_equal(a, b, kind) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if kind == "classification":
        a = a.argmax(1) if a.ndim == 2 and a.shape[1] > 1 else a.reshape(-1)
        b = b.argmax(1) if b.ndim == 2 and b.shape[1] > 1 else b.reshape(-1)
        return a.shape == b.shape and bool(np.array_equal(a.astype(np.int64), b.astype(np.int64)))
    return a.size == b.size and bool(np.allclose(a.reshape(-1), b.reshape(-1), rtol=0, atol=1e-6))


def load_task_data(task: str, seed: int):
    """The task's splits as studies allcase_fix / insert_clean / handoff (make_splits with the allcase_fix config)."""
    from tools import t1_insert_clean as itc
    return itc.load_data(task, int(seed))


def method_predictions(task, seed, data, root=None, studies=None) -> dict:
    """{method: {pred, target, recorded_err, unit} | {missing: reason}} of the per-query test predictions recorded
    for (task, seed); every split digest is checked against ``data``."""
    from model.t1 import records
    from model.common import tracking
    from tools import t1_paper_main_table as tpm
    from tools import t1_grid_search as gs
    from tools import t1_insert_clean as itc
    from tools.t1_allcase_pair_rf import split_sha256
    st = dict(cbcdh=CBCDH_STUDY, pairrf=PAIRRF_STUDY, ac=AC_STUDY, ic=IC_STUDY, **(studies or {}))
    kind = task_type_of(task)
    idx = data.meta["split_indices"]
    sha_pairrf, sha_grid = split_sha256(idx), gs.split_digest(idx)
    y = data.y_test.numpy()
    out = {}
    ddir = dataset_dir(task)

    def fail(name, why):
        out[name] = {"missing": why}

    # main-table core: pair-RF F_eval (diabets core_eval) holds p0_all (F retrieval) and the pair-RF final
    unit_name = "core_eval" if task in NO_F else "F_eval"
    key = records.key(st["pairrf"], "pairrf_v1", ddir, unit_name, f"s{seed}")
    unit = try_unit(key, root)
    if unit is None:
        fail("pairrf_F", f"missing {key.run_id}")
        fail("F_retrieval", f"missing {key.run_id}")
    else:
        row = records.record(unit, "row")
        pr = unit.load_state("test_predictions")
        tgt = pr["target"].numpy()
        if row["split_indices_sha256"] != sha_pairrf or not _targets_equal(tgt, y, kind):
            fail("pairrf_F", "split or test targets differ from the rebuilt split")
            fail("F_retrieval", "split or test targets differ from the rebuilt split")
        else:
            out["pairrf_F"] = dict(pred=pr["final"].numpy(), target=y, recorded_err=float(row["test_error"]),
                                   unit=key.run_id)
            out["F_retrieval"] = dict(pred=pr["p0_all"].numpy(), target=y, recorded_err=float(row["test_retrieval_error"]),
                                      unit=key.run_id)
    # case-based CDH (calibrated) on the same retrieval
    key = records.key(st["cbcdh"], "cbcdh_v1", ddir, f"{cbcdh_arm(task)}_cb", f"s{seed}")
    unit = try_unit(key, root)
    if unit is None:
        fail("cbcdh", f"missing {key.run_id}")
    else:
        cal = next(r for r in records.record(unit, "rows") if r["method"] == "cbcdh_cal")
        pr = unit.load_state("test_predictions")
        if cal["split_indices_sha256"] != sha_pairrf or not _targets_equal(pr["target"].numpy(), y, kind):
            fail("cbcdh", "split or test targets differ from the rebuilt split")
        else:
            out["cbcdh"] = dict(pred=pr["cal"].numpy(), target=y, recorded_err=float(cal["test_error"]), unit=key.run_id)
    # control core nnknn_ac: evaluation trial arrays; its pair-RF: insert_clean full_eval
    try:
        cid = itc.task_config(task)["candidate_id"]
        path = records.trial_unit(st["ac"], task, "nnknn_ac", "evaluation", cid, int(seed), root)
        d = tracking.load_run(path, arrays=True)
        trial = records.unordered(d.record("trial"))
        sha = (trial.get("dataset") or {}).get("split_indices_sha256")
        tgt = d.array("test_target")
        if sha != sha_grid or not _targets_equal(tgt, y, kind):
            fail("ac_retrieval", "split or test targets differ from the rebuilt split")
        else:
            tm = trial["test_metrics"]
            rec = 1.0 - float(tm["accuracy"]) if kind == "classification" else float(tm["rmse_standardized"])
            out["ac_retrieval"] = dict(pred=d.array("test_prediction"), target=y, recorded_err=rec, unit=str(path))
    except (FileNotFoundError, tracking.TrackingError, KeyError) as exc:
        fail("ac_retrieval", f"{type(exc).__name__}: {exc}")
    key = itc.ukey(st["ic"], task, "full_eval", seed)
    unit = try_unit(key, root)
    if unit is None:
        fail("ac_pairrf", f"missing {key.run_id}")
    else:
        row = next(r for r in records.record(unit, "rows") if r["case_base"] == "full")
        pred = unit.load_state("test_predictions")["full"]
        pred = pred.numpy() if hasattr(pred, "numpy") else np.asarray(pred)
        out["ac_pairrf"] = dict(pred=pred, target=y, recorded_err=float(row["test_error"]), unit=key.run_id)
    # baselines: the main table's evaluation trial units
    t1 = runs_root(root) / "t1"
    for fam in ("knn", "rf", "catboost"):
        jobs = tpm.enumerate_units(t1, [fam], {task}, (int(seed),))
        if len(jobs) != 1:
            fail(fam, f"{len(jobs)} evaluation units found")
            continue
        try:
            d = tracking.load_run(jobs[0]["path"], arrays=True)
        except tracking.TrackingError as exc:
            fail(fam, str(exc))
            continue
        trial = records.unordered(d.record("trial"))
        ds = dict(trial.get("dataset") or {})
        sha = ds.get("split_indices_sha256") or (gs.split_digest(ds["split_indices"]) if "split_indices" in ds else None)
        try:
            pred, tgt = d.array("test_prediction"), d.array("test_target")
        except KeyError:
            fail(fam, "no test_prediction array (per-query predictions not recorded)")
            continue
        if sha != sha_grid or not _targets_equal(tgt, y, kind):
            fail(fam, "split or test targets differ from the rebuilt split")
            continue
        tm = trial["test_metrics"]
        rec = 1.0 - float(tm["accuracy"]) if kind == "classification" else float(tm["rmse_standardized"])
        out[fam] = dict(pred=pred, target=y, recorded_err=rec, unit=jobs[0]["rel"])
    return out


def dedup_line(task, seed, data, preds: dict) -> dict:
    kind = task_type_of(task)
    stats_, mask = dup_stats(data.X_train.numpy(), data.y_train.numpy(), data.X_test.numpy(), data.y_test.numpy(),
                             data.X_val.numpy())
    keep = ~mask
    methods = {}
    for name in DEDUP_METHODS:
        p = preds.get(name)
        if p is None or "missing" in p:
            methods[name] = {"status": "missing", "detail": (p or {}).get("missing", "not loaded")}
            continue
        loss = per_query(p["pred"], p["target"], kind)
        if len(loss) != len(keep):
            methods[name] = {"status": "check_failed", "detail": f"{len(loss)} predictions for {len(keep)} test rows"}
            continue
        ok, why = reproduces(loss, p["recorded_err"], kind)
        if not ok:
            methods[name] = {"status": "check_failed", "detail": f"per-query record does not reproduce: {why}"}
            continue
        methods[name] = {"status": "ok", "unit": p["unit"], **summarise_losses(loss, keep, kind)}
    return {"tool_version": TOOL_VERSION, "task": task, "task_type": kind, "seed": int(seed), "dup": stats_,
            "methods": methods}


def dedup_path(out: Path, task: str, seed: int) -> Path:
    return out / "dedup" / "units" / f"{task}__s{seed}.json"


def cmd_dedup(a) -> int:
    out = Path(a.out)
    tasks, seeds = resolve_tasks(a.tasks), [int(s) for s in a.seeds]
    if not (runs_root(a.runs) / "t1").is_dir():
        raise SystemExit(f"{runs_root(a.runs) / 't1'} does not exist")
    for task in tasks:
        for seed in seeds:
            path = dedup_path(out, task, seed)
            if path.is_file() and not a.force:
                old = json.loads(path.read_text())
                if old.get("tool_version") == TOOL_VERSION and all(m["status"] == "ok" for m in old["methods"].values()):
                    print(f"[done] {task} s{seed}", file=sys.stderr)
                    continue
            t0 = time.perf_counter()
            data = load_task_data(task, seed)
            line = dedup_line(task, seed, data, method_predictions(task, seed, data, a.runs))
            line["seconds"] = time.perf_counter() - t0
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(line, indent=1))
            tmp.replace(path)
            bad = [k for k, v in line["methods"].items() if v["status"] != "ok"]
            print(f"[dedup] {task} s{seed}: test dup {line['dup']['test_rows_dup_in_train']}/{line['dup']['n_test']}, "
                  f"train dup rows {line['dup']['train_rows_in_dup_groups']}; not ok: {bad} "
                  f"({line['seconds']:.1f}s)", file=sys.stderr, flush=True)
    return dedup_report(out, tasks, seeds, a.allow_missing)


def dedup_cells(lines: list[dict]):
    """(cells_all, cells_nodup, tasks dict) in tools/t1_paper_main_table's cell format."""
    all_, nodup, tasks = defaultdict(dict), defaultdict(dict), {}
    for x in lines:
        t, s, kind = x["task"], int(x["seed"]), x["task_type"]
        tasks[t] = {"task_type": kind}
        for m, v in x["methods"].items():
            if v["status"] != "ok":
                continue
            if kind == "classification":
                all_[m, t][s] = cell(v["wrong"] / v["n"], v["err"], v["wrong"], v["n"])
                if v["n_nodup"]:
                    nodup[m, t][s] = cell(v["wrong_nodup"] / v["n_nodup"], v["err_nodup"], v["wrong_nodup"], v["n_nodup"])
            else:
                all_[m, t][s] = cell(v["err"], v["err"], None, v["n"])
                if v["n_nodup"]:
                    nodup[m, t][s] = cell(v["err_nodup"], v["err_nodup"], None, v["n_nodup"])
    return all_, nodup, tasks


def dedup_compare(cells_all, cells_nodup, tasks, seeds) -> list[dict]:
    from tools import t1_paper_main_table as tpm
    keys = sorted(tasks)
    scopes = {"all": keys, "classification": [t for t in keys if tasks[t]["task_type"] == "classification"],
              "regression": [t for t in keys if tasks[t]["task_type"] == "regression"]}
    rows = []
    for subset, cells in (("all_test", cells_all), ("no_dup_test", cells_nodup)):
        for scope, tl in scopes.items():
            for fam in dict.fromkeys(f for f, _, _ in DEDUP_PAIRS):
                fam_rows = [tpm.compare(cells, tasks, a_, b_, tl, seeds) for f, a_, b_ in DEDUP_PAIRS if f == fam]
                adj = tpm.holm({i: r["p"] for i, r in enumerate(fam_rows) if math.isfinite(r["p"])})
                for i, r in enumerate(fam_rows):
                    rows.append({"subset": subset, "scope": scope, "family": fam, **r,
                                 "p_holm": adj.get(i, float("nan"))})
    return rows


def dedup_report(out: Path, tasks=None, seeds=SEEDS, allow_missing=False) -> int:
    od = out / "dedup"
    od.mkdir(parents=True, exist_ok=True)
    tasks = tasks or task_registry()
    seeds = tuple(int(s) for s in seeds)
    lines, comp = [], []
    for t in tasks:
        for s in seeds:
            p = dedup_path(out, t, s)
            if not p.is_file():
                comp.append({"part": "dedup", "item": f"{t} s{s}", "status": "no_line", "detail": str(p)})
                continue
            x = json.loads(p.read_text())
            lines.append(x)
            for m, v in x["methods"].items():
                comp.append({"part": "dedup", "item": f"{t} s{s} {m}", "status": "ok" if v["status"] == "ok" else
                             f"method_{v['status']}", "detail": v.get("detail", "")})
    cells_all, cells_nodup, tdict = dedup_cells(lines)
    rows = dedup_compare(cells_all, cells_nodup, tdict, seeds)
    flat = [{k: v for k, v in r.items() if k != "per_task"} for r in rows]
    write_csv(od / "comparisons.csv", flat)
    dups = [{"task": x["task"], "seed": x["seed"], **x["dup"]} for x in lines]
    write_csv(od / "duplicates.csv", dups)
    # per-task verdict changes between the subsets
    changes = []
    idx = {(r["scope"], r["family"], r["A"], r["B"], r["subset"]): r for r in rows if r["scope"] == "all"}
    for f, a_, b_ in DEDUP_PAIRS:
        ra, rb = idx.get(("all", f, a_, b_, "all_test")), idx.get(("all", f, a_, b_, "no_dup_test"))
        if not ra or not rb:
            continue
        pa = {p["task"]: p["result"] for p in ra["per_task"]}
        pb = {p["task"]: p["result"] for p in rb["per_task"]}
        for t in sorted(set(pa) | set(pb)):
            if pa.get(t) != pb.get(t):
                changes.append({"family": f, "A": a_, "B": b_, "task": t, "all_test": pa.get(t, "not paired"),
                                "no_dup_test": pb.get(t, "not paired")})
    write_csv(od / "verdict_changes.csv", changes, ["family", "A", "B", "task", "all_test", "no_dup_test"])
    md = header("Duplicate-row sensitivity of the main comparisons (B3)")
    md += ["Exact duplicate feature rows after the task's preprocessing (the train-fitted scaler / one-hot of "
           "model.t1.data.make_splits, float32, -0.0 = 0.0). `no_dup_test`: the test queries with NO exact duplicate "
           "among the training cases (the retrieval case base); `all_test`: every test query (reproduces the recorded "
           "unit errors, checked per unit). Classification ties exact on summed wrong counts (sum over seeds of "
           "wrong / n of the subset), regression |d| <= 1e-9; GMR with eps 0.5/n; Wilcoxon; Holm within subset x scope "
           "x family.", "",
           "Methods with per-query records: " + ", ".join(f"`{m}` = {DEDUP_LABEL[m]}" for m in DEDUP_METHODS) + ". "
           "Not covered: NN-kNN F with its own NN-CDH (the main-table F column; its row units record aggregate metrics, "
           "per-query classification predictions only inside the ~33 GB retrieval_events of the F units, not read "
           "here), MLP, TabM, Linear, ModernNCA, TabPFN (their trial units record test_prediction too, but B3 asked for "
           "kNN, RF and CatBoost; add them to DEDUP_METHODS to extend).", "",
           "## Duplicates (seed means)", "", "| task | n_train | train rows in dup groups | train dup groups (label "
           "conflict) | test rows dup in train | share | of which label differs | val rows dup in train |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    by_task = defaultdict(list)
    for d in dups:
        by_task[d["task"]].append(d)
    for t in sorted(by_task):
        ds = by_task[t]
        m = lambda k: float(np.mean([d[k] for d in ds]))  # noqa: E731
        md.append(f"| {t} | {m('n_train'):.0f} | {m('train_rows_in_dup_groups'):.1f} | {m('train_dup_groups'):.1f} "
                  f"({m('train_dup_groups_label_conflict'):.1f}) | {m('test_rows_dup_in_train'):.1f} / {m('n_test'):.0f} | "
                  f"{m('test_rows_dup_in_train_share'):.3f} | {m('test_rows_dup_in_train_label_conflict'):.1f} | "
                  f"{m('val_rows_dup_in_train'):.1f} |")
    md += ["", "## Comparisons, all test queries vs no duplicated test queries (scope all; others in comparisons.csv)",
           "", "| family | A | B | W/T/L all | W/T/L no-dup | GMR all | GMR no-dup | p Holm all | p Holm no-dup | tasks |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for f, a_, b_ in DEDUP_PAIRS:
        ra, rb = idx.get(("all", f, a_, b_, "all_test")), idx.get(("all", f, a_, b_, "no_dup_test"))
        if ra and rb:
            md.append(f"| {f} | {a_} | {b_} | {ra['wtl']} | {rb['wtl']} | {fmt(ra['gmr'])} | {fmt(rb['gmr'])} | "
                      f"{fmt(ra['p_holm'])} | {fmt(rb['p_holm'])} | {ra['tasks_paired']} / {rb['tasks_paired']} |")
    md += ["", f"Per-task verdict changes (scope all): {len(changes)} (verdict_changes.csv)."]
    md += [f"- {c['family']} {c['A']} vs {c['B']} on {c['task']}: {c['all_test']} -> {c['no_dup_test']}" for c in changes[:40]]
    (od / "dedup.md").write_text("\n".join(md) + "\n")
    print(f"wrote {od}/dedup.md ({len(lines)} lines)", file=sys.stderr)
    return completeness(od, comp, allow_missing)


# ============================================================================ D1: worked explanation example


def feature_contributions(W_row, q, c) -> dict:
    """Per-feature terms of the learned squared distance of one (query, case) pair: W_cd (q_d - c_d)^2 (the model's
    elementwise form, effective weights of the CASE); the distance is sqrt(relu(sum)). Negative effective weights
    make terms negative."""
    W_row, q, c = (np.asarray(x, dtype=np.float64) for x in (W_row, q, c))
    terms = W_row * (q - c) ** 2
    s = float(terms.sum())
    return {"terms": terms, "sum": s, "distance": math.sqrt(max(s, 0.0)), "negative_weights": int((W_row < 0).sum()),
            "negative_terms_sum": float(terms[terms < 0].sum())}


def anchor_corrections(forest, context, part, q: int) -> dict:
    """Per-anchor pair-RF terms of query ``q`` (top-K anchors of the recorded context), for both modes, and the
    predictions they add up to (model/t1/allcase_pair_adapter.predict_modes for one query)."""
    from model.t1.allcase_pair_adapter import per_case_distribution
    from model.t1.pairwise_adaptation import forest_pair_predict
    kind = context["task_type"]
    z = np.asarray(context["case_z"], dtype=np.float32)
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    i = np.asarray(part["indices"][q])
    w_raw = np.asarray(part["w_raw"][q], dtype=np.float64)
    w = np.asarray(part["weights"][q], dtype=np.float64)
    total = float(np.asarray(part["total"][q]))
    p0_all = np.asarray(part["p0_all"][q], dtype=np.float64)
    p0 = np.asarray(part["p0"][q], dtype=np.float64)
    a = np.broadcast_to(np.asarray(part["query_z"][q], dtype=np.float32), (len(i), z.shape[1])).copy()
    values = forest_pair_predict(forest, a, z[i], kind).reshape(-1)
    share = w_raw / total
    if kind == "classification":
        dist = per_case_distribution(values[None], targets[i][None], context["prior"])[0]
        res_terms = share[:, None] * (dist - targets[i])
        ren_terms = w[:, None] * dist
        res = np.maximum(p0_all + res_terms.sum(0), 0.0)
        res = res / max(res.sum(), 1e-12)
        ren = ren_terms.sum(0)
        ren = ren / max(ren.sum(), 1e-12)
        adapted = dist
    else:
        res_terms = (w_raw * values)[:, None]
        ren_terms = (w * values)[:, None]
        res = p0_all + res_terms.sum(0)
        ren = p0 + ren_terms.sum(0)
        adapted = targets[i].reshape(-1) + values
    return {"indices": i, "w_raw": w_raw, "share": share, "w_ren": w, "values": values, "adapted": adapted,
            "res_terms": res_terms, "ren_terms": ren_terms, "res": res, "ren": ren, "p0_all": p0_all, "p0": p0}


def failure_query(final, y, kind) -> tuple[int, str]:
    """Declared failure rule on the recorded pair-RF test predictions of seed 50: classification the first test query
    (in test order) whose final argmax is wrong (none wrong: the lowest true-class probability); regression the
    largest absolute error (ties: lowest index)."""
    final, y = np.asarray(final), np.asarray(y)
    if kind == "classification":
        wrong = np.flatnonzero(final.argmax(1) != y.astype(np.int64))
        if len(wrong):
            return int(wrong[0]), "first test query whose pair-RF prediction is wrong"
        return int(np.argmin(final[np.arange(len(y)), y.astype(np.int64)])), "no wrong query: lowest true-class probability"
    err = np.abs(final.reshape(-1) - y.reshape(-1))
    return int(np.flatnonzero(err == err.max())[0]), "largest absolute pair-RF error"


def explain_task(task: str, seed: int, root=None, ic_study=IC_STUDY, cbcdh_study=CBCDH_STUDY) -> dict:
    """Everything the D1 block of one task needs (numbers only; markdown in explain_md)."""
    import torch
    from model.t1 import allcase_fix as acf
    from model.t1 import records
    from tools import t1_insert_clean as itc
    from tools.t1_allcase_pair_rf import split_sha256
    kind = task_type_of(task)
    data = load_task_data(task, seed)
    src_unit, trial = itc.full_source(task, seed, root)
    rec = itc.check_full_trial(trial, data, task, seed)
    model = acf.from_state(src_unit.load_state("model"))
    # the context and the selected forest of the pair-RF adapter fitted on this core (insert_clean arm full)
    ctx_unit = need_unit(itc.ukey(ic_study, task, "ctx_full", seed), root)
    if not records.record(ctx_unit, "context")["available"]:
        raise Missing(f"{task} s{seed}: the pair-RF context of the control core is recorded as unavailable")
    context = itc.numpy_state(ctx_unit.load_state("context"))
    ev = need_unit(itc.ukey(ic_study, task, "full_eval", seed), root)
    chosen = records.record(ev, "selection")["chosen"]
    forest = None
    for cid in itc.candidates():
        u = need_unit(itc.ukey(ic_study, task, f"full_{cid}", seed), root)
        if records.record(u, "row")["candidate"] == chosen["candidate"]:
            forest = records.unpack(u.load_state("model"))
    if forest is None:
        raise Missing(f"{task} s{seed}: selected candidate {chosen['candidate']} not found")
    recorded_final = ev.load_state("test_predictions")["full"]
    recorded_final = np.asarray(recorded_final.numpy() if hasattr(recorded_final, "numpy") else recorded_final)
    y = data.y_test.numpy()
    got = itc.ic.score(itc.ic.predict(model, data.X_test), data.y_test, kind)
    tol = 1e-6 if kind == "classification" else 1e-5 * max(1.0, abs(rec["err"]))
    if abs(got["err"] - rec["err"]) > tol:
        raise AssertionError(f"{task} s{seed}: the rebuilt core scores {got['err']}, its unit recorded {rec['err']}")
    q_fail, fail_rule = failure_query(recorded_final, y, kind)
    W = acf.effective_weights(model.base, model.weighting).detach().numpy()
    train_idx = data.meta["split_indices"]["train"]
    test_idx = data.meta["split_indices"]["test"]
    out = {"task": task, "task_type": kind, "seed": seed,
           "feature_extractor": model.base.feature_extractor is not None, "tau": float(model.base.tau),
           "n_cases": model.case_count(), "selected": dict(chosen), "y_scale": data.y_scale,
           "w_negative_share": float((W < 0).mean()), "queries": []}
    for role, q in (("first test query", 0), ("failure case", q_fail)):
        r = acf.retrieval(model, data.X_test[q:q + 1])
        w = r["weights"][0].numpy().astype(np.float64)
        dist = r["distances"][0].numpy().astype(np.float64)
        score = r["scores"][0].numpy().astype(np.float64)
        order = np.argsort(-w, kind="stable")[:5]
        p0_all = model.aggregate(r["weights"]).detach().numpy()[0]
        ctx_q = context["test"]
        if not np.allclose(np.asarray(ctx_q["p0_all"][q], dtype=np.float64), p0_all, atol=1e-5, rtol=1e-5):
            raise AssertionError(f"{task} s{seed} q{q}: recomputed retrieval differs from the recorded context")
        if not np.allclose(w[np.asarray(ctx_q["indices"][q])], ctx_q["w_raw"][q], rtol=1e-4, atol=1e-7):
            raise AssertionError(f"{task} s{seed} q{q}: context top-K weights differ from the recomputed weights")
        top1 = int(order[0])
        qf, cf = r["query_features"][0].numpy(), r["case_features"][top1].numpy()
        contrib = feature_contributions(W[top1], qf, cf)
        if abs(contrib["distance"] - dist[top1]) > 1e-4 * max(1.0, dist[top1]):
            raise AssertionError(f"{task} q{q}: per-feature terms give {contrib['distance']}, the model {dist[top1]}")
        anc = anchor_corrections(forest, context, ctx_q, q)
        mode = chosen["mode"]
        # the eval unit stores float32 predictions: compare at float32 resolution
        if not np.allclose(anc[mode].reshape(-1), recorded_final[q].reshape(-1), atol=1e-6, rtol=1e-6):
            raise AssertionError(f"{task} q{q}: per-anchor terms give {anc[mode]}, the unit recorded {recorded_final[q]}")
        labels = model.base.labels[: model.case_count()]
        lab = (labels.argmax(1) if kind == "classification" else labels.reshape(-1)).numpy()
        top_terms = np.argsort(-np.abs(contrib["terms"]), kind="stable")[:10]
        out["queries"].append({
            "role": role, "query": int(q), "dataset_row": int(test_idx[q]), "target": y[q].tolist(),
            "retrieval_prediction": p0_all.tolist(), "final_prediction": anc[mode].reshape(-1).tolist(),
            "recorded_final": recorded_final[q].reshape(-1).tolist(), "mode": mode,
            "top5": [{"case": int(i), "dataset_row": int(train_idx[i]), "distance": float(dist[i]),
                      "bias": float(model.base.biases[i]), "score": float(score[i]), "attention": float(w[i]),
                      "label": lab[i].tolist(), "negative_weights": int((W[i] < 0).sum())} for i in order],
            "top5_mass": float(w[order].sum()),
            "top1_contrib": {"case": top1, "sum": contrib["sum"], "distance": contrib["distance"],
                             "negative_weights": contrib["negative_weights"], "dims": int(len(qf)),
                             "negative_terms_sum": contrib["negative_terms_sum"],
                             "top": [{"dim": int(d), "q": float(qf[d]), "c": float(cf[d]), "W": float(W[top1][d]),
                                      "term": float(contrib["terms"][d])} for d in top_terms],
                             "rest_sum": float(contrib["sum"] - contrib["terms"][top_terms].sum())},
            "anchors": [{"case": int(i), "w_raw": float(anc["w_raw"][k]), "share": float(anc["share"][k]),
                         "w_ren": float(anc["w_ren"][k]), "label": lab[i].tolist(), "value": float(anc["values"][k]),
                         "adapted": np.asarray(anc["adapted"][k]).tolist(),
                         "res_term": np.asarray(anc["res_terms"][k]).tolist(),
                         "ren_term": np.asarray(anc["ren_terms"][k]).tolist()} for k, i in enumerate(anc["indices"])],
            "p0_topk_ren": anc["p0"].tolist(), "res": np.asarray(anc["res"]).reshape(-1).tolist(),
            "ren": np.asarray(anc["ren"]).reshape(-1).tolist()})
    # case-based CDH: recorded trace of test query 0 on the handoff core (another first tier), when the split agrees
    key = records.key(cbcdh_study, "cbcdh_v1", dataset_dir(task), f"{cbcdh_arm(task)}_cb", f"s{seed}")
    unit = try_unit(key, root)
    if unit is None:
        out["cbcdh"] = {"missing": key.run_id}
    else:
        cal = next(r for r in records.record(unit, "rows") if r["method"] == "cbcdh_cal")
        same = cal["split_indices_sha256"] == split_sha256(data.meta["split_indices"])
        out["cbcdh"] = {"unit": key.run_id, "same_split": same, "trace": records.record(unit, "first_test_trace")}
    return out


def _v(x, d=4):
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    return fmt(float(x[0]), d) if x.size == 1 else "[" + ", ".join(format(v, f".{d}f") for v in x) + "]"


def explain_md(e: dict) -> list[str]:
    kind, cls = e["task_type"], e["task_type"] == "classification"
    space = ("learned embedding dimension (MLP representation)" if e["feature_extractor"]
             else "input feature after preprocessing (train-standardised)")
    md = [f"## {e['task']} (seed {e['seed']})", "",
          f"Model: control all-case core (allcase_fix_20261206_r760, family nnknn_ac), {e['n_cases']} stored cases, "
          f"tau {e['tau']}; {100 * e['w_negative_share']:.1f}% of the effective feature weights are negative (leaky "
          f"glocal weighting), so a per-feature term W_cd (q_d - c_d)^2 can be negative and the distance is "
          f"sqrt(max(0, sum of terms)). Pair-RF adapter: insert_clean_20261207_r760 arm full, candidate "
          f"{e['selected']['candidate']}, mode {e['selected']['mode']} (chosen on validation). Feature index = {space}.", ""]
    for qd in e["queries"]:
        tgt = qd["target"]
        ys = e.get("y_scale")
        tgt_txt = f"class {tgt}" if cls else (f"{_v(tgt)} (standardised; original {float(tgt) * ys[1] + ys[0]:.4f})"
                                              if ys else _v(tgt))
        md += [f"### {qd['role']}: test query {qd['query']} (dataset row {qd['dataset_row']})", "",
               f"True {'label' if cls else 'target'}: {tgt_txt}. Retrieval-only prediction (all-case attention over "
               f"every case): {_v(qd['retrieval_prediction'])}. After pair-RF ({qd['mode']}): "
               f"{_v(qd['final_prediction'])} (equals the recorded test prediction). Top-5 attention mass: "
               f"{qd['top5_mass']:.3f}.", "",
               "| rank | case (dataset row) | learned distance | bias | score b - d | attention | "
               f"{'label' if cls else 'target'} | negative W entries |", "|---|---|---:|---:|---:|---:|---|---:|"]
        for k, c in enumerate(qd["top5"], 1):
            md.append(f"| {k} | {c['case']} ({c['dataset_row']}) | {c['distance']:.4f} | {c['bias']:.4f} | "
                      f"{c['score']:.4f} | {c['attention']:.4f} | {_v(c['label'])} | {c['negative_weights']} |")
        t1c = qd["top1_contrib"]
        md += ["", f"Top-1 case {t1c['case']}: squared distance {t1c['sum']:.5f} = sum over {t1c['dims']} dimensions of "
               f"W_d (q_d - c_d)^2 ({t1c['negative_weights']} negative W_d; negative terms sum to "
               f"{t1c['negative_terms_sum']:.5f}); the 10 largest |terms|:", "",
               "| dim | q_d | c_d | W_d | W_d (q_d - c_d)^2 |", "|---:|---:|---:|---:|---:|"]
        md += [f"| {t['dim']} | {t['q']:.4f} | {t['c']:.4f} | {t['W']:.5f} | {t['term']:.5f} |" for t in t1c["top"]]
        md += [f"| rest | | | | {t1c['rest_sum']:.5f} |", "",
               f"Pair-RF per anchor (the K={len(qd['anchors'])} heaviest cases; res: final = retrieval + sum of "
               "share_i x (adapted_i - solution_i); ren: final = sum of w~_i x adapted_i):", "",
               "| anchor | raw weight | share | w~ | " + ("label | same-class prob. | " if cls else "target | forest delta | ")
               + "adapted | res term | ren term |", "|---|---:|---:|---:|---|---:|---|---|---|"]
        for an in qd["anchors"]:
            md.append(f"| {an['case']} | {an['w_raw']:.4f} | {an['share']:.4f} | {an['w_ren']:.4f} | {_v(an['label'])} | "
                      f"{an['value']:.4f} | {_v(an['adapted'], 3)} | {_v(an['res_term'], 4)} | {_v(an['ren_term'], 4)} |")
        md += ["", f"res: {_v(qd['res'])}; ren: {_v(qd['ren'])} (top-K renormalised retrieval {_v(qd['p0_topk_ren'])}).", ""]
    cb = e.get("cbcdh", {})
    if "trace" in cb:
        tr = cb["trace"]
        md += ["### Case-based CDH (recorded trace, test query 0)", "",
               f"Unit {cb['unit']} (handoff_cbcdh_r760): its first tier is the handoff all-case F retrieval "
               f"(handoff_allcaseF_r760), NOT the control core above; same test split: {cb['same_split']}. Selected: "
               f"{tr.get('selected')}. Retrieval {_v(tr.get('p0_all'))} -> CB-CDH {_v(tr.get('prediction'))}; "
               f"target {tr.get('target')}.", "",
               "| anchor | raw weight | w~ | Delta | eligible pairs |", "|---|---:|---:|---|---:|"]
        md += [f"| {an['case']} | {an['w_raw']:.4f} | {an['w_ren']:.4f} | {_v(an['delta'])} | {an['eligible_pairs']} |"
               for an in tr.get("anchors", [])]
        md.append("")
    else:
        md += [f"Case-based CDH trace: missing ({cb.get('missing')}).", ""]
    return md


def cmd_explain(a) -> int:
    out = Path(a.out) / "explain"
    out.mkdir(parents=True, exist_ok=True)
    tasks = resolve_tasks(a.tasks)
    comp, results = [], []
    for task in tasks:
        try:
            e = explain_task(task, int(a.seed), a.runs)
            results.append(e)
            comp.append({"part": "explain", "item": task, "status": "ok", "detail": ""})
            if "missing" in e.get("cbcdh", {}):
                comp.append({"part": "explain", "item": f"{task} cbcdh", "status": "missing_unit",
                             "detail": e["cbcdh"]["missing"]})
        except Missing as exc:
            comp.append({"part": "explain", "item": task, "status": "missing_unit", "detail": str(exc)})
    md = header("Worked explanation examples (D1)")
    md += ["Choice rule (declared before running): tasks " + ", ".join(tasks) + f", seed {a.seed}; queries: the first "
           "test query (index 0) and one failure case (classification: the first test query whose final pair-RF "
           "prediction is wrong, else the lowest true-class probability; regression: the largest absolute error).", ""]
    for e in results:
        md += explain_md(e)
    (out / "explain.md").write_text("\n".join(md) + "\n")
    (out / "explain.json").write_text(json.dumps(results, indent=1, default=lambda x: np.asarray(x).tolist()))
    print(f"wrote {out}/explain.md", file=sys.stderr)
    return completeness(out, comp, a.allow_missing)


# ============================================================================ G6(a): retain tie rules


def verdict_tol(d_mean: float, tol: float) -> str:
    """tools/t1_retain_table rule: d > 0 = policy better (accuracy, -RMSE), tie |d| <= tol."""
    return "win" if d_mean > tol else ("loss" if d_mean < -tol else "tie")


def verdict_exact(g, metric: str, task_type: str, n_test: dict) -> str:
    """Protocol rule on the per-task seed mean: classification exact on summed integer wrong counts (n_test from the
    all-case core unit of the same task and seed), regression |d| <= 1e-9."""
    from tools.t1_retain_ac import wrong_count
    if task_type == "classification":
        wa = sum(wrong_count(v, n_test[(t, s)]) for v, t, s in zip(g[metric], g.task, g.seed))
        wb = sum(wrong_count(v, n_test[(t, s)]) for v, t, s in zip(g[metric + "_ref"], g.task, g.seed))
        return "tie" if wa == wb else ("win" if wa < wb else "loss")
    d = float(g.d.mean())
    return "tie" if abs(d) <= REG_TIE else ("win" if d > 0 else "loss")


def tie_table(frames: dict, n_test: dict, policies=RETAIN_POLICIES, ks=("0.2",), tol=RETAIN_TOL, n_seeds=3):
    """(summary rows, changed cells): W/T/L vs random per (core, metric, task type, policy, K) under both rules."""
    from tools import t1_retain_table as rt
    summary, changed = [], []
    for core, df in frames.items():
        for metric in ("m", "m_nofinetune"):
            for tt in ("classification", "regression"):
                for pol in policies:
                    for K in ks:
                        pairs, dropped = rt.paired(df, pol, "random", K, tt, metric, n_seeds)
                        cnt = {r: defaultdict(int) for r in ("tol", "exact")}
                        for task, g in pairs.groupby("task"):
                            vt = verdict_tol(float(g.d.mean()), tol)
                            ve = verdict_exact(g, metric, tt, n_test)
                            cnt["tol"][vt] += 1
                            cnt["exact"][ve] += 1
                            if vt != ve:
                                changed.append({"core": core, "metric": metric, "task_type": tt, "policy": pol, "K": K,
                                                "task": task, "d_mean": float(g.d.mean()), "tol_rule": vt,
                                                "exact_rule": ve})
                        w = lambda r: f"{cnt[r]['win']}/{cnt[r]['tie']}/{cnt[r]['loss']}"  # noqa: E731
                        summary.append({"core": core, "metric": metric, "task_type": tt, "policy": pol, "K": K,
                                        "tasks": int(pairs.task.nunique()) if len(pairs) else 0,
                                        "wtl_tol": w("tol"), "wtl_exact": w("exact"),
                                        "changed": sum(1 for c in changed if (c["core"], c["metric"], c["task_type"],
                                                       c["policy"], c["K"]) == (core, metric, tt, pol, K)),
                                        "dropped_tasks": ";".join(dropped)})
    return summary, changed


def cmd_retain_ties(a) -> int:
    from tools import t1_retain_ac as rac
    from tools import t1_retain_table as rt
    out = Path(a.out) / "retain_ties"
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.reuse_dumps) if a.reuse_dumps else out
    ac_dump, mk_dump = src / "units_allcase.jsonl", src / "units_masked.jsonl"
    if not a.reuse_dumps:
        if a.runs:
            os.environ["NNKNN_RUNS"] = str(a.runs)  # tools/t1_retain_table.dump reads runs_root() without an argument
        if not (runs_root(a.runs) / "t1").is_dir():
            raise SystemExit(f"{runs_root(a.runs) / 't1'} does not exist")
        print(rac.dump_study(a.study, ac_dump, a.runs), "all-case lines", file=sys.stderr, flush=True)
        rt.dump(argparse.Namespace(out=str(mk_dump), workers=a.workers, seeds=list(rt.SEEDS)))
    elif not (ac_dump.is_file() and mk_dump.is_file()):
        raise SystemExit(f"--reuse-dumps {src}: units_allcase.jsonl / units_masked.jsonl missing")
    comp = []
    needed = set(NEEDED_MASKED) | {a.study}
    for path in (ac_dump, mk_dump):
        status = defaultdict(int)
        for line in open(path):
            r = json.loads(line)
            if r.get("status") == "missing_study":
                comp.append({"part": "retain_ties", "item": f"study {r['study']}",
                             "status": "missing_study" if r["study"] in needed else "ok",
                             "detail": path.name + ("" if r["study"] in needed else ": optional study, not used here")})
                continue
            status[(r["study"], r.get("status"))] += 1
            m = rt.RUN_RE.match(r.get("run", ""))
            in_scope = r["study"] in needed and (r.get("run") == "_core" or (
                m is not None and m["policy"] in (*RETAIN_POLICIES, "random") and m["K"] in a.K))
            if r.get("status") != "complete" and in_scope:
                comp.append({"part": "retain_ties", "item": f"{r['study']}/{r.get('experiment')}/{r.get('dataset')}/"
                             f"{r.get('run')}/{r.get('seed')}", "status": f"unit_{r.get('status')}", "detail": path.name})
        for (st, s), n in sorted(status.items()):
            if s == "complete":
                comp.append({"part": "retain_ties", "item": f"{st}: {n} complete units", "status": "ok", "detail": ""})
    tasks = list(rac.task_registry())
    ac, mk = rac._frames(ac_dump, mk_dump, a.study, tasks)
    cores = rac._core_lines(ac_dump)
    n_test = {k: int(v["n_test"]) for k, v in cores.items()}
    for t in tasks:
        tk = f"{t.split('__', 1)[0][:3]}:{t.split('__', 1)[1]}"
        for s in RETAIN_SEEDS:
            if (tk, f"s{s}") not in n_test:
                comp.append({"part": "retain_ties", "item": f"{t} s{s} _core", "status": "missing_core_unit",
                             "detail": "n_test for the exact rule"})
    ks = tuple(a.K)
    summary, changed = tie_table({"masked": mk, "allcase": ac}, n_test, ks=ks)
    write_csv(out / "tie_summary.csv", summary)
    write_csv(out / "tie_changes.csv", changed, ["core", "metric", "task_type", "policy", "K", "task", "d_mean",
                                                 "tol_rule", "exact_rule"])
    md = header("Retain W/T/L vs random under the two tie rules (G6a)")
    md += [f"Cores: masked (studies of tools/t1_retain_table.py, {', '.join(rt.STUDIES)}) and all-case "
           f"({a.study}); seeds 30-32; K {', '.join(ks)}. Pairing as tools/t1_retain_table.paired (same task and seed, "
           "equal n_before and identical full-memory metric and loss, all seeds). Rule `tol`: |d| <= 0.005 on the "
           "per-task seed mean of d (accuracy, -RMSE; the retain tables). Rule `exact` (protocol): classification "
           "equal summed integer wrong counts (n_test from the all-case core unit of the same task and seed), "
           "regression |d| <= 1e-9. W = policy better than random.", "",
           "| core | metric | task type | policy | K | tasks | W/T/L tol 0.005 | W/T/L exact | cells changed |",
           "|---|---|---|---|---|---:|---|---|---:|"]
    md += [f"| {r['core']} | {r['metric']} | {r['task_type']} | {r['policy']} | {r['K']} | {r['tasks']} | {r['wtl_tol']} | "
           f"{r['wtl_exact']} | {r['changed']} |" for r in summary]
    md += ["", f"## Cells whose verdict changes ({len(changed)})", "", "| core | metric | policy | K | task | d mean | tol | exact |",
           "|---|---|---|---|---|---:|---|---|"]
    md += [f"| {c['core']} | {c['metric']} | {c['policy']} | {c['K']} | {c['task']} | {c['d_mean']:+.5f} | {c['tol_rule']} | "
           f"{c['exact_rule']} |" for c in changed]
    md += ["", "Not covered here (inventory G6, needs what is said): the check of new-policy units recorded before the "
           "2026-11-26 retention tie fix (commit 4235e10 on the pre-graft history; needs each masked unit's recorded "
           "code commit mapped through reports/2026-11-22-graft-commit-map.tsv and a rerun of the selection on the "
           "rebuilt masked core, which tools/t1_run.py builds); non-complete units (e.g. staging_incomplete on "
           "xps8960) are listed in completeness.csv."]
    (out / "retain_ties.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out}/retain_ties.md ({len(changed)} changed cells)", file=sys.stderr)
    return completeness(out, comp, a.allow_missing)


# ============================================================================ G5: k-center direction


def kcenter_metrics(D, kept) -> dict:
    """Mean pairwise learned distance (both directions, off-diagonal) among kept / deleted / across, and the k-center
    objective of the kept set as centres in the selection's direction (row = covered case as query, column = kept
    centre): radius max_i min_j D[i, j] and mean min distance over the deleted cases."""
    D = np.asarray(D, dtype=np.float64)
    n = len(D)
    kept = np.asarray(sorted(set(int(k) for k in kept)), dtype=np.int64)
    mask = np.zeros(n, dtype=bool)
    mask[kept] = True
    dele = np.flatnonzero(~mask)
    S = (D + D.T) / 2

    def mean_off(a, b):
        sub = S[np.ix_(a, b)]
        if a is b or (len(a) == len(b) and np.array_equal(a, b)):
            m = len(a)
            return float((sub.sum() - np.trace(sub)) / (m * (m - 1))) if m > 1 else float("nan")
        return float(sub.mean()) if sub.size else float("nan")

    cover = D[np.ix_(dele, kept)].min(1) if len(dele) and len(kept) else np.array([])
    off = D[~np.eye(n, dtype=bool)]
    return {"n": n, "K": int(len(kept)), "mean_pair_kept": mean_off(kept, kept), "mean_pair_deleted": mean_off(dele, dele),
            "mean_pair_cross": mean_off(kept, dele), "radius": float(cover.max()) if cover.size else float("nan"),
            "mean_cover": float(cover.mean()) if cover.size else float("nan"),
            "zero_distance_share": float((off == 0).mean()) if off.size else float("nan")}


def jaccard(a, b) -> float:
    a, b = set(int(x) for x in a), set(int(x) for x in b)
    return len(a & b) / len(a | b) if a | b else 1.0


def kcenter_job(task, seed, k, root=None, study=RETAIN_STUDY) -> dict:
    """One (task, seed): the recorded kcenter and random keep sets on the rebuilt all-case core, their distance
    statistics, and k-center rerun on D (must reproduce the recorded set) and on D^T (directed-distance check)."""
    import torch
    from model.t1 import maintenance as mt
    from model.t1.maintenance import CaseArchive, run_maintenance
    from tools import t1_retain_ac as rac
    torch.set_num_threads(1)
    td = rac.load_task(task)
    data = rac.load_data(td, seed)
    core = need_unit(rac.ukey(study, td, "_core", seed), root)
    kc = need_unit(rac.ukey(study, td, rac.unit_label("kcenter", k), seed), root, arrays=True)
    rnd = need_unit(rac.ukey(study, td, rac.unit_label("random", k), seed), root, arrays=True)
    model, _opt, _cc = rac.rebuild_core(td, data, seed, core.load_state("core"))
    ids = model.active_case_ids().detach().cpu().numpy()
    if not np.array_equal(ids, np.arange(len(ids))):
        raise AssertionError(f"{task} s{seed}: core case ids are not the training rows in order")
    kept_kc, kept_rnd = kc.array("kept_case_ids"), rnd.array("kept_case_ids")
    D = mt.case_case_distance(model).cpu().numpy()
    out = {"task": task, "seed": int(seed), "K_label": k, "kcenter": kcenter_metrics(D, kept_kc),
           "random": kcenter_metrics(D, kept_rnd)}
    K = rac.resolve_K(k, len(ids))
    if len(kept_kc) != K:
        raise AssertionError(f"{task} s{seed}: recorded kcenter keeps {len(kept_kc)} cases, K = {K}")
    store, _ = rac.run_audit(model, data)
    state = store.state_dict()

    def select(dist):
        from model.t1.provenance import CaseStatisticsStore
        m = copy.deepcopy(model)
        saved = mt.case_case_distance
        mt.case_case_distance = lambda _model, *a_, **k_: torch.as_tensor(dist)
        try:
            res = run_maintenance(m, CaseStatisticsStore.from_state_dict(copy.deepcopy(state)), CaseArchive(), K,
                                  rac.retention_config("kcenter", td["task_type"], seed), rac.score_config(), step=0,
                                  run_id="small_checks_kcenter", optimizer=None, reg_bins=data.reg_bins,
                                  reference=rac.reference(data))
        finally:
            mt.case_case_distance = saved
        return np.asarray(res["kept_case_ids"], dtype=np.int64)

    kept_D, kept_DT = select(D), select(np.ascontiguousarray(D.T))
    out.update(rerun_D_jaccard_recorded=jaccard(kept_D, kept_kc), rerun_DT_jaccard_recorded=jaccard(kept_DT, kept_kc),
               rerun_DT_jaccard_D=jaccard(kept_DT, kept_D), DT=kcenter_metrics(D, kept_DT),
               asymmetry=float(np.abs(D - D.T).max()))
    return out


def kcenter_path(out: Path, task: str, seed: int, k: str) -> Path:
    return out / "kcenter" / "units" / f"{task}__s{seed}__K{k}.json"


def cmd_kcenter(a) -> int:
    out = Path(a.out)
    tasks, seeds = resolve_tasks(a.tasks), [int(s) for s in a.seeds]
    if not (runs_root(a.runs) / "t1").is_dir():
        raise SystemExit(f"{runs_root(a.runs) / 't1'} does not exist")
    comp, lines = [], []
    for task in tasks:
        for seed in seeds:
            for k in a.K:
                path = kcenter_path(out, task, seed, k)
                if path.is_file() and not a.force and json.loads(path.read_text()).get("tool_version") == TOOL_VERSION:
                    lines.append(json.loads(path.read_text()))
                    comp.append({"part": "kcenter", "item": f"{task} s{seed} K{k}", "status": "ok", "detail": "cached"})
                    continue
                t0 = time.perf_counter()
                try:
                    x = kcenter_job(task, seed, k, a.runs, a.study)
                except Missing as exc:
                    comp.append({"part": "kcenter", "item": f"{task} s{seed} K{k}", "status": "missing_unit",
                                 "detail": str(exc)})
                    continue
                x.update(tool_version=TOOL_VERSION, seconds=time.perf_counter() - t0)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(x, indent=1))
                lines.append(x)
                st = "ok" if x["rerun_D_jaccard_recorded"] == 1.0 else "rerun_differs_from_recorded"
                comp.append({"part": "kcenter", "item": f"{task} s{seed} K{k}", "status": st,
                             "detail": f"jaccard {x['rerun_D_jaccard_recorded']:.4f}"})
                print(f"[kcenter] {task} s{seed} K{k}: kept {x['kcenter']['mean_pair_kept']:.4f} deleted "
                      f"{x['kcenter']['mean_pair_deleted']:.4f} radius kc {x['kcenter']['radius']:.4f} random "
                      f"{x['random']['radius']:.4f}; J(D,rec) {x['rerun_D_jaccard_recorded']:.3f} J(D^T,rec) "
                      f"{x['rerun_DT_jaccard_recorded']:.3f} ({x['seconds']:.1f}s)", file=sys.stderr, flush=True)
    od = out / "kcenter"
    od.mkdir(parents=True, exist_ok=True)
    rows = []
    for x in lines:
        r = {"task": x["task"], "seed": x["seed"], "K": x["K_label"], "n": x["kcenter"]["n"], "kept": x["kcenter"]["K"],
             "asymmetry_max": x["asymmetry"], "zero_distance_share": x["kcenter"]["zero_distance_share"],
             "J_rerunD_recorded": x["rerun_D_jaccard_recorded"], "J_rerunDT_recorded": x["rerun_DT_jaccard_recorded"]}
        for arm in ("kcenter", "random", "DT"):
            for f in ("mean_pair_kept", "mean_pair_deleted", "radius", "mean_cover"):
                r[f"{arm}_{f}"] = x[arm][f]
        r["kept_spread_gt_deleted"] = r["kcenter_mean_pair_kept"] > r["kcenter_mean_pair_deleted"]
        r["radius_le_random"] = r["kcenter_radius"] <= r["random_radius"]
        rows.append(r)
    write_csv(od / "kcenter.csv", rows)
    by = defaultdict(list)
    for r in rows:
        by[(r["task"], r["K"])].append(r)
    md = header("k-center direction check and D vs D^T (G5)")
    md += [f"Study {a.study} (all-case cores, seeds {', '.join(map(str, seeds))}). D = the core's learned case-case "
           "distance (model.t1.maintenance.case_case_distance: row = case as query, column = stored case with its own "
           "effective weights); the k-center rule covers a deleted case i by min_j D[i, j] over kept centres j. Mean "
           "pairwise distance uses (D + D^T)/2 off the diagonal. A keep set that is the selected centres (not their "
           "complement) spreads out: mean pairwise distance kept > deleted, and its covering radius is at most the "
           "random keep set's. J = Jaccard of keep sets: rerun of k-center on D vs the recorded set (must be 1), on "
           "D^T vs the recorded set.", "",
           "| task | K | kept spread > deleted (seeds) | radius <= random (seeds) | mean pair kept | mean pair deleted | "
           "radius kcenter | radius random | J(D rerun, rec) | J(D^T, rec) | max |D - D^T| | zero-distance share |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for (t, k), rs in sorted(by.items()):
        m = lambda f: float(np.mean([r[f] for r in rs]))  # noqa: E731
        md.append(f"| {t} | {k} | {sum(r['kept_spread_gt_deleted'] for r in rs)}/{len(rs)} | "
                  f"{sum(r['radius_le_random'] for r in rs)}/{len(rs)} | {m('kcenter_mean_pair_kept'):.4f} | "
                  f"{m('kcenter_mean_pair_deleted'):.4f} | {m('kcenter_radius'):.4f} | {m('random_radius'):.4f} | "
                  f"{m('J_rerunD_recorded'):.3f} | {m('J_rerunDT_recorded'):.3f} | {m('asymmetry_max'):.3g} | "
                  f"{m('zero_distance_share'):.4f} |")
    md += ["", "Masked cores (plan_full_r760 / handoff_newpol_r760 kcenter units) are not covered: their cores are the "
           "confirm_final masked winners, rebuilt only through tools/t1_run.py, which this tool does not use."]
    (od / "kcenter.md").write_text("\n".join(md) + "\n")
    print(f"wrote {od}/kcenter.md", file=sys.stderr)
    return completeness(od, comp, a.allow_missing)


# ============================================================================ B2: October confirmation on OpenML tasks


def restricted_endpoint(e: dict, keep: set, recompute_floor: bool = True) -> dict:
    """Pool one recorded endpoint's per-task log ratios over the tasks in ``keep`` (tools/t1_confirm_report.compare
    and pool: within-task variance floored at the smallest positive one of the pooled tasks, REML + Hartung-Knapp)."""
    from tools import t1_confirm_report as tcr
    per = [p for p in e["per_task"] if p["task"] in keep and p["n_seeds"] > 1]
    raw = np.array([p["within_var"] for p in per], dtype=np.float64)
    if recompute_floor:
        floor = float(raw[raw > 0].min()) if (raw > 0).any() else 1e-12
    else:
        floor = float(e["variance_floor"])
    pooled = tcr.pool([p["log_ratio"] for p in per], np.maximum(raw, floor))
    return {"k": pooled.k, **pooled.summary(), "variance_floor": floor, "p_one_sided": pooled.p_below(e["margin_log"]),
            "tasks": [p["task"] for p in per]}


def cmd_b2(a) -> int:
    import hashlib
    from tools import t1_confirm_report as tcr
    out = Path(a.out) / "b2"
    out.mkdir(parents=True, exist_ok=True)
    rpath = Path(a.report)
    if not rpath.is_file():
        raise SystemExit(f"{rpath} is missing")
    rep = json.loads(rpath.read_text())
    prereg = json.loads(PREREG.read_text())
    sha = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    comp = [{"part": "b2", "item": "prereg sha256", "status": "ok" if sha == rep["prereg_sha256"] else "prereg_differs",
             "detail": sha[:16]}]
    eps = rep["primary"]["endpoints"]
    all_tasks = {t["key"] for t in rep["tasks"]}
    openml = {t for t in all_tasks if tcr.is_openml(t.split("__", 1)[1])}
    groups = {t["key"]: t["group"] for t in rep["tasks"]}
    comp.append({"part": "b2", "item": f"OpenML tasks: {len(openml)}", "status": "ok" if len(openml) == 14 else
                 "unexpected_task_count", "detail": ";".join(sorted(openml))})
    rows = []
    for name, e in eps.items():
        full = restricted_endpoint(e, all_tasks, recompute_floor=False)
        same = abs(full["gmr"] - e["gmr"]) < 1e-9 and abs(full["p_one_sided"] - e["p_one_sided"]) < 1e-9
        comp.append({"part": "b2", "item": f"{name}: recorded pooling reproduced", "status": "ok" if same else
                     "does_not_reproduce", "detail": f"gmr {full['gmr']:.6f} vs {e['gmr']:.6f}"})
        for scope, keep in (("openml14", openml), ("openml14_legacy", {t for t in openml if groups[t] == "legacy"}),
                            ("openml14_transfer", {t for t in openml if groups[t] == "transfer"})):
            r = restricted_endpoint(e, keep)
            rows.append({"endpoint": name, "scope": scope, "test": e["test"], "reference": e["reference"], **r,
                         "recorded_all30_gmr": e["gmr"], "recorded_all30_p_holm": e["p_holm"]})
    prim = [r for r in rows if r["scope"] == "openml14"]
    adj = tcr.holm({r["endpoint"]: r["p_one_sided"] if math.isfinite(r["p_one_sided"]) else 1.0 for r in prim})
    for r in rows:
        r["p_holm"] = adj[r["endpoint"]] if r["scope"] == "openml14" else float("nan")
        spec = prereg["endpoints"][r["endpoint"]]
        if r["scope"] == "openml14":
            if spec["test"] == "superiority":
                r["supported"] = bool(r["p_holm"] <= tcr.ALPHA and r["gmr"] <= spec["gmr_max"])
            else:
                r["supported"] = bool(r["p_holm"] <= tcr.ALPHA)
    write_csv(out / "b2.csv", [{k: v for k, v in r.items() if k != "tasks"} for r in rows])
    md = header("October confirmation (E1-E3b) restricted to the 14 OpenML fixed-split tasks (B2)",
                f"Source: `{rpath}` (recorded per-task log ratios and within-task variances of the October report; "
                "declared deviation: not read from runs/).")
    md += ["Pooling as tools/t1_confirm_report.py (REML tau^2, Hartung-Knapp, one-sided p against the prereg margin; "
           "within-task variance floored at the smallest positive one of the pooled tasks), Holm over E1-E3b within "
           "the OpenML scope. Group rows are descriptive. E2's guards and the transfer check are not recomputed "
           "(their per-task inputs are in the report, but they are not part of this restriction).", "",
           "| endpoint | scope | tasks | GMR [95% CI] | one-sided upper | p one-sided | p Holm | supported | all 30 (recorded) |",
           "|---|---|---:|---|---:|---:|---:|---|---|"]
    for r in rows:
        md.append(f"| {r['endpoint']} | {r['scope']} | {r['k']} | {fmt(r['gmr'], 3)} [{fmt(r['gmr_ci95'][0], 3)}, "
                  f"{fmt(r['gmr_ci95'][1], 3)}] | {fmt(r['gmr_upper95_one_sided'], 3)} | {fmt(r['p_one_sided'])} | "
                  f"{fmt(r['p_holm'])} | {r.get('supported', '')} | {fmt(r['recorded_all30_gmr'], 3)}, p Holm "
                  f"{fmt(r['recorded_all30_p_holm'])} |")
    md += ["", "Wine-dedup row: not computed. It needs the per-query test predictions of the October units of "
           "regression__wine at seeds 40-49 (F and retrieval-only); the October rows were recorded on g234 before the "
           "run-unit conversion, and the run root's `confirm_repro_r760` is a later reproduction whose per-query "
           "records were not checked from accel. B3 (`dedup`) covers wine on the November units.",
           "Caveat: OpenML outer folds are fixed per seed, but seeds 40-49 may alias the development seeds' outer folds "
           "(fold = seed mod folds, repeat = (seed div folds) mod repeats); this restriction removes the per-seed "
           "re-split overlap of the non-OpenML tasks, not every possible reuse of a fold."]
    (out / "b2.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out}/b2.md", file=sys.stderr)
    return completeness(out, comp, a.allow_missing)


# ============================================================================ report and jobs


def cmd_report(a) -> int:
    out = Path(a.out)
    code = dedup_report(out, resolve_tasks(a.tasks), a.seeds, a.allow_missing) if (out / "dedup" / "units").is_dir() else 0
    parts = {"maintable": "maintable.md", "dedup": "dedup.md", "explain": "explain.md", "retain_ties": "retain_ties.md",
             "kcenter": "kcenter.md", "b2": "b2.md"}
    md = header("Small checks: index")
    md += ["| part | file | completeness (not ok) |", "|---|---|---|"]
    for part, f in parts.items():
        p = out / part / f
        c = out / part / "completeness.csv"
        bad = sum(1 for r in csv.DictReader(open(c)) if r["status"] != "ok") if c.is_file() else "-"
        md.append(f"| {part} | {'`' + str(p.relative_to(out)) + '`' if p.is_file() else 'not run'} | {bad} |")
    (out / "index.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out}/index.md", file=sys.stderr)
    return code


# seed-50 shapes (n_train, model input dim, n_test) read with the drivers' load_data on accel (insert_clean job
# estimates, /srv/joker/tmp/nnknn-wave2/insert/dims.json); used only for job estimates
SHAPES = {
    "classification__balance": (375, 4, 125), "classification__breast_cancer": (341, 30, 114),
    "classification__digits": (1077, 64, 360), "classification__iris": (90, 4, 30),
    "classification__tabarena_363614": (449, 83, 299), "classification__tabarena_363623": (2500, 73, 1666),
    "classification__tabarena_363626": (500, 61, 333), "classification__tabarena_363681": (3000, 120, 4228),
    "classification__tabarena_363702": (1595, 250, 1063), "classification__tabarena_363704": (2212, 229, 1474),
    "classification__tabarena_363711": (849, 345, 566), "classification__wine": (106, 13, 36),
    "classification__zebra": (66, 2, 22), "classification__zebra_special": (132, 2, 44),
    "regression__abalone": (2505, 10, 836), "regression__airfoil": (901, 5, 301), "regression__body_fat": (150, 10, 51),
    "regression__car": (3977, 7, 1326), "regression__diabets": (264, 10, 89),
    "regression__energy_efficiency": (460, 8, 154), "regression__student_performance": (389, 58, 130),
    "regression__tabarena_363625": (515, 8, 343), "regression__tabarena_363631": (3000, 26, 17980),
    "regression__tabarena_363675": (669, 11, 446), "regression__tabarena_363686": (3000, 16, 4592),
    "regression__tabarena_363693": (3000, 9, 15243), "regression__tabarena_363705": (3000, 81, 7087),
    "regression__wine": (3897, 11, 1300), "regression__yacht": (184, 6, 62),
}
CALIBRATION = 0.302  # tools/t1_retain_ac.py jobs (r760 / accel per-epoch speed), /srv/joker/tmp/nnknn-wave2/revret
DATA_LOAD_S = 15.0  # make_splits per (task, seed): OpenML cache parquet + preprocessing (upper side)
UNIT_LOAD_S = 3.0  # one small run unit (event parse + state file) on r760's disks (upper side)


def job_estimates() -> dict:
    """(est_seconds, mem_gb) per subcommand job; see the declaration's 'Job estimates'."""
    from tools import t1_retain_ac as rac
    reg = task_registry()
    rep = {t: rac.load_task(t)["params"]["representation"] for t in reg}
    dims = {t: (16 if rep[t] == "mlp" else SHAPES[t][1]) for t in reg}
    # kcenter: data load, 3 unit loads, core rebuild, audit (1 epoch-equivalent), D (1), two k-center reruns
    # (greedy: about n K^2 / 2 float copies each at ~2e8 per second), per seed
    kc = 0.0
    kc_mem = 0.0
    for t in reg:
        n = SHAPES[t][0]
        K = max(1, round(0.2 * n))
        epoch = rac.epoch_seconds(n, SHAPES[t][1], rep[t]) * CALIBRATION
        greedy = 2 * (n * K * K / 2) / 2e8
        kc += 3 * (DATA_LOAD_S + 4 * UNIT_LOAD_S + 3 * epoch + greedy)
        gb = 1.0 + 4 * 512 * n * dims[t] * 4 / 1e9 + 12 * n ** 2 * 8 / 1e9
        kc_mem = max(kc_mem, gb * 1.5)
    dedup = sum(3 * (DATA_LOAD_S + 8 * UNIT_LOAD_S) for _ in reg)
    explain = 2 * (DATA_LOAD_S + 6 * UNIT_LOAD_S + 60)
    maintable = 2700 * 0.02 + 87 * UNIT_LOAD_S + 120
    # retain-ties: ~6000 masked + ~3700 all-case policy/core units, ~0.6 s each (event parse); masked with 2 workers
    retain = 6000 * 0.6 / 2 + 3741 * 0.6 + 120
    return {"maintable": (maintable, 2), "dedup": (dedup, 4), "explain": (explain, 3), "retain-ties": (retain, 3),
            "kcenter": (kc, math.ceil(kc_mem)), "b2": (60, 1)}


def cmd_jobs(a) -> int:
    est = job_estimates()
    jobs = []
    for sub, (sec, gb) in est.items():
        argv = [a.python, "tools/t1_small_checks.py", sub]
        if sub == "retain-ties":
            argv += ["--workers", "2"]
        jobs.append({"name": f"smallchk_{sub.replace('-', '_')}", "cwd": a.cwd, "argv": argv,
                     "log": f"{a.logs}/small_checks_20261207/{sub}.log", "est_seconds": int(math.ceil(1.5 * sec / 10) * 10),
                     "mem_gb": float(gb)})
    jobs.append({"name": "smallchk_report", "cwd": a.cwd, "argv": [a.python, "tools/t1_small_checks.py", "report"],
                 "log": f"{a.logs}/small_checks_20261207/report.log", "est_seconds": 120, "mem_gb": 1.0,
                 "after": [j["name"] for j in jobs]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as fh:
        for j in jobs:
            fh.write(json.dumps(j) + "\n")
    total = sum(j["est_seconds"] for j in jobs) / 3600
    print(f"{len(jobs)} jobs -> {a.out}; {total:.2f} h estimated (one thread each, retain-ties uses 2 reader processes);"
          f" peak {max(j['mem_gb'] for j in jobs)} GB", file=sys.stderr)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, tasks=True, seeds=SEEDS):
        p.add_argument("--runs", default=None, help="run root (default $NNKNN_RUNS / NN-KNN/runs)")
        p.add_argument("--out", default=str(OUT), help="results base (default results/t1/small_checks_20261207)")
        p.add_argument("--allow-missing", action="store_true", help="exit 0 even when items are not ok")
        if tasks:
            p.add_argument("--tasks", nargs="+", default=task_registry())
        if seeds:
            p.add_argument("--seeds", nargs="+", type=int, default=list(seeds))

    p = sub.add_parser("maintable", help="C1")
    common(p, tasks=False)
    p.add_argument("--units", default=str(MAIN_UNITS))
    p.add_argument("--cbcdh-study", default=CBCDH_STUDY)
    p = sub.add_parser("dedup", help="B3")
    common(p)
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("explain", help="D1")
    common(p, seeds=None)
    p.set_defaults(tasks=list(EXPLAIN_TASKS))
    p.add_argument("--seed", type=int, default=50)
    p = sub.add_parser("retain-ties", help="G6(a)")
    common(p, tasks=False, seeds=None)
    p.add_argument("--study", default=RETAIN_STUDY)
    p.add_argument("--K", nargs="+", default=["0.2"], choices=["0.2", "0.5", "0.75"])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--reuse-dumps", default=None, help="directory holding units_allcase.jsonl / units_masked.jsonl")
    p = sub.add_parser("kcenter", help="G5")
    common(p, seeds=RETAIN_SEEDS)
    p.add_argument("--study", default=RETAIN_STUDY)
    p.add_argument("--K", nargs="+", default=["0.2"], choices=["0.2", "0.5", "0.75"])
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("b2", help="B2")
    common(p, tasks=False, seeds=None)
    p.add_argument("--report", default=str(OCT_REPORT))
    p = sub.add_parser("report", help="dedup summary and index")
    common(p)
    p = sub.add_parser("jobs", help="supervisor job list")
    p.add_argument("--out", required=True)
    p.add_argument("--cwd", default="/mnt/largedata/NN-KNN/neural-cbr")
    p.add_argument("--python", default="/mnt/largedata/NN-KNN/.venv/bin/python")
    p.add_argument("--logs", default="/mnt/largedata/NN-KNN/logs")
    a = ap.parse_args(argv)
    if getattr(a, "tasks", None) is not None:
        a.tasks = resolve_tasks(a.tasks)  # every name checked before anything is read
    fn = {"maintable": cmd_maintable, "dedup": cmd_dedup, "explain": cmd_explain, "retain-ties": cmd_retain_ties,
          "kcenter": cmd_kcenter, "b2": cmd_b2, "report": cmd_report, "jobs": cmd_jobs}[a.cmd]
    try:
        return fn(a)
    except Missing as exc:
        print(f"MISSING: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
