"""Read-only summary of the NN-kNN variants study ``nnknn_variants_20261201_r760`` (test seeds 50-52).

Exploratory, our choice, not a PI decision (configs/t1/nnknn_variants_20261201/DECLARATION.md). Two steps:

  dump    python tools/t1_nnknn_variants_summary.py dump --out <file.jsonl> [--runs <NN-KNN/runs>]
                 [--main-cache <paper_main_table units.jsonl>] [--git-head <sha>]
          reads only ``<runs>/t1``: every unit of the study (``<study>/<task>/<family>/evaluation/<cid>/s<seed>``,
          test row, split digest, n_test, training seconds, and from the unit's ``model`` state the epochs run and the
          best epoch), and, for context, the recorded test units of kNN, CatBoost, TabM, RF, ModernNCA, all-case F and
          pair-RF (F retrieval) through ``tools/t1_paper_main_table.dump`` (its cache: a copy of an earlier
          ``units.jsonl`` given by ``--main-cache`` lets it skip unchanged units). Writes ``--out`` and
          ``<out dir>/main/units.jsonl``, nothing else. One process, torch threads 1.
  report  python tools/t1_nnknn_variants_summary.py report --units <file.jsonl> [--out DIR]
          writes variants_summary.md and csv files to ``--out`` (default results/t1/nnknn_variants_20261201_r760).

Rules (exploratory, our choice, not a PI decision), the same as tools/t1_paper_main_table.py, whose helpers are
imported: error = 1 - accuracy from integer wrong counts (classification) or the RMSE of the train-standardised target;
a variant vs plain ``nnknn`` per task: d = mean over seeds of e_variant - e_nnknn, classification ties exactly on the
summed wrong counts (as fractions of n_test), regression ties when |d| <= 1e-9, the variant wins when d < 0;
GMR = exp(mean of per-task mean log((e_A + eps) / (e_B + eps))), eps = 0.5 / n_test (classification) or 0
(regression), < 1 = the variant is better; Wilcoxon signed-rank (two-sided, zero_method wilcox) over the per-task log
ratios; Holm within one scope over the variants (each variant paired only on the tasks where it ran).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import t1_paper_main_table as tpm  # noqa: E402

STUDY = "nnknn_variants_20261201_r760"
DEFAULT_OUT = REPO / "results" / "t1" / STUDY
SEEDS = tpm.SEEDS
CHOICE = tpm.CHOICE
PLAIN = "nnknn"
VARIANTS = ("nnknn_emb", "nnknn_ens", "nnknn_samp", "nnknn_ts", "nnknn_plus")
FAMILIES = (PLAIN,) + VARIANTS
RANK5 = (PLAIN, "nnknn_emb", "nnknn_ens", "nnknn_samp", "nnknn_plus")
CONTEXT = ("catboost", "modernnca", "tabm", "rf", "knn", "F", "pairrf_F")
CONTEXT_DUMP = ("F", "knn", "catboost", "tabm", "rf", "modernnca", "pairrf_F", "pairrf_core")  # pairrf_core: diabetes F
ZEBRA = {"classification__zebra", "classification__zebra_special"}
# DECLARATION: the 11 tasks with a categorical column (nnknn_ts runs only there); checked against the units
CATEGORICAL = {"classification__tabarena_363614", "classification__tabarena_363626", "regression__student_performance",
               "regression__tabarena_363675", "classification__tabarena_363702", "classification__tabarena_363704",
               "classification__tabarena_363681", "classification__tabarena_363623", "classification__tabarena_363711",
               "regression__tabarena_363686", "regression__tabarena_363631"}
NO_NUMERIC = {"classification__tabarena_363702"}  # nnknn_emb equals plain there and was not run
SWITCHES = {"nnknn_emb": ("emb_bins",), "nnknn_ens": ("ens_members",), "nnknn_samp": ("sample_rate",),
            "nnknn_ts": ("ts_prior_weight",),
            "nnknn_plus": ("emb_bins", "ens_members", "sample_rate", "ts_prior_weight")}
LABEL = {"nnknn": "nnknn (plain)", "nnknn_emb": "emb", "nnknn_ens": "ens", "nnknn_samp": "samp", "nnknn_ts": "ts",
         "nnknn_plus": "plus"}
tpm.LABEL.update({k: v for k, v in LABEL.items() if k not in tpm.LABEL})


def expected_tasks(family: str, tasks) -> list[str]:
    """Tasks a family was declared to run on."""
    if family == "nnknn_ts":
        return sorted(t for t in tasks if t in CATEGORICAL)
    if family == "nnknn_emb":
        return sorted(t for t in tasks if t not in NO_NUMERIC)
    return sorted(tasks)


# ============================================================================ dump


def _set_threads() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    import torch
    torch.set_num_threads(1)


def variant_jobs(t1: Path, study: str = STUDY, seeds=SEEDS) -> list[dict]:
    jobs = []
    for p in sorted(glob.glob(str(t1 / study / "*" / "*" / "evaluation" / "*" / "s*"))):
        rel = os.path.relpath(p, t1)
        if tpm._embargoed(rel) or tpm._leaf_seed(rel) not in seeds:
            continue
        path = Path(p)
        if not path.is_dir() or not tpm._event_files(path):
            continue
        fam = rel.split("/")[2]
        jobs.append({"method": fam, "role": "test", "rel": rel, "path": str(path)})
    return jobs


def _scal(d) -> dict:
    return {k: v for k, v in (d or {}).items() if isinstance(v, (int, float, str, bool)) or v is None}


def read_variant_unit(job: dict) -> dict:
    """tpm.read_unit's line plus training seconds, parameters and the fit record (epochs) of the model state."""
    from model.common.tracking import load_run
    from model.t1.records import unordered
    line = tpm.read_unit(job)
    line["source"] = "variants"
    if line.get("status") != "complete" or line.get("kind") != "trial":
        return line
    data = load_run(Path(job["path"]), arrays=False)
    tr = unordered(data._single["trial"])
    line["extra"] = {k: tr.get(k) for k in ("training_seconds", "inference_seconds", "training_case_count",
                                            "active_case_count", "family")}
    line["parameters"] = tr.get("parameters")
    try:
        st = data.load_state("model")
        info = st.get("info") or {}
        hist = info.get("history")
        spec = info.get("spec") or {}
        ts = spec.get("ts") if isinstance(spec, dict) else None
        line["fit"] = {"best_epoch": info.get("best_epoch"), "epochs_run": info.get("epochs_run"),
                       "history_len": len(hist) if isinstance(hist, list) else None,
                       "best_val": None if info.get("best_val") is None else float(info["best_val"]),
                       "epochs_budget": (info.get("core") or {}).get("epochs"),
                       "patience": (info.get("core") or {}).get("patience"),
                       "spec": {**_scal(spec), "ts_groups": None if not ts else len(ts.get("groups") or []),
                                "ts_width": None if not ts else ts.get("width")} if spec else None}
    except Exception as exc:  # recorded, not fatal: the test error does not need the state
        line["fit"] = {"error": f"{type(exc).__name__}: {exc}"}
    return line


def dump(runs: Path, out: Path, main_cache: Path | None = None, git_head: str | None = None,
         study: str = STUDY) -> dict:
    _set_threads()
    runs, out = Path(runs), Path(out)
    t1 = runs / "t1"
    if not (t1 / study).is_dir():
        raise FileNotFoundError(f"{t1 / study} does not exist")
    for bad in (runs, REPO / "results"):
        if out.resolve().is_relative_to(bad.resolve()):
            raise ValueError(f"--out {out} lies under {bad}: write elsewhere (read-only on runs/ and results/)")
    tpm._git_head = lambda: git_head or ""  # no git process on the host the units are on
    out.parent.mkdir(parents=True, exist_ok=True)
    main = out.parent / "main"
    main.mkdir(exist_ok=True)
    if main_cache and not (main / "units.jsonl").exists():
        shutil.copyfile(main_cache, main / "units.jsonl")  # cache only: unchanged units are not read again
    ctx = tpm.dump(runs, main, workers=1, methods=list(CONTEXT_DUMP))
    ctx_lines = [x for x in tpm.load_lines(main / "units.jsonl") if x.get("kind") != "meta"]
    jobs = variant_jobs(t1, study)
    print(f"{len(jobs)} variant units", file=sys.stderr, flush=True)
    meta = {"kind": "meta", "run_root": str(runs.resolve()), "study": study, "git_head": git_head or "",
            "seeds": list(SEEDS), "context_methods": list(CONTEXT_DUMP), "context_dump": ctx,
            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    partial = out.with_name(out.name + ".partial")
    with open(partial, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for x in ctx_lines:
            f.write(json.dumps({**x, "source": "context"}, default=str) + "\n")
        for i, j in enumerate(jobs, 1):
            x = read_variant_unit(j)
            f.write(json.dumps(x, default=str) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {x['status']} {x['rel']}", file=sys.stderr, flush=True)
    os.replace(partial, out)
    return {"variant_units": len(jobs), "context_lines": len(ctx_lines)}


# ============================================================================ report: pure functions


def build_variants(lines: list[dict], tasks: dict, seeds=SEEDS):
    """Per (family, task): seed -> rec (as tpm.build); the unusable units; extra info per unit. Splits are NOT
    checked here (split_check reports them; nothing is dropped)."""
    cells, not_complete, info = defaultdict(dict), [], {}
    for x in lines:
        if x.get("kind") == "meta" or x.get("source") != "variants":
            continue
        if tpm._leaf_seed(x["rel"]) not in seeds:
            continue
        why = tpm._valid_test_unit(x)
        if why is None and x.get("task_type") is None:
            x["task_type"] = x["task"].split("__", 1)[0]
        e = tpm.unit_error(x) if why is None else None
        if why is None and e is None:
            why = "no test value"
        if why is not None:
            not_complete.append({"method": x["method"], "rel": x["rel"], "status": x["status"], "kind": x["kind"],
                                 "reason": why})
            continue
        task, s = x["task"], int(x["seed"])
        if task not in tasks:
            not_complete.append({"method": x["method"], "rel": x["rel"], "status": x["status"], "kind": x["kind"],
                                 "reason": "task outside the 29"})
            continue
        if f"{x['task_type']}__{x.get('dataset_name')}" != task and x.get("dataset_name"):
            raise ValueError(f"{x['rel']}: dataset {x.get('dataset_name')} is not its task dir")
        err, raw, wrong = e
        if s in cells[x["method"], task]:
            raise ValueError(f"two units for {x['method']} {task} s{s}")
        cells[x["method"], task][s] = {"err": err, "raw": raw, "wrong": wrong,
                                      "n": None if x.get("n_test") is None else int(x["n_test"]),
                                      "split": x.get("split_sha256"), "rel": x["rel"], "cid": x.get("candidate_id"),
                                      "study": x["rel"].split("/")[0]}
        info[x["method"], task, s] = {"parameters": x.get("parameters"), "fit": x.get("fit") or {},
                                      "extra": x.get("extra") or {}}
    return cells, not_complete, info


def split_check(cells, ref: str, others, seeds=SEEDS) -> list[dict]:
    """Every unit of ``others`` against ``ref`` at the same (task, seed): split digest and n_test. A unit whose
    digest is None (pair-RF: another encoding) is checked on n_test only. Missing ref units are reported too."""
    rows = []
    tasks = sorted({t for (m, t) in cells if m in others})
    for m in others:
        for t in tasks:
            for s in seeds:
                u = cells.get((m, t), {}).get(s)
                if u is None:
                    continue
                r = cells.get((ref, t), {}).get(s)
                if r is None:
                    rows.append({"method": m, "task": t, "seed": s, "problem": f"no {ref} unit", "rel": u["rel"]})
                    continue
                if u["split"] is not None and r["split"] is not None and u["split"] != r["split"]:
                    rows.append({"method": m, "task": t, "seed": s, "problem": "split digest differs",
                                 "rel": u["rel"], "detail": f"{u['split'][:12]} vs {r['split'][:12]}"})
                if u["split"] is None and m in VARIANTS + (PLAIN,):
                    rows.append({"method": m, "task": t, "seed": s, "problem": "no split digest", "rel": u["rel"]})
                if u["n"] != r["n"]:
                    rows.append({"method": m, "task": t, "seed": s, "problem": "n_test differs", "rel": u["rel"],
                                 "detail": f"{u['n']} vs {r['n']}"})
    return rows


def parameter_check(info, tasks, seeds=SEEDS) -> list[dict]:
    """A variant's parameters must be the plain unit's parameters plus exactly its switches."""
    rows = []
    for (m, t, s), v in sorted(info.items()):
        if m == PLAIN:
            continue
        p, ref = v.get("parameters"), (info.get((PLAIN, t, s)) or {}).get("parameters")
        if p is None or ref is None:
            continue
        base = {k: x for k, x in p.items() if k not in SWITCHES[m]}
        if base != ref or set(p) - set(ref) != set(SWITCHES[m]):
            rows.append({"method": m, "task": t, "seed": s, "problem": "parameters are not plain + switches",
                         "detail": json.dumps({"variant": p, "plain": ref}, sort_keys=True, default=str)})
    return rows


def identical_to_plain(cells, family: str, task: str, seeds=SEEDS) -> bool:
    """Every seed's raw test error equal to the plain unit's (to the float)."""
    a, b = cells.get((family, task)), cells.get((PLAIN, task))
    return bool(tpm.complete(a, seeds) and tpm.complete(b, seeds) and all(a[s]["raw"] == b[s]["raw"] for s in seeds))


def variant_scopes(tasks: dict) -> dict[str, list[str]]:
    sc = {k: v for k, v in tpm.scopes(tasks).items() if k != "tabpfn24"}
    sc["no_zebra"] = [t for t in sc["all"] if t not in ZEBRA]
    sc["categorical11"] = [t for t in sc["all"] if t in CATEGORICAL]
    sc["no_categorical18"] = [t for t in sc["all"] if t not in CATEGORICAL]
    return sc


def variant_pairwise(cells, tasks: dict, seeds=SEEDS, variants=VARIANTS) -> list[dict]:
    """Each variant (A) vs plain nnknn (B) per scope; Holm over the variants of a scope that have a finite p."""
    rows = []
    for scope, tl in variant_scopes(tasks).items():
        fam = [tpm.compare(cells, tasks, v, PLAIN, tl, seeds) for v in variants]
        adj = tpm.holm({i: r["p"] for i, r in enumerate(fam) if r["tasks_paired"] and math.isfinite(r["p"])})
        for i, r in enumerate(fam):
            if not r["tasks_paired"]:
                continue
            rows.append({"scope": scope, **{k: v for k, v in r.items() if k != "per_task"},
                         "p_holm": adj.get(i, float("nan")), "holm_family_size": len(adj)})
    return rows


def per_task_rows(cells, tasks: dict, families=FAMILIES, seeds=SEEDS) -> list[dict]:
    rows = []
    for t in sorted(tasks):
        means = {}
        for m in families:
            c = cells.get((m, t), {})
            errs = [c[s]["err"] for s in seeds if s in c]
            rows.append({"task": t, "group": tasks[t]["group"], "task_type": tasks[t]["task_type"], "method": m,
                         "n_seeds": len(errs), "complete": len(errs) == len(seeds),
                         "mean": statistics.fmean(errs) if errs else float("nan"),
                         "sd": statistics.stdev(errs) if len(errs) > 1 else float("nan"),
                         "n_test": ";".join(str(c[s]["n"]) for s in seeds if s in c),
                         **{f"err_s{s}": c[s]["err"] if s in c else "" for s in seeds},
                         **{f"wrong_s{s}": c[s]["wrong"] if s in c and c[s]["wrong"] is not None else "" for s in seeds},
                         "identical_to_plain": identical_to_plain(cells, m, t, seeds) if m != PLAIN else ""})
            if len(errs) == len(seeds):
                means[m] = round(rows[-1]["mean"], 12)
        best = min(means.values()) if means else None
        for r in rows[-len(families):]:
            r["best"] = r["complete"] and means.get(r["method"]) == best
            r["d_vs_plain"] = (r["mean"] - rows[-len(families)]["mean"]) if r["method"] != PLAIN and r["complete"] \
                and rows[-len(families)]["complete"] else float("nan")
    return rows


# ============================================================================ report


def _f(x, nd=4) -> str:
    return tpm._fmt(x) if nd == 4 else ("nan" if x is None or not math.isfinite(x) else f"{x:.{nd}f}")


def report(units: Path, out: Path, prereg: Path = tpm.PREREG, seeds=SEEDS) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = tpm.load_tasks(prereg)
    lines = tpm.load_lines(units)
    meta = next((x for x in lines if x.get("kind") == "meta"), {})
    cells, not_complete, info = build_variants(lines, tasks, seeds)
    ctx_lines = [x for x in lines if x.get("source") == "context"]
    ctx_cells = {}
    ctx_note = ""
    if ctx_lines:
        cc, ctx_nc, _outside, _nosplit = tpm.build(ctx_lines, tasks, seeds)
        ctx_cells = {k: v for k, v in cc.items() if k[0] in CONTEXT}
        ctx_note = f"{len(ctx_nc)} context units not complete or unusable"
    allc = {**cells, **ctx_cells}

    # ---- 1. completeness and checks
    comp = []
    for m in FAMILIES:
        exp_t = expected_tasks(m, tasks)
        found = sum(len(cells.get((m, t), {})) for t in tasks)
        cells_full = sum(tpm.complete(cells.get((m, t)), seeds) for t in exp_t)
        unexpected = sorted(t for t in tasks if cells.get((m, t)) and t not in exp_t)
        missing = sorted(t for t in exp_t if not tpm.complete(cells.get((m, t)), seeds))
        comp.append({"family": m, "tasks_expected": len(exp_t), "units_expected": len(exp_t) * len(seeds),
                     "units_complete": found, "tasks_complete": cells_full,
                     "units_unusable": sum(r["method"] == m for r in not_complete),
                     "tasks_missing": ";".join(missing), "tasks_unexpected": ";".join(unexpected)})
    tpm._write_csv(out / "completeness.csv", comp)
    sc_rows = split_check(cells, PLAIN, VARIANTS, seeds)
    sc_ctx = split_check(allc, PLAIN, CONTEXT, seeds) if ctx_cells else []
    pc_rows = parameter_check(info, tasks, seeds)
    tpm._write_csv(out / "split_check.csv", sc_rows + sc_ctx + pc_rows,
                   ["method", "task", "seed", "problem", "rel", "detail"])
    tpm._write_csv(out / "units_not_complete.csv", not_complete, ["method", "rel", "status", "kind", "reason"])
    ts_tasks = {t for (m, t) in cells if m == "nnknn_ts"}
    cat_mismatch = sorted(ts_tasks ^ (CATEGORICAL & set(tasks)))
    plus_ts = defaultdict(set)  # does the plus unit carry target statistics?
    for (m, t, s), v in info.items():
        if m == "nnknn_plus":
            spec = (v["fit"] or {}).get("spec") or {}
            plus_ts[t].add(spec.get("ts_groups") is not None)
    plus_ts_mismatch = sorted(t for t, v in plus_ts.items() if v != {t in CATEGORICAL})
    ident = [(m, t) for m in VARIANTS for t in sorted(tasks) if identical_to_plain(cells, m, t, seeds)]

    # ---- 2. per task
    pt = per_task_rows(cells, tasks, FAMILIES, seeds)
    tpm._write_csv(out / "per_task.csv", pt)

    # ---- 3. pairwise
    pw = variant_pairwise(cells, tasks, seeds)
    tpm._write_csv(out / "pairwise.csv", pw, ["scope", "A", "B", "tasks_paired", "tasks_in_scope", "wins", "ties",
                                              "losses", "wtl", "wtl_p1compat", "gmr", "gmr_p1compat", "n_nonfinite",
                                              "wilcoxon_stat", "n_nonzero", "p", "p_holm", "holm_family_size"])

    # ---- 4. ranks
    sc = variant_scopes(tasks)
    rank_sets = {"R5_all": (list(RANK5), sc["all"]),
                 "R6_categorical": (list(RANK5) + ["nnknn_ts"], sc["categorical11"])}
    rk = tpm.ranks(cells, tasks, rank_sets, seeds)
    tpm._write_csv(out / "ranks.csv", rk)

    # ---- 5. context
    ctx_rows = []
    best_v = None
    if ctx_cells:
        allrow = {r["A"]: r for r in pw if r["scope"] == "all"}
        cand = [v for v in VARIANTS if v in allrow and math.isfinite(allrow[v]["gmr"]) and allrow[v]["tasks_paired"] == len(sc["all"])]
        best_v = min(cand, key=lambda v: allrow[v]["gmr"]) if cand else None
        for a in FAMILIES:
            for b in CONTEXT:
                for scope in ("all", "classification", "regression"):
                    r = tpm.compare(allc, tasks, a, b, sc[scope], seeds)
                    ctx_rows.append({"scope": scope, "A": a, "B": b, "best_variant": a == best_v,
                                     **{k: r[k] for k in ("tasks_paired", "tasks_in_scope", "wins", "ties", "losses",
                                                          "wtl", "gmr", "n_nonfinite")}})
        tpm._write_csv(out / "context.csv", ctx_rows)

    # ---- 6. epochs and fit seconds
    ep_rows = []
    odd_epochs = []
    for m in FAMILIES:
        vals = [v for (mm, t, s), v in info.items() if mm == m]
        hl = [v["fit"].get("history_len") for v in vals if v["fit"].get("history_len") is not None]
        be = [v["fit"].get("best_epoch") for v in vals if v["fit"].get("best_epoch") is not None]
        er = [v["fit"].get("epochs_run") for v in vals if v["fit"].get("epochs_run") is not None]
        secs = [v["extra"].get("training_seconds") for v in vals if v["extra"].get("training_seconds") is not None]
        budget = {v["fit"].get("epochs_budget") for v in vals}
        pat = {v["fit"].get("patience") for v in vals}
        cap = sum(1 for v in vals if v["fit"].get("epochs_run") is not None
                  and v["fit"].get("epochs_run") == v["fit"].get("epochs_budget"))
        errs = sum(1 for v in vals if "error" in v["fit"])
        gaps = [v["fit"]["epochs_run"] - v["fit"]["best_epoch"] for v in vals
                if v["fit"].get("epochs_run") is not None and v["fit"].get("best_epoch") is not None]
        for (mm, t, s), v in sorted(info.items()):
            f = v["fit"]
            if mm != m or f.get("epochs_run") is None or f.get("best_epoch") is None:
                continue
            g = f["epochs_run"] - f["best_epoch"]
            if f["epochs_run"] != f.get("epochs_budget") and g != (f.get("patience") or 0) + 1:
                odd_epochs.append({"family": m, "task": t, "seed": s, "best_epoch": f["best_epoch"],
                                   "epochs_run": f["epochs_run"], "history_len": f.get("history_len")})
        ep_rows.append({"family": m, "units": len(vals), "units_without_fit_record": errs,
                        "mean_epochs_run": statistics.fmean(er) if er else float("nan"),
                        "mean_history_len": statistics.fmean(hl) if hl else float("nan"),
                        "mean_best_epoch": statistics.fmean(be) if be else float("nan"),
                        "median_best_epoch": statistics.median(be) if be else float("nan"),
                        "units_at_epoch_budget": cap, "epochs_budget": ";".join(map(str, sorted(budget, key=str))),
                        "patience": ";".join(map(str, sorted(pat, key=str))),
                        "min_gap_run_minus_best": min(gaps) if gaps else "", "max_gap_run_minus_best": max(gaps) if gaps else "",
                        "mean_fit_seconds": statistics.fmean(secs) if secs else float("nan"),
                        "median_fit_seconds": statistics.median(secs) if secs else float("nan"),
                        "max_fit_seconds": max(secs) if secs else float("nan"),
                        "total_fit_hours": sum(secs) / 3600 if secs else float("nan")})
    tpm._write_csv(out / "epochs.csv", ep_rows)
    tpm._write_csv(out / "epochs_unexpected.csv", odd_epochs,
                   ["family", "task", "seed", "best_epoch", "epochs_run", "history_len"])

    # ---- markdown
    md = [f"# NN-kNN variants vs plain NN-kNN (study {meta.get('study', STUDY)}, test seeds {', '.join(map(str, seeds))})",
          "",
          f"**Exploratory, our choice, not a PI decision.** Read-only summary of recorded run units, generated by "
          f"tools/t1_nnknn_variants_summary.py (report at git {tpm._git_head()[:12]}; units dumped on "
          f"{meta.get('run_root', '?')} at {meta.get('written', '?')}, code {meta.get('git_head', '')[:12]}).",
          "",
          "- Test seeds 50, 51, 52. These seeds have been used before (the main table, the baselines and earlier "
          "handoff runs report them), so they are not fresh held-out seeds.",
          "- Every family runs the task's plain `nnknn` grid winner, a **masked core** (`pre_topk_mask` true, top-k "
          "softmax), not the all-case F model of the main table.",
          "- **The variants are not tuned**: each is the plain winner with one switch on (emb 8 bins, ens 4 members, "
          "samp 30% candidates, ts prior weight 1; plus = all of them), `selection: fixed`.",
          "- **`nnknn_ts` and `nnknn_plus` (on the 11 categorical tasks) have a train/test mismatch**: stored cases carry "
          "full-train target statistics, a training query its ordered statistic. This can only lower their test "
          "result: a gain is real, a null or a loss is inconclusive.",
          "- Variants use the matrix-form retrieval, plain `nnknn` its elementwise code: they also differ by float "
          "rounding. `nnknn_emb` was not run on classification__tabarena_363702 (no numeric column: it equals plain).",
          "- Error: classification 1 - accuracy (integer wrong counts), regression RMSE of the train-standardised "
          "target; lower is better. Ties: classification exact on summed wrong counts, regression |d| <= 1e-9. "
          "GMR < 1 = the variant is better. Holm within each scope over the variants.",
          ""]

    md += ["## 1. Completeness and checks", "",
           "| family | tasks expected | units expected | units complete | tasks complete | units unusable | tasks missing |",
           "|---|---|---|---|---|---|---|"]
    for r in comp:
        md.append(f"| {r['family']} | {r['tasks_expected']} | {r['units_expected']} | {r['units_complete']} | "
                  f"{r['tasks_complete']} | {r['units_unusable']} | {r['tasks_missing'] or '-'} |")
    n_var = sum(r["units_complete"] for r in comp)
    md += ["", f"- Units complete in total: {n_var} (expected {sum(r['units_expected'] for r in comp)}). "
           f"Unusable units: {len(not_complete)} (units_not_complete.csv).",
           f"- Split check, every variant unit vs the plain `nnknn` unit of the same (task, seed), split digest and "
           f"n_test: **{len(sc_rows)} problem(s)**" + (": " + "; ".join(f"{r['method']} {r['task']} s{r['seed']} "
                                                       f"{r['problem']} {r.get('detail', '')}" for r in sc_rows[:20])
                                                      if sc_rows else "") + ".",
           f"- Parameter check (variant = plain parameters + its switches only): **{len(pc_rows)} problem(s)**"
           + (": " + "; ".join(f"{r['method']} {r['task']} s{r['seed']}" for r in pc_rows[:20]) if pc_rows else "") + ".",
           f"- Tasks of `nnknn_ts` vs the declared 11 categorical tasks: "
           + (f"**differ: {', '.join(cat_mismatch)}**" if cat_mismatch else "identical") + ". `nnknn_plus` units "
           "carrying target statistics exactly on those 11: " + (f"**no: {', '.join(plus_ts_mismatch)}**"
                                                                  if plus_ts_mismatch else "yes") + ".",
           "- Variant cells identical to plain on every seed (raw test error equal): "
           + (", ".join(f"{m} on {t}" for m, t in ident) if ident else "none") + ".",
           ("- Context units: split digest / n_test vs the plain `nnknn` unit of the same (task, seed): "
            f"**{len(sc_ctx)} problem(s)**" + (": " + "; ".join(f"{r['method']} {r['task']} s{r['seed']} "
                                                f"{r['problem']}" for r in sc_ctx[:20]) if sc_ctx else "")
            + f" (pair-RF digests use another encoding: n_test only). {ctx_note}.") if ctx_cells else
           "- Context units: not in the dump.",
           ""]

    md += ["## 2. Per-task test error (mean ± sd over 3 seeds; best of the row in bold; - not run)", ""]
    for tt in ("classification", "regression"):
        md += [f"### {tt}", "", "| task | group | " + " | ".join(LABEL[m] for m in FAMILIES) + " |",
               "|---|---|" + "---|" * len(FAMILIES)]
        for t in sorted((t for t in tasks if tasks[t]["task_type"] == tt), key=lambda k: (tasks[k]["group"], k)):
            rc = {r["method"]: r for r in pt if r["task"] == t}
            cs = []
            for m in FAMILIES:
                r = rc[m]
                if not r["n_seeds"]:
                    cs.append("-")
                    continue
                txt = f"{r['mean']:.4f}" + (f"±{r['sd']:.4f}" if math.isfinite(r["sd"]) else "")
                if not r["complete"]:
                    txt += f" (n={r['n_seeds']})"
                elif r["best"]:
                    txt = f"**{txt}**"
                cs.append(txt)
            md.append(f"| {t.split('__', 1)[1]} | {tasks[t]['group']} | " + " | ".join(cs) + " |")
        md.append("")

    md += ["## 3. Each variant vs plain nnknn", "",
           "Scopes: all, classification, regression, legacy, transfer, no_zebra (all without zebra and zebra_special), "
           "categorical11 (the 11 tasks with a categorical column), no_categorical18. A variant is paired only on the "
           "tasks where it ran (tasks column: paired/in scope). Holm family = the variants of one scope.", "",
           "| scope | variant | tasks | W/T/L | GMR | Wilcoxon p | Holm p | Holm family |", "|---|---|---|---|---|---|---|---|"]
    for r in pw:
        md.append(f"| {r['scope']} | {LABEL[r['A']]} | {r['tasks_paired']}/{r['tasks_in_scope']} | {r['wtl']} | "
                  f"{_f(r['gmr'])} | {_f(r['p'])} | {_f(r['p_holm'])} | {r['holm_family_size']} |")
    md.append("")

    md += ["## 4. Mean rank (1 = lowest error; ties averaged; tasks where every family of the set is complete)", "",
           "| rank set | tasks used | " + " | ".join(LABEL[m] for m in RANK5 + ("nnknn_ts",)) + " | Friedman p |",
           "|---|---|" + "---|" * (len(RANK5) + 1) + "---|"]
    for name in rank_sets:
        rr = {r["method"]: r for r in rk if r["rank_set"] == name}
        a = next(iter(rr.values()))
        md.append(f"| {name} | {a['tasks_used']}/{a['tasks_in_scope']} | "
                  + " | ".join(_f(rr[m]["mean_rank"]) if m in rr else "" for m in RANK5 + ("nnknn_ts",))
                  + f" | {_f(a['friedman_p'])} |")
    dropped = {r["rank_set"]: r["tasks_dropped"] for r in rk}
    md += ["", "Tasks dropped: " + "; ".join(f"{k}: {v or 'none'}" for k, v in dropped.items()) + ".", ""]

    md += ["## 5. Context: against the recorded other methods (CONTEXT ONLY)", ""]
    if ctx_cells:
        md += ["**Context, not a matched comparison**: the other methods have their own model-family protocol (their "
               "own grids, frozen winners, all-case F with its own adaptation, pair-RF on the F retrieval). Same tasks, "
               "same splits (checked above), same seeds 50-52. W/T/L and GMR only, no tests. A = the NN-kNN family, "
               "B = the other method; GMR < 1 = A better. "
               + (f"Best variant (marked *) = the variant with the lowest GMR vs plain over all 29 tasks in section 3 "
                  f"(chosen on these test results, so context only): **{LABEL[best_v]}**." if best_v else
                  "No variant ran on all 29 tasks: no best variant marked."), ""]
        md += ["| scope | A | " + " | ".join(tpm.LABEL[b] for b in CONTEXT) + " |", "|---|---|" + "---|" * len(CONTEXT)]
        for scope in ("all", "classification", "regression"):
            for a in FAMILIES:
                rr = {r["B"]: r for r in ctx_rows if r["scope"] == scope and r["A"] == a}
                md.append(f"| {scope} | {LABEL[a]}{' *' if a == best_v else ''} | "
                          + " | ".join(f"{rr[b]['wtl']} ({rr[b]['tasks_paired']}) GMR {_f(rr[b]['gmr'])}" for b in CONTEXT)
                          + " |")
        md.append("")
    else:
        md += ["The context units were not in the dump: section omitted.", ""]

    md += ["## 6. Epochs and fit seconds (from the units' model state and trial row)", "",
           "| family | units | mean epochs run (history length) | mean / median best epoch | units at the epoch budget | "
           "run - best epoch (min..max) | mean / median / max fit s | total fit h |", "|---|---|---|---|---|---|---|---|"]
    for r in ep_rows:
        md.append(f"| {r['family']} | {r['units']} | {_f(r['mean_history_len'], 1)} | {_f(r['mean_best_epoch'], 1)} / "
                  f"{_f(r['median_best_epoch'], 1)} | {r['units_at_epoch_budget']} | {r['min_gap_run_minus_best']}.."
                  f"{r['max_gap_run_minus_best']} | {_f(r['mean_fit_seconds'], 0)} / {_f(r['median_fit_seconds'], 0)} / "
                  f"{_f(r['max_fit_seconds'], 0)} | {_f(r['total_fit_hours'], 2)} |")
    md += ["", f"- Epoch budget / patience recorded (all families): {', '.join(sorted({r['epochs_budget'] for r in ep_rows}))} / "
           f"{', '.join(sorted({r['patience'] for r in ep_rows}))}. Fit seconds = the trial's training_seconds (data "
           "loading, fit and the validation prediction), one torch thread, r760.",
           f"- Units whose epochs run is neither the budget nor best epoch + patience + 1: {len(odd_epochs)} "
           "(epochs_unexpected.csv).", ""]
    (out / "variants_summary.md").write_text("\n".join(md) + "\n")
    summary = {"choice": CHOICE, "git_head": tpm._git_head(), "dump_meta": meta, "seeds": list(seeds),
               "completeness": comp, "split_problems": sc_rows, "context_split_problems": sc_ctx,
               "parameter_problems": pc_rows, "categorical_mismatch": cat_mismatch,
               "plus_ts_mismatch": plus_ts_mismatch, "identical_to_plain": ident, "pairwise": pw, "ranks": rk,
               "best_variant_context": best_v, "context": ctx_rows, "epochs": ep_rows,
               "epochs_unexpected": odd_epochs, "units_not_complete": not_complete}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {out}/variants_summary.md", file=sys.stderr)
    return summary


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--runs", default=None, help="run root (default: model.common.tracking.runs_root())")
    d.add_argument("--out", required=True, help="jsonl to write (never under runs/ or results/)")
    d.add_argument("--main-cache", default=None, help="an earlier tools/t1_paper_main_table.py units.jsonl (cache)")
    d.add_argument("--git-head", default=None, help="code commit recorded in the dump (no git call is made)")
    d.add_argument("--study", default=STUDY)
    r = sub.add_parser("report")
    r.add_argument("--units", required=True)
    r.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    if a.cmd == "dump":
        from model.common.tracking import runs_root
        print(json.dumps(dump(runs_root(a.runs), Path(a.out), Path(a.main_cache) if a.main_cache else None,
                              a.git_head, a.study)), file=sys.stderr)
    else:
        report(Path(a.units), Path(a.out))


if __name__ == "__main__":
    main()
