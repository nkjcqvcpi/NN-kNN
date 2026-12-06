"""Read-only summary of the all-case audit-fix study ``allcase_fix_20261206_r760`` (test seeds 50-52).

Exploratory, our choice, not a PI decision (configs/t1/allcase_fix_20261206/DECLARATION.md). Two steps:

  dump    python tools/t1_allcase_fix_summary.py dump --out <file.jsonl> [--runs <NN-KNN/runs>]
                 [--main-cache <paper_main_table units.jsonl>] [--git-head <sha>] [--no-context]
          reads only ``<runs>/t1``: every evaluation unit of the study (``<study>/<task>/<family>/evaluation/<cid>/s<seed>``:
          test row, split digest, n_test, test NLL, the unit's ``allcase_fix_diagnostics``, training seconds, and from
          its ``model`` state the epochs run, best epoch and training-loop counts) and, unless --no-context, the
          recorded test units of the all-case retrieval-only arm of handoff_allcaseF_r760 (the recorded all-case core,
          pre-adaptation output), all-case F, kNN, CatBoost, TabM, RF and ModernNCA through
          ``tools/t1_paper_main_table.dump`` (its cache: a copy of an earlier ``units.jsonl`` given by --main-cache).
          Writes ``--out`` and ``<out dir>/main/units.jsonl``, nothing else. One process, torch threads 1.
  report  python tools/t1_allcase_fix_summary.py report --units <file.jsonl> [--out DIR]
          writes allcase_fix_summary.md, csv files and summary.json to ``--out`` (default
          results/t1/allcase_fix_20261206_r760).

Rules (exploratory, our choice, not a PI decision), those of tools/t1_paper_main_table.py, whose helpers are imported:
error = 1 - accuracy from integer wrong counts (classification) or the RMSE of the train-standardised target; an arm vs
the control ``nnknn_ac`` per task: d = mean over seeds of e_arm - e_control, classification ties exactly on the summed
wrong counts, regression ties when |d| <= 1e-9, the arm wins when d < 0; GMR = exp(mean over tasks of the seed-mean
log((e_A + eps) / (e_B + eps))), eps = 0.5 / n_test (classification) or 0 (regression), < 1 = the arm is better;
Wilcoxon signed-rank (two-sided, zero_method wilcox) over the per-task log ratios; Holm within one scope over the arms
(each arm paired only on the tasks where it ran). Classification test NLL (the grid's log loss, probabilities clipped
at 1e-12): the same W/T/L (tie when |d| <= 1e-12), GMR with eps 0, Wilcoxon and Holm.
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

STUDY = "allcase_fix_20261206_r760"
DEFAULT_OUT = REPO / "results" / "t1" / STUDY
SEEDS = tpm.SEEDS
CHOICE = tpm.CHOICE
CONTROL = "nnknn_ac"
ARMS = ("nnknn_acg", "nnknn_acl", "nnknn_acr", "nnknn_acf", "nnknn_acft")
FAMILIES = (CONTROL,) + ARMS
CLASSIFICATION_ONLY = {"nnknn_acl"}
TAU_GRID = (0.25, 0.5, 1.0, 2.0)
CORE = "retrieval_only"  # the recorded all-case core of handoff_allcaseF_r760 (pre-adaptation output)
CONTEXT = ("catboost", "modernnca", "tabm", "rf", "knn", "F")
CONTEXT_DUMP = (CORE, "F", "knn", "catboost", "tabm", "rf", "modernnca")
ZEBRA = {"classification__zebra", "classification__zebra_special"}
NLL_TIE = 1e-12
LABEL = {"nnknn_ac": "ac (control)", "nnknn_acg": "acg (glocal fix)", "nnknn_acl": "acl (log-space loss)",
         "nnknn_acr": "acr (relu clamp)", "nnknn_acf": "acf (all fixes)", "nnknn_acft": "acft (all fixes, tau re-selected)"}
tpm.LABEL.update({k: v for k, v in LABEL.items() if k not in tpm.LABEL})
DIAG_MEAN = ("w_neg_entry_share", "w_cases_any_neg_share", "w_zero_entry_share", "w_cases_all_nonpositive_share",
             "test_neff_median", "test_nll", "test_nll_logspace")


def expected_tasks(family: str, tasks) -> list[str]:
    """Tasks a family was declared to run on (``nnknn_acl``: classification only)."""
    if family in CLASSIFICATION_ONLY:
        return sorted(t for t in tasks if tasks[t]["task_type"] == "classification")
    return sorted(tasks)


# ============================================================================ dump


def _set_threads() -> None:
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    import torch
    torch.set_num_threads(1)


def study_jobs(t1: Path, study: str = STUDY, seeds=SEEDS, tasks=None) -> list[dict]:
    jobs = []
    for p in sorted(glob.glob(str(t1 / study / "*" / "*" / "evaluation" / "*" / "s*"))):
        rel = os.path.relpath(p, t1)
        if tpm._embargoed(rel) or tpm._leaf_seed(rel) not in seeds or (tasks and rel.split("/")[1] not in tasks):
            continue
        path = Path(p)
        if not path.is_dir() or not tpm._event_files(path):
            continue
        jobs.append({"method": rel.split("/")[2], "role": "test", "rel": rel, "path": str(path)})
    return jobs


def _scal(d) -> dict:
    return {k: v for k, v in (d or {}).items() if isinstance(v, (int, float, str, bool)) or v is None}


def read_fix_unit(job: dict) -> dict:
    """tpm.read_unit's line plus the diagnostics, parameters, training seconds and the fit record of the state."""
    from model.common.tracking import load_run
    from model.t1.records import unordered
    line = tpm.read_unit(job)
    line["source"] = "allcase_fix"
    if line.get("status") != "complete" or line.get("kind") != "trial":
        return line
    data = load_run(Path(job["path"]), arrays=False)
    tr = unordered(data._single["trial"])
    line["extra"] = {k: tr.get(k) for k in ("training_seconds", "inference_seconds", "training_case_count",
                                            "active_case_count", "family")}
    line["parameters"] = tr.get("parameters")
    line["diag"] = _scal(tr.get("allcase_fix_diagnostics"))
    try:
        info = data.load_state("model").get("info") or {}
        hist = info.get("history") if isinstance(info.get("history"), list) else []
        line["fit"] = {"best_epoch": info.get("best_epoch"), "epochs_run": info.get("epochs_run"),
                       "history_len": len(hist), "best_val": None if info.get("best_val") is None else float(info["best_val"]),
                       "epochs_budget": (info.get("core") or {}).get("epochs"),
                       "patience": (info.get("core") or {}).get("patience"),
                       "train_queries_left_out": sum(int(h.get("train_queries_left_out", 0)) for h in hist),
                       "train_distance_excluded_pairs": sum(int(h.get("train_distance_excluded_pairs", 0)) for h in hist),
                       "bias_init": _scal(info.get("bias_init")), "spec": _scal(info.get("spec"))}
    except Exception as exc:  # recorded, not fatal: the test numbers do not need the state
        line["fit"] = {"error": f"{type(exc).__name__}: {exc}"}
    return line


def dump(runs: Path, out: Path, main_cache: Path | None = None, git_head: str | None = None, study: str = STUDY,
         context: bool = True, tasks: list[str] | None = None, context_methods=CONTEXT_DUMP) -> dict:
    """``tasks`` (task keys) restricts both the study units and the context units (a subset dump; the report then
    shows the other tasks as missing); ``context_methods`` names the tpm.SOURCES methods read for context."""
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
    ctx, ctx_lines = None, []
    if context:
        main = out.parent / "main"
        main.mkdir(exist_ok=True)
        if main_cache and not (main / "units.jsonl").exists():
            shutil.copyfile(main_cache, main / "units.jsonl")  # cache only: unchanged units are not read again
        ctx = tpm.dump(runs, main, workers=1, methods=list(context_methods), tasks=tasks)
        ctx_lines = [x for x in tpm.load_lines(main / "units.jsonl") if x.get("kind") != "meta"]
    jobs = study_jobs(t1, study, tasks=set(tasks) if tasks else None)
    print(f"{len(jobs)} study units", file=sys.stderr, flush=True)
    meta = {"kind": "meta", "run_root": str(runs.resolve()), "study": study, "git_head": git_head or "",
            "seeds": list(SEEDS), "context_methods": list(context_methods) if context else [], "context_dump": ctx,
            "tasks": sorted(tasks) if tasks else "all",
            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    partial = out.with_name(out.name + ".partial")
    with open(partial, "w") as f:
        f.write(json.dumps(meta) + "\n")
        for x in ctx_lines:
            f.write(json.dumps({**x, "source": "context"}, default=str) + "\n")
        for i, j in enumerate(jobs, 1):
            x = read_fix_unit(j)
            f.write(json.dumps(x, default=str) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {x['status']} {x['rel']}", file=sys.stderr, flush=True)
    os.replace(partial, out)
    return {"study_units": len(jobs), "context_lines": len(ctx_lines)}


# ============================================================================ report: pure functions


def build_fix(lines: list[dict], tasks: dict, seeds=SEEDS):
    """Per (family, task): seed -> rec (tpm.build's fields plus ``nll``); the unusable units; extra info per unit."""
    cells, not_complete, info = defaultdict(dict), [], {}
    for x in lines:
        if x.get("kind") == "meta" or x.get("source") != "allcase_fix":
            continue
        if tpm._leaf_seed(x["rel"]) not in seeds:
            continue
        why = tpm._valid_test_unit(x)
        if why is None and x.get("task_type") is None:
            x["task_type"] = x["task"].split("__", 1)[0]
        e = tpm.unit_error(x) if why is None else None
        if why is None and e is None:
            why = "no test value"
        if why is None and x["task"] not in tasks:
            why = "task outside the 29"
        if why is not None:
            not_complete.append({"method": x["method"], "rel": x["rel"], "status": x["status"], "kind": x["kind"],
                                 "reason": why})
            continue
        task, s = x["task"], int(x["seed"])
        if x.get("dataset_name") and f"{x['task_type']}__{x['dataset_name']}" != task:
            raise ValueError(f"{x['rel']}: dataset {x.get('dataset_name')} is not its task dir")
        if s in cells[x["method"], task]:
            raise ValueError(f"two units for {x['method']} {task} s{s}")
        err, raw, wrong = e
        nll = (x.get("test_metrics") or {}).get("loss") if x["task_type"] == "classification" else None
        cells[x["method"], task][s] = {"err": err, "raw": raw, "wrong": wrong, "nll": nll,
                                      "n": None if x.get("n_test") is None else int(x["n_test"]),
                                      "split": x.get("split_sha256"), "rel": x["rel"], "cid": x.get("candidate_id"),
                                      "study": x["rel"].split("/")[0]}
        info[x["method"], task, s] = {"parameters": x.get("parameters"), "fit": x.get("fit") or {},
                                      "extra": x.get("extra") or {}, "diag": x.get("diag") or {}}
    return cells, not_complete, info


def split_check(cells, ref: str, others, seeds=SEEDS) -> list[dict]:
    """Every unit of ``others`` against ``ref`` at the same (task, seed): split digest and n_test."""
    rows = []
    for m in others:
        for t in sorted({t for (mm, t) in cells if mm == m}):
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
                if u["split"] is None and m in FAMILIES:
                    rows.append({"method": m, "task": t, "seed": s, "problem": "no split digest", "rel": u["rel"]})
                if u["n"] != r["n"]:
                    rows.append({"method": m, "task": t, "seed": s, "problem": "n_test differs", "rel": u["rel"],
                                 "detail": f"{u['n']} vs {r['n']}"})
    return rows


def parameter_check(info, seeds=SEEDS) -> list[dict]:
    """Every arm runs the control's parameters (``nnknn_acft``: except tau, which must be a value of its grid)."""
    rows = []
    for (m, t, s), v in sorted(info.items()):
        if m == CONTROL:
            continue
        p, ref = v.get("parameters"), (info.get((CONTROL, t, s)) or {}).get("parameters")
        if p is None or ref is None:
            continue
        if m == "nnknn_acft":
            ok = ({k: x for k, x in p.items() if k != "tau"} == {k: x for k, x in ref.items() if k != "tau"}
                  and p.get("tau") in TAU_GRID)
        else:
            ok = p == ref
        if not ok:
            rows.append({"method": m, "task": t, "seed": s, "problem": "parameters differ from the control",
                         "detail": json.dumps({"arm": p, "control": ref}, sort_keys=True, default=str)})
    return rows


def identical_to_control(cells, family: str, task: str, seeds=SEEDS) -> bool:
    a, b = cells.get((family, task)), cells.get((CONTROL, task))
    return bool(tpm.complete(a, seeds) and tpm.complete(b, seeds) and all(a[s]["raw"] == b[s]["raw"] for s in seeds))


def fix_scopes(tasks: dict) -> dict[str, list[str]]:
    sc = {k: v for k, v in tpm.scopes(tasks).items() if k != "tabpfn24"}
    sc["no_zebra"] = [t for t in sc["all"] if t not in ZEBRA]
    return sc


def nll_scopes(tasks: dict) -> dict[str, list[str]]:
    cls = [t for t in sorted(tasks) if tasks[t]["task_type"] == "classification"]
    return {"classification": cls, "classification_legacy": [t for t in cls if tasks[t]["group"] == "legacy"],
            "classification_transfer": [t for t in cls if tasks[t]["group"] == "transfer"],
            "classification_no_zebra": [t for t in cls if t not in ZEBRA]}


def compare_nll(cells, a: str, b: str, task_list, seeds=SEEDS) -> dict:
    """A vs B on the classification test NLL over the tasks of ``task_list`` where both are complete with an NLL."""
    per = []
    for t in task_list:
        ca, cb = cells.get((a, t)), cells.get((b, t))
        if not (tpm.complete(ca, seeds) and tpm.complete(cb, seeds)):
            continue
        if any(ca[s]["nll"] is None or cb[s]["nll"] is None for s in seeds):
            continue
        d = sum(ca[s]["nll"] - cb[s]["nll"] for s in seeds) / len(seeds)
        res = "tie" if abs(d) <= NLL_TIE else ("win" if d < 0 else "loss")
        logs = [math.log(ca[s]["nll"] / cb[s]["nll"]) if ca[s]["nll"] > 0 and cb[s]["nll"] > 0 else float("nan")
                for s in seeds]
        per.append({"task": t, "d": d, "result": res, "log_ratio": sum(logs) / len(logs)})
    finite = [r["log_ratio"] for r in per if math.isfinite(r["log_ratio"])]
    w = lambda k: sum(r["result"] == k for r in per)  # noqa: E731
    stat, p, nz = tpm.wilcoxon(finite)
    return {"A": a, "B": b, "metric": "test_nll", "tasks_paired": len(per), "tasks_in_scope": len(task_list),
            "wins": w("win"), "ties": w("tie"), "losses": w("loss"), "wtl": f"{w('win')}/{w('tie')}/{w('loss')}",
            "gmr": math.exp(sum(finite) / len(finite)) if finite else float("nan"),
            "n_nonfinite": len(per) - len(finite), "wilcoxon_stat": stat, "n_nonzero": nz, "p": p,
            "mean_d": statistics.fmean(r["d"] for r in per) if per else float("nan"), "per_task": per}


def _holm_rows(scope, results):
    adj = tpm.holm({i: r["p"] for i, r in enumerate(results) if r["tasks_paired"] and math.isfinite(r["p"])})
    return [{"scope": scope, **{k: v for k, v in r.items() if k != "per_task"},
             "p_holm": adj.get(i, float("nan")), "holm_family_size": len(adj)}
            for i, r in enumerate(results) if r["tasks_paired"]]


def arm_pairwise(cells, tasks: dict, seeds=SEEDS, arms=ARMS) -> list[dict]:
    """Each arm (A) vs the control (B) per scope on the test error; Holm over the arms of a scope."""
    rows = []
    for scope, tl in fix_scopes(tasks).items():
        rows += _holm_rows(scope, [{**tpm.compare(cells, tasks, a, CONTROL, tl, seeds), "metric": "test_error"}
                                   for a in arms])
    return rows


def arm_pairwise_nll(cells, tasks: dict, seeds=SEEDS, arms=ARMS) -> list[dict]:
    rows = []
    for scope, tl in nll_scopes(tasks).items():
        rows += _holm_rows(scope, [compare_nll(cells, a, CONTROL, tl, seeds) for a in arms])
    return rows


def per_task_rows(cells, tasks: dict, families=FAMILIES, seeds=SEEDS) -> list[dict]:
    rows = []
    for t in sorted(tasks):
        block = []
        for m in families:
            c = cells.get((m, t), {})
            errs = [c[s]["err"] for s in seeds if s in c]
            nlls = [c[s]["nll"] for s in seeds if s in c and c[s]["nll"] is not None]
            block.append({"task": t, "group": tasks[t]["group"], "task_type": tasks[t]["task_type"], "method": m,
                          "n_seeds": len(errs), "complete": len(errs) == len(seeds),
                          "mean": statistics.fmean(errs) if errs else float("nan"),
                          "sd": statistics.stdev(errs) if len(errs) > 1 else float("nan"),
                          "mean_nll": statistics.fmean(nlls) if nlls else float("nan"),
                          "n_test": ";".join(str(c[s]["n"]) for s in seeds if s in c),
                          **{f"err_s{s}": c[s]["err"] if s in c else "" for s in seeds},
                          **{f"wrong_s{s}": c[s]["wrong"] if s in c and c[s]["wrong"] is not None else "" for s in seeds},
                          "identical_to_control": identical_to_control(cells, m, t, seeds) if m != CONTROL else ""})
        means = {r["method"]: round(r["mean"], 12) for r in block if r["complete"]}
        best = min(means.values()) if means else None
        ctrl = block[0]
        for r in block:
            r["best"] = r["complete"] and means.get(r["method"]) == best
            r["d_vs_control"] = (r["mean"] - ctrl["mean"]) if r["method"] != CONTROL and r["complete"] \
                and ctrl["complete"] else float("nan")
        rows += block
    return rows


def diagnostic_rows(info, tasks: dict, families=FAMILIES) -> tuple[list[dict], list[dict]]:
    """(per family x task type: unit means and count-pooled shares; per family x task: 3-seed means)."""
    def agg(vals):
        d = [v["diag"] for v in vals if v["diag"]]
        out = {"units": len(vals), "units_with_diagnostics": len(d)}
        for k in DIAG_MEAN:
            xs = [x[k] for x in d if isinstance(x.get(k), (int, float)) and math.isfinite(x[k])]
            out[f"mean_{k}"] = statistics.fmean(xs) if xs else float("nan")
        nq = sum(int(x.get("n_queries") or 0) for x in d)
        out["test_queries"] = nq
        out["pooled_test_top1_collapsed_share"] = (sum(int(x.get("test_top1_collapsed") or 0) for x in d) / nq
                                                   if nq else float("nan"))
        pairs = sum(int(x.get("n_queries") or 0) * int(x.get("n_cases") or 0) - int(x.get("test_pairs_duplicate") or 0)
                    for x in d)
        out["pooled_test_pairs_collapsed_nondup_share"] = (
            sum(int(x.get("test_pairs_collapsed_nondup") or 0) for x in d) / pairs if pairs else float("nan"))
        out["units_with_negative_weights"] = sum(1 for x in d if (x.get("w_neg_entry_share") or 0) > 0)
        out["units_with_all_nonpositive_case"] = sum(1 for x in d if (x.get("w_cases_all_nonpositive_share") or 0) > 0)
        out["units_with_collapsed_top1"] = sum(1 for x in d if (x.get("test_top1_collapsed") or 0) > 0)
        return out
    pooled, per_task = [], []
    for m in families:
        for tt in ("all", "classification", "regression"):
            vals = [v for (mm, t, s), v in info.items() if mm == m and (tt == "all" or tasks[t]["task_type"] == tt)]
            if vals:
                pooled.append({"family": m, "task_type": tt, **agg(vals)})
        for t in sorted(tasks):
            vals = [v for (mm, tk, s), v in info.items() if mm == m and tk == t]
            if vals:
                per_task.append({"family": m, "task": t, **agg(vals)})
    return pooled, per_task


def epoch_rows(info, families=FAMILIES) -> tuple[list[dict], list[dict]]:
    rows, odd = [], []
    for m in families:
        vals = [(k, v) for k, v in info.items() if k[0] == m]
        fits = [v["fit"] for _, v in vals]
        er = [f["epochs_run"] for f in fits if f.get("epochs_run") is not None]
        be = [f["best_epoch"] for f in fits if f.get("best_epoch") is not None]
        secs = [v["extra"].get("training_seconds") for _, v in vals if v["extra"].get("training_seconds") is not None]
        cap = sum(1 for f in fits if f.get("epochs_run") is not None and f.get("epochs_run") == f.get("epochs_budget"))
        for (mm, t, s), v in sorted(vals):
            f = v["fit"]
            if f.get("epochs_run") is None or f.get("best_epoch") is None:
                continue
            if f["epochs_run"] != f.get("epochs_budget") and f["epochs_run"] - f["best_epoch"] != (f.get("patience") or 0) + 1:
                odd.append({"family": m, "task": t, "seed": s, "best_epoch": f["best_epoch"], "epochs_run": f["epochs_run"]})
        rows.append({"family": m, "units": len(vals), "units_without_fit_record": sum(1 for f in fits if "error" in f),
                     "mean_epochs_run": statistics.fmean(er) if er else float("nan"),
                     "mean_best_epoch": statistics.fmean(be) if be else float("nan"),
                     "median_best_epoch": statistics.median(be) if be else float("nan"),
                     "units_at_epoch_budget": cap,
                     "epochs_budget": ";".join(map(str, sorted({f.get("epochs_budget") for f in fits}, key=str))),
                     "patience": ";".join(map(str, sorted({f.get("patience") for f in fits}, key=str))),
                     "train_queries_left_out": sum(int(f.get("train_queries_left_out") or 0) for f in fits),
                     "train_distance_excluded_pairs": sum(int(f.get("train_distance_excluded_pairs") or 0) for f in fits),
                     "mean_fit_seconds": statistics.fmean(secs) if secs else float("nan"),
                     "max_fit_seconds": max(secs) if secs else float("nan"),
                     "total_fit_hours": sum(secs) / 3600 if secs else float("nan")})
    return rows, odd


def selected_tau(info) -> list[dict]:
    """The tau of every nnknn_acft evaluation unit next to the control's (the all-case winner's)."""
    rows = []
    for (m, t, s), v in sorted(info.items()):
        if m != "nnknn_acft":
            continue
        ref = (info.get((CONTROL, t, s)) or {}).get("parameters") or {}
        rows.append({"task": t, "seed": s, "tau_acft": (v.get("parameters") or {}).get("tau"), "tau_control": ref.get("tau")})
    return rows


def core_context(cells, tasks: dict, seeds=SEEDS) -> list[dict]:
    """nnknn_ac vs the recorded all-case core (retrieval-only arm of handoff_allcaseF_r760) per scope: W/T/L, GMR,
    mean |d| and the tasks whose three seeds give identical raw errors."""
    rows = []
    for scope, tl in fix_scopes(tasks).items():
        r = tpm.compare(cells, tasks, CONTROL, CORE, tl, seeds)
        per = r.pop("per_task")
        same = [t for t in tl if tpm.complete(cells.get((CONTROL, t)), seeds) and tpm.complete(cells.get((CORE, t)), seeds)
                and all(cells[CONTROL, t][s]["raw"] == cells[CORE, t][s]["raw"] for s in seeds)]
        rows.append({"scope": scope, **{k: r[k] for k in ("A", "B", "tasks_paired", "tasks_in_scope", "wtl", "gmr", "p")},
                     "mean_abs_d": statistics.fmean(abs(x["d"]) for x in per) if per else float("nan"),
                     "max_abs_d": max((abs(x["d"]) for x in per), default=float("nan")),
                     "tasks_identical": len(same)})
    return rows


# ============================================================================ report


def _f(x, nd=4) -> str:
    if isinstance(x, str):
        return x
    return tpm._fmt(x) if nd == 4 else ("nan" if x is None or not math.isfinite(x) else f"{x:.{nd}f}")


def _pct(x) -> str:
    return "nan" if x is None or not math.isfinite(x) else f"{100 * x:.2f}%"


def report(units: Path, out: Path, prereg: Path = tpm.PREREG, seeds=SEEDS) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tasks = tpm.load_tasks(prereg)
    lines = tpm.load_lines(units)
    meta = next((x for x in lines if x.get("kind") == "meta"), {})
    cells, not_complete, info = build_fix(lines, tasks, seeds)
    ctx_lines = [x for x in lines if x.get("source") == "context"]
    ctx_cells, ctx_note = {}, ""
    if ctx_lines:
        cc, ctx_nc, _outside, _nosplit = tpm.build(ctx_lines, tasks, seeds)
        ctx_cells = {k: v for k, v in cc.items() if k[0] in CONTEXT + (CORE,)}
        ctx_note = f"{len(ctx_nc)} context units not complete or unusable"
    allc = {**cells, **ctx_cells}

    # ---- 1. completeness and checks
    comp = []
    for m in FAMILIES:
        exp_t = expected_tasks(m, tasks)
        comp.append({"family": m, "tasks_expected": len(exp_t), "units_expected": len(exp_t) * len(seeds),
                     "units_complete": sum(len(cells.get((m, t), {})) for t in tasks),
                     "tasks_complete": sum(tpm.complete(cells.get((m, t)), seeds) for t in exp_t),
                     "units_unusable": sum(r["method"] == m for r in not_complete),
                     "tasks_missing": ";".join(t for t in exp_t if not tpm.complete(cells.get((m, t)), seeds)),
                     "tasks_unexpected": ";".join(sorted(t for t in tasks if cells.get((m, t)) and t not in exp_t))})
    tpm._write_csv(out / "completeness.csv", comp)
    sc_rows = split_check(cells, CONTROL, ARMS, seeds)
    sc_ctx = split_check(allc, CONTROL, CONTEXT + (CORE,), seeds) if ctx_cells else []
    pc_rows = parameter_check(info, seeds)
    tpm._write_csv(out / "split_check.csv", sc_rows + sc_ctx + pc_rows, ["method", "task", "seed", "problem", "rel", "detail"])
    tpm._write_csv(out / "units_not_complete.csv", not_complete, ["method", "rel", "status", "kind", "reason"])
    ident = [(m, t) for m in ARMS for t in sorted(tasks) if identical_to_control(cells, m, t, seeds)]

    # ---- 2. per task, 3. pairwise
    pt = per_task_rows(cells, tasks, FAMILIES, seeds)
    tpm._write_csv(out / "per_task.csv", pt)
    pw = arm_pairwise(cells, tasks, seeds)
    pwn = arm_pairwise_nll(cells, tasks, seeds)
    fields = ["metric", "scope", "A", "B", "tasks_paired", "tasks_in_scope", "wins", "ties", "losses", "wtl", "gmr",
              "n_nonfinite", "wilcoxon_stat", "n_nonzero", "p", "p_holm", "holm_family_size", "mean_d"]
    tpm._write_csv(out / "pairwise.csv", pw + pwn, fields)

    # ---- 4. diagnostics, 5. tau, 6. epochs
    diag, diag_task = diagnostic_rows(info, tasks)
    tpm._write_csv(out / "diagnostics.csv", diag)
    tpm._write_csv(out / "diagnostics_per_task.csv", diag_task)
    taus = selected_tau(info)
    tpm._write_csv(out / "acft_tau.csv", taus, ["task", "seed", "tau_acft", "tau_control"])
    ep_rows, odd = epoch_rows(info)
    tpm._write_csv(out / "epochs.csv", ep_rows)
    tpm._write_csv(out / "epochs_unexpected.csv", odd, ["family", "task", "seed", "best_epoch", "epochs_run"])

    # ---- 7. context
    core_rows, ctx_rows = [], []
    if ctx_cells:
        core_rows = core_context(allc, tasks, seeds)
        tpm._write_csv(out / "context_core.csv", core_rows)
        sc = fix_scopes(tasks)
        for a in FAMILIES:
            for b in CONTEXT:
                for scope in ("all", "classification", "regression"):
                    r = tpm.compare(allc, tasks, a, b, sc[scope], seeds)
                    ctx_rows.append({"scope": scope, "A": a, "B": b, **{k: r[k] for k in (
                        "tasks_paired", "tasks_in_scope", "wins", "ties", "losses", "wtl", "gmr", "n_nonfinite")}})
        tpm._write_csv(out / "context.csv", ctx_rows)

    # ---- markdown
    md = [f"# All-case NN-kNN retrieval with and without the audit's fixes (study {meta.get('study', STUDY)}, "
          f"test seeds {', '.join(map(str, seeds))})", "",
          f"**Exploratory, our choice, not a PI decision.** Read-only summary of recorded run units, generated by "
          f"tools/t1_allcase_fix_summary.py (report at git {tpm._git_head()[:12]}; units dumped on "
          f"{meta.get('run_root', '?')} at {meta.get('written', '?')}, code {meta.get('git_head', '')[:12]}). "
          "Definitions: configs/t1/allcase_fix_20261206/DECLARATION.md.", "",
          "- Every family retrains the task's all-case grid winner (softmax over every eligible case, no adapter); "
          "`selection: fixed` except `nnknn_acft` (tau re-selected on development seeds 20-21). Test seeds 50-52 were "
          "used before (main table, baselines, handoff), so they are not fresh held-out seeds.",
          "- ac = control (standard all-case training); acg = glocal fix only; acl = log-space class loss only "
          "(classification only); acr = relu clamp of the effective weights only; acf = every fix; acft = acf with "
          "tau re-selected. The centred case-bias penalty of acf/acft is inert (lambda_case_bias 0 in every winner).",
          "- Error: classification 1 - accuracy (integer wrong counts), regression RMSE of the train-standardised "
          "target. Ties: classification exact on summed wrong counts, regression |d| <= 1e-9; NLL |d| <= 1e-12. "
          "GMR < 1 = the arm is better. Holm within each scope over the arms.", ""]
    md += ["## 1. Completeness and checks", "",
           "| family | tasks expected | units expected | units complete | tasks complete | units unusable | tasks missing |",
           "|---|---|---|---|---|---|---|"]
    for r in comp:
        md.append(f"| {r['family']} | {r['tasks_expected']} | {r['units_expected']} | {r['units_complete']} | "
                  f"{r['tasks_complete']} | {r['units_unusable']} | {r['tasks_missing'] or '-'} |")
    md += ["", f"- Unusable units: {len(not_complete)} (units_not_complete.csv).",
           f"- Split check, every arm unit vs the control unit of the same (task, seed): **{len(sc_rows)} problem(s)**"
           + (": " + "; ".join(f"{r['method']} {r['task']} s{r['seed']} {r['problem']}" for r in sc_rows[:20])
              if sc_rows else "") + ".",
           f"- Parameter check (arms = the control's parameters; acft: except tau from its grid): **{len(pc_rows)} "
           "problem(s)**" + (": " + "; ".join(f"{r['method']} {r['task']} s{r['seed']}" for r in pc_rows[:20])
                             if pc_rows else "") + ".",
           "- Arm cells identical to the control on every seed (raw test error equal): "
           + (", ".join(f"{LABEL[m]} on {t}" for m, t in ident) if ident else "none") + ".",
           (f"- Context units: split / n_test vs the control: **{len(sc_ctx)} problem(s)**. {ctx_note}."
            if ctx_cells else "- Context units: not in the dump."), ""]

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

    md += ["## 3. Each arm vs the control (test error)", "",
           "Scopes: all, classification, regression, legacy, transfer, no_zebra (without zebra and zebra_special). "
           "An arm is paired only on the tasks where it ran (tasks: paired/in scope).", "",
           "| scope | arm | tasks | W/T/L | GMR | Wilcoxon p | Holm p | Holm family |", "|---|---|---|---|---|---|---|---|"]
    for r in pw:
        md.append(f"| {r['scope']} | {LABEL[r['A']]} | {r['tasks_paired']}/{r['tasks_in_scope']} | {r['wtl']} | "
                  f"{_f(r['gmr'])} | {_f(r['p'])} | {_f(r['p_holm'])} | {r['holm_family_size']} |")
    md += ["", "### Classification test NLL, each arm vs the control", "",
           "| scope | arm | tasks | W/T/L | GMR | mean d | Wilcoxon p | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for r in pwn:
        md.append(f"| {r['scope']} | {LABEL[r['A']]} | {r['tasks_paired']}/{r['tasks_in_scope']} | {r['wtl']} | "
                  f"{_f(r['gmr'])} | {_f(r['mean_d'])} | {_f(r['p'])} | {_f(r['p_holm'])} |")
    md.append("")

    md += ["## 4. Diagnostics (from every evaluation unit; unit means, test shares pooled over queries)", "",
           "neg = share of negative effective weight entries; zero = exactly zero entries; rows<=0 = cases whose whole "
           "weight row is <= 0 (at distance 0 from every query); top-1 collapsed = test queries whose highest-attention "
           "case is at learned distance < 1e-8 without being an exact input duplicate; pairs collapsed = such pairs "
           "among the non-duplicate test pairs; neff = median 1 / sum w^2.", "",
           "| family | task type | units | neg | units with neg | zero | rows<=0 | top-1 collapsed | units with collapsed "
           "top-1 | pairs collapsed | neff | test NLL |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in diag:
        md.append(f"| {LABEL[r['family']]} | {r['task_type']} | {r['units']} | {_pct(r['mean_w_neg_entry_share'])} | "
                  f"{r['units_with_negative_weights']} | {_pct(r['mean_w_zero_entry_share'])} | "
                  f"{_pct(r['mean_w_cases_all_nonpositive_share'])} | {_pct(r['pooled_test_top1_collapsed_share'])} | "
                  f"{r['units_with_collapsed_top1']} | {_pct(r['pooled_test_pairs_collapsed_nondup_share'])} | "
                  f"{_f(r['mean_test_neff_median'], 1)} | {_f(r['mean_test_nll'])} |")
    md += ["", "Per task: diagnostics_per_task.csv.", ""]

    md += ["## 5. nnknn_acft: tau selected on development seeds 20-21", ""]
    if taus:
        by = defaultdict(set)
        for r in taus:
            by[r["task"]].add((r["tau_acft"], r["tau_control"]))
        changed = sorted(t for t, v in by.items() if any(a != b for a, b in v))
        md += [f"- Tasks with acft units: {len(by)}; tau differs from the all-case winner's on {len(changed)}: "
               + (", ".join(f"{t.split('__', 1)[1]} ({'/'.join(str(a) for a, _ in sorted(by[t], key=str))} vs "
                            f"{next(iter(by[t]))[1]})" for t in changed) if changed else "none") + " (acft_tau.csv).", ""]
    else:
        md += ["No acft units.", ""]

    md += ["## 6. Epochs and fit seconds", "",
           "| family | units | mean epochs run | mean / median best epoch | at budget | training queries left out "
           "(log-space loss) | distance-excluded training pairs | mean / max fit s | total fit h |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in ep_rows:
        md.append(f"| {LABEL[r['family']]} | {r['units']} | {_f(r['mean_epochs_run'], 1)} | {_f(r['mean_best_epoch'], 1)} / "
                  f"{_f(r['median_best_epoch'], 1)} | {r['units_at_epoch_budget']} | {r['train_queries_left_out']} | "
                  f"{r['train_distance_excluded_pairs']} | {_f(r['mean_fit_seconds'], 0)} / {_f(r['max_fit_seconds'], 0)} | "
                  f"{_f(r['total_fit_hours'], 2)} |")
    md += ["", f"- Units whose epochs run is neither the budget nor best epoch + patience + 1: {len(odd)}.", ""]

    md += ["## 7. Context (CONTEXT ONLY)", ""]
    if ctx_cells:
        md += ["`nnknn_ac` vs the recorded all-case core of handoff_allcaseF_r760 (its retrieval-only arm, pre output): "
               "the same winners and seeds, another trainer path (tools/t1_run.py core training, 300/40 epochs, batch 64) "
               "and another unit; expected close, not identical.", "",
               "| scope | tasks | W/T/L | GMR | mean abs d | max abs d | tasks identical |", "|---|---|---|---|---|---|---|"]
        for r in core_rows:
            md.append(f"| {r['scope']} | {r['tasks_paired']}/{r['tasks_in_scope']} | {r['wtl']} | {_f(r['gmr'])} | "
                      f"{_f(r['mean_abs_d'])} | {_f(r['max_abs_d'])} | {r['tasks_identical']} |")
        md += ["", "Against the recorded other methods (their own protocols; same tasks, splits and seeds; W/T/L "
               "(tasks paired) and GMR, A = the family, GMR < 1 = A better):", "",
               "| scope | A | " + " | ".join(tpm.LABEL[b] for b in CONTEXT) + " |", "|---|---|" + "---|" * len(CONTEXT)]
        for scope in ("all", "classification", "regression"):
            for a in FAMILIES:
                rr = {r["B"]: r for r in ctx_rows if r["scope"] == scope and r["A"] == a}
                md.append(f"| {scope} | {LABEL[a]} | " + " | ".join(
                    f"{rr[b]['wtl']} ({rr[b]['tasks_paired']}) GMR {_f(rr[b]['gmr'])}" for b in CONTEXT) + " |")
        md.append("")
    else:
        md += ["The context units were not in the dump: section omitted.", ""]
    (out / "allcase_fix_summary.md").write_text("\n".join(md) + "\n")
    summary = {"choice": CHOICE, "git_head": tpm._git_head(), "dump_meta": meta, "seeds": list(seeds),
               "completeness": comp, "split_problems": sc_rows, "context_split_problems": sc_ctx,
               "parameter_problems": pc_rows, "identical_to_control": ident, "pairwise": pw, "pairwise_nll": pwn,
               "diagnostics": diag, "acft_tau": taus, "epochs": ep_rows, "epochs_unexpected": odd,
               "context_core": core_rows, "context": ctx_rows, "units_not_complete": not_complete}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"wrote {out}/allcase_fix_summary.md", file=sys.stderr)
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
    d.add_argument("--no-context", action="store_true", help="skip the recorded context units")
    d.add_argument("--tasks", nargs="+", help="task keys <task_type>__<name> (subset dump; default: all)")
    d.add_argument("--context-methods", nargs="+", default=list(CONTEXT_DUMP),
                   help=f"context methods of tools/t1_paper_main_table.py (default: {' '.join(CONTEXT_DUMP)})")
    r = sub.add_parser("report")
    r.add_argument("--units", required=True)
    r.add_argument("--out", default=str(DEFAULT_OUT))
    a = ap.parse_args(argv)
    if a.cmd == "dump":
        from model.common.tracking import runs_root
        print(json.dumps(dump(runs_root(a.runs), Path(a.out), Path(a.main_cache) if a.main_cache else None,
                              a.git_head, a.study, not a.no_context, a.tasks, a.context_methods)), file=sys.stderr)
    else:
        report(Path(a.units), Path(a.out))


if __name__ == "__main__":
    main()
