"""Pair random-forest adapter on the audit-fixed all-case core (nnknn_acft) next to the unfixed control (nnknn_ac).

Exploratory, our choice, not a PI decision (configs/t1/fix_pairrf_20261207_r760/DECLARATION.md). Nothing is trained
except the adapter's forests: no core is (re)trained here.

Per (task, seed), on the unchanged splits of study allcase_fix_20261206_r760:

  acft arm   the recorded ``nnknn_acft`` evaluation unit (all audit fixes, tau re-selected; read only) gets the pair
             random-forest adapter through EXACTLY the code path that fitted it on the recorded ``nnknn_ac`` unit in
             study insert_clean_20261207_r760 (arm ``full``): ``tools/t1_insert_clean.adapter_arm`` (context through
             ``insert_clean.Retriever`` + ``allcase_pair_adapter.build_context``, K = 10, Heuzi's
             ``local_pair_random_forest`` leaf 5 / 20, leaf x res/ren chosen on validation, test once).
  qd_ac,     per test query flags of each recorded core (``model/t1/fix_pairrf.query_flags``: collapsed top-1 case,
  qd_acft    top-1 case with a negative effective weight entry, attention mass on such cases), for the split of the
             adapter's effect by query.

The ac side (ac + pair RF) is NOT refitted: the summary reads the recorded units ``ctx_full`` / ``full_eval`` of study
insert_clean_20261207_r760.

Units (run root ``$NNKNN_RUNS``): ``runs/t1/<study>/insclean_v1/<task>/<unit>/s<seed>`` (the experiment folder of the
reused insert_clean code path) with units ``ctx_acft``, ``acft_l0``, ``acft_l1``, ``acft_eval``, ``qd_ac``,
``qd_acft``. A complete unit is never recomputed; an interrupted one restarts in place (forests resume from their
checkpoints).

Run:        tools/t1_fix_pairrf.py --study fix_pairrf_20261207_r760 --tasks classification__iris --seeds 50
Summarize:  tools/t1_fix_pairrf.py --study fix_pairrf_20261207_r760 --mode summarize
            (reads runs/ only: this study's units and the insert_clean arm 'full' units ctx_full / full_eval; the
            recorded allcase_fix diagnostics come through the qd units; writes results/t1/<study>/)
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
from model.t1 import allcase_fix as acf  # noqa: E402
from model.t1 import fix_pairrf as fp  # noqa: E402
from model.t1 import insert_clean as ic  # noqa: E402
from tools import t1_insert_clean as itc  # noqa: E402

DEFAULT_STUDY = "fix_pairrf_20261207_r760"
SOURCE_STUDY = itc.SOURCE_STUDY  # allcase_fix_20261206_r760
INS_STUDY = itc.DEFAULT_STUDY  # insert_clean_20261207_r760: the recorded ac + pair RF (arm "full")
CONTROL, FIX = "nnknn_ac", "nnknn_acft"
AC_ARM, FIX_ARM = "full", "acft"  # adapter arm names: insert_clean's arm on nnknn_ac, ours on nnknn_acft
CORES = ("ac", "acft")
TASKS, SEEDS = itc.TASKS, itc.SEEDS
ZEBRA = ("classification__zebra", "classification__zebra_special")
REG_TIE = itc.REG_TIE
CHECK_TOL = 1e-6  # summary: a recomputed error from the stored predictions vs the unit's recorded row
STATUS = itc.STATUS
PROTOCOL = dict(version=1, declaration="configs/t1/fix_pairrf_20261207_r760/DECLARATION.md",
                status="exploratory_our_choice_not_a_PI_decision", control=CONTROL, fixed=FIX,
                source_study=SOURCE_STUDY, ac_adapter_study=INS_STUDY,
                adapter="tools/t1_insert_clean.adapter_arm_unchanged_K10_heuzi_local_pair_random_forest",
                query_flags="model/t1/fix_pairrf.query_flags_collapse_1e-8_as_allcase_fix_diagnostics")
METHODS = ("ac_ret", "ac_rf", "acft_ret", "acft_rf")
PRIMARY = (("acft_rf", "ac_rf"), ("ac_rf", "ac_ret"), ("acft_rf", "acft_ret"))
REFERENCE = (("acft_ret", "ac_ret"), ("acft_rf", "ac_ret"))
GROUPS = ("ac_top1_collapsed", "ac_top1_neg_case")  # query groups from the ac core's flags


def planned_units():
    return [f"ctx_{FIX_ARM}", *(f"{FIX_ARM}_{c}" for c in itc.candidates()), f"{FIX_ARM}_eval", "qd_ac", "qd_acft"]


# ----------------------------------------------------------------------------- the recorded acft unit


@functools.cache
def acft_config(stem: str) -> dict:
    """The task's nnknn_acft grid (configs/t1/allcase_fix_20261206/<task>__acft.yaml): its candidates by config id;
    checked to use the ac config's dataset entry and splits and the ac winner's parameters except tau."""
    from tools import t1_grid_search as gs
    from model.common.artifacts import config_id
    path = itc.CONFIG_DIR / f"{stem}__acft.yaml"
    cfg = yaml.safe_load(path.read_text())
    ac = itc.task_config(stem)
    if len(cfg["datasets"]) != 1:
        raise ValueError(f"{path.name}: expected one dataset")
    ds = cfg["datasets"][0]
    if gs.task_key(ds) != stem or ds != ac["dataset"] or gs.dataset_splits(cfg, ds) != ac["splits"]:
        raise ValueError(f"{path.name}: dataset entry or splits differ from the {CONTROL} config")
    grid = gs.expand_grid(cfg["grids"][FIX])
    for p in grid:
        if {k: v for k, v in p.items() if k != "tau"} != {k: v for k, v in ac["params"].items() if k != "tau"}:
            raise ValueError(f"{path.name}: a candidate differs from the {CONTROL} winner beyond tau: {p}")
    return dict(candidates={config_id(p): p for p in grid}, tau_grid=sorted(float(p["tau"]) for p in grid))


def check_trial(trial: dict, data, family: str, cid: str, seed: int, stem: str) -> dict:
    """The recorded trial must be this family, candidate, seed and split; its test error (classification: the
    integer wrong count, checked) and n."""
    if trial.get("status") != "completed" or trial.get("candidate_id") != cid or int(trial.get("seed")) != int(seed) \
            or trial.get("family") != family:
        raise AssertionError(f"{stem} s{seed}: the recorded trial is not the {family} evaluation {cid} of this seed")
    sha = (trial.get("dataset") or {}).get("split_indices_sha256")
    if sha != itc.split_sha(data):
        raise AssertionError(f"{stem} s{seed}: the recorded {family} unit used another split ({sha})")
    tm, n = trial["test_metrics"], len(data.y_test)
    if data.task_type == "classification":
        err = 1.0 - float(tm["accuracy"])
        wrong = int(round(err * n))
        if abs(err * n - wrong) > 1e-3:
            raise AssertionError(f"{stem} s{seed}: recorded accuracy is not a multiple of 1/{n}")
        return dict(err=wrong / n, wrong=wrong, n=n)
    return dict(err=float(tm["rmse_standardized"]), n=n)


def acft_source(stem: str, seed: int, source_root=None):
    """(unit, trial, candidate id) of the recorded nnknn_acft evaluation of this task and seed: exactly one of the
    task's acft grid candidates must have a complete evaluation unit (FileNotFoundError when none,
    AssertionError when several)."""
    found = []
    for cid in acft_config(stem)["candidates"]:
        path = records.trial_unit(SOURCE_STUDY, stem, FIX, "evaluation", cid, int(seed), source_root)
        if not path.is_dir():
            continue
        try:
            unit = tracking.load_run(path, arrays=False)
        except tracking.TrackingError:
            continue
        found.append((unit, records.unordered(unit.record("trial")), cid))
    if not found:
        raise FileNotFoundError(f"no complete recorded {FIX} evaluation unit of {stem} s{seed} in {SOURCE_STUDY} "
                                "(it is never trained here)")
    if len(found) > 1:
        raise AssertionError(f"{stem} s{seed}: several {FIX} evaluation units ({[c for *_, c in found]})")
    return found[0]


def ac_source(stem: str, seed: int, source_root=None):
    """(unit, trial, candidate id) of the recorded nnknn_ac evaluation (``insert_clean.full_source``)."""
    unit, trial = itc.full_source(stem, seed, source_root)
    return unit, trial, itc.task_config(stem)["candidate_id"]


def model_loader(unit, rec, data, stem, seed, family):
    """A cached loader of the recorded model that checks it reproduces the recorded test error."""
    kind = data.task_type

    @functools.cache
    def get():
        model = acf.from_state(unit.load_state("model"))
        got = ic.score(ic.predict(model, data.X_test), data.y_test, kind)
        tol = itc.REPRO_ACC if kind == "classification" else itc.REPRO_RMSE * max(1.0, abs(rec["err"]))
        if abs(got["err"] - rec["err"]) > tol:
            raise AssertionError(f"{stem} s{seed}: the recorded {family} core scores {got['err']} on test, its unit "
                                 f"recorded {rec['err']}")
        return model
    return get


# ----------------------------------------------------------------------------- query flags unit


def flags_config(stem, seed, core, source):
    return dict(experiment="fixrf_v1", role="query_flags", protocol=PROTOCOL, task=stem, seed=int(seed), core=core,
                source=source)


def run_flags(study, stem, seed, core, src_unit, trial, get_model, data, root=None):
    key, config = itc.ukey(study, stem, f"qd_{core}", seed), flags_config(stem, seed, core, itc.identity(src_unit))
    unit = itc.finished(key, config, root)
    if unit is not None:
        return unit
    started = time.perf_counter()
    with tracking.open_run(key, config=config, root=root) as run:
        run.load_resume()  # deterministic: an interrupted session computes everything again
        flags = fp.query_flags(get_model(), data.X_test)
        diag = trial.get("allcase_fix_diagnostics") or {}
        row = dict(task=stem, task_type=data.task_type, seed=int(seed), core=core, family=trial.get("family"),
                   tau=(trial.get("parameters") or {}).get("tau"), n_test=len(data.y_test), n_cases=flags["n_cases"],
                   neg_cases=flags["neg_cases"], top1_collapsed=int(flags["top1_collapsed"].sum()),
                   top1_neg_case=int(flags["top1_neg_case"].sum()), top1_duplicate=int(flags["top1_duplicate"].sum()),
                   collapsed_mass_mean=float(flags["collapsed_mass"].mean()) if len(data.y_test) else float("nan"),
                   neg_case_mass_mean=float(flags["neg_case_mass"].mean()) if len(data.y_test) else float("nan"),
                   recorded_top1_collapsed=diag.get("test_top1_collapsed"),
                   recorded_w_neg_entry_share=diag.get("w_neg_entry_share"),
                   recorded_w_cases_any_neg_share=diag.get("w_cases_any_neg_share"),
                   recorded_test_neff_median=diag.get("test_neff_median"))
        row["matches_recorded_collapsed"] = (row["recorded_top1_collapsed"] is not None
                                             and int(row["recorded_top1_collapsed"]) == row["top1_collapsed"])
        row["elapsed_seconds"] = time.perf_counter() - started
        run.save_state("flags", records.storable({k: flags[k] for k in fp.FLAGS}))
        run.log_record("row", row)
        run.log_final(records.numeric({k: v for k, v in row.items() if not isinstance(v, bool)}))
    print(f"[flags] {stem} s{seed} {core}: top-1 collapsed {row['top1_collapsed']}/{row['n_test']} (recorded "
          f"{row['recorded_top1_collapsed']}), neg cases {row['neg_cases']}/{row['n_cases']}", flush=True)
    return tracking.load_unit(key, config=config, root=root, arrays=False)


# ----------------------------------------------------------------------------- one job


def run_split(study, stem, seed, root=None, source_root=None):
    data = itc.load_data(stem, seed)
    fx_unit, fx_trial, fx_cid = acft_source(stem, seed, source_root)
    fx_rec = check_trial(fx_trial, data, FIX, fx_cid, seed, stem)
    get_fx = model_loader(fx_unit, fx_rec, data, stem, seed, FIX)
    itc.adapter_arm(study, stem, int(seed), FIX_ARM, dict(acft=itc.identity(fx_unit)), get_fx, data,
                    lambda context: {FIX_ARM: lambda: context}, {FIX_ARM: fx_rec["err"]}, root)
    run_flags(study, stem, seed, "acft", fx_unit, fx_trial, get_fx, data, root)
    ac_unit, ac_trial, ac_cid = ac_source(stem, seed, source_root)
    ac_rec = check_trial(ac_trial, data, CONTROL, ac_cid, seed, stem)
    run_flags(study, stem, seed, "ac", ac_unit, ac_trial, model_loader(ac_unit, ac_rec, data, stem, seed, CONTROL),
              data, root)


# ----------------------------------------------------------------------------- summary


def side(st, stem, seed, arm, root):
    """(eval row, final [n, C|1], p0_all, target, recorded source identity) of one adapter arm from its ctx/eval
    units; None when missing. The eval unit must have been made from this very context unit."""
    ev = itc.try_unit(itc.ukey(st, stem, f"{arm}_eval", seed), root)
    ctx = itc.try_unit(itc.ukey(st, stem, f"ctx_{arm}", seed), root)
    if ev is None or ctx is None:
        return None
    if (ev.config.get("context") or {}).get("unit") != ctx.info.run_id:
        raise AssertionError(f"{st} {stem} s{seed}: {arm}_eval was not made from the recorded ctx_{arm}")
    row = next(r for r in records.record(ev, "rows") if r["case_base"] == arm)
    part = itc.numpy_state(ctx.load_state("context"))["test"]
    final = np.asarray(itc.numpy_state(ev.load_state("test_predictions"))[arm], dtype=np.float64)
    return (row, final, np.asarray(part["p0_all"], dtype=np.float64), np.asarray(part["target"]),
            (ctx.config.get("source") or {}).get(arm))


def per_query(kind, final, p0, target):
    """Per-query arrays: before / after error indicator (classification) or squared error (regression), and for
    regression the category of ``tools/t1_adaptation_diagnostics.regression_diagnostics`` (the wrong-direction
    definition of the pair-RF summaries) with its summary."""
    if kind == "classification":
        t = target.astype(int)
        return dict(before=(p0.argmax(1) != t), after=(final.argmax(1) != t)), None
    from tools.t1_adaptation_diagnostics import regression_diagnostics
    pre, post, y = p0.reshape(-1), final.reshape(-1), target.reshape(-1).astype(np.float64)
    s, cases, _ = regression_diagnostics(pre, post, y)
    cat = np.array([c["category"] for c in cases], dtype=object)
    return dict(before=(pre - y) ** 2, after=(post - y) ** 2, category=cat), s


def check_pairing(stem, seed, sides, flags):
    """The two studies must describe the same test queries and the same recorded cores: (a) the ac and acft context
    test targets are equal elementwise (same split, same row order); (b) each core's adapter context was built from the
    very recorded core unit its query-flag unit read (ctx source identity == qd source identity)."""
    if sides["ac"] is not None and sides["acft"] is not None:
        ta, tf = sides["ac"][3], sides["acft"][3]
        if ta.shape != tf.shape or not np.array_equal(ta, tf):
            raise AssertionError(f"{stem} s{seed}: the ac ({INS_STUDY}) and acft context test targets differ")
    for c in CORES:
        if sides[c] is not None and flags[c] is not None and sides[c][4] != flags[c].config.get("source"):
            raise AssertionError(f"{stem} s{seed}: the {c} adapter context and qd_{c} read different recorded core "
                                 f"units ({sides[c][4]} vs {flags[c].config.get('source')})")


def collect(study, tasks, seeds, root=None, ins_root=None):
    """Unit rows (task x seed x core) with the per-query arrays kept aside for the query-group split; and missing."""
    rows, queries, missing = [], {}, []
    for stem in tasks:
        kind = itc.task_type_of(stem)
        for seed in seeds:
            sides = {"ac": side(INS_STUDY, stem, seed, AC_ARM, ins_root), "acft": side(study, stem, seed, FIX_ARM, root)}
            flags = {c: itc.try_unit(itc.ukey(study, stem, f"qd_{c}", seed), root) for c in CORES}
            for c in CORES:
                if sides[c] is None:
                    missing.append(f"{stem} s{seed} {c} adapter ({INS_STUDY} {AC_ARM}_eval)" if c == "ac" else
                                   f"{stem} s{seed} {c} adapter ({FIX_ARM}_eval)")
                if flags[c] is None:
                    missing.append(f"{stem} s{seed} qd_{c}")
            check_pairing(stem, seed, sides, flags)
            for c in CORES:
                if sides[c] is None:
                    continue
                r, final, p0, target, _ = sides[c]
                q, s = per_query(kind, final, p0, target)
                n = len(target)
                fl = None if flags[c] is None else records.record(flags[c], "row")
                out = dict(task=stem, task_type=kind, seed=int(seed), core=c, n=n, mode=r["selected_mode"],
                           leaf=r["selected_leaf"], ret_error=r["retrieval_error"], rf_error=r["test_error"],
                           ret_wrong=r["retrieval_wrong"], rf_wrong=r["wrong"], helped=r["helped"], harmed=r["harmed"],
                           mass_topk=r["test_topk_mass_mean"])
                # the stored predictions must reproduce the unit's own numbers
                if kind == "classification":
                    chk = (int(q["before"].sum()) - r["retrieval_wrong"], int(q["after"].sum()) - r["wrong"])
                    bad = any(chk)
                else:
                    chk = (math.sqrt(q["before"].mean()) - r["retrieval_error"], math.sqrt(q["after"].mean()) - r["test_error"])
                    bad = any(abs(x) > CHECK_TOL * max(1.0, r["test_error"]) for x in chk)
                if bad:
                    raise AssertionError(f"{stem} s{seed} {c}: stored predictions do not reproduce the unit's errors {chk}")
                if s is not None:
                    active = n - s["count_unchanged"]
                    out.update(active=active, wrong_direction=s["count_wrong_direction"],
                               wrong_direction_rate=s["count_wrong_direction"] / active if active else None,
                               worsened=s["worsened"], improved=s["improved"], worsened_rate=s["worsened"] / s["n"])
                else:
                    changed = r["helped"] + r["harmed"]
                    out.update(changed=changed, harmed_share_of_changed=r["harmed"] / changed if changed else None)
                if fl is not None:
                    out.update(tau=fl["tau"], neg_cases=fl["neg_cases"], n_cases=fl["n_cases"],
                               top1_collapsed=fl["top1_collapsed"], top1_neg_case=fl["top1_neg_case"],
                               neg_case_mass_mean=fl["neg_case_mass_mean"], collapsed_mass_mean=fl["collapsed_mass_mean"],
                               w_neg_entry_share=fl["recorded_w_neg_entry_share"],
                               flags_match_recorded=fl["matches_recorded_collapsed"])
                rows.append(out)
                queries[(stem, seed, c)] = q
            if flags["ac"] is not None:
                f = itc.numpy_state(flags["ac"].load_state("flags"))
                queries[(stem, seed, "flags")] = {"ac_top1_collapsed": np.asarray(f["top1_collapsed"], dtype=bool),
                                                  "ac_top1_neg_case": np.asarray(f["top1_neg_case"], dtype=bool)}
    return rows, queries, missing


def cells_of(rows):
    """{(method, task): {seed: dict(test_error, n, wrong)}} for tools/t1_pair_gate.compare."""
    cells = {}
    for r in rows:
        for pipe, err, wrong in (("ret", r["ret_error"], r["ret_wrong"]), ("rf", r["rf_error"], r["rf_wrong"])):
            cells.setdefault((f"{r['core']}_{pipe}", r["task"]), {})[r["seed"]] = dict(test_error=float(err), n=r["n"],
                                                                                       wrong=wrong)
    return cells


def gain_compare(cells, tasks, seeds):
    """Does the adapter gain more, RELATIVELY, on acft than on ac? Every statistic of this test is on ONE scale, the
    relative (log-ratio) scale:

    per task  g_core = seed mean of log((rf + eps) / (ret + eps)) (eps = 0.5 / n classification, 0 regression; the
              offset of the GMR of ``tools/t1_pair_gate.compare``); D = g_acft - g_ac (D < 0: the adapter cuts acft's
              error by a larger factor than ac's).
    W/T/L     the sign of D: win = D < 0, loss = D > 0. Ties: classification exact on the integer wrong counts (D = 0
              exactly iff prod_s (2 w_acft_rf + 1)(2 w_ac_ret + 1) == prod_s (2 w_acft_ret + 1)(2 w_ac_rf + 1), the same
              n per seed on both cores; the sign of D is also taken from this integer comparison); regression
              |D| <= 1e-9. A tied task enters the Wilcoxon test with D = 0 (dropped by its zero rule).
    GMR       exp(mean D) over the tasks; < 1 = acft's relative gain is larger.
    Wilcoxon  two-sided signed rank over the per-task D.

    A regression task with a zero error (log undefined) is 'undefined' and left out of all three. The absolute change
    difference (mean over seeds of (acft_rf - acft_ret) - (ac_rf - ac_ret), classification on the error rate) is kept
    per task as ``abs_change_diff`` (descriptive only) and ``scale_disagreements`` counts the tasks whose absolute sign
    is opposite to the sign of D."""
    from tools.t1_paper_main_table import wilcoxon
    per = []
    for t in tasks:
        need = [cells.get((m, t)) for m in METHODS]
        if not all(need) or any(s not in c for c in need for s in seeds):
            continue
        cls = itc.task_type_of(t) == "classification"
        cr, cf, fr, ff = need  # ac_ret, ac_rf, acft_ret, acft_rf
        absd = float(np.mean([(ff[s]["test_error"] - fr[s]["test_error"]) - (cf[s]["test_error"] - cr[s]["test_error"])
                              for s in seeds]))
        if cls:
            for s in seeds:
                if len({c[s]["n"] for c in need}) != 1:
                    raise AssertionError(f"{t} s{s}: the four cells do not share one test size")
            o = lambda c, s: 2 * int(c[s]["wrong"]) + 1  # noqa: E731  (2 (wrong + 0.5/n * n))
            lhs = math.prod(o(ff, s) * o(cr, s) for s in seeds)
            rhs = math.prod(o(fr, s) * o(cf, s) for s in seeds)
            D = float(np.mean([math.log(o(ff, s) / o(fr, s)) - math.log(o(cf, s) / o(cr, s)) for s in seeds]))
            res = "tie" if lhs == rhs else ("win" if lhs < rhs else "loss")
        else:
            def lg(a, b, s):
                num, den = a[s]["test_error"], b[s]["test_error"]
                return math.log(num / den) if num > 0 and den > 0 else float("nan")
            D = float(np.mean([lg(ff, fr, s) - lg(cf, cr, s) for s in seeds]))
            res = ("undefined" if not math.isfinite(D) else
                   "tie" if abs(D) <= REG_TIE else ("win" if D < 0 else "loss"))
        if res == "tie":
            D = 0.0
        disagree = res in ("win", "loss") and absd != 0 and ((absd < 0) != (res == "win"))
        per.append(dict(task=t, log_gain_ratio=D, result=res, abs_change_diff=absd, scale_disagreement=disagree))
    finite = [r["log_gain_ratio"] for r in per if r["result"] != "undefined"]
    stat, p, nz = wilcoxon(finite)
    w = lambda k: sum(r["result"] == k for r in per)  # noqa: E731
    return dict(A="gain(acft)", B="gain(ac)", tasks=len(per), wins=w("win"), ties=w("tie"), losses=w("loss"),
                wtl=f"{w('win')}/{w('tie')}/{w('loss')}", undefined=w("undefined"),
                gmr=math.exp(sum(finite) / len(finite)) if finite else float("nan"), wilcoxon_stat=stat, n_nonzero=nz,
                p=p, scale="relative: W/T/L = sign of D, GMR = exp(mean D), Wilcoxon over D",
                scale_disagreements=sum(r["scale_disagreement"] for r in per), per_task=per)


def scopes_of(tasks):
    """all / classification / regression / legacy / transfer / no_zebra. The legacy / transfer groups come from the
    prereg (``tools/t1_paper_main_table.load_tasks``, 20 + 9); a failure to load them, or a protocol task without a
    group, stops the summary (no silent fallback)."""
    from tools.t1_paper_main_table import load_tasks
    groups = {k: v["group"] for k, v in load_tasks().items()}
    lost = sorted(set(TASKS) - set(groups))
    if lost:
        raise ValueError(f"protocol tasks without a legacy / transfer group in the prereg: {lost}")
    out = {"all": list(tasks), "classification": [t for t in tasks if itc.task_type_of(t) == "classification"],
           "regression": [t for t in tasks if itc.task_type_of(t) == "regression"],
           "legacy": [t for t in tasks if groups.get(t) == "legacy"],
           "transfer": [t for t in tasks if groups.get(t) == "transfer"],
           "no_zebra": [t for t in tasks if t not in ZEBRA]}
    return out


def wrong_direction_block(rows, tasks, core):
    sub = [r for r in rows if r["core"] == core and r["task"] in tasks and r["task_type"] == "regression"]
    rates = [r["wrong_direction_rate"] for r in sub if r.get("wrong_direction_rate") is not None]
    active = sum(r["active"] for r in sub)
    return dict(core=core, units=len(sub), tasks=len({r["task"] for r in sub}),
                mean_rate=float(np.mean(rates)) if rates else float("nan"),
                pooled_rate=sum(r["wrong_direction"] for r in sub) / active if active else float("nan"),
                active=active, wrong_direction=sum(r["wrong_direction"] for r in sub),
                mean_worsened_rate=float(np.mean([r["worsened_rate"] for r in sub])) if sub else float("nan"))


def classification_change_block(rows, tasks, core):
    sub = [r for r in rows if r["core"] == core and r["task"] in tasks and r["task_type"] == "classification"]
    h, x = sum(r["helped"] for r in sub), sum(r["harmed"] for r in sub)
    return dict(core=core, units=len(sub), fixed=h, harmed=x,
                harmed_share_of_changed=x / (h + x) if h + x else float("nan"))


def query_groups(queries, tasks, seeds):
    """Pooled over the tasks of each type and the seeds, per query group (from the ac core's flags: True / False)
    and core: classification n, retrieval wrong, RF wrong, fixed, harmed; regression n, retrieval and RF RMS over the
    queries (train-standardised units), applied corrections, wrong direction. Only (task, seed) with both cores and
    the ac flags."""
    out = []
    for kind in ("classification", "regression"):
        for g in GROUPS:
            for val in (True, False):
                for core in CORES:
                    acc = dict(n=0, before=0.0, after=0.0, fixed=0, harmed=0, active=0, wrong_direction=0, tasks=set())
                    for t in tasks:
                        if itc.task_type_of(t) != kind:
                            continue
                        for s in seeds:
                            fl = queries.get((t, s, "flags"))
                            if fl is None or (t, s, "ac") not in queries or (t, s, "acft") not in queries:
                                continue
                            q = queries[(t, s, core)]
                            m = fl[g] == val
                            if len(m) != len(q["before"]):
                                raise AssertionError(f"{t} s{s}: flags and predictions differ in length")
                            if not m.any():
                                continue
                            acc["tasks"].add(t)
                            acc["n"] += int(m.sum())
                            acc["before"] += float(q["before"][m].sum())
                            acc["after"] += float(q["after"][m].sum())
                            if kind == "classification":
                                acc["fixed"] += int((q["before"][m] & ~q["after"][m]).sum())
                                acc["harmed"] += int((~q["before"][m] & q["after"][m]).sum())
                            else:
                                cat = q["category"][m]
                                acc["active"] += int((cat != "unchanged").sum())
                                acc["wrong_direction"] += int((cat == "wrong_direction").sum())
                    n = acc["n"]
                    row = dict(task_type=kind, group=g, value=val, core=core, tasks=len(acc["tasks"]), n=n)
                    if kind == "classification":
                        row.update(ret_error=acc["before"] / n if n else float("nan"),
                                   rf_error=acc["after"] / n if n else float("nan"), fixed=acc["fixed"],
                                   harmed=acc["harmed"])
                    else:
                        row.update(ret_rms=math.sqrt(acc["before"] / n) if n else float("nan"),
                                   rf_rms=math.sqrt(acc["after"] / n) if n else float("nan"), active=acc["active"],
                                   wrong_direction=acc["wrong_direction"],
                                   wrong_direction_rate=acc["wrong_direction"] / acc["active"] if acc["active"]
                                   else float("nan"))
                    out.append(row)
    return out


def summarize(study, tasks, seeds, out_dir=None, root=None, ins_root=None):
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import holm
    rows, queries, missing = collect(study, tasks, seeds, root, ins_root)
    cells = cells_of(rows)
    scopes = scopes_of(tasks)
    comparisons, wdir, cchange = [], [], []
    for scope, st in scopes.items():
        fam = [dict(compare(cells, itc.task_type_of, a, b, st, seeds), scope=scope, family="primary")
               for a, b in PRIMARY]
        fam.append(dict(gain_compare(cells, st, seeds), scope=scope, family="primary"))
        adj = holm({i: c["p"] for i, c in enumerate(fam) if math.isfinite(c["p"])})
        for i, c in enumerate(fam):
            c.update(p_holm=adj.get(i, float("nan")), holm_family_size=len(adj))
        comparisons += fam
        for a, b in REFERENCE:
            comparisons.append(dict(compare(cells, itc.task_type_of, a, b, st, seeds), scope=scope,
                                    family="reference (not corrected)", p_holm=float("nan"), holm_family_size=0))
        for core in CORES:
            wdir.append(dict(wrong_direction_block(rows, st, core), scope=scope))
            cchange.append(dict(classification_change_block(rows, st, core), scope=scope))
    groups = query_groups(queries, tasks, seeds)
    per_task = []
    for t in tasks:
        d = dict(task=t, task_type=itc.task_type_of(t))
        for m in METHODS:
            c = cells.get((m, t), {})
            d[m] = float(np.mean([c[s]["test_error"] for s in seeds])) if all(s in c for s in seeds) else None
        for core in CORES:
            sub = [r for r in rows if r["task"] == t and r["core"] == core]
            d[f"{core}_modes"] = "/".join(r["mode"] for r in sorted(sub, key=lambda r: r["seed"]))
            nt = sum(r["n"] for r in sub if "top1_collapsed" in r)
            d[f"{core}_top1_collapsed_share"] = (sum(r["top1_collapsed"] for r in sub if "top1_collapsed" in r) / nt
                                                 if nt else None)
            d[f"{core}_neg_entry_share"] = _mean(r.get("w_neg_entry_share") for r in sub)
            d[f"{core}_neg_case_mass"] = _mean(r.get("neg_case_mass_mean") for r in sub)
            if d["task_type"] == "regression":
                d[f"{core}_wrong_direction_rate"] = _mean(r.get("wrong_direction_rate") for r in sub)
            if sub and "tau" in sub[0]:
                d[f"{core}_tau"] = "/".join(str(r.get("tau")) for r in sorted(sub, key=lambda r: r["seed"]))
        per_task.append(d)
    mismatch = [f"{r['task']} s{r['seed']} {r['core']}" for r in rows if r.get("flags_match_recorded") is False]
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study
    out_dir.mkdir(parents=True, exist_ok=True)
    itc.write_csv(out_dir / "rows.csv", rows)
    itc.write_csv(out_dir / "per_task.csv", per_task)
    itc.write_csv(out_dir / "comparisons.csv", [{k: v for k, v in c.items() if k != "per_task"} for c in comparisons])
    itc.write_csv(out_dir / "wrong_direction.csv", wdir)
    itc.write_csv(out_dir / "classification_changes.csv", cchange)
    itc.write_csv(out_dir / "query_groups.csv", groups)
    (out_dir / "summary.json").write_text(json.dumps(dict(
        study=study, status=STATUS, n_rows=len(rows), missing=missing, flag_mismatch=mismatch,
        comparisons=comparisons, wrong_direction=wdir, classification_changes=cchange, query_groups=groups),
        indent=1, default=float))
    (out_dir / "summary.md").write_text(report(study, rows, missing, mismatch, comparisons, wdir, cchange, groups,
                                               per_task))
    print(f"[summary] {len(rows)} rows, {len(missing)} missing -> {out_dir}", flush=True)
    absent = [c for c in CORES if not any(r["core"] == c for r in rows)]
    if absent:  # the files above still list what is missing; the exit status says the summary is not usable
        print(f"[summary] ERROR: no recorded adapter unit for core(s) {absent} "
              f"(ac: {INS_STUDY} arm {AC_ARM}; acft: {study}); check --root / --ins-runs", file=sys.stderr, flush=True)
        return 2
    return 0


def _mean(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return float(np.mean(v)) if v else None


def _f(x, d=4):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else format(x, f".{d}f")


def _pct(x):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{100 * x:.1f}%"


def report(study, rows, missing, mismatch, comparisons, wdir, cchange, groups, per_task):
    md = [f"# {study}: pair random-forest adapter on the audit-fixed all-case core (acft) vs the control (ac)", "",
          f"Status: {STATUS} (configs/t1/fix_pairrf_20261207_r760/DECLARATION.md). Generated by "
          "`tools/t1_fix_pairrf.py --mode summarize` from runs/ only.", "",
          "Question: does the adapter's gain, and the model's standing, depend on the negative effective weights / "
          "collapsed neighbours of the unfixed core? `ac` = recorded `nnknn_ac` (control: leaky glocal weights), "
          "`acft` = recorded `nnknn_acft` (all audit fixes, tau re-selected), both from study "
          f"{SOURCE_STUDY}, same splits. `_ret` = retrieval only (the context's all-case prediction p0_all), `_rf` = "
          "+ pair random-forest adapter. Both adapters come from the identical code path and recipe "
          "(`tools/t1_insert_clean.adapter_arm`: K = 10, Heuzi's local_pair_random_forest leaf 5 / 20, leaf x res/ren "
          f"chosen on validation, test once); the ac side is the recorded arm `full` of study {INS_STUDY}.", "",
          "Errors: classification error, regression RMSE in train-standardised units. W/T/L on the 3-seed mean per "
          "task (A better / tie / worse; classification ties exact on integer wrong counts, regression |d| <= 1e-9); "
          "GMR = geometric mean over tasks of error_A / error_B (0.5/n offset for classification); two-sided Wilcoxon "
          "over the per-task mean log ratios; Holm within the four primary tests of each scope (scopes overlap and are "
          "not jointly corrected). gain(acft) vs gain(ac) is entirely on the relative scale: per task D = seed mean "
          "log((rf + eps) / (ret + eps)) of acft minus that of ac; W/T/L = sign of D (win = D < 0, the adapter cuts "
          "acft's error by a larger factor; classification ties exact on the integer wrong counts, regression "
          "|D| <= 1e-9), GMR = exp(mean D), Wilcoxon over D. The absolute change difference is in "
          "`summary.json` per task (descriptive); 'scale disagreements' counts tasks where its sign differs from D's.",
          "", "`tasks` counts only tasks with all seeds of both methods present (out of 29 in scope `all`); a task "
          "with any missing unit drops out of that comparison and is listed under missing.", "",
          "Wrong direction (regression): an applied correction (|final - p0_all| > EPS of "
          "`tools/t1_adaptation_diagnostics.regression_diagnostics`) whose sign is opposite to the residual "
          "target - p0_all; rate = wrong / applied per unit (mean over units) and pooled (sum / sum).", "",
          f"Rows: {len(rows)}; missing: {len(missing)}; query-flag totals differing from the recorded "
          f"diagnostics: {len(mismatch)}", ""]
    if missing:
        md += [f"- missing: {m}" for m in missing[:60]] + ([f"- ... {len(missing) - 60} more"] if len(missing) > 60
                                                          else []) + [""]
    if mismatch:
        md += [f"- flag total differs from the recorded diagnostic: {m}" for m in mismatch[:30]] + [""]
    md += ["## 1. Pooled comparisons", "", "| scope | A | vs | tasks | W/T/L | GMR | p | p Holm | family |",
           "|---|---|---|---:|---|---:|---:|---:|---|"]
    md += [f"| {c['scope']} | {c['A']} | {c['B']} | {c['tasks']} | {c['wtl']} | {_f(c['gmr'])} | {_f(c['p'])} | "
           f"{_f(c['p_holm'])} | {c['family']} |" for c in comparisons]
    md += ["", "gain(acft) vs gain(ac), relative scale; undefined (zero regression error) / tasks whose absolute "
           "change difference points the other way: " +
           "; ".join(f"{c['scope']} {c['undefined']} / {c['scale_disagreements']}" for c in comparisons
                     if c["A"] == "gain(acft)")]
    md += ["", "## 2. Regression: corrections that point the wrong way on test", "",
           "| scope | core | units | applied | wrong | mean rate | pooled rate | mean worsened rate |",
           "|---|---|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {b['scope']} | {b['core']} | {b['units']} | {b['active']} | {b['wrong_direction']} | "
           f"{_pct(b['mean_rate'])} | {_pct(b['pooled_rate'])} | {_pct(b['mean_worsened_rate'])} |"
           for b in wdir if b["units"]]
    md += ["", "Classification analogue (changed predictions): fixed = wrong before, right after; harmed = the "
           "reverse.", "", "| scope | core | units | fixed | harmed | harmed / changed |", "|---|---|---:|---:|---:|---:|"]
    md += [f"| {b['scope']} | {b['core']} | {b['units']} | {b['fixed']} | {b['harmed']} | "
           f"{_pct(b['harmed_share_of_changed'])} |" for b in cchange if b["units"]]
    md += ["", "## 3. Split by query: the queries whose top-1 case is collapsed / has a negative weight entry under ac",
           "", "Groups from the ac core's per-query flags (`qd_ac`); both cores scored on the same test queries, "
           "pooled over tasks and seeds (descriptive, no test).", "",
           "| task type | group | value | core | tasks | queries | ret | RF | fixed / applied | harmed / wrong dir. |",
           "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for g in groups:
        if g["task_type"] == "classification":
            md.append(f"| {g['task_type']} | {g['group']} | {g['value']} | {g['core']} | {g['tasks']} | {g['n']} | "
                      f"{_f(g['ret_error'])} | {_f(g['rf_error'])} | {g['fixed']} | {g['harmed']} |")
        else:
            md.append(f"| {g['task_type']} | {g['group']} | {g['value']} | {g['core']} | {g['tasks']} | {g['n']} | "
                      f"{_f(g['ret_rms'])} | {_f(g['rf_rms'])} | {g['active']} | {g['wrong_direction']} "
                      f"({_pct(g['wrong_direction_rate'])}) |")
    md += ["", "## 4. Per task (3-seed means)", "",
           "| task | ac ret | ac RF | acft ret | acft RF | ac neg entries | ac top-1 collapsed | acft top-1 collapsed "
           "| ac wrong dir. | acft wrong dir. | modes ac / acft |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for d in per_task:
        md.append(f"| {d['task']} | " + " | ".join(_f(d[m]) for m in METHODS) +
                  f" | {_pct(d.get('ac_neg_entry_share'))} | {_pct(d.get('ac_top1_collapsed_share'))} | "
                  f"{_pct(d.get('acft_top1_collapsed_share'))} | {_pct(d.get('ac_wrong_direction_rate'))} | "
                  f"{_pct(d.get('acft_wrong_direction_rate'))} | {d.get('ac_modes', '')} / {d.get('acft_modes', '')} |")
    return "\n".join(md) + "\n"


# ----------------------------------------------------------------------------- CLI


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True)
    parser.add_argument("--mode", choices=("run", "summarize"), default="run")
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), help="config stems or bare dataset names")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--root", default=None, help="run root of this study (default $NNKNN_RUNS)")
    parser.add_argument("--source-runs", default=None, help=f"run root holding {SOURCE_STUDY} (default: --root)")
    parser.add_argument("--ins-runs", default=None, help=f"run root holding {INS_STUDY} (default: --root)")
    parser.add_argument("--out", default=None, help="summary directory (default: results/t1/<study>)")
    args = parser.parse_args(argv)
    tasks = list(dict.fromkeys(itc.resolve_task(t) for t in args.tasks))  # every name checked before anything runs
    records.check_study(args.study, args.root)
    torch.set_num_threads(1)
    if args.mode == "summarize":
        return summarize(args.study, tasks, args.seeds, args.out, args.root, args.ins_runs or args.root)
    records.check_unit_paths(args.study, [(itc.EXPERIMENT, t, u, f"s{s}") for t in tasks for u in planned_units()
                                          for s in args.seeds], args.root)
    for stem in tasks:
        torch.set_num_threads(itc.task_config(stem)["torch_threads"])
        for seed in args.seeds:
            run_split(args.study, stem, int(seed), args.root, args.source_runs or args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
