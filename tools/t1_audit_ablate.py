"""Audit ablation of the all-case NN-kNN core (study audit_ablate_20261208_r760, pilot audit_ablate_pilot_20261208_r760).

Exploratory, our choice, not a PI decision (configs/t1/audit_ablate_20261208/DECLARATION.md). Every point of the
2026-12-03 mathematics audit is an opt-in switch of model/t1/audit_ablate.py (families ``nnknn_aa_*``); the arms are
TRAINED by tools/t1_grid_search.py with the configs this tool writes. Sub-commands, in the order a runner uses them:

    pilot --task T --term bias|locality [--lambdas ...] --study audit_ablate_pilot_20261208_r760
        the gradient-ratio pilot (own runner): dev seed 20, 30 epochs, validation only, the test stream is never
        scored; one unit per lambda at runs/t1/<pilot study>/<task>/<family>/pilot/<candidate>/s20.
    pilot-summary [--extend]
        the declared pilot rule (DECLARATION section 4); writes configs/t1/audit_ablate_20261208/lambda_grid.json and
        results/t1/<pilot study>/pilot.csv. Exit 2: a pilot unit is missing; 3: no lambda reached the ratio, rerun the
        pilot with one more decade (``jobs --phase pilot --extend``) and call ``pilot-summary --extend``; 4: the
        declared extension did not reach it either (stop and ask).
    configs --phase 1|2|3a|3b|3c [--check] | configs --phase 3b --tasks TASK [TASK ...]
        phase 1: <task>__p1.yaml (fixed: idd, dloo, entx, msk, gid) from committed files only, and <task>__bc.yaml /
        <task>__la.yaml (grid over the pilot's three lambdas; needs lambda_grid.json). Phase 2: reads the bc / la
        evaluation units (selected lambdas) and the recorded nnknn_acft evaluation units (tau_acft) from runs/, the
        training targets of the dev-seed 20 / 21 splits (sigma_y for the ll flag, no training), writes selected.json
        and <task>__p2.yaml. Phase 3a (fair test, DECLARATION section 8; committed files only): <task>__p3lb.yaml (fixed
        ac_lb, acg_lb, all_lb at 600/60), <task>__p3t.yaml (grids: acg_t, entx_t over tau, msk_t over tau x K, at
        300/40), <task>__p3at.yaml (grid: all_t over tau at 600/60). Phase 3b: reads the all_t evaluation units (tau
        selected on dev seeds), writes selected_p3.json and <task>__p3c.yaml (grid: all_fin over lambda_b x lambda_loc
        with 0 selectable, at the all_t tau, 600/60). ``--tasks`` (3b only, not with --check): only the named tasks, as
        their all_t units finish; their entries are merged into selected_p3.json (others kept), so the files end up the
        same as one run over all 29. Phase 3c (committed files only, declared 2026-12-10): <task>__p3w.yaml (grid:
        entx_tw over tau in {2, 4, 8, 16, 32} x tau_ac at 300/40, entx_t's settings on a wider grid).
    jobs --phase pilot|1|rf1|2|rf2|summary|3a|rf3a|3b|rf3b|3c|rf3c|summary3 --out FILE.jsonl
        job lines for the r760 supervisor queue (name, cwd, argv, log, est_seconds, mem_gb; no dependencies: each phase
        is its own file, appended by hand when the previous one has finished).
    pairrf --study S --tasks .. --seeds .. --arms ..
        the pair random-forest adapter on recorded evaluation units through tools/t1_insert_clean.adapter_arm unchanged
        (K = 10, Heuzi's local pair RF leaf 5 / 20, res/ren chosen on validation, test once). Nothing is retrained.
    summarize --study S [--upto 1|2|3]
        reads runs/ only; writes results/t1/<study>/ (csv files, ablation_matrix.md, audit_points/<point>.md with a
        blank Conclusion line each, audit_append.md). Exit 2 when a unit is missing (completeness.csv lists them), so
        it can run after phase 1 alone (``--upto 1`` expects phase-1 arms only; ``--upto 3`` adds the phase-3 arms,
        the fair-test comparisons and audit_points/PHASE3-fair-test.md).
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
from model.t1 import audit_ablate as aa  # noqa: E402

DEFAULT_STUDY = "audit_ablate_20261208_r760"
PILOT_STUDY = "audit_ablate_pilot_20261208_r760"
PACK = REPO / "configs" / "t1" / "audit_ablate_20261208"
SOURCE_STUDY = "allcase_fix_20261206_r760"  # reused nnknn_ac / acg / acl / acr / acf / acft (never retrained)
INS_STUDY = "insert_clean_20261207_r760"  # reused ac + pair RF (arm 'full')
FIXRF_STUDY = "fix_pairrf_20261207_r760"  # reused acft + pair RF (arm 'acft')
STATUS = "exploratory, our choice, not a PI decision"
SEEDS = (50, 51, 52)
DEV_SEEDS = (20, 21)
PILOT_SEED, PILOT_EPOCHS = 20, 30
PILOT_LAMBDAS = {"bias": (0.01, 0.1, 1.0, 10.0, 100.0), "locality": (0.01, 0.1, 1.0, 10.0)}
PILOT_TERM = {"bias": dict(family="nnknn_aa_bc", key="lambda_case_bias", group="bias"),
              "locality": dict(family="nnknn_aa_la", key="lambda_expdist", group="all")}
RATIO_TARGET, GRID_DECADES = 0.01, 3
R760 = dict(cwd="/mnt/largedata/NN-KNN/neural-cbr", python="/mnt/largedata/NN-KNN/.venv/bin/python",
            logs="/mnt/largedata/NN-KNN/logs")
ALPHA = 0.05
HOLM_MIN_TASKS = 10  # declared: a scope with n < 10 is never Holm-corrected
DESCRIPTIVE_SCOPES = ("S1", "repr_mlp")
DESCRIPTIVE_PAIRS = (("dloo", "idd"),)  # its own scope is repr_mlp (n = 10): reported descriptively (design section 5)
REPRO_ACC, REPRO_RMSE = 1e-9, 1e-5
PARITY = 1e-6
ZEBRA = ("classification__zebra", "classification__zebra_special")
PIPES = ("ret", "rf")
TEST_FILE = "tests/test_t1_audit_ablate_20261208.py"


def fam(arm: str) -> str:
    return f"nnknn_aa_{arm}"


P1_FIXED = ("idd", "dloo", "entx", "msk", "gid")
P1_GRID = ("bc", "la")
P1_ARMS = P1_FIXED + P1_GRID
P2_ARMS = tuple(f[len("nnknn_aa_"):] for f in aa.PHASES[2])
AA_ARMS = P1_ARMS + P2_ARMS
REUSED = {"ac": "nnknn_ac", "acg": "nnknn_acg", "acl": "nnknn_acl", "acr": "nnknn_acr", "acf": "nnknn_acf",
          "acft": "nnknn_acft"}
NO_RF = ("acl", "acr", "acf")  # reused, never given a pair-RF run (design section 1)
RF1_ARMS = P1_ARMS + ("acg",)  # new pair-RF runs after phase 1 (acg: on the reused units)
RF2_ARMS = P2_ARMS
CONFIG_OF = {**{a: "p1" for a in P1_FIXED}, "bc": "bc", "la": "la", **{a: "p2" for a in P2_ARMS}}
LAMBDA_KEY = {"bc": "lambda_case_bias", "la": "lambda_expdist"}
assert set(AA_ARMS) == {f[len("nnknn_aa_"):] for p in (1, 2) for f in aa.PHASES[p]}

# phase 3 (2026-12-09, DECLARATION section 8): the fair test of the audited choices. Stage 3a needs committed files
# only; 3b (all_fin) needs the tau that all_t selected.
LONG = (600, 60)  # the longer budget (refit epochs, patience)
TAU_FACTORS = (0.5, 1.0, 2.0, 4.0)  # tau grid = factor x tau_ac
MSK_KS = (5, 10, 20)  # mask K, selected jointly with tau
BIAS_GRID3 = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)  # lambda_case_bias inside ALL, 0 selectable
LOC_GRID3 = (0.0, 0.001, 0.01, 0.1, 1.0)  # lambda_expdist inside ALL (regression), 0 selectable
P3_FIXED = ("ac_lb", "acg_lb", "all_lb")
P3_TAU = ("acg_t", "entx_t", "msk_t", "all_t")
P3A_ARMS = P3_FIXED + P3_TAU
P3B_ARMS = ("all_fin",)
# stage 3c (2026-12-10, DECLARATION section 8, exploratory): entx_t picked the upper edge 4x on 22 of 29 tasks, so
# entx_tw repeats it on a wider grid (committed files only; same screen / refit / selection settings as entx_t)
TAU_FACTORS_W = (2.0, 4.0, 8.0, 16.0, 32.0)
P3C_ARMS = ("entx_tw",)
P3_ARMS = P3A_ARMS + P3B_ARMS + P3C_ARMS
P3_GRID = P3_TAU + P3B_ARMS + P3C_ARMS
RF3A_ARMS, RF3B_ARMS, RF3C_ARMS = P3A_ARMS, P3B_ARMS, P3C_ARMS
CONFIG_OF.update(ac_lb="p3lb", acg_lb="p3lb", all_lb="p3lb", acg_t="p3t", entx_t="p3t", msk_t="p3t", all_t="p3at",
                 all_fin="p3c", entx_tw="p3w")
BUDGET_OF = {a: LONG for a in ("ac_lb", "acg_lb", "all_lb", "all_t", "all_fin")}  # others: the control's 300 / 40
P3_SELECTS = {"acg_t": ("tau",), "entx_t": ("tau",), "msk_t": ("tau", "top_k"), "all_t": ("tau",),
              "all_fin": ("lambda_case_bias", "lambda_expdist"), "entx_tw": ("tau",)}
assert all(aa.FAMILIES[fam(a)]["phase"] == 3 for a in P3_ARMS)

# (n_train, input width D, r760 seconds per nnknn_ac fit, r760 eval seconds, recorded peak RSS GB) per task: the
# insert_clean sizing of 2026-12-07 (r760-recorded fit times of allcase_fix_20261206_r760). For job estimates only.
SIZES = {
    "classification__balance": (375, 4, 23, 2, 0.75), "classification__breast_cancer": (341, 30, 21, 2, 0.76),
    "classification__digits": (1077, 64, 152, 17, 1.16), "classification__iris": (90, 4, 15, 1, 0.74),
    "classification__tabarena_363614": (449, 83, 44, 6, 0.83),
    "classification__tabarena_363623": (2500, 73, 355, 103, 2.35),
    "classification__tabarena_363626": (500, 61, 57, 9, 0.97),
    "classification__tabarena_363681": (3000, 120, 889, 481, 2.57),
    "classification__tabarena_363702": (1595, 250, 622, 129, 2.84),
    "classification__tabarena_363704": (2212, 229, 150, 32, 1.6),
    "classification__tabarena_363711": (849, 345, 338, 43, 2.23), "classification__wine": (106, 13, 15, 1, 0.75),
    "classification__zebra": (66, 2, 7, 1, 0.75), "classification__zebra_special": (132, 2, 10, 1, 0.76),
    "regression__abalone": (2505, 10, 140, 22, 1.32), "regression__airfoil": (901, 5, 106, 10, 0.87),
    "regression__body_fat": (150, 10, 16, 1, 0.76), "regression__car": (3977, 7, 186, 25, 1.35),
    "regression__diabets": (264, 10, 21, 2, 0.76), "regression__energy_efficiency": (460, 8, 40, 3, 0.79),
    "regression__student_performance": (389, 58, 33, 3, 0.79),
    "regression__tabarena_363625": (515, 8, 51, 7, 0.85), "regression__tabarena_363631": (3000, 26, 305, 694, 3.38),
    "regression__tabarena_363675": (669, 11, 78, 10, 0.92), "regression__tabarena_363686": (3000, 16, 199, 121, 2.38),
    "regression__tabarena_363693": (3000, 9, 284, 450, 2.91),
    "regression__tabarena_363705": (3000, 81, 1685, 1532, 2.89), "regression__wine": (3897, 11, 266, 36, 1.74),
    "regression__yacht": (184, 6, 30, 2, 0.76)}
# training-time factor of an arm against one nnknn_ac fit (margins, not measured): the exact entmax backward and the
# first-batch split gradients cost more; locality adds a top-K pass per batch and on validation
SLOW = {"entx": 2.0, "gid": 1.3, "bc": 1.2, "bp": 1.2, "la": 1.5, "ll": 1.5, "entx_t": 2.0, "entx_tw": 2.0}
SLOW_ALL = 1.6


# ============================================================================ tasks


def stems() -> tuple[str, ...]:
    from tools import t1_insert_clean as itc
    return itc.TASKS


def resolve_task(arg: str) -> str:
    from tools import t1_insert_clean as itc
    return itc.resolve_task(arg)


def task_type_of(stem: str) -> str:
    return stem.split("__", 1)[0]


def task_info(stem: str) -> dict:
    """The control winner of the task (configs/t1/allcase_fix_20261206/<task>.yaml): type, representation, S, tau."""
    from tools import t1_insert_clean as itc
    c = itc.task_config(stem)
    p = c["params"]
    return dict(task_type=task_type_of(stem), representation=p["representation"], S=int(p["glocal_fw_set_num"]),
                tau_ac=float(p["tau"]), params=dict(p), cid=c["candidate_id"], epochs=c["epochs"],
                patience=c["patience"])


def selected_file() -> dict:
    p = PACK / "selected.json"
    return json.loads(p.read_text())["tasks"] if p.is_file() else {}


def ll_flags() -> dict:
    return {t: bool(v.get("ll_flag")) for t, v in selected_file().items()}


def applies(arm: str, info: dict, ll_flag: bool = False) -> bool:
    """Whether arm runs on (or is defined for) the task: dloo on mlp winners, gid on S > 1, locality arms on
    regression, ll on the flagged regression tasks, acl on classification."""
    t = info["task_type"]
    if arm == "acl":
        return t == "classification"
    if arm == "dloo":
        return info["representation"] == "mlp"
    if arm == "gid":
        return info["S"] > 1
    if arm in ("la", "all_b", "all_c"):
        return t == "regression"
    if arm == "ll":
        return t == "regression" and bool(ll_flag)
    return True


# ============================================================================ pilot


def pilot_plan(sizes: dict) -> dict:
    """The declared pilot tasks from training sizes {stem: n_train}: per task type the largest and the smallest N
    (bias, 4 tasks); the regression largest, smallest and median N (locality, 3 tasks). Ties broken by the task
    name (sorted by (N, name)); the median of an even count is the lower one."""
    out = {}
    by = {k: sorted((n, t) for t, n in sizes.items() if task_type_of(t) == k) for k in ("classification", "regression")}
    bias = []
    for k in ("classification", "regression"):
        if by[k]:
            bias += [by[k][-1][1], by[k][0][1]]
    reg = by["regression"]
    loc = [reg[-1][1], reg[0][1], reg[(len(reg) - 1) // 2][1]] if reg else []
    out["bias"] = list(dict.fromkeys(bias))
    out["locality"] = list(dict.fromkeys(loc))
    out["sizes"] = {t: int(n) for t, n in sorted(sizes.items())}
    out["lambdas"] = {k: list(v) for k, v in PILOT_LAMBDAS.items()}
    out["rule"] = ("per task type the largest and smallest training N (bias), plus the regression median N "
                   "(locality); ties by task name; dev seed 20 split")
    return out


def train_sizes(tasks) -> dict:
    """Training rows of each task's dev-seed-20 split (loads the data; no training)."""
    from tools import t1_insert_clean as itc
    return {t: int(len(itc.load_data(t, PILOT_SEED).y_train)) for t in tasks}


def term_lambdas(term: str, extend: bool = False) -> list[float]:
    lams = list(PILOT_LAMBDAS[term])
    return lams + [lams[-1] * 10.0] if extend else lams


def pilot_params(stem: str, term: str, lam: float) -> dict:
    return dict(task_info(stem)["params"], **{PILOT_TERM[term]["key"]: float(lam)})


def pilot_key(study, stem, term, lam):
    from model.common.artifacts import config_id
    return records.key(study, stem, PILOT_TERM[term]["family"], "pilot", config_id(pilot_params(stem, term, lam)),
                       f"s{PILOT_SEED}")


def pilot_config(stem, term, lam, epochs=PILOT_EPOCHS):
    from tools import t1_insert_clean as itc
    c = itc.task_config(stem)
    return dict(kind="t1_audit_pilot", status=STATUS, declaration="configs/t1/audit_ablate_20261208/DECLARATION.md",
                task=stem, term=term, family=PILOT_TERM[term]["family"], lam=float(lam),
                parameters=records.jsonable(pilot_params(stem, term, lam)), seed=PILOT_SEED, epochs=int(epochs),
                patience=int(epochs), data=dict(dataset=c["dataset"], splits=c["splits"]),
                ratio_group=PILOT_TERM[term]["group"])


def unit_ratio(history: list, group: str) -> tuple[float, list]:
    """(median over epochs, per-epoch list) of ||grad_reg|| / ||grad_task|| on ``group`` (first batch of each
    epoch); epochs with a zero task norm are left out."""
    per = []
    for h in history:
        t = (h.get("grad_task_norm") or {}).get(group)
        r = (h.get("grad_reg_norm") or {}).get(group)
        per.append(float(r) / float(t) if t and r is not None and float(t) > 0 else float("nan"))
    finite = [x for x in per if math.isfinite(x)]
    return (float(np.median(finite)) if finite else float("nan")), per


def run_pilot(study, stem, term, lambdas, root=None, epochs=PILOT_EPOCHS, data_of=None) -> list[dict]:
    """One unit per lambda (validation only, the test rows are never passed to the model)."""
    import tools.t1_grid_search as gs
    from tools import t1_insert_clean as itc
    spec = PILOT_TERM[term]
    if spec["family"] == "nnknn_aa_la" and task_type_of(stem) != "regression":
        raise SystemExit(f"{stem}: the locality pilot runs on regression tasks only")
    full = (data_of or itc.load_data)(stem, PILOT_SEED)
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val,
                   task=full.task_type, classes=full.num_classes)
    rows = []
    for lam in lambdas:
        key, config = pilot_key(study, stem, term, lam), pilot_config(stem, term, lam, epochs)
        unit = itc.finished(key, config, root)
        if unit is None:
            params = pilot_params(stem, term, lam)
            started = time.perf_counter()
            with tracking.open_run(key, config=config, root=root) as run:
                run.load_resume()  # deterministic: an interrupted unit computes everything again
                torch.manual_seed(PILOT_SEED)
                np.random.seed(PILOT_SEED)
                model, info = aa.fit(spec["family"], params, allowed, PILOT_SEED, int(epochs), int(epochs),
                                     gs.nnknn_core_settings)
                metrics = gs.numeric_metrics(gs.prediction(model, spec["family"], full.X_val, full.task_type),
                                             full.y_val.numpy(), full.task_type, full.y_scale)
                r, per = unit_ratio(info["history"], spec["group"])
                row = dict(task=stem, task_type=full.task_type, term=term, family=spec["family"], lam=float(lam),
                           seed=PILOT_SEED, n_train=int(len(full.y_train)), epochs_run=info["epochs_run"],
                           best_epoch=info["best_epoch"], ratio_group=spec["group"], ratio_median=r,
                           ratio_per_epoch=per,
                           validation_error=(1. - metrics["accuracy"]) if full.num_classes else
                           metrics["rmse_standardized"], test_stream_evaluated=False,
                           elapsed_seconds=time.perf_counter() - started)
                run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
                records.log_curves(run, info["history"])
                run.log_record("pilot", row)
                run.log_final(records.numeric(row))
            unit = tracking.load_unit(key, config=config, root=root, arrays=False)
        row = records.record(unit, "pilot")
        print(f"[pilot] {stem} {term} lambda {lam:g}: ratio {row['ratio_median']:.4g}", flush=True)
        rows.append(row)
    return rows


def pilot_rule(medians: dict, target: float = RATIO_TARGET, decades: int = GRID_DECADES) -> dict:
    """The declared rule on {lambda: median over tasks of r(lambda)}: the grid is ``decades`` consecutive decades
    starting at the smallest lambda whose median ratio is >= target; outcome 'extend' when none reaches it."""
    ok = sorted(lam for lam, r in medians.items() if math.isfinite(r) and r >= target)
    if not ok:
        return dict(outcome="extend", start=None, grid=None)
    start = ok[0]
    grid = [float(f"{start * 10 ** i:.12g}") for i in range(decades)]
    return dict(outcome="ok", start=start, grid=grid, lower_edge=start == min(medians))


def pilot_rows(study, plan, root=None, extend=False):
    rows, missing = [], []
    for term in ("bias", "locality"):
        for stem in plan[term]:
            for lam in term_lambdas(term, extend):
                u = None
                try:
                    u = tracking.load_unit(pilot_key(study, stem, term, lam), config=None, root=root, arrays=False)
                except (FileNotFoundError, tracking.TrackingError):
                    pass
                if u is None:
                    missing.append(f"pilot {stem} {term} lambda {lam:g}")
                    continue
                r = records.record(u, "pilot")
                rows.append({k: v for k, v in r.items() if k != "ratio_per_epoch"})
    return rows, missing


def summarize_pilot(rows: list, plan: dict, extend: bool = False) -> dict:
    out = {}
    for term in ("bias", "locality"):
        sub = [r for r in rows if r["term"] == term]
        per_task = {t: {float(r["lam"]): r["ratio_median"] for r in sub if r["task"] == t} for t in plan[term]}
        medians = {}
        for lam in term_lambdas(term, extend):
            vals = [v[lam] for v in per_task.values() if lam in v and math.isfinite(v[lam])]
            medians[lam] = float(np.median(vals)) if vals else float("nan")
        rule = pilot_rule(medians)
        if rule["outcome"] == "extend" and extend:
            rule["outcome"] = "failed_after_extension"
        out[term] = dict(family=PILOT_TERM[term]["family"], key=PILOT_TERM[term]["key"],
                         ratio_group=PILOT_TERM[term]["group"], tasks=plan[term], lambdas=term_lambdas(term, extend),
                         extended=extend, per_task={t: {str(k): v for k, v in d.items()} for t, d in per_task.items()},
                         median={str(k): v for k, v in medians.items()}, **rule)
    return out


def cmd_pilot(args) -> int:
    stem = resolve_task(args.task)
    records.check_study(args.study, args.root)
    torch.set_num_threads(1)
    lams = [float(x) for x in args.lambdas] if args.lambdas else term_lambdas(args.term)
    run_pilot(args.study, stem, args.term, lams, args.root, args.epochs)
    return 0


def cmd_pilot_summary(args) -> int:
    from tools.t1_prep import write_csv
    plan_path = PACK / "pilot_plan.json"
    if not plan_path.is_file():
        raise SystemExit(f"{plan_path} is missing: write it with `jobs --phase pilot` first")
    plan = json.loads(plan_path.read_text())
    rows, missing = pilot_rows(args.study, plan, args.root, args.extend)
    out = Path(args.out) if args.out else records.RESULTS / "t1" / args.study
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "pilot.csv", rows)
    if missing:
        print("missing pilot units:", *missing, sep="\n  ", file=sys.stderr)
        return 2
    res = summarize_pilot(rows, plan, args.extend)
    for term, r in res.items():
        print(f"[pilot-summary] {term}: median ratios {r['median']} -> {r['outcome']} {r['grid']}", flush=True)
    bad = [t for t, r in res.items() if r["outcome"] != "ok"]
    if bad and not args.extend:
        print(f"ERROR: no pilot lambda reached r = {RATIO_TARGET} for {bad}. Declared: extend by one decade and repeat "
              "the pilot once: `jobs --phase pilot --extend`, run it, then `pilot-summary --extend`.", file=sys.stderr)
        return 3
    if bad:
        print(f"ERROR: {bad} did not reach r = {RATIO_TARGET} after the declared extension; stop and ask the owner.",
              file=sys.stderr)
        return 4
    PACK.mkdir(parents=True, exist_ok=True)
    doc = dict(status=STATUS, study=args.study, rule=("r(lambda) = median over epochs 1-30 of ||grad_reg|| / "
                                                      "||grad_task|| (case-bias group for bias, all parameters for "
                                                      "locality); median over the pilot tasks; grid = 3 consecutive "
                                                      "decades from the smallest lambda with median r >= 0.01"),
               generated_by="tools/t1_audit_ablate.py pilot-summary", terms=res)
    (PACK / "lambda_grid.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"wrote {PACK / 'lambda_grid.json'}", flush=True)
    return 0


def lambda_grid() -> dict:
    p = PACK / "lambda_grid.json"
    if not p.is_file():
        raise FileNotFoundError(f"{p} is missing: run the pilot and `pilot-summary` first")
    doc = json.loads(p.read_text())
    return {t: [float(x) for x in doc["terms"][t]["grid"]] for t in ("bias", "locality")}


# ============================================================================ configs


def _num(v) -> str:
    """A float as YAML reads it back as the same float (never '1e-05', which YAML reads as a string)."""
    s = np.format_float_positional(float(v), trim="0")
    if yaml.safe_load(s) != float(v):
        raise ValueError(f"{v!r} does not round-trip through YAML as {s!r}")
    return s


def _fmt(v) -> str:
    if v is False:
        return "false"
    if v is True:
        return "true"
    if isinstance(v, float):
        return _num(v)
    return str(v)


PART_TITLE = {"p1": "phase 1, fixed single-change arms", "bc": "phase 1, centred bias penalty with lambda selection",
              "la": "phase 1, audited locality with lambda selection", "p2": "phase 2, fixed arms at the selections",
              "p3lb": "phase 3, fixed arms at the longer budget 600/60",
              "p3t": "phase 3, temperature (and mask K) re-selection at 300/40",
              "p3at": "phase 3, ALL with temperature re-selection at 600/60",
              "p3c": "phase 3, final ALL with lambda re-selection inside ALL at 600/60",
              "p3w": "phase 3c, Entmax15 with temperature re-selection on a wider grid at 300/40"}
GRID_PARTS = ("bc", "la", "p3t", "p3at", "p3c", "p3w")


def part_settings(part: str, src: dict) -> dict:
    """Budget and selection settings of a config part. bc / la: screens at the full budget, 1 finalist (phase 1).
    Phase-3 grids: the nnknn_acft re-selection settings (the source grid's screen budget and finalists), refit and
    evaluation at the part's budget. Fixed parts: the part's budget (600/60 for p3lb, else the source refit)."""
    refit = (int(src["refit_epochs"]), int(src["refit_patience"]))
    if part in ("p3lb", "p3at", "p3c"):
        refit = LONG
    if part in ("bc", "la"):
        return dict(grid=True, screen=refit, refit=refit, finalists=1)
    if part in GRID_PARTS:
        return dict(grid=True, screen=(int(src["screen_epochs"]), int(src["screen_patience"])), refit=refit,
                    finalists=int(src["finalists"]))
    return dict(grid=False, refit=refit)


def _render(key, group, src, ds, part, families: dict, notes=()) -> str:
    from tools import t1_allcase_fix_configs as acc
    st = part_settings(part, src)
    grid = st["grid"]
    lines = [f"# Audit ablation 2026-12-08 ({PART_TITLE[part]}) for {key}, exploratory, our choice, not a PI decision "
             "(see DECLARATION.md).", "# Generated by tools/t1_audit_ablate.py configs; do not edit by hand.",
             *[f"# {n}" for n in notes],
             f"# Dataset entry and splits copied verbatim from {acc.SOURCES[group]} (as configs/t1/allcase_fix_20261206). "
             f"Study {DEFAULT_STUDY}.",
             "status: exploratory_audit_ablate_20261208", f"experiment: audit_ablate_20261208_{key}__{part}"]
    if grid:
        lines += [f"development_seeds: {acc._seeds(DEV_SEEDS)}", f"evaluation_seeds: {acc._seeds(SEEDS)}",
                  f"screen_epochs: {st['screen'][0]}", f"screen_patience: {st['screen'][1]}",
                  f"refit_epochs: {st['refit'][0]}", f"refit_patience: {st['refit'][1]}",
                  f"finalists: {st['finalists']}"]
    else:
        lines += ["selection: fixed", "development_seeds: []", f"evaluation_seeds: {acc._seeds(SEEDS)}",
                  f"refit_epochs: {st['refit'][0]}", f"refit_patience: {st['refit'][1]}"]
    lines += [f"torch_threads: {src['torch_threads']}", f"splits: {acc.flow(src['splits'])}",
              f"families: [{', '.join(families)}]", "datasets:", f"- {acc.flow(ds)}", "grids:"]
    for f, params in families.items():
        lines.append(f"  {f}:")
        for k, v in params.items():
            vals = v if isinstance(v, list) else [v]
            lines.append(f"    {k}: [{', '.join(_fmt(x) for x in vals)}]")
    return "\n".join(lines) + "\n"


def _sources():
    """(key, group, src, ds, winner params, source note) of the 29 tasks, checked against the allcase_fix configs."""
    from tools import t1_allcase_fix_configs as acc
    from tools.t1_grid_search import task_key
    for group, src, ds in acc.tasks():
        if src["torch_threads"] != 1 or list(src["development_seeds"]) != list(DEV_SEEDS):
            raise ValueError(f"{acc.SOURCES[group]}: unexpected threads or development seeds")
        key = task_key(ds)
        params, source = acc.winner(key)
        if params != task_info(key)["params"]:
            raise ValueError(f"{key}: the winner differs from configs/t1/allcase_fix_20261206/{key}.yaml")
        yield key, group, src, ds, params, source


def p1_outputs(grids: dict | None):
    for key, group, src, ds, params, source in _sources():
        info = task_info(key)
        fams = {fam(a): dict(params) for a in P1_FIXED if applies(a, info)}
        yield PACK / f"{key}__p1.yaml", _render(key, group, src, ds, "p1", fams, (
            "selection: fixed: every family has one candidate, the task's all-case nnknn_ac winner",
            f"(configs/t1/handoff_20261126/p1-allcase/allcase_grid_selection.json; grid selection: {source}).",
            "dloo only on mlp winners, gid only on S > 1 winners (declared applicability)."))
        if grids is None:
            continue
        yield PACK / f"{key}__bc.yaml", _render(key, group, src, ds, "bc", {fam("bc"): dict(
            params, lambda_case_bias=list(grids["bias"]))}, (
            "selection: grid over lambda_case_bias (the pilot's three decades, lambda_grid.json); screens at the full",
            "budget on development seeds 20 and 21, one finalist refitted, the winner evaluated on 50, 51, 52."))
        if info["task_type"] == "regression":
            yield PACK / f"{key}__la.yaml", _render(key, group, src, ds, "la", {fam("la"): dict(
                params, lambda_expdist=list(grids["locality"]))}, (
                "selection: grid over lambda_expdist (the pilot's three decades, lambda_grid.json); screens at the full",
                "budget on development seeds 20 and 21, one finalist refitted, the winner evaluated on 50, 51, 52."))


def p2_params(arm: str, info: dict, sel: dict) -> dict:
    """The phase-2 candidate of an arm: the winner, with tau_acft for ALL and its leave-one-outs (all_tac keeps
    tau_ac), lambda_b where the bias penalty is on, lambda_loc where locality is on (regression)."""
    p = dict(info["params"])
    sw = aa.family_switches(fam(arm))
    if arm.startswith("all") and arm != "all_tac":
        p["tau"] = float(sel["tau_acft"])
    if sw["bias_penalty"] != "none":
        p["lambda_case_bias"] = float(sel["lambda_b"])
    if sw["locality"] != "off" and info["task_type"] == "regression":
        p["lambda_expdist"] = float(sel["lambda_loc"])
    return p


def p2_outputs(selected: dict):
    for key, group, src, ds, params, source in _sources():
        info, sel = task_info(key), selected[key]
        fams = {fam(a): p2_params(a, info, sel) for a in P2_ARMS if applies(a, info, sel.get("ll_flag"))}
        yield PACK / f"{key}__p2.yaml", _render(key, group, src, ds, "p2", fams, (
            "selection: fixed: the winner with the phase-1 selections (selected.json): lambda_b from the nnknn_aa_bc",
            "evaluation units, lambda_loc from nnknn_aa_la, tau_acft from the recorded nnknn_acft evaluation units.",
            "ll only on the flagged regression tasks (MAD == 0 or |ln sigma_y^2| > ln 4, at most 5)."))


def _r(x: float) -> float:
    return float(f"{float(x):.12g}")


def tau_grid(info: dict, factors=TAU_FACTORS) -> list[float]:
    return [_r(f * info["tau_ac"]) for f in factors]


def all_t_taus(info: dict, sel: dict) -> list[float]:
    """all_t's tau grid: {0.5, 1, 2, 4} x tau_ac plus tau_acft (ALL's phase-2 tau, so all_lb's candidate is in it)."""
    return sorted(set(tau_grid(info)) | {_r(sel["tau_acft"])})


def p3_params(arm: str, info: dict, sel: dict, sel3: dict | None = None) -> dict:
    """The phase-3 grid (lists) or candidate (scalars) of an arm. ac_lb / acg_lb: the winner; all_lb: nnknn_aa_all's
    phase-2 candidate (tau_acft, lambda_b, lambda_loc); acg_t / entx_t: the winner with tau over TAU_FACTORS x tau_ac;
    msk_t: also K over MSK_KS; all_t: ALL's phase-2 candidate with tau over all_t_taus; all_fin: the winner at the tau
    all_t selected (``sel3``) with lambda_b over BIAS_GRID3 and (regression) lambda_loc over LOC_GRID3; entx_tw: the
    winner with tau over TAU_FACTORS_W x tau_ac."""
    if arm in ("ac_lb", "acg_lb"):
        return dict(info["params"])
    if arm == "all_lb":
        return p2_params("all", info, sel)
    if arm in ("acg_t", "entx_t", "msk_t"):
        p = dict(info["params"], tau=tau_grid(info))
        if arm == "msk_t":
            p["top_k"] = list(MSK_KS)
        return p
    if arm == "entx_tw":
        return dict(info["params"], tau=tau_grid(info, TAU_FACTORS_W))
    if arm == "all_t":
        return dict(p2_params("all", info, sel), tau=all_t_taus(info, sel))
    if arm == "all_fin":
        if sel3 is None:
            raise ValueError("all_fin needs the tau all_t selected (selected_p3.json)")
        p = dict(info["params"], tau=_r(sel3["tau_all_t"]), lambda_case_bias=list(BIAS_GRID3))
        if info["task_type"] == "regression":
            p["lambda_expdist"] = list(LOC_GRID3)
        return p
    raise ValueError(f"{arm} is not a phase-3 arm")


def p3a_outputs(selected: dict):
    for key, group, src, ds, params, source in _sources():
        info, sel = task_info(key), selected[key]
        yield PACK / f"{key}__p3lb.yaml", _render(key, group, src, ds, "p3lb", {
            fam(a): p3_params(a, info, sel) for a in P3_FIXED}, (
            "selection: fixed at the longer budget 600/60 (answers F3: the 300/40 budget truncated the glocal arms):",
            "ac_lb and acg_lb = the winner; all_lb = nnknn_aa_all's phase-2 candidate (tau_acft, lambda_b, lambda_loc).",))
        yield PACK / f"{key}__p3t.yaml", _render(key, group, src, ds, "p3t", {
            fam(a): p3_params(a, info, sel) for a in ("acg_t", "entx_t", "msk_t")}, (
            "selection: grid over tau in {0.5, 1, 2, 4} x tau_ac (msk_t: jointly with K in {5, 10, 20}); the nnknn_acft",
            "re-selection settings (screen 60/15 on dev seeds 20 / 21, 3 finalists refitted at 300/40, validation only),",
            "the winner evaluated on 50, 51, 52 at 300/40 (answers F2 and F5)."))
        yield PACK / f"{key}__p3at.yaml", _render(key, group, src, ds, "p3at", {
            fam("all_t"): p3_params("all_t", info, sel)}, (
            "selection: grid over tau in {0.5, 1, 2, 4} x tau_ac plus tau_acft, ALL at the phase-2 lambdas; screen 60/15",
            "on dev seeds 20 / 21, 3 finalists refitted at 600/60, the winner evaluated on 50, 51, 52 at 600/60.",))


def p3b_outputs(selected: dict, sel3: dict, tasks=None):
    """The <task>__p3c.yaml configs (``tasks``: only these stems; default all 29). A task's config depends on its own
    selections only, so writing it per task gives the same file as writing all 29 at once."""
    for key, group, src, ds, params, source in _sources():
        if tasks is not None and key not in tasks:
            continue
        info = task_info(key)
        yield PACK / f"{key}__p3c.yaml", _render(key, group, src, ds, "p3c", {
            fam("all_fin"): p3_params("all_fin", info, selected[key], sel3[key])}, (
            "selection: grid over lambda_case_bias in {0, 0.01, 0.1, 1, 10, 100} x (regression) lambda_expdist in",
            "{0, 0.001, 0.01, 0.1, 1}, inside ALL at the tau all_t selected (selected_p3.json); screen 60/15 on dev",
            "seeds 20 / 21, 3 finalists refitted at 600/60, the winner evaluated on 50, 51, 52 at 600/60 (answers F4)."))


def p3w_outputs():
    """The <task>__p3w.yaml configs (stage 3c, committed files only): entx_tw over the wider tau grid."""
    for key, group, src, ds, params, source in _sources():
        info = task_info(key)
        yield PACK / f"{key}__p3w.yaml", _render(key, group, src, ds, "p3w", {
            fam("entx_tw"): p3_params("entx_tw", info, {})}, (
            "selection: grid over tau in {2, 4, 8, 16, 32} x tau_ac (entx_t's grid {0.5, 1, 2, 4} x tau_ac did",
            "not bracket the optimum: upper edge 4x on 22 of 29 tasks; declared 2026-12-10 after seeing those",
            "selections); entx_t's settings (screen 60/15 on dev seeds 20 / 21, 3 finalists refitted at 300/40,",
            "validation only), the winner evaluated on 50, 51, 52 at 300/40."))


def compute_selected_p3(tasks, seeds=SEEDS, root=None) -> dict:
    """selected_p3.json: per task the tau all_t selected (its evaluation units; the grid chose it on dev seeds 20 / 21,
    validation only), its ratio to tau_ac and the source unit paths."""
    out = {}
    for stem in tasks:
        tau, paths = selected_value(stem, "all_t", seeds, root, key="tau")
        out[stem] = dict(tau_all_t=tau, tau_ac=task_info(stem)["tau_ac"],
                         ratio_to_tau_ac=_r(tau / task_info(stem)["tau_ac"]), sources=dict(all_t=paths))
    return out


def selected_p3_file() -> dict:
    p = PACK / "selected_p3.json"
    return json.loads(p.read_text())["tasks"] if p.is_file() else {}


def arm_candidates_from(path: Path, stem: str, arm: str) -> dict:
    from tools import t1_grid_search as gs
    from tools import t1_insert_clean as itc
    from model.common.artifacts import config_id
    cfg = yaml.safe_load(path.read_text())
    ac = itc.task_config(stem)
    ds = cfg["datasets"][0]
    epochs, patience = BUDGET_OF.get(arm, (ac["epochs"], ac["patience"]))
    if (len(cfg["datasets"]) != 1 or gs.task_key(ds) != stem or ds != ac["dataset"]
            or gs.dataset_splits(cfg, ds) != ac["splits"] or int(cfg["refit_epochs"]) != epochs
            or int(cfg["refit_patience"]) != patience):
        raise ValueError(f"{path.name}: dataset entry or splits differ from the nnknn_ac config, or the budget is not "
                         f"{arm}'s {epochs}/{patience}")
    if fam(arm) not in cfg["families"]:
        raise FileNotFoundError(f"{path.name} has no {fam(arm)} (not applicable to {stem})")
    return {config_id(p): p for p in gs.expand_grid(cfg["grids"][fam(arm)])}


@functools.cache
def arm_candidates(stem: str, arm: str) -> dict:
    """{candidate id: parameters} of the arm in its config (FileNotFoundError when the config is not written)."""
    path = PACK / f"{stem}__{CONFIG_OF[arm]}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not written yet")
    return arm_candidates_from(path, stem, arm)


def selected_value(stem, arm, seeds, root=None, key=None) -> tuple[float, list]:
    """The value of ``key`` (default the lambda of bc / la) the grid selected for arm on stem: the parameters of its
    evaluation units (equal over the seeds) and their paths."""
    vals, paths = set(), []
    key = key or LAMBDA_KEY[arm]
    for s in seeds:
        unit, trial, cid = arm_source(stem, s, arm, DEFAULT_STUDY, root)
        vals.add(float(trial["parameters"][key]))
        paths.append(str(unit.info.path))
    if len(vals) != 1:
        raise AssertionError(f"{stem} {arm}: the evaluation seeds disagree on the selected {key} {vals}")
    return vals.pop(), paths


def tau_acft_of(stem, seeds, source_root=None) -> tuple[float, list]:
    from tools import t1_fix_pairrf as fp
    vals, paths = set(), []
    for s in seeds:
        unit, trial, cid = fp.acft_source(stem, s, source_root)
        vals.add(float(trial["parameters"]["tau"]))
        paths.append(str(unit.info.path))
    if len(vals) != 1:
        raise AssertionError(f"{stem}: the nnknn_acft evaluation seeds disagree on tau {vals}")
    return vals.pop(), paths


def ll_select(sig: dict, limit: int = 5) -> list[str]:
    """Flagged regression tasks for nnknn_aa_ll: MAD == 0 or |ln sigma_y^2| > ln 4; at most ``limit``, MAD == 0
    first, then the largest |ln sigma_y^2| (ties by name). ``sig`` {task: (sigma_y, mad_zero)}."""
    cand = [(not mz, -abs(math.log(s ** 2)), t) for t, (s, mz) in sig.items()
            if mz or abs(math.log(s ** 2)) > math.log(4.0)]
    return [t for *_, t in sorted(cand)[:limit]]


def compute_selected(tasks, seeds=SEEDS, root=None, source_root=None, load=None) -> dict:
    """selected.json: per task lambda_b, lambda_loc, tau_ac, tau_acft, sigma_y (median over the development splits
    20 / 21, per seed kept), mad_zero (any dev seed), ll_flag, source unit paths. Reads runs/ (bc / la / acft evaluation
    units; their lambdas were selected by the grid on dev seeds) and the training targets of the dev-seed splits (no
    training). The ll task selection therefore uses development seeds only, as declared."""
    from tools import t1_insert_clean as itc
    load = load or itc.load_data
    out, sig = {}, {}
    for stem in tasks:
        info = task_info(stem)
        lb, pb = selected_value(stem, "bc", seeds, root)
        ta, pa = tau_acft_of(stem, seeds, source_root)
        row = dict(lambda_b=lb, lambda_loc=None, tau_ac=info["tau_ac"], tau_acft=ta, sigma_y=None, sigma_y_seeds=None,
                   mad_zero=None, ll_flag=False, sources=dict(bc=pb, acft=pa))
        if info["task_type"] == "regression":
            row["lambda_loc"], row["sources"]["la"] = selected_value(stem, "la", seeds, root)
            per = [aa.robust_scale(torch.as_tensor(load(stem, s).y_train)) for s in DEV_SEEDS]
            row["sigma_y_seeds"] = {str(s): v[0] for s, v in zip(DEV_SEEDS, per)}
            row["sigma_y"] = float(np.median([v[0] for v in per]))
            row["mad_zero"] = any(v[1] for v in per)
            sig[stem] = (row["sigma_y"], row["mad_zero"])
        out[stem] = row
    for t in ll_select(sig):
        out[t]["ll_flag"] = True
    return out


def cmd_configs(args) -> int:
    outs, notes, code = [], [], 0
    sel_name = "selected.json"
    if args.tasks and args.phase != "3b":
        raise SystemExit("--tasks is only for --phase 3b")
    if args.tasks and args.check:
        raise SystemExit("--check checks the complete set: run it without --tasks")
    if args.phase == "1":
        try:
            grids = lambda_grid()
        except FileNotFoundError as exc:
            grids = None
            notes.append(f"{exc}; only the <task>__p1.yaml configs are written")
            code = 1
        outs = list(p1_outputs(grids))
        pattern = ("*__p1.yaml", "*__bc.yaml", "*__la.yaml") if grids else ("*__p1.yaml",)
        sel_text = None
    elif args.phase == "3a":
        if not (PACK / "selected.json").is_file():
            raise SystemExit("selected.json is missing: phase 3a needs the phase-2 selections")
        outs = list(p3a_outputs(selected_file()))
        pattern = ("*__p3lb.yaml", "*__p3t.yaml", "*__p3at.yaml")
        sel_text = None
    elif args.phase == "3c":
        outs = list(p3w_outputs())
        pattern = ("*__p3w.yaml",)
        sel_text = None
    elif args.phase == "3b":
        named = list(dict.fromkeys(resolve_task(t) for t in args.tasks)) if args.tasks else None
        sel3 = compute_selected_p3(named or list(stems()), SEEDS, args.root)
        outs = list(p3b_outputs(selected_file(), sel3, named))
        if named:  # per task as the all_t units finish: merge into selected_p3.json, other tasks' entries are kept
            sel3 = {**selected_p3_file(), **sel3}
        pattern = ("*__p3c.yaml",)
        sel_name = "selected_p3.json"
        sel_text = json.dumps(dict(status=STATUS, generated_by="tools/t1_audit_ablate.py configs --phase 3b",
                                   rule=dict(tau_all_t="the grid's selection on dev seeds 20/21, validation only "
                                                       "(nnknn_aa_all_t evaluation units)"),
                                   tasks=sel3), indent=1, sort_keys=True) + "\n"
    else:
        tasks = list(stems())
        sel = compute_selected(tasks, SEEDS, args.root, args.source_runs or args.root)
        outs = list(p2_outputs(sel))
        pattern = ("*__p2.yaml",)
        sel_text = json.dumps(dict(status=STATUS, generated_by="tools/t1_audit_ablate.py configs --phase 2",
                                   rule=dict(ll="MAD == 0 or |ln sigma_y^2| > ln 4, at most 5 (MAD == 0 first, then the "
                                                "largest |ln sigma_y^2|); sigma_y = median over the dev splits 20 / 21",
                                             lambdas="the grid's selection on dev seeds 20/21 (bc / la evaluation units)",
                                             tau_acft="the recorded nnknn_acft evaluation units"),
                                   tasks=sel), indent=1, sort_keys=True) + "\n"
    bad = []
    names = {p.name for p, _ in outs}
    for path, text in outs:
        if args.check:
            if not path.exists() or path.read_text() != text:
                bad.append(path.name)
        else:
            PACK.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
    if sel_text is not None:
        sp = PACK / sel_name
        if args.check:
            if not sp.exists() or sp.read_text() != sel_text:
                bad.append(sp.name)
        else:
            tmp = sp.with_name(sp.name + ".tmp")
            tmp.write_text(sel_text)
            os.replace(tmp, sp)
    if args.check and PACK.is_dir():
        bad += sorted(p.name for pat in pattern for p in PACK.glob(pat) if p.name not in names)
    for n in notes:
        print("NOTE:", n, file=sys.stderr)
    if bad:
        print("differs:", *bad)
        return 1
    print(f"{'checked' if args.check else 'wrote'} {len(outs)} configs in {PACK}", flush=True)
    return code


# ============================================================================ jobs


def _size(stem):
    return SIZES.get(stem, (1000, 20, 120, 20, 1.5))


def _train_mem(stem, raw):
    n, D, _, _, rss = _size(stem)
    return max(2, math.ceil(1.5 * (rss + 64 * n * D * 16 / 1e9))) if raw else max(2, math.ceil(1.5 * rss)) + 1


def train_job(stem, arm, study, info, fits):
    n, D, fit, _, _ = _size(stem)
    f = SLOW_ALL if arm.startswith("all") else SLOW.get(arm, 1.1)
    py, cwd, logs = R760["python"], R760["cwd"], R760["logs"]
    cfg = f"configs/t1/audit_ablate_20261208/{stem}__{CONFIG_OF[arm]}.yaml"
    return dict(name=f"aa_train_{stem}_{arm}", cwd=cwd,
                argv=[py, "tools/t1_grid_search.py", cfg, "--only-family", fam(arm), "--workers", "1", "--study", study,
                      "--out", f"results/t1/{study}/grid/{stem}/{fam(arm)}"],
                log=f"{logs}/{study}/train__{stem}__{arm}.log", est_seconds=int(round(60 + 1.5 * fits * fit * f, -1)),
                mem_gb=_train_mem(stem, info["representation"] == "raw"))


def rf_job(stem, arm, seed, study, info):
    n, D, _, ev, rss = _size(stem)
    Dc = D if info["representation"] == "raw" else 16
    rf = 1.1 * 5.5e-5 * 3 * Dc * 2 * 10 * 2 * n
    py, cwd, logs = R760["python"], R760["cwd"], R760["logs"]
    return dict(name=f"aa_pairrf_{stem}_{arm}_s{seed}", cwd=cwd,
                argv=[py, "tools/t1_audit_ablate.py", "pairrf", "--study", study, "--tasks", stem, "--seeds", str(seed),
                      "--arms", arm],
                log=f"{logs}/{study}/pairrf__{stem}__{arm}__s{seed}.log",
                est_seconds=int(max(120, round(1.5 * (rf / 3 + 0.5 * ev + 30), -1))),
                mem_gb=max(2, math.ceil(1.5 * (rss + 3 * 2 * 10 * n * 3 * Dc * 4 / 1e9))))


def pilot_jobs(plan, study=PILOT_STUDY, extend=False):
    py, cwd, logs = R760["python"], R760["cwd"], R760["logs"]
    out = []
    for term in ("bias", "locality"):
        lams = term_lambdas(term, extend)
        for stem in plan[term]:
            _, _, fit, _, _ = _size(stem)
            out.append(dict(name=f"aa_pilot_{stem}_{term}{'_ext' if extend else ''}", cwd=cwd,
                            argv=[py, "tools/t1_audit_ablate.py", "pilot", "--study", study, "--task", stem, "--term",
                                  term, "--lambdas", *[_num(x) for x in lams]],
                            log=f"{logs}/{study}/pilot__{stem}__{term}{'_ext' if extend else ''}.log",
                            est_seconds=int(round(60 + 1.5 * len(lams) * 0.4 * fit * 1.5, -1)), mem_gb=4))
    return out


def p3_candidates(arm: str, info: dict, sel: dict | None) -> int:
    """Number of grid candidates of a phase-3 arm (1 for the fixed arms)."""
    if arm in P3_FIXED:
        return 1
    if arm in ("acg_t", "entx_t"):
        return len(TAU_FACTORS)
    if arm == "entx_tw":
        return len(TAU_FACTORS_W)
    if arm == "msk_t":
        return len(TAU_FACTORS) * len(MSK_KS)
    if arm == "all_t":
        return len(all_t_taus(info, sel))
    return len(BIAS_GRID3) * (len(LOC_GRID3) if info["task_type"] == "regression" else 1)


def p3_fits(arm: str, info: dict, sel: dict | None, finalists: int = 3) -> float:
    """Fit equivalents of one phase-3 training line (one nnknn_ac fit at 300/40 = 1; a 60/15 screen counted as 0.2;
    600/60 as 2): screens on 2 dev seeds, finalists refitted on 2 dev seeds, 3 evaluation seeds."""
    b = LONG[0] / 300 if arm in BUDGET_OF else 1.0
    n = p3_candidates(arm, info, sel)
    if arm in P3_FIXED:
        return 3 * b
    return n * len(DEV_SEEDS) * 0.2 + (min(n, finalists) * len(DEV_SEEDS) + len(SEEDS)) * b


def phase_jobs(phase, tasks, study=DEFAULT_STUDY, flags=None, infos=None, sel=None):
    """Job lines of one phase: '1' / '2' / '3a' / '3b' / '3c' training (one line per task and family), 'rf1' / 'rf2'
    / 'rf3a' / 'rf3b' / 'rf3c' pair RF (one line per task, seed and arm), 'summary' / 'summary3' (``--upto 3``).
    ``sel``: the phase-2 selections (selected.json tasks; phase 3a, for all_t's tau grid size)."""
    flags = flags or {}
    infos = infos or {t: task_info(t) for t in tasks}
    out = []
    if phase in ("summary", "summary3"):
        py, cwd, logs = R760["python"], R760["cwd"], R760["logs"]
        three = phase == "summary3"
        return [dict(name="aa_summary3" if three else "aa_summary", cwd=cwd,
                     argv=[py, "tools/t1_audit_ablate.py", "summarize", "--study", study] + (["--upto", "3"] if three
                                                                                            else []),
                     log=f"{logs}/{study}/summary{'3' if three else ''}.log", est_seconds=3600, mem_gb=6)]
    arms = {"1": P1_ARMS, "2": P2_ARMS, "rf1": RF1_ARMS, "rf2": RF2_ARMS, "3a": P3A_ARMS, "3b": P3B_ARMS,
            "3c": P3C_ARMS, "rf3a": RF3A_ARMS, "rf3b": RF3B_ARMS, "rf3c": RF3C_ARMS}[phase]
    if phase == "3a" and sel is None:
        sel = selected_file()
    for stem in tasks:
        info = infos[stem]
        for arm in arms:
            if not applies(arm, info, flags.get(stem, False)):
                continue
            if phase in ("1", "2"):
                out.append(train_job(stem, arm, study, info, 11 if arm in P1_GRID else 3))
            elif phase in ("3a", "3b", "3c"):
                out.append(train_job(stem, arm, study, info, p3_fits(arm, info, (sel or {}).get(stem))))
            else:
                out += [rf_job(stem, arm, s, study, info) for s in SEEDS]
    out.sort(key=lambda j: (-j["est_seconds"], j["name"]))
    return out


def cmd_jobs(args) -> int:
    tasks = list(dict.fromkeys(resolve_task(t) for t in args.tasks)) if args.tasks else list(stems())
    if args.phase == "pilot":
        plan_path = PACK / "pilot_plan.json"
        if plan_path.is_file():
            plan = json.loads(plan_path.read_text())
        else:
            plan = pilot_plan(train_sizes(list(stems())))
            PACK.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps(plan, indent=1) + "\n")
            print(f"wrote {plan_path}", file=sys.stderr)
        lines = pilot_jobs(plan, args.study or PILOT_STUDY, args.extend)
    else:
        flags = {}
        if args.phase in ("2", "rf2", "3a"):
            if not (PACK / "selected.json").is_file():
                raise SystemExit("selected.json is missing: run `configs --phase 2` first")
            flags = ll_flags()
        lines = phase_jobs(args.phase, tasks, args.study or DEFAULT_STUDY, flags)
        if args.phase in ("1", "2", "3a", "3b", "3c"):
            lost = sorted({j["argv"][2] for j in lines if not (REPO / j["argv"][2]).is_file()})
            if lost:
                raise SystemExit(f"configs not written yet: {lost[:3]}... (run `configs --phase {args.phase}`)")
    names = [j["name"] for j in lines]
    if len(names) != len(set(names)):
        raise AssertionError("duplicate job names")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("".join(json.dumps(j) + "\n" for j in lines))
    print(f"{len(lines)} jobs, {sum(j['est_seconds'] for j in lines) / 3600:.1f} CPU-h estimated, peak "
          f"{max((j['mem_gb'] for j in lines), default=0)} GB per job -> {args.out}", file=sys.stderr)
    return 0


# ============================================================================ pair RF


def trial_error(trial: dict) -> dict:
    from tools.t1_prep import trial_error as te
    return te(trial)


def split_sha_of(trial: dict) -> str | None:
    return (trial.get("dataset") or {}).get("split_indices_sha256")


def _load(path):
    try:
        return tracking.load_run(path, arrays=False)
    except tracking.TrackingError:
        return None


def arm_source(stem: str, seed: int, arm: str, study: str = DEFAULT_STUDY, root=None):
    """(unit, trial, candidate id) of the arm's recorded evaluation unit: an nnknn_aa_* unit of this study, or for a
    reused arm the allcase_fix_20261206_r760 unit (acft: through tools/t1_fix_pairrf.acft_source). FileNotFoundError
    when none is recorded (nothing is trained here)."""
    if arm == "acft":
        from tools import t1_fix_pairrf as fp
        return fp.acft_source(stem, seed, root)
    if arm in REUSED:
        cid = task_info(stem)["cid"]
        if arm == "ac":
            from tools import t1_insert_clean as itc
            unit, trial = itc.full_source(stem, seed, root)
            return unit, trial, cid
        unit = _load(records.trial_unit(SOURCE_STUDY, stem, REUSED[arm], "evaluation", cid, int(seed), root))
        if unit is None:
            raise FileNotFoundError(f"no complete recorded {REUSED[arm]} evaluation unit of {stem} s{seed} in "
                                    f"{SOURCE_STUDY}")
        return unit, records.unordered(unit.record("trial")), cid
    found = []
    for cid in arm_candidates(stem, arm):
        path = records.trial_unit(study, stem, fam(arm), "evaluation", cid, int(seed), root)
        unit = _load(path) if path.is_dir() else None
        if unit is not None:
            found.append((unit, records.unordered(unit.record("trial")), cid))
    if not found:
        raise FileNotFoundError(f"no complete recorded {fam(arm)} evaluation unit of {stem} s{seed} (train it with "
                                "tools/t1_grid_search.py first; it is never trained here)")
    if len(found) > 1:
        raise AssertionError(f"{stem} s{seed}: several {fam(arm)} evaluation units ({[c for *_, c in found]})")
    return found[0]


def reproduces(got: float, recorded: float, task_type: str) -> bool:
    """The declared reload check: within 1e-9 absolute for classification (error = wrong / n), within 1e-5 relative
    for regression (standardised RMSE; a 1e-12 floor keeps a recorded error of 0 checkable)."""
    if task_type == "classification":
        return abs(got - recorded) <= REPRO_ACC
    return abs(got - recorded) <= REPRO_RMSE * max(abs(recorded), 1e-12)


def load_arm(unit, rec, data, stem, seed, arm):
    """Cached loader of the recorded model; it must reproduce its recorded test error (and carry the arm's family)."""
    from model.t1 import allcase_fix as acf
    from model.t1 import insert_clean as ic

    @functools.cache
    def get():
        state = unit.load_state("model")
        if arm in REUSED:
            model, predict = acf.from_state(state), acf.predict
        else:
            model, predict = aa.from_state(state), aa.predict
            if model.spec.get("family") != fam(arm):
                raise AssertionError(f"{stem} s{seed} {arm}: the recorded unit is {model.spec.get('family')}")
        got = ic.score(np.asarray(predict(model, data.X_test), dtype=np.float64), data.y_test, data.task_type)
        if not reproduces(got["err"], rec["err"], data.task_type):
            raise AssertionError(f"{stem} s{seed} {arm}: the recorded unit scores {got['err']} on test, recorded "
                                 f"{rec['err']}")
        return model
    return get


def run_pairrf(study, stem, seed, arms, root=None, arm_root=None, source_root=None):
    """The pair-RF adapter on every requested arm of one task and seed (insert_clean's adapter_arm, unchanged)."""
    from tools import t1_insert_clean as itc
    data = itc.load_data(stem, seed)
    info = task_info(stem)
    flags = ll_flags()
    for arm in arms:
        if not applies(arm, info, flags.get(stem, arm == "ll")):
            raise SystemExit(f"{arm} does not apply to {stem}")
        unit, trial, cid = arm_source(stem, seed, arm, study, source_root if arm in REUSED else arm_root)
        family = REUSED.get(arm, fam(arm))
        if trial.get("status") != "completed" or trial.get("family") != family or int(trial["seed"]) != int(seed):
            raise AssertionError(f"{stem} s{seed}: the recorded trial is not the {family} evaluation of this seed")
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
    arms = tuple(args.arms) if args.arms else RF1_ARMS
    known = RF1_ARMS + RF2_ARMS + RF3A_ARMS + RF3B_ARMS + RF3C_ARMS
    unknown = [a for a in arms if a not in known]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; arms are {', '.join(known)}")
    records.check_study(args.study, args.root)
    records.check_unit_paths(args.study, [(itc.EXPERIMENT, t, u, f"s{s}") for t in tasks for u in planned_units(arms)
                                          for s in args.seeds], args.root)
    torch.set_num_threads(1)
    for stem in tasks:
        for seed in args.seeds:
            run_pairrf(args.study, stem, int(seed), arms, args.root, args.arm_runs or args.root,
                       args.source_runs or args.root)
    return 0


# ============================================================================ summary

# (Holm family, audit point, role, A, B): A vs B per scope and pipeline (design section 5)
COMPARISONS = (
    ("H1", "P4a", "add-one", "acg", "ac"), ("H1", "P7", "add-one", "acl", "ac"), ("H1", "P5", "add-one", "idd", "ac"),
    ("H1", "P8", "add-one", "bc", "ac"), ("H1", "P6", "add-one", "la", "ac"),
    ("H2", "P1", "reverse", "entx", "ac"), ("H2", "P2", "reverse", "msk", "ac"), ("H2", "P5", "reverse", "dloo", "idd"),
    ("H2", "P4b", "reverse", "gid", "acg"),
    ("H3", "P4a", "leave-one-out", "all_g", "all"), ("H3", "P11", "leave-one-out", "all_tac", "all"),
    ("H3", "P5", "leave-one-out", "all_i", "all"), ("H3", "P8", "leave-one-out", "all_b", "all"),
    ("H3", "P6", "leave-one-out", "all_c", "all"), ("H3", "P2", "leave-one-out", "all_m", "all"),
    ("H4", "P8", "form", "bp", "bc"), ("H4", "P6", "form", "ll", "la"),
    ("H5", "ALL", "headline", "all", "ac"), ("H5", "ALL", "headline", "all", "acft"),
    # phase 3, the fair test (DECLARATION section 8): every arm at a re-selected tau or at the longer budget
    ("H6", "P4a", "fair add-one", "acg_t", "ac"), ("H6", "P4a", "fair add-one", "acg_lb", "ac_lb"),
    ("H7", "P1", "fair reverse", "entx_t", "ac"), ("H7", "P2", "fair reverse", "msk_t", "ac"),
    ("H7", "P1", "fair reverse", "entx_tw", "ac"),  # stage 3c (2026-12-10): entx at a tau grid that brackets it
    ("H8", "ALL", "fair headline", "all_lb", "ac_lb"), ("H8", "ALL", "fair headline", "all_fin", "ac_lb"),
    ("H8", "ALL", "fair headline", "all_fin", "ac"))
HFAMILIES = ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8")
HELPS = {"H1": "<", "H5": "<", "H2": ">", "H3": ">", "H4": ">", "H6": "<", "H7": ">", "H8": "<"}  # GMR side on
# which the audited choice helps
REFERENCES = (("ref", "acr", "ac"), ("P11", "acf", "acft"), ("P5", "acf", "acg"),
              # phase 3: the budget (F3), the tau re-selection (F2, F5) and the coefficient re-selection (F4) alone
              ("budget", "ac_lb", "ac"), ("budget", "acg_lb", "acg"), ("budget", "all_lb", "all"),
              ("P11", "acg_t", "acg"), ("P11", "entx_t", "entx"), ("P11", "msk_t", "msk"), ("P11", "all_t", "all_lb"),
              ("coef", "all_fin", "all_t"), ("coef", "all_fin", "all_lb"),
              # stage 3c: the wider tau grid against the narrow one and against entx at tau_ac
              ("P11", "entx_tw", "entx_t"), ("P11", "entx_tw", "entx"))
P3_PAIRS = tuple((a, b) for h, *_, a, b in COMPARISONS if h in ("H6", "H7", "H8")) + tuple(
    (a, b) for _, a, b in REFERENCES[3:])
P7_UNTESTABLE = ("untestable on these tasks (no recorded nnknn_aa_* classification unit has true-class mass below the "
                 "floor, P_t < 1e-6; the reused ac / acl units that P7 compares carry no true-mass record)")
INTERACTIONS = (("P4a", ("all_g", "all"), ("ac", "acg")), ("P5", ("all_i", "all"), ("ac", "idd")),
                ("P2", ("all_m", "all"), ("msk", "ac")))
POINTS = (
    ("P1-softmax-not-entmax15", "P1", "Retire Entmax15 from training; softmax normaliser.", None),
    ("P2-no-pre-topk-mask", "P2", "No pre-top-k mask: every eligible case gets attention.", None),
    ("P3-post-attention-topk", "P3", "Post-attention top-K for explanations and the locality loss.",
     ("test_11_explanation_topk_never_returns_an_excluded_case",
      "a selection rule with no accuracy effect on its own; it enters training only through the locality arms (P6)")),
    ("P4a-glocal-softmax-softplus-meanone", "P4a", "W = softmax(G) @ (softplus(F) / mean softplus(F)).", None),
    ("P4b-independent-pattern-init", "P4b", "Independent pattern initialisation for S > 1.", None),
    ("P5-loo-id-or-distance", "P5", "Leave-one-out by stable ID or learned distance < 1e-8.", None),
    ("P6-regression-locality-target-units", "P6", "Squared excess-distance locality in target units.", None),
    ("P7-log-space-class-loss", "P7", "Log-space class loss instead of the floored class mass.", None),
    ("P8-centred-case-bias-penalty", "P8", "Centred case-bias penalty lambda mean((b - mean b)^2).", None),
    ("P9-regression-target-shape", "P9", "One scalar target per query, flattened before training.",
     ("test_9_target_shape_flat_and_column_agree_two_columns_raise",
      "T1 already flattens the targets (core.py:217/407, allcase_fix.py:239/313): a retrain would be identical")),
    ("P10-adapter-only-eval-mode-and-explicit-eligibility", "P10",
     "Adapter-only phases: frozen retrieval in eval mode, explicit IDs and distance exclusion.",
     ("test_10_projector_mode_free_at_dropout_zero_and_sync_adapter_phase_in_eval_mode",
      "the F pipeline (sync.py) already runs the adapter phase in eval mode with explicit IDs and the encoder is "
      "deterministic at dropout 0; retraining F would reproduce the recorded F")),
    ("P11-temperature-recalibration", "P11", "Recalibrate tau after the parameterisation changes.", None),
    ("P12-support-and-validity-checks", "P12", "Support, empty / single-case rows, per-class neff, split gradient "
     "norms and clipping.", ("test_family_table_and_state_round_trip",
                             "diagnostics only: recorded on every new unit (table below), no arm of its own")),
    ("P13-not-applicable-gradient-audit-items", "P13", "Five gradient-audit items off the T1 all-case path.",
     (None, "not on the T1 all-case path (no adapter in the core, sampling off, identity-based bias estimator, F uses "
            "nominal residual scores, no ramp); the core bugs cannot be fixed here because nnknn_model.py is shared "
            "with Table 1")),
)
DIAG_COMMON = ("units", "epochs_run", "best_epoch", "hit_budget", "test_neff_median", "single_case_share",
               "empty_rows", "clip_fraction")
POINT_DIAG = {
    "P1": ("test_neff_median", "single_case_share", "empty_rows", "zero_true_mass_share", "tiny_true_mass_share",
           "test_nll"),
    "P2": ("zero_true_mass_share", "tiny_true_mass_share", "train_zero_true_mass_best", "train_tiny_true_mass_best",
           "train_left_out_best", "test_nll", "test_nll_logspace"),
    "P4a": ("w_neg_entry_share", "top1_collapsed_share", "test_neff_median", "top1_not_nearest_share"),
    "P4b": ("w_neg_entry_share", "top1_collapsed_share", "test_neff_median", "grad_task_case", "grad_task_glocal"),
    "P5": ("train_distance_excluded_best", "train_self_retained_best", "train_left_out_best", "top1_collapsed_share",
           "top1_not_nearest_share"),
    "P6": ("topk_excess", "locality_audited", "sigma_y", "best_epoch_plain", "rule_differs", "val_mse_gap",
           "grad_task_all", "grad_reg_all"),
    "P7": ("zero_true_mass_share", "tiny_true_mass_share", "test_nll", "test_nll_logspace"),
    "P8": ("bias_std_over_tau", "grad_task_bias", "grad_reg_bias", "grad_task_all", "grad_reg_all"),
    "P11": ("tau", "test_neff_median", "single_case_share", "top1_collapsed_share"),
    "P12": ("w_neg_entry_share", "top1_collapsed_share", "test_neff_median", "single_case_share", "empty_rows",
            "zero_true_mass_share", "tiny_true_mass_share", "top1_not_nearest_share", "bias_std_over_tau",
            "grad_task_all", "grad_reg_all", "clip_fraction"),
    "ALL": ("w_neg_entry_share", "top1_collapsed_share", "test_neff_median", "bias_std_over_tau", "topk_excess"),
}


def scopes_of(tasks, infos) -> dict[str, list[str]]:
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
            "repr_raw": [t for t in tasks if infos[t]["representation"] == "raw"],
            "repr_mlp": [t for t in tasks if infos[t]["representation"] == "mlp"],
            "S4": [t for t in tasks if infos[t]["S"] > 1],
            "S1": [t for t in tasks if infos[t]["S"] == 1]}


def expected_arms(upto: int) -> tuple:
    base = ("ac", "acg", "acl", "acr", "acf", "acft")
    return base + (P1_ARMS if upto == 1 else AA_ARMS if upto == 2 else AA_ARMS + P3_ARMS)


def has_rf(arm: str) -> bool:
    return arm not in NO_RF


def context_unavailable(study, stem, arm, seed, root) -> str | None:
    from tools import t1_insert_clean as itc
    ctx = itc.try_unit(itc.ukey(study, stem, f"ctx_{arm}", seed), root)
    if ctx is None:
        return None
    rec = records.record(ctx, "context")
    return None if rec.get("available", True) else str(rec.get("reason") or "context unavailable")


def rf_study(arm, study):
    return {"ac": (INS_STUDY, "full"), "acft": (FIXRF_STUDY, "acft")}.get(arm, (study, arm))


def _hist_at(history, epoch):
    for h in history or []:
        if h.get("epoch") == epoch:
            return h
    return {}


def _mean_of(history, key, group=None):
    vals = []
    for h in history or []:
        v = h.get(key)
        if group is not None:
            v = (v or {}).get(group)
        if v is not None and math.isfinite(float(v)):
            vals.append(float(v))
    return float(np.mean(vals)) if vals else None


def unit_diag(trial, unit) -> dict:
    """Diagnostics of one recorded evaluation unit: its trial's ``allcase_fix_diagnostics`` and, from the recorded
    model info, the history at the best epoch (train true-mass shares, left-out queries, distance-excluded and
    self-retained pairs), epoch means of the split gradient norms and the clip fraction, and both checkpoint rules."""
    d = trial.get("allcase_fix_diagnostics") or {}
    out = dict(w_neg_entry_share=d.get("w_neg_entry_share"), top1_collapsed=d.get("test_top1_collapsed"),
               n_queries=d.get("n_queries"), test_neff_median=d.get("test_neff_median"), test_nll=d.get("test_nll"),
               single_case_share=d.get("test_single_case_share"), empty_rows=d.get("test_empty_rows"),
               zero_true_mass_share=d.get("test_zero_true_mass_share"),
               tiny_true_mass_share=d.get("test_tiny_true_mass_share"),
               top1_not_nearest_share=d.get("test_top1_not_nearest_share"),
               bias_std_over_tau=d.get("bias_std_over_tau"), test_nll_logspace=d.get("test_nll_logspace_support"),
               topk_excess=d.get("test_topk_excess"), locality_audited=d.get("test_locality_audited"),
               sigma_y=d.get("sigma_y"), tau=(trial.get("parameters") or {}).get("tau"))
    try:
        info = unit.load_state("model")["info"]
    except Exception:  # noqa: BLE001 (a reused unit without info keeps the trial diagnostics only)
        return out
    hist, best = info.get("history") or [], info.get("best_epoch")
    hb = _hist_at(hist, best)
    budget = (info.get("core") or {}).get("epochs")
    out.update(epochs_run=info.get("epochs_run"), best_epoch=best,
               hit_budget=bool(budget) and info.get("epochs_run") is not None and int(info["epochs_run"]) >= int(budget),
               train_zero_true_mass_best=hb.get("train_zero_true_mass"),
               train_tiny_true_mass_best=hb.get("train_tiny_true_mass"),
               train_tiny_true_mass_max=max((float(h["train_tiny_true_mass"]) for h in hist
                                             if h.get("train_tiny_true_mass") is not None), default=None),
               train_left_out_best=hb.get("train_queries_left_out"),
               train_distance_excluded_best=hb.get("train_distance_excluded_pairs"),
               train_self_retained_best=hb.get("train_self_retained_pairs"),
               clip_fraction=_mean_of(hist, "clip_fraction"))
    for g in ("all", "bias", "case", "glocal"):
        out[f"grad_task_{g}"] = _mean_of(hist, "grad_task_norm", g)
        out[f"grad_reg_{g}"] = _mean_of(hist, "grad_reg_norm", g)
    plain = [(h.get("val_mse_plain"), h.get("epoch")) for h in hist if h.get("val_mse_plain") is not None]
    if plain and hb.get("val_locality") is not None:
        m, e = min(plain)
        out.update(best_epoch_plain=e, rule_differs=e != best, val_mse_gap=float(hb.get("val_mse_plain")) - float(m))
    return out


def collect(study, tasks, seeds, arms, root=None, source_root=None, ins_root=None, fixrf_root=None, flags=None):
    """cells {(arm_pipe, task): {seed: cell}}, unit diagnostics, selections, missing, unavailable. Split digests must
    agree per (task, seed); a context recorded as unavailable is listed, not missing (that task drops from that
    pipeline)."""
    cells, diag, sel, missing, unavailable = {}, [], {}, [], []
    flags = flags or {}

    def put(method, task, seed, err, n, wrong):
        cells.setdefault((method, task), {})[seed] = dict(test_error=float(err), err=float(err), n=int(n), wrong=wrong)

    for stem in tasks:
        info = task_info(stem)
        for seed in seeds:
            shas = {}
            for arm in arms:
                if not applies(arm, info, flags.get(stem, False)):
                    continue
                src = source_root if arm in REUSED else root
                try:
                    unit, trial, cid = arm_source(stem, seed, arm, study, src)
                except FileNotFoundError:
                    missing.append(f"{stem} s{seed} {arm}_ret ({REUSED.get(arm, fam(arm))} evaluation unit)")
                    continue
                rec = trial_error(trial)
                put(f"{arm}_ret", stem, seed, rec["err"], rec["n"], rec["wrong"])
                shas[arm] = split_sha_of(trial)
                diag.append(dict(task=stem, seed=seed, arm=arm, **unit_diag(trial, unit)))
                if arm in LAMBDA_KEY:
                    sel.setdefault(stem, {})[LAMBDA_KEY[arm]] = (trial.get("parameters") or {}).get(LAMBDA_KEY[arm])
                if arm == "acft":
                    sel.setdefault(stem, {})["tau_acft"] = (trial.get("parameters") or {}).get("tau")
                for k in P3_SELECTS.get(arm, ()):  # phase 3: what the arm's grid selected (dev seeds, validation)
                    if k in (trial.get("parameters") or {}):
                        sel.setdefault(stem, {})[f"{arm}.{k}"] = trial["parameters"][k]
                if not has_rf(arm):
                    continue
                st, rarm = rf_study(arm, study)
                rr = {"ac": ins_root, "acft": fixrf_root}.get(arm, root)
                from tools import t1_insert_clean as itc
                ev = itc.try_unit(itc.ukey(st, stem, f"{rarm}_eval", seed), rr)
                if ev is None:
                    why = context_unavailable(st, stem, rarm, seed, rr)
                    if why:
                        unavailable.append(f"{stem} s{seed} {arm}_rf ({st} ctx_{rarm}: {why})")
                    else:
                        missing.append(f"{stem} s{seed} {arm}_rf ({st} {rarm}_eval)")
                    continue
                r = next(x for x in records.record(ev, "rows") if x["case_base"] == rarm)
                if abs(r["retrieval_error"] - rec["err"]) > PARITY * max(1.0, abs(rec["err"])):
                    raise AssertionError(f"{stem} s{seed} {arm}: adapter context retrieval error {r['retrieval_error']} "
                                         f"!= recorded unit {rec['err']}")
                put(f"{arm}_rf", stem, seed, r["test_error"], r["n"], r["wrong"])
            if len(set(shas.values())) > 1:
                raise AssertionError(f"{stem} s{seed}: split digests differ between units: {shas}")
        sel.setdefault(stem, {})["tau_ac"] = info["tau_ac"]
    return cells, diag, sel, missing, unavailable


def applicable_tasks(st, a, b, infos, flags):
    return [t for t in st if applies(a, infos[t], flags.get(t, False)) and applies(b, infos[t], flags.get(t, False))]


def _strip(c):
    return {k: v for k, v in c.items() if k not in ("A", "B", "per_task")}


def comparisons(cells, tasks, seeds, infos, flags, arms):
    """Every (Holm family, scope, pipeline) block of design section 5 plus the uncorrected reference rows and the
    adapter gain (rf vs ret). Holm within (family, scope, pipeline) over the rows with n >= 10 in a corrected scope."""
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import holm
    rows = []
    for scope, st in scopes_of(tasks, infos).items():
        for pipe in PIPES:
            for hf in HFAMILIES:
                block = []
                for h, point, role, a, b in COMPARISONS:
                    if h != hf or a not in arms or b not in arms or (pipe == "rf" and not (has_rf(a) and has_rf(b))):
                        continue
                    app = applicable_tasks(st, a, b, infos, flags)
                    if not app:
                        continue
                    c = compare(cells, task_type_of, f"{a}_{pipe}", f"{b}_{pipe}", app, seeds)
                    desc = (scope in DESCRIPTIVE_SCOPES or c["tasks"] < HOLM_MIN_TASKS
                            or (a, b) in DESCRIPTIVE_PAIRS)
                    block.append(dict(kind="primary", hfamily=hf, point=point, role=role, A=a, B=b, pipeline=pipe,
                                      scope=scope, tasks_in_scope=len(app), helps_if=f"GMR {HELPS[hf]} 1",
                                      descriptive=desc, **_strip(c)))
                adj = holm({i: r["p"] for i, r in enumerate(block) if not r["descriptive"] and math.isfinite(r["p"])})
                for i, r in enumerate(block):
                    r["p_holm"] = adj.get(i, float("nan"))
                    r["holm_family_size"] = len(adj)
                    r["reading"] = reading(r)
                rows += block
            for point, a, b in REFERENCES:
                if a not in arms or b not in arms or (pipe == "rf" and not (has_rf(a) and has_rf(b))):
                    continue
                app = applicable_tasks(st, a, b, infos, flags)
                if app:
                    c = compare(cells, task_type_of, f"{a}_{pipe}", f"{b}_{pipe}", app, seeds)
                    rows.append(dict(kind="reference", hfamily="", point=point, role="reference", A=a, B=b,
                                     pipeline=pipe, scope=scope, tasks_in_scope=len(app), helps_if="",
                                     descriptive=True, **_strip(c), p_holm=float("nan"), holm_family_size=0,
                                     reading="reference, not corrected"))
        for a in arms:
            if not has_rf(a):
                continue
            app = [t for t in st if applies(a, infos[t], flags.get(t, False))]
            if app:
                c = compare(cells, task_type_of, f"{a}_rf", f"{a}_ret", app, seeds)
                rows.append(dict(kind="reference", hfamily="", point="gain", role="adapter gain", A=a, B=a,
                                 pipeline="gain", scope=scope, tasks_in_scope=len(app), helps_if="", descriptive=True,
                                 **_strip(c), p_holm=float("nan"), holm_family_size=0,
                                 reading="reference, not corrected"))
    return rows


def reading(row) -> str:
    """Declared reading: Holm p < 0.05 in the stated direction = the audited choice helps; in the other direction =
    it hurts; otherwise no detectable difference. Descriptive rows (n < 10 or scope S1 / repr_mlp) are not read."""
    g = row.get("gmr")
    if row.get("tasks", 0) == 0 or g is None or not math.isfinite(g):
        return "not computable"
    if row.get("descriptive"):
        return "descriptive (not Holm-corrected)"
    p = row.get("p_holm")
    if p is None or not math.isfinite(p):
        return "not computable"
    if p < ALPHA:
        helps = (g < 1) if HELPS[row["hfamily"]] == "<" else (g > 1)
        return "the audited choice helps" if helps else "the audited choice hurts"
    return "no detectable difference"


def interactions(cells, tasks, seeds, infos, flags, arms):
    """log(A1/B1) - log(A2/B2) per task (seed-mean log ratios, 0.5/n classification offset); Wilcoxon over tasks."""
    from tools.t1_pair_gate import compare
    from tools.t1_paper_main_table import wilcoxon
    out = []
    for point, (a1, b1), (a2, b2) in INTERACTIONS:
        if not {a1, b1, a2, b2} <= set(arms):
            continue
        for pipe in PIPES:
            if pipe == "rf" and not all(has_rf(x) for x in (a1, b1, a2, b2)):
                continue
            app = [t for t in tasks if all(applies(x, infos[t], flags.get(t, False)) for x in (a1, b1, a2, b2))]
            p1 = {r["task"]: r["log_ratio"] for r in compare(cells, task_type_of, f"{a1}_{pipe}", f"{b1}_{pipe}",
                                                             app, seeds)["per_task"]}
            p2 = {r["task"]: r["log_ratio"] for r in compare(cells, task_type_of, f"{a2}_{pipe}", f"{b2}_{pipe}",
                                                             app, seeds)["per_task"]}
            diffs = [p1[t] - p2[t] for t in app if t in p1 and t in p2 and math.isfinite(p1[t] - p2[t])]
            stat, p, nz = wilcoxon(diffs)
            out.append(dict(point=point, contrast=f"log({a1}/{b1}) - log({a2}/{b2})", pipeline=pipe, tasks=len(diffs),
                            mean=float(np.mean(diffs)) if diffs else float("nan"),
                            median=float(np.median(diffs)) if diffs else float("nan"), wilcoxon_stat=stat,
                            n_nonzero=nz, p=p))
    return out


def diag_rows(diag, arms):
    from tools.t1_prep import _mean
    out = []
    for arm in arms:
        sub = [d for d in diag if d["arm"] == arm]
        if not sub:
            continue
        q = sum(d.get("n_queries") or 0 for d in sub)
        row = dict(arm=arm, units=len(sub),
                   top1_collapsed_share=(sum(d.get("top1_collapsed") or 0 for d in sub) / q) if q else None,
                   hit_budget=sum(1 for d in sub if d.get("hit_budget")),
                   rule_differs=sum(1 for d in sub if d.get("rule_differs")),
                   empty_rows=sum(d.get("empty_rows") or 0 for d in sub) if any("empty_rows" in d and
                                                                                 d["empty_rows"] is not None
                                                                                 for d in sub) else None)
        keys = dict.fromkeys(k for d in sub for k in d if k not in ("task", "seed", "arm", "top1_collapsed",
                                                                     "n_queries", "hit_budget", "rule_differs",
                                                                     "empty_rows"))
        for k in keys:
            vals = [d.get(k) for d in sub]
            if all(v is None or isinstance(v, (int, float)) and not isinstance(v, bool) for v in vals):
                row[k] = _mean(vals)
        out.append(row)
    return out


def per_task_rows(cells, tasks, seeds, infos, arms):
    out = []
    for t in tasks:
        row = dict(task=t, task_type=task_type_of(t), representation=infos[t]["representation"], S=infos[t]["S"])
        for a in arms:
            for pipe in PIPES:
                c = cells.get((f"{a}_{pipe}", t))
                ok = c is not None and all(s in c for s in seeds)
                row[f"{a}_{pipe}"] = float(np.mean([c[s]["test_error"] for s in seeds])) if ok else None
        out.append(row)
    return out


def lambda_curves(study, tasks, root=None):
    """Development-seed validation errors of the bc / la screens and refits (descriptive)."""
    out = []
    for stem in tasks:
        for arm in ("bc", "la"):
            try:
                cands = arm_candidates(stem, arm)
            except FileNotFoundError:
                continue
            for cid, p in cands.items():
                for stage in ("screen", "refit"):
                    for s in DEV_SEEDS:
                        u = _load(records.trial_unit(study, stem, fam(arm), stage, cid, s, root))
                        if u is None:
                            continue
                        tr = records.unordered(u.record("trial"))
                        out.append(dict(task=stem, arm=arm, lam=p[LAMBDA_KEY[arm]], stage=stage, seed=s,
                                        validation_error=tr.get("validation_error")))
    return out


def _f(x, d=4):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "-"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return str(x)
    return f"{x:.{d}f}"


def _cell(r):
    if r is None:
        return "-"
    p = "descr." if r["descriptive"] else _f(r["p_holm"], 3)
    head = f"{r['A']} vs {r['B']}: "
    if str(r.get("reading", "")).startswith("untestable"):
        head += "untestable on these tasks, "
    return f"{head}{r['wtl']}, GMR {_f(r['gmr'], 3)}, Holm p {p}"


MATRIX_ROLES = ("add-one", "reverse", "leave-one-out", "form", "fair add-one", "fair reverse")


def _rk(role: str) -> str:
    return role.replace(" ", "_")


def ablation_matrix(comp):
    """One row per audit point: add-one / reverse / leave-one-out / form effects and the phase-3 fair add-one / fair
    reverse effects (scope all), ret and rf; untrained points carry the reason and their unit test."""
    prim = [r for r in comp if r["kind"] == "primary" and r["scope"] == "all"]
    out = []
    for pid, short, title, untrained in POINTS:
        row = dict(point=pid, decision=title)
        for role in MATRIX_ROLES:
            for pipe in PIPES:
                hits = [r for r in prim if r["point"] == short and r["role"] == role and r["pipeline"] == pipe]
                row[f"{_rk(role)}_{pipe}"] = "; ".join(_cell(r) for r in hits) if hits else ""
        if untrained:
            row["not_trained"] = untrained[1]
            row["unit_test"] = f"{TEST_FILE}::{untrained[0]}" if untrained[0] else ""
        out.append(row)
    return out


def _comp_table(rows):
    md = ["| role | A vs B | pipeline | scope | tasks | W/T/L | GMR (A/B) | the audited choice helps if | p | Holm p | "
          "reading |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['role']} | {r['A']} vs {r['B']} | {r['pipeline']} | {r['scope']} | "
                  f"{r['tasks']}/{r['tasks_in_scope']} | {r['wtl']} | {_f(r['gmr'], 3)} | {r['helps_if'] or '-'} | "
                  f"{_f(r['p'], 3)} | {'descr.' if r['descriptive'] else _f(r['p_holm'], 3)} | {r['reading']} |")
    return md


def _diag_table(dg, arms, keys):
    keys = tuple(dict.fromkeys(("units",) + tuple(keys) + ("epochs_run", "best_epoch", "hit_budget")))
    md = ["| arm | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for a in arms:
        r = next((x for x in dg if x["arm"] == a), None)
        if r is not None:
            md.append(f"| {a} | " + " | ".join(_f(r.get(k)) for k in keys) + " |")
    return md


def point_block(pid, short, title, untrained, comp, dg, inter, study):
    md = [f"### {pid}", "", f"Audit decision: {title}", "",
          f"Study {study}, {STATUS}. Error: classification wrong / n, regression standardised RMSE, 3-seed mean per task. "
          "W/T/L = A better / tie / worse; GMR = geometric mean of A / B (0.5/n classification offset, > 1 = A worse); "
          "p = two-sided Wilcoxon over per-task mean log ratios; Holm within (family, scope, pipeline); 'descr.' = a "
          "descriptive row (n < 10 or scope S1 / repr_mlp), never corrected. ret = retrieval only, rf = + pair RF.", ""]
    rows = [r for r in comp if r["point"] == short]
    if short == "P7" and any(str(r.get("reading", "")).startswith("untestable") for r in rows):
        md += [f"Reading: {P7_UNTESTABLE}. The floored and the log-space losses differ only on queries whose true-class "
               "mass is positive and below 1e-6; no training epoch and no test query of any recorded nnknn_aa_* "
               "classification unit had one (the reused ac / acl units compared here record no true-class mass, so "
               "this is read from the audit units trained at the same winners), so these rows cannot show an effect "
               "of the loss either way.", ""]
    if untrained and not rows:
        test = f"`{TEST_FILE}::{untrained[0]}`" if untrained[0] else "none"
        md += ["No trained arm.", "", "| point | evidence | unit test | reason |", "|---|---|---|---|",
               f"| {pid} | {'unit test' if untrained[0] else 'none (not on the T1 path)'} | {test} | "
               f"{untrained[1]} |", ""]
    if rows:
        md += ["Comparisons:", ""] + _comp_table(rows) + [""]
        its = [r for r in inter if r["point"] == short]
        if its:
            md += ["Interaction contrasts (reference, not corrected):", "",
                   "| contrast | pipeline | tasks | mean | median | p |", "|---|---|---|---|---|---|"]
            md += [f"| {r['contrast']} | {r['pipeline']} | {r['tasks']} | {_f(r['mean'])} | {_f(r['median'])} | "
                   f"{_f(r['p'], 3)} |" for r in its] + [""]
    arms = list(dict.fromkeys(x for r in rows for x in (r["A"], r["B"])))
    if short == "P12":
        arms = [r["arm"] for r in dg]
    if arms:
        md += ["Diagnostics (means over the arm's units; counts summed):", ""]
        md += _diag_table(dg, arms, POINT_DIAG.get(short, ())) + [""]
    md += ["Conclusion:", ""]
    return "\n".join(md) + "\n"


def p7_status(diag) -> str | None:
    """'testable' when some classification unit had true-class mass in (0, 1e-6) on a training epoch (any epoch) or a
    test query, 'untestable' when every recorded value is 0, None when no unit recorded it."""
    vals = []
    for d in diag:
        if task_type_of(d["task"]) != "classification":
            continue
        for k in ("tiny_true_mass_share", "train_tiny_true_mass_best", "train_tiny_true_mass_max"):
            v = d.get(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                vals.append(float(v))
    if not vals:
        return None
    return "testable" if any(v > 0 for v in vals) else "untestable"


TAU_EDGE = {"entx_tw": TAU_FACTORS_W}  # arms whose selected tau is flagged as lower edge / interior / upper edge


def selection_rows(sel, tasks, infos) -> list[dict]:
    """Phase 3: what each grid selected per task (dev seeds 20 / 21, validation only), tau as a multiple of tau_ac,
    and where a selected lambda sits in its grid (zero / lower edge / interior / upper edge)."""
    out = []
    for t in tasks:
        row = dict(task=t, task_type=task_type_of(t), tau_ac=infos[t]["tau_ac"])
        for arm, keys in P3_SELECTS.items():
            for k in keys:
                v = sel.get(t, {}).get(f"{arm}.{k}")
                row[f"{arm}.{k}"] = v
                if k == "tau" and v is not None:
                    row[f"{arm}.tau_over_tau_ac"] = _r(float(v) / infos[t]["tau_ac"])
                    if arm in TAU_EDGE:  # where the selected tau sits in the arm's own factor grid
                        lo, hi = TAU_EDGE[arm][0], TAU_EDGE[arm][-1]
                        f = row[f"{arm}.tau_over_tau_ac"]
                        row[f"{arm}.tau.where"] = (f"lower edge ({lo:g}x)" if math.isclose(f, lo) else
                                                   f"upper edge ({hi:g}x)" if math.isclose(f, hi) else "interior")
                if k.startswith("lambda") and v is not None:
                    grid = BIAS_GRID3 if k == "lambda_case_bias" else LOC_GRID3
                    v = float(v)
                    row[f"{arm}.{k}.where"] = ("zero" if v == 0 else "lower edge" if v == grid[1] else
                                               "upper edge" if v == grid[-1] else "interior")
        out.append(row)
    return out


def _counts(rows, key) -> str:
    vals = [r.get(key) for r in rows if r.get(key) is not None]
    if not vals:
        return "-"
    c = {}
    for v in vals:
        c[v] = c.get(v, 0) + 1
    return ", ".join(f"{k}: {n}" for k, n in sorted(c.items(), key=lambda kv: str(kv[0])))


def phase3_block(comp, dg, srows, study, p7):
    """audit_points/PHASE3-fair-test.md: the phase-3 comparisons pooled and split by task type, both pipelines; what
    the grids selected; the budget diagnostics; a blank Conclusion line."""
    md = ["### PHASE3-fair-test", "",
          "Fair test of the audited choices (DECLARATION section 8): the arms re-select their temperature (acg_t, entx_t, "
          "msk_t with K, all_t), ALL re-selects its coefficients inside ALL with 0 selectable (all_fin, at all_t's tau), "
          "and the budget is raised to 600/60 (ac_lb, acg_lb, all_lb, all_t, all_fin). Stage 3c (declared 2026-12-10 "
          "after entx_t picked its upper grid edge 4x on 22 of 29 tasks; exploratory): entx_tw re-selects tau over "
          "{2, 4, 8, 16, 32} x tau_ac (H7 with entx_t). Every selection uses dev seeds 20 / 21 and validation data "
          "only.", "",
          f"Study {study}, {STATUS}. Same statistics as every block (GMR of A / B, > 1 = A worse; Wilcoxon over tasks; "
          "Holm within (family, scope, pipeline): H6 fair add-one and H8 fair headline help if GMR < 1, H7 fair reverse "
          "helps if GMR > 1; reference rows are not corrected).", ""]
    for scope in ("all", "classification", "regression"):
        rows = [r for r in comp if r["scope"] == scope and r["pipeline"] in PIPES and (r["A"], r["B"]) in P3_PAIRS]
        rows.sort(key=lambda r: (r["kind"] != "primary", r["hfamily"], r["pipeline"], r["A"], r["B"]))
        md += [f"Scope {scope}:", ""] + (_comp_table(rows) if rows else ["(no phase-3 rows)"]) + [""]
    if p7:
        what = P7_UNTESTABLE if p7 == "untestable" else "testable (some unit has true-class mass below the floor)"
        md += [f"Log-space class loss (P7): {what}.", ""]
    md += ["Selections (tasks per selected value; tau as a multiple of tau_ac):", "", "| selection | all tasks | "
           "classification | regression |", "|---|---|---|---|"]
    keys = [f"{a}.tau_over_tau_ac" for a in ("acg_t", "entx_t", "msk_t", "all_t", "all_fin", "entx_tw")] + [
        "entx_tw.tau.where", "msk_t.top_k", "all_fin.lambda_case_bias", "all_fin.lambda_case_bias.where",
        "all_fin.lambda_expdist", "all_fin.lambda_expdist.where"]
    for k in keys:
        cls = [r for r in srows if r["task_type"] == "classification"]
        reg = [r for r in srows if r["task_type"] == "regression"]
        md.append(f"| {k} | {_counts(srows, k)} | {_counts(cls, k)} | {_counts(reg, k)} |")
    md += ["", "Budget diagnostics (hit_budget = units that ran to the last epoch):", ""]
    md += _diag_table(dg, ("ac", "ac_lb", "acg", "acg_lb", "acg_t", "entx", "entx_t", "entx_tw", "msk", "msk_t", "all",
                           "all_lb", "all_t", "all_fin"), ("tau", "test_neff_median", "single_case_share")) + [""]
    md += ["Conclusion:", ""]
    return "\n".join(md) + "\n"


def pilot_table(root=None):
    plan_path = PACK / "pilot_plan.json"
    if not plan_path.is_file():
        return [], "no pilot plan (configs/t1/audit_ablate_20261208/pilot_plan.json)"
    plan = json.loads(plan_path.read_text())
    rows, missing = pilot_rows(PILOT_STUDY, plan, root)
    rows2, _ = pilot_rows(PILOT_STUDY, plan, root, extend=True)
    rows += [r for r in rows2 if r not in rows]
    return rows, (f"{len(missing)} pilot unit(s) missing" if missing else None)


def summarize(study, tasks, seeds, out_dir=None, root=None, source_root=None, ins_root=None, fixrf_root=None,
              upto=2, pilot_root=None):
    from tools.t1_prep import write_csv
    out = Path(out_dir) if out_dir else records.RESULTS / "t1" / study
    (out / "audit_points").mkdir(parents=True, exist_ok=True)
    infos = {t: task_info(t) for t in tasks}
    flags = ll_flags()
    arms = expected_arms(upto)
    cells, diag, sel, missing, unavailable = collect(study, tasks, seeds, arms, root, source_root, ins_root,
                                                     fixrf_root, flags)
    comp = comparisons(cells, tasks, seeds, infos, flags, arms)
    p7 = p7_status(diag)
    if p7 == "untestable":
        for r in comp:
            if r["point"] == "P7" and r["kind"] == "primary":
                r["reading"] = P7_UNTESTABLE
    inter = interactions(cells, tasks, seeds, infos, flags, arms)
    dg = diag_rows(diag, arms)
    matrix = ablation_matrix(comp)
    pt = per_task_rows(cells, tasks, seeds, infos, arms)
    sfile = selected_file()
    selected = [dict(task=t, **sel.get(t, {}), **{k: sfile.get(t, {}).get(k) for k in ("sigma_y", "mad_zero", "ll_flag")})
                for t in tasks]
    pilot, pilot_note = pilot_table(pilot_root or root)
    write_csv(out / "comparisons.csv", comp)
    write_csv(out / "per_task.csv", pt)
    write_csv(out / "diagnostics.csv", dg)
    write_csv(out / "diagnostics_units.csv", diag)
    write_csv(out / "ablation_matrix.csv", matrix)
    write_csv(out / "interactions.csv", inter)
    write_csv(out / "selected.csv", selected)
    write_csv(out / "pilot.csv", pilot)
    write_csv(out / "lambda_curves.csv", lambda_curves(study, tasks, root))
    p3_text = None
    if upto >= 3:
        srows = selection_rows(sel, tasks, infos)
        write_csv(out / "selected_p3.csv", srows)
        p3_text = phase3_block(comp, dg, srows, study, p7)
        (out / "audit_points" / "PHASE3-fair-test.md").write_text(p3_text)
    write_csv(out / "completeness.csv", [dict(item=m, status="missing") for m in missing]
              + [dict(item=m, status="unavailable (recorded; task drops from that pipeline)") for m in unavailable])
    blocks = {}
    for pid, short, title, untrained in POINTS:
        blocks[pid] = point_block(pid, short, title, untrained, comp, dg, inter, study)
        (out / "audit_points" / f"{pid}.md").write_text(blocks[pid])
    head = point_block("ALL-headline", "ALL", "All audited choices together (H5: all vs ac, all vs acft).", None, comp,
                       dg, inter, study)
    (out / "audit_points" / "ALL-headline.md").write_text(head)
    roles = MATRIX_ROLES if upto >= 3 else MATRIX_ROLES[:4]
    mx = ["| point | " + " | ".join(f"{role} {p}" for role in roles for p in PIPES) + " | not trained (unit test) |",
          "|---|" + "---|" * (len(roles) * len(PIPES) + 1)]
    for r in matrix:
        nt = f"{r.get('not_trained', '')} ({r.get('unit_test') or 'no test'})" if r.get("not_trained") else ""
        mx.append(f"| {r['point']} | " + " | ".join(r[f"{_rk(role)}_{p}"] or "-" for role in roles for p in PIPES)
                  + f" | {nt} |")
    (out / "ablation_matrix.md").write_text("\n".join(mx) + "\n")
    incomplete = f" INCOMPLETE STUDY ({len(missing)} unit(s) missing): numbers are partial." if missing else ""
    app = [f"## Audit ablation results ({study})", "",
           f"**{STATUS[0].upper() + STATUS[1:]}.** Definitions: neural-cbr configs/t1/audit_ablate_20261208/"
           f"DECLARATION.md. Seeds {', '.join(map(str, seeds))}, {len(tasks)} tasks; 3 seeds, so every result is "
           f"exploratory.{incomplete} Unavailable adapter contexts: {len(unavailable)}.", "",
           "The audited choices live in the opt-in module model/t1/audit_ablate.py (families nnknn_aa_*); the core files "
           "and the default T1 families are unchanged, and the F pipeline keeps ID-only leave-one-out.", "",
           "### Ablation matrix (scope all)", ""] + mx + ["", "### Headline", ""] + head.split("\n")[2:]
    for pid, *_ in POINTS:
        app += [blocks[pid]]
    if p3_text:
        app += [p3_text]
    if pilot_note:
        app += ["", f"Pilot: {pilot_note}."]
    (out / "audit_append.md").write_text("\n".join(app) + "\n")
    summary = dict(study=study, status=STATUS, seeds=list(seeds), tasks=len(tasks), upto=upto, missing=len(missing),
                   p7_log_space=p7 or "no true-mass record",
                   unavailable=unavailable, pilot=pilot_note, generated=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    print(f"wrote {out} ({len(missing)} missing)", flush=True)
    if missing:
        print(f"ERROR: {len(missing)} unit(s) missing; see {out}/completeness.csv", file=sys.stderr, flush=True)
        return 2
    return 0


def cmd_summarize(args) -> int:
    tasks = list(dict.fromkeys(resolve_task(t) for t in args.tasks))
    return summarize(args.study, tasks, args.seeds, args.out, args.root, args.source_runs or args.root,
                     args.ins_runs or args.root, args.fixrf_runs or args.root, args.upto, args.pilot_runs or args.root)


# ============================================================================ CLI


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--study", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--term", choices=tuple(PILOT_TERM), required=True)
    p.add_argument("--lambdas", nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=PILOT_EPOCHS)
    p.add_argument("--root", default=None, help="run root (default $NNKNN_RUNS)")
    p = sub.add_parser("pilot-summary")
    p.add_argument("--study", default=PILOT_STUDY)
    p.add_argument("--extend", action="store_true", help="include the declared one-decade extension")
    p.add_argument("--root", default=None)
    p.add_argument("--out", default=None, help="default results/t1/<pilot study>")
    p = sub.add_parser("configs")
    p.add_argument("--phase", choices=("1", "2", "3a", "3b", "3c"), required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--root", default=None, help="phase 2 / 3b: run root of this study (default $NNKNN_RUNS)")
    p.add_argument("--source-runs", default=None, help=f"phase 2: run root holding {SOURCE_STUDY} (default --root)")
    p.add_argument("--tasks", nargs="+", default=None,
                   help="phase 3b only: write the p3c configs of these tasks (config stems or bare dataset names) and "
                        "merge their entries into selected_p3.json, keeping the other tasks' entries (default: all 29)")
    p = sub.add_parser("jobs")
    p.add_argument("--phase", choices=("pilot", "1", "rf1", "2", "rf2", "summary", "3a", "rf3a", "3b", "rf3b", "3c",
                                       "rf3c", "summary3"), required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--study", default=None, help=f"default {DEFAULT_STUDY} ({PILOT_STUDY} for the pilot)")
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--extend", action="store_true", help="pilot: the declared one-decade extension")
    for name in ("pairrf", "summarize"):
        p = sub.add_parser(name)
        p.add_argument("--study", required=True)
        p.add_argument("--tasks", nargs="+", default=None, help="config stems or bare dataset names (default: all 29)")
        p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
        p.add_argument("--root", default=None, help="run root of this study (default $NNKNN_RUNS)")
        p.add_argument("--source-runs", default=None, help=f"run root holding {SOURCE_STUDY} (default: --root)")
        if name == "pairrf":
            p.add_argument("--arms", nargs="+", default=None, help=f"default: {', '.join(RF1_ARMS)}")
            p.add_argument("--arm-runs", default=None, help="run root holding the arm units (default: --root)")
        else:
            p.add_argument("--ins-runs", default=None, help=f"run root holding {INS_STUDY} (default: --root)")
            p.add_argument("--fixrf-runs", default=None, help=f"run root holding {FIXRF_STUDY} (default: --root)")
            p.add_argument("--pilot-runs", default=None, help=f"run root holding {PILOT_STUDY} (default: --root)")
            p.add_argument("--upto", type=int, choices=(1, 2, 3), default=2,
                           help="expect phase-1 arms only (1), phases 1-2 (2) or also the phase-3 fair test (3)")
            p.add_argument("--out", default=None, help="summary directory (default: results/t1/<study>)")
    args = parser.parse_args(argv)
    if args.cmd == "pilot":
        return cmd_pilot(args)
    if args.cmd == "pilot-summary":
        return cmd_pilot_summary(args)
    if args.cmd == "configs":
        return cmd_configs(args)
    if args.cmd == "jobs":
        return cmd_jobs(args)
    if args.tasks is None:
        args.tasks = list(stems())
    if args.cmd == "pairrf":
        return cmd_pairrf(args)
    return cmd_summarize(args)


if __name__ == "__main__":
    raise SystemExit(main())
