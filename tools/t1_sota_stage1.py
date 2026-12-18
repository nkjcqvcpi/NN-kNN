"""Stage 1 arms of the 2026-12-13 SOTA-gap plan (study sota_gap_20261213_r760): S1-1 ``nnknn_wide`` with its declared
factorial, S1-4 ``nnknn_ac_hyg`` (with the 100-configuration budget curve), S1-7 ``nnknn_acd``, and their parents.

Round 2 (DECLARATION section 10, declared after the round-1 screen of ``wide`` lost to ModernNCA-q on every task): the
corrected core ``nnknn_wide2`` (arm ``wide2``), its ModernNCA-equivalent parity configuration with the recorded
ModernNCA-q winner (``wide2_par``, one option per task), ModernNCA-q itself under this protocol (``mnca_s1``, the fair
reference; its 32-point grid on the CPU), the shared-weight ensemble ``nnknn_be`` (``be``) and the pair-RF arms
``wide2_rf`` / ``be_rf``. Families: model/t1/nnknn_wide2.py and model/t1/native_baselines.py. The round-1 arms, their
configuration files and stage1/plan.json are unchanged (round 2 has its own stage1/plan_r2.json).

Round 3 (DECLARATION section 13): ``be_pfn`` loads the recorded be pick-1 unit of each task and seed, retrieves the
top-k training rows of each scoring row by the be core's mean attention, and fits TabPFN v2 once per query on them
(S0-6 mechanics, k in {32, 128, 512} chosen on the other seed); ``be_pfn_mix`` (summary only) averages it with the be
pick-1. Rows: half B capped at 500 per seed; every round-3 comparison is on those rows. Its file is stage1/be_pfn.json.

Round 6 (DECLARATION section 16): ``bea`` is the family ``nnknn_bea`` (``nnknn_be`` plus an adaptation network trained
jointly with the retrieval, model/t1/nnknn_wide2.py) on the same 32 hyperparameter draws as ``be`` (paired; the
configuration ids differ only by the family's fixed adaptation settings ``nnknn_wide2.ADAPT_FIXED``), the 16 Stage 1
tasks, the development seeds, the be run, timing and job path. Its file is stage1/bea.json; the earlier files are
unchanged (``config_files`` without ``rounds`` still gives exactly the round 1-3 set).

Exploratory, our choice, not a PI decision (configs/t1/sota_gap_20261213/DECLARATION.md section 9; plan
reports/2026-12-13-nnknn-vs-sota-diagnosis.md section 4.2). Driven through tools/t1_sota_gap.py (``configs --arm``,
``run --arm``, ``jobs --arm``, ``timing``, ``summarize --stage 1``); this module holds the logic. Families:
model/t1/nnknn_wide.py, model/t1/allcase_hyg.py, model/t1/allcase_fix.py (the parent ``nnknn_ac``), all fitted through
``tools/t1_grid_search.fit_candidate``'s registered dispatch or the family's own ``fit`` with the same arguments.

Arms (``ARMS``): one family, one declared configuration list (``configs/t1/sota_gap_20261213/stage1/<arm>.json``), the
development seeds 20 and 21, 300 epochs / patience 40 (the evaluation budget is the selection budget). Every
(configuration, seed) is a unit ``runs/t1/<study>/<task>/<family>/<stage>/<cid>/s<seed>`` holding the per-epoch
history (TensorBoard steps), the validation prediction, its scores on the rows all / A / B and the weights. The pair
random-forest arms ``ac_rf`` / ``wide_rf`` put Heuzi's local pair forest (K = 10, leaf 5 / 20, res / ren) on the
finalists of the screen (the 3 best configurations of each seed by validation error, then loss, on half B; the forests
run on their union on both seeds) under ``runs/t1/<study>/s1rf_<arm>/<task>/<cid>_<unit>/s<seed>``. No evaluation seed
is used and no test row enters a choice (the pair-RF contexts of ``build_context`` also hold the development seed's test
split, which nothing reads).

Rows (plan section 4.0): every screen unit early-stops and restores its best epoch on validation half A of its own seed
(``EARLY_STOP_ROWS``). Selection and scoring are cross-seed on half B: a configuration (and adapter option) is chosen on
one development seed's half B and scored on the other seed's half B, both ways; for the pair-RF arms the options of
scoring seed s are the finalists of the other seed only. Every comparison of an arm with its parent uses the same
number of configurations (32, the size of the ac grid); the budget curve of S1-4 compares 100 with 32 configurations
of the same arm on the same scoring rows, which is the plan's own rule. A diverged configuration (non-finite training
loss or validation prediction) is recorded as a unit with error and loss inf on every row set: the worst option on
both seeds.
"""
from __future__ import annotations

import functools
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from model.common.artifacts import config_id
from model.t1 import records
from model.t1 import sota_gap as sg

PROTOCOL_STAGE1 = dict(version=1, declaration="configs/t1/sota_gap_20261213/DECLARATION.md#9",
                       status="exploratory_our_choice_not_a_PI_decision")
EPOCHS, PATIENCE = 300, 40
N_EQUAL = 32            # configurations per arm in every parent comparison (the ac grid's size)
HYG_N = 100             # S1-4 budget curve: 100 configurations, the first 32 are the equal-count set
FACT_PER_CELL = 8       # S1-1 factorial: 8 configurations per cell, 4 cells (32 configurations) per factor level
FINALISTS = 3           # pair-RF stage: the 3 best screen configurations of each seed
TIMING_TASK = "classification__tabarena_363681"
TIMING_SEED, TIMING_CONFIGS, TIMING_EPOCHS = 20, 3, 5
CHUNK_SECONDS = 4 * 3600   # CPU job lines hold at most about 4 estimated hours
GEN_SEED = {"ac_hyg": 2026121341, "wide": 2026121311, "wide_fact": 2026121312}
STAGE1_DIR = "stage1"
EARLY_STOP_ROWS = "A"      # validation half used for early stopping and the best-state restore
SELECT_ROWS = SCORE_ROWS = "B"   # cross-seed: chosen on the other seed's half B, scored on this seed's half B

# the all-case grid (configs/t1/handoff_20261126/p1-allcase, allcase_grid_selection.json; 2 x 2 x 2 x 4 = 32)
AC_GRID = dict(pre_topk_mask=[False], representation=["raw", "mlp"], top_k=[10], lr_case=[0.001, 0.01],
               glocal_fw_set_num=[1, 4], tau=[0.25, 0.5, 1.0, 2.0])
HYG_SPACE = dict(representation=["raw", "mlp"], tau="log-uniform [0.0625, 8]", lr_case="log-uniform [1e-3, 1e-1]",
                 glocal_fw_set_num=[1, 2, 4, 8], clip=["total_0.5", "group_1.0", "none"], case_bias=[True, False],
                 stop_metric=["loss", "error"], learn_tau=[False, True], fixed=dict(pre_topk_mask=False, top_k=10))
WIDE_SPACE = dict(plr="on", n_frequencies="int uniform [16, 96]", frequency_scale="log-uniform [0.01, 10]",
                  d_embedding="int uniform [16, 32]", dim=[128, 256, 512], n_blocks=[0, 1, 2],
                  dropout="uniform [0, 0.5]", lr="log-uniform [1e-4, 1e-2]", weight_decay="log-uniform [1e-6, 1e-3]",
                  tau="log-uniform [0.1, 4]", learn_tau=[False, True], case_bias=[False, True],
                  lr_bias="log-uniform [1e-3, 1e-1] (case_bias on)",
                  sample_rate="1.0 (all cases) with probability 0.25, else uniform [0.05, 0.6]",
                  batch_size=[128, 256, 512], stop_metric=["loss", "error"])
FACT_FACTORS = dict(plr=("off", "on"), width=(32, 256), reg=("off", "on"))
FACT_SPACE = dict(WIDE_SPACE, n_blocks=[1, 2], cells="plr {off, on} x dim {32, 256} x (AdamW weight decay + dropout) "
                  "{off: 0 and 0, on: the drawn values}; the other values are drawn once per configuration index and "
                  "shared by the 8 cells (paired cells)")

# ---- round 2 (DECLARATION section 10): the corrected wide core, its parity check, the fair ModernNCA reference and the
# shared-weight ensemble. The round-1 arms, their configuration files and stage1/plan.json are unchanged.
DECLARATION_R2 = "configs/t1/sota_gap_20261213/DECLARATION.md#10"
GEN_SEED.update(wide2=2026121321)
MNCA_GRID_SOURCE = "configs/t1/native_baselines_20261208/legacy_classification.yaml"   # grids.modernnca_q (same in all 4)
BE_MEMBERS = (8, 16)    # nnknn_be configuration j = wide2 configuration j with members 8 (j even) or 16 (j odd)
WIDE2_SPACE = dict(input="quantile", plr="on", n_frequencies="int uniform [48, 96]",
                   frequency_scale="log-uniform [0.01, 0.2] (TALENT default 0.0443 near its log-centre)",
                   d_embedding="int uniform [16, 64]", dim=[128, 256, 512], n_blocks=[0, 1, 2], block="mnca",
                   d_block=[256, 512, 1024], final_norm="mnca", dropout="uniform [0, 0.4]",
                   lr="log-uniform [3e-4, 1e-2]", weight_decay="log-uniform [1e-5, 1e-3]",
                   tau="1.0 with probability 1/2, else log-uniform [0.5, 8]", learn_tau=False,
                   case_bias="off with probability 3/4; on: lr_bias log-uniform [1e-4, 1e-2] (lazy Adam)",
                   sampling="mnca", sample_rate="uniform [0.2, 0.8]", batch_size=None, encode="separate",
                   cls_loss="mnca", stop_metric="loss")
BE_SPACE = dict(WIDE2_SPACE, members="8 for even configuration index j, 16 for odd j (paired with wide2 j)")
PAR_SPACE = dict(rule="nnknn_wide2.parity_params of each point of the ModernNCA-q grid; per task only the point of "
                      "the recorded native_baselines_20261208 modernnca_q winner is run (one option)",
                 grid_source=MNCA_GRID_SOURCE)
GPU_FAMILIES = ("nnknn_wide", "nnknn_wide2", "nnknn_be", "nnknn_bea")
W2_FAMILIES = ("nnknn_wide2", "nnknn_be", "nnknn_bea")
MNCA_SKIP = ("classification__tabarena_363702",)   # no numeric column: modernnca_q equals modernnca (not applicable)
THRESHOLDS_R2 = dict(parity=(0.97, 1.03), be_vs_wide2=0.98, rf_vs_ac_rf=0.95, rf_vs_mnca=1.00)

# ---- round 6 (DECLARATION section 16): be with a jointly trained adaptation step (family nnknn_bea)
DECLARATION_R6 = "configs/t1/sota_gap_20261213/DECLARATION.md#16"
THRESHOLDS_R6 = dict(bea_vs_be=0.98)
BEA_COST = 2.0          # per-unit cost of nnknn_bea relative to nnknn_be (a guess until the timing line has run)
R6_SUMMARY_ARMS = ("bea",)   # get the section 11 / 12 summary-only arms (top-k, selection rules) like SPREAD_ARMS

ARMS = {
    "ac": dict(family="nnknn_ac", stage="s1", kind="screen", device="cpu", plan="parent of S1-1, S1-4, S1-7",
               role="the all-case grid (32 configurations) re-selected on the development seeds at 300/40"),
    "acd": dict(family="nnknn_acd", stage="s1", kind="screen", device="cpu", plan="S1-7 (H11 b)",
                role="ac with duplicate-excluding leave-one-out (loo id_or_distance), the ac grid"),
    "ac_hyg": dict(family="nnknn_ac_hyg", stage="s1", kind="screen", device="cpu", plan="S1-4 (H5, H7, H10)",
                   role="ac with training-loop hygiene, 100 random configurations"),
    "wide": dict(family="nnknn_wide", stage="s1", kind="screen", device="cuda", plan="S1-1 (H1)",
                 role="learned wide encoder in front of the all-case retrieval, 32 random configurations"),
    "wide_fact": dict(family="nnknn_wide", stage="s1f", kind="screen", device="cuda", plan="S1-1 factorial (H1)",
                      role="PLR x width x (AdamW + dropout), 8 cells x 8 paired configurations"),
    "ac_rf": dict(kind="rf", of="ac", plan="parent of S1-1 (ac + pair RF)", role="pair RF on the ac finalists"),
    "wide_rf": dict(kind="rf", of="wide", plan="S1-1 (wide + pair RF)", role="pair RF on the wide finalists"),
    "wide2": dict(family="nnknn_wide2", stage="s1", kind="screen", device="cuda", round=2,
                  plan="S1-1 round 2 (corrected core)",
                  role="the corrected wide core (ModernNCA-q's choice of every switch by default), 32 random "
                       "configurations of the corrected space"),
    "wide2_par": dict(family="nnknn_wide2", stage="s1p", kind="screen", device="cuda", round=2,
                      plan="round 2 parity check",
                      role="nnknn_wide2 in its ModernNCA-equivalent configuration with the task's recorded ModernNCA-q "
                           "winner (one option per task)"),
    "mnca_s1": dict(family="modernnca_q", stage="s1", kind="screen", device="cpu", round=2,
                    plan="round 2 fair reference",
                    role="ModernNCA-q (model/t1/native_baselines.py), its 32-point grid under the Stage 1 protocol"),
    "be": dict(family="nnknn_be", stage="s1", kind="screen", device="cuda", round=2, plan="round 2 ensemble",
               role="shared-weight ensemble of 8 or 16 case-based members on nnknn_wide2 (TabM-mini adapters), "
                    "paired with the wide2 configurations"),
    "wide2_rf": dict(kind="rf", of="wide2", round=2, plan="round 2 (wide2 + pair RF)",
                     role="pair RF on the wide2 finalists"),
    "be_rf": dict(kind="rf", of="be", round=2, plan="round 2 (be + pair RF)", role="pair RF on the be finalists"),
    "bea": dict(family="nnknn_bea", stage="s1", kind="screen", device="cuda", round=6,
                plan="round 6 adaptation (DECLARATION section 16)",
                role="be plus an adaptation network delta(q, i) on [h_q - h_i, h_q, h_i] trained jointly with the "
                     "retrieval (each case contributes y_i + delta), paired with the be configurations"),
    "be_pfn": dict(kind="pfn", of="be", device="cuda", round=3, plan="round 3 hybrid route (DECLARATION section 13)",
                   role="TabPFN v2 (8 estimators, raw columns) fitted per query on the top-k cases of the be pick's "
                        "mean-attention retrieval, k in {32, 128, 512} chosen cross-seed (S0-6 mechanics)"),
}
ROUND1_ARMS = tuple(a for a, v in ARMS.items() if v.get("round", 1) == 1)
ROUND2_ARMS = tuple(a for a, v in ARMS.items() if v.get("round", 1) == 2)
SCREEN_ARMS = tuple(a for a, v in ARMS.items() if v["kind"] == "screen")
RF_ARMS = tuple(a for a, v in ARMS.items() if v["kind"] == "rf")
GPU_ARMS = tuple(a for a in SCREEN_ARMS if ARMS[a]["device"] == "cuda")
PFN_ARMS = tuple(a for a, v in ARMS.items() if v["kind"] == "pfn")
THRESHOLDS = dict(wide_vs_ac_rf=0.95, wide_vs_mnca=1.00, factor=0.97, hyg_vs_ac=0.98, hyg_budget=0.97,
                  acd_vs_ac=0.98)
ACD_WATCH = ("regression__car", "regression__tabarena_363705", "regression__wine")
ACD_EXTRA = tuple(t for t in ACD_WATCH if t not in sg.FOCUS_GUARD)   # tabarena_363705: the duplicate task of H11
ARM_TASKS = {"ac": sg.FOCUS_GUARD + ACD_EXTRA, "acd": sg.FOCUS_GUARD + ACD_EXTRA,
             "mnca_s1": tuple(t for t in sg.FOCUS_GUARD if t not in MNCA_SKIP),
             "wide2_par": tuple(t for t in sg.FOCUS_GUARD if t not in MNCA_SKIP)}
RULE_TASKS_ACD = sg.FOCUS_GUARD + ACD_EXTRA   # S1-7 and its watch table; the other rules stay on FOCUS_GUARD


def arm_tasks(arm: str) -> tuple:
    """The default task list of an arm: focus 12 + guard 4, plus tabarena_363705 for ac and acd (S1-7)."""
    return ARM_TASKS.get(arm, sg.FOCUS_GUARD)


def tsg():
    from tools import t1_sota_gap as m
    return m


# ============================================================================ configurations


def _r(x: float) -> float:
    return float(f"{float(x):.4g}")


def _logu(rng, lo, hi) -> float:
    return _r(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def ac_configs() -> list[dict]:
    keys = list(AC_GRID)
    return [dict(zip(keys, v)) for v in itertools.product(*(AC_GRID[k] for k in keys))]


def hyg_configs(n: int = HYG_N, seed: int = GEN_SEED["ac_hyg"]) -> list[dict]:
    """``n`` distinct random configurations of the S1-4 space (``HYG_SPACE``) in draw order."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        p = dict(pre_topk_mask=False, representation=str(rng.choice(["raw", "mlp"])), top_k=10,
                 lr_case=_logu(rng, 1e-3, 1e-1), glocal_fw_set_num=int(rng.choice([1, 2, 4, 8])),
                 tau=_logu(rng, 0.0625, 8.0), learn_tau=bool(rng.integers(2)), case_bias=bool(rng.integers(2)),
                 clip=str(rng.choice(["total_0.5", "group_1.0", "none"])), stop_metric=str(rng.choice(["loss", "error"])))
        if (cid := config_id(p)) not in seen:
            seen.add(cid)
            out.append(p)
    return out


def _wide_draw(rng, blocks=(0, 1, 2)) -> dict:
    bias = bool(rng.integers(2))
    rate = 1.0 if rng.uniform() < 0.25 else _r(rng.uniform(0.05, 0.6))
    return dict(plr=True, n_frequencies=int(rng.integers(16, 97)), frequency_scale=_logu(rng, 0.01, 10.0),
                d_embedding=int(rng.integers(16, 33)), dim=int(rng.choice([128, 256, 512])),
                n_blocks=int(rng.choice(list(blocks))), dropout=_r(rng.uniform(0.0, 0.5)), lr=_logu(rng, 1e-4, 1e-2),
                weight_decay=_logu(rng, 1e-6, 1e-3), tau=_logu(rng, 0.1, 4.0), learn_tau=bool(rng.integers(2)),
                case_bias=bias, lr_bias=_logu(rng, 1e-3, 1e-1) if bias else None, sample_rate=rate,
                batch_size=int(rng.choice([128, 256, 512])), stop_metric=str(rng.choice(["loss", "error"])))


def wide_configs(n: int = N_EQUAL, seed: int = GEN_SEED["wide"]) -> list[dict]:
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        p = _wide_draw(rng)
        if (cid := config_id(p)) not in seen:
            seen.add(cid)
            out.append(p)
    return out


def fact_cells() -> list[dict]:
    return [dict(zip(FACT_FACTORS, v)) for v in itertools.product(*FACT_FACTORS.values())]


def apply_cell(p: dict, cell: dict) -> dict:
    q = dict(p, dim=int(cell["width"]))
    if cell["plr"] == "off":
        q.update(plr=False, n_frequencies=None, frequency_scale=None, d_embedding=None)
    if cell["reg"] == "off":
        q.update(dropout=0.0, weight_decay=0.0)
    return q


def fact_configs(per_cell: int = FACT_PER_CELL, seed: int = GEN_SEED["wide_fact"]) -> list[dict]:
    """The factorial: configuration index j draws every value once (n_blocks in {1, 2}, so dropout acts); each of the
    8 cells applies its fixed factors to it. Returns entries {params, cell} ordered by cell, then j."""
    rng = np.random.default_rng(seed)
    base = [_wide_draw(rng, blocks=(1, 2)) for _ in range(per_cell)]
    return [dict(params=apply_cell(p, cell), cell=cell, index=j) for cell in fact_cells() for j, p in enumerate(base)]


def _wide2_draw(rng) -> dict:
    bias = bool(rng.uniform() < 0.25)
    tau = 1.0 if rng.uniform() < 0.5 else _logu(rng, 0.5, 8.0)
    return dict(input="quantile", plr=True, n_frequencies=int(rng.integers(48, 97)),
                frequency_scale=_logu(rng, 0.01, 0.2), d_embedding=int(rng.integers(16, 65)),
                dim=int(rng.choice([128, 256, 512])), n_blocks=int(rng.choice([0, 1, 2])), block="mnca",
                d_block=int(rng.choice([256, 512, 1024])), final_norm="mnca", dropout=_r(rng.uniform(0.0, 0.4)),
                lr=_logu(rng, 3e-4, 1e-2), weight_decay=_logu(rng, 1e-5, 1e-3), tau=tau, learn_tau=False,
                case_bias=bias, lr_bias=_logu(rng, 1e-4, 1e-2) if bias else None, sampling="mnca",
                sample_rate=_r(rng.uniform(0.2, 0.8)), batch_size=None, encode="separate", cls_loss="mnca",
                stop_metric="loss")


def wide2_configs(n: int = N_EQUAL, seed: int = GEN_SEED["wide2"]) -> list[dict]:
    """``n`` distinct random configurations of the corrected space (``WIDE2_SPACE``) in draw order."""
    rng = np.random.default_rng(seed)
    out, seen = [], set()
    while len(out) < n:
        p = _wide2_draw(rng)
        if (cid := config_id(p)) not in seen:
            seen.add(cid)
            out.append(p)
    return out


def be_configs() -> list[dict]:
    """wide2 configuration j with ``members`` 8 (j even) or 16 (j odd): the be arm is paired with the wide2 arm."""
    return [dict(p, members=BE_MEMBERS[j % 2]) for j, p in enumerate(wide2_configs())]


def bea_configs() -> list[dict]:
    """be configuration j with the fixed adaptation settings (``nnknn_wide2.ADAPT_FIXED``): paired with be."""
    from model.t1.nnknn_wide2 import ADAPT_FIXED
    return [dict(p, **ADAPT_FIXED) for p in be_configs()]


def mnca_grid() -> dict:
    """The recorded ModernNCA-q grid (``grids.modernnca_q`` of native_baselines_20261208; the same in its 4 yamls)."""
    import yaml
    path = tsg().REPO / MNCA_GRID_SOURCE
    grids = [yaml.safe_load(p.read_text())["grids"]["modernnca_q"] for p in sorted(path.parent.glob("*.yaml"))]
    if not grids or any(g != grids[0] for g in grids):
        raise AssertionError(f"the modernnca_q grids of {path.parent} differ")
    return grids[0]


def mnca_configs() -> list[dict]:
    """The 32 grid points in the grid's declared order (``t1_grid_search.expand_grid``)."""
    keys = list(mnca_grid())
    return [dict(zip(keys, v)) for v in itertools.product(*(mnca_grid()[k] for k in keys))]


def grid_index(params: dict) -> int:
    """The index of a recorded ModernNCA-q candidate's parameters in ``mnca_configs`` (values compared with a
    relative tolerance of 1e-9; AssertionError when it is not a grid point)."""
    for i, g in enumerate(mnca_configs()):
        if set(g) == set(params) and all(
                (math.isclose(float(g[k]), float(params[k]), rel_tol=1e-9) if isinstance(g[k], (int, float))
                 and not isinstance(g[k], bool) else g[k] == params[k]) for k in g):
            return i
    raise AssertionError(f"the recorded ModernNCA-q parameters {params} are not a point of the grid")


_WINNERS: dict = {}


def winner_index(stem: str, root=None) -> int | None:
    """The grid index of the task's recorded native_baselines_20261208 modernnca_q winner (``t1_sota_gap.mnca_winner``:
    its configuration only, no test number), or None when it cannot be read under ``root``."""
    key = (stem, str(root or os.environ.get("NNKNN_RUNS")))
    if key not in _WINNERS:
        try:
            _, params = tsg().mnca_winner(stem, root)
            _WINNERS[key] = grid_index(params)
        except (FileNotFoundError, OSError):
            _WINNERS[key] = None
    return _WINNERS[key]


def par_index(study, stem, root=None) -> int | None:
    """The grid index of the task's wide2_par option: the recorded ModernNCA-q winner (``winner_index``), else the
    single declared wide2_par configuration that has a unit under ``root`` (None when neither is readable)."""
    w = winner_index(stem, root)
    if w is not None:
        return w
    have = [i for i, (cid, _) in enumerate(declared("wide2_par"))
            if any(tsg().try_unit(screen_key(study, "wide2_par", stem, cid, s), root) is not None for s in sg.DEV_SEEDS)]
    return have[0] if len(have) == 1 else None


def arm_entries(arm: str) -> list[dict]:
    """The declared configuration list of a screen arm: [{cid, params, (cell, index)}], in declared (tie) order."""
    if arm == "wide2":
        rows = [dict(params=p) for p in wide2_configs()]
    elif arm == "be":
        rows = [dict(params=p, paired_with=config_id(w)) for p, w in zip(be_configs(), wide2_configs())]
    elif arm == "bea":
        rows = [dict(params=p, paired_with=config_id(b)) for p, b in zip(bea_configs(), be_configs())]
    elif arm == "mnca_s1":
        rows = [dict(params=p) for p in mnca_configs()]
    elif arm == "wide2_par":
        from model.t1.nnknn_wide2 import parity_params
        rows = [dict(params=parity_params(p), mnca_index=i, mnca_cid=config_id(p))
                for i, p in enumerate(mnca_configs())]
    elif arm in ("ac", "acd"):
        rows = [dict(params=p) for p in ac_configs()]
    elif arm == "ac_hyg":
        rows = [dict(params=p) for p in hyg_configs()]
    elif arm == "wide":
        rows = [dict(params=p) for p in wide_configs()]
    elif arm == "wide_fact":
        rows = fact_configs()
    else:
        raise ValueError(f"{arm} has no configurations of its own")
    out = [dict(cid=config_id(r["params"]), **r) for r in rows]
    if len({r["cid"] for r in out}) != len(out):
        raise AssertionError(f"{arm}: duplicate configurations")
    return out


def arm_document(arm: str) -> dict:
    a = ARMS[arm]
    space = {"ac": AC_GRID, "acd": AC_GRID, "ac_hyg": HYG_SPACE, "wide": WIDE_SPACE, "wide_fact": FACT_SPACE,
             "wide2": WIDE2_SPACE, "be": BE_SPACE, "wide2_par": PAR_SPACE, "bea": bea_space(),
             "mnca_s1": dict(grid=mnca_grid() if arm == "mnca_s1" else None, grid_source=MNCA_GRID_SOURCE)}[arm]
    entries = arm_entries(arm)
    doc = dict(study=sg.STUDY, status=sg.STATUS, arm=arm, family=a["family"], stage=a["stage"], plan_item=a["plan"],
               role=a["role"], epochs=EPOCHS, patience=PATIENCE, dev_seeds=list(sg.DEV_SEEDS),
               generator_seed=GEN_SEED.get(arm), space=space, n_configs=len(entries),
               equal_count=N_EQUAL, configs=records.jsonable(entries))
    if a.get("round") == 2:
        doc.update(round=2, declaration=DECLARATION_R2, tasks=list(arm_tasks(arm)))
    elif a.get("round") == 6:
        doc.update(round=6, declaration=DECLARATION_R6, tasks=list(arm_tasks(arm)), paired_arm="be",
                   thresholds=THRESHOLDS_R6)
    return doc


def bea_space() -> dict:
    from model.t1.nnknn_wide2 import ADAPT_FIXED
    return dict(BE_SPACE, **ADAPT_FIXED,
                adaptation="delta(q, i) = Linear(H, out)(Dropout(ReLU(Linear(3 dim, H)([h_q - h_i, h_q, h_i])))), "
                           "H = round(adapt_frac x d_block), dropout = the block's, last layer zero-initialised; "
                           "on each member's top adapt_topk cases by attention weight (delta = 0 on the rest), in "
                           "training and at inference; regression y_i + delta (standardised target), classification "
                           "softmax(adapt_scale onehot(y_i) + delta); trained in the encoder's AdamW group",
                pairing="be configuration j plus the fixed adaptation settings (configuration ids differ only by "
                        "them; the family differs in the unit path)")


def stage1_plan_r2() -> dict:
    """stage1/plan_r2.json: the round-2 arms, their rules and the parity mapping (stage1/plan.json stays round 1)."""
    return dict(study=sg.STUDY, status=sg.STATUS, declaration=DECLARATION_R2,
                arms={a: dict(ARMS[a]) for a in ROUND2_ARMS}, epochs=EPOCHS, patience=PATIENCE,
                dev_seeds=list(sg.DEV_SEEDS), arm_tasks={a: list(arm_tasks(a)) for a in ROUND2_ARMS},
                equal_count=N_EQUAL, finalists=FINALISTS, be_members=list(BE_MEMBERS), thresholds=THRESHOLDS_R2,
                mnca_grid_source=MNCA_GRID_SOURCE,
                parity_rule="wide2_par vs mnca_s1_w only (same grid point, same protocol); wide2_par vs mnca_s1 is a "
                            "reference row (it includes the selection leak of the recorded winner)",
                mnca_winner="the single modernnca_q evaluation candidate of native_baselines_20261208 (its trial "
                            "parameters only; t1_sota_gap.mnca_winner)",
                references=dict(mnca_q="leaky reference (grid chosen on the scoring rows, early-stopped on A + B)",
                                mnca_s1_w="mnca_s1's unit of the recorded winner's grid point (one option)",
                                tabpfn8_B="S0-7 TabPFN v2 (8 estimators) on each seed's half B, no selection"),
                early_stop_rows=f"validation half {EARLY_STOP_ROWS} of the unit's own seed",
                selection="cross-seed: chosen on the other development seed's half B, scored on this seed's half B")


def stage1_plan() -> dict:
    return dict(study=sg.STUDY, status=sg.STATUS, declaration=PROTOCOL_STAGE1["declaration"],
                arms={a: {k: v for k, v in ARMS[a].items()} for a in ROUND1_ARMS}, epochs=EPOCHS, patience=PATIENCE,
                dev_seeds=list(sg.DEV_SEEDS), tasks_first=list(sg.FOCUS_GUARD),
                arm_tasks={a: list(arm_tasks(a)) for a in ROUND1_ARMS}, equal_count=N_EQUAL, hyg_n=HYG_N,
                fact_per_cell=FACT_PER_CELL, fact_factors={k: list(v) for k, v in FACT_FACTORS.items()},
                finalists=FINALISTS, thresholds=THRESHOLDS, acd_watch=list(ACD_WATCH),
                early_stop_rows=f"validation half {EARLY_STOP_ROWS} of the unit's own seed",
                selection=dict(rule="cross_seed",
                               select=f"the other development seed's validation half {SELECT_ROWS}",
                               score=f"this seed's validation half {SCORE_ROWS}",
                               rf_options="finalists of the other development seed x the 4 adapter options",
                               diverged="error and loss inf on every row set (worst option)",
                               tie_order="error, loss, declared configuration order"),
                timing=dict(task=TIMING_TASK, seed=TIMING_SEED, configs=TIMING_CONFIGS, epochs=TIMING_EPOCHS))


ALL_ROUNDS = (1, 2, 3, 6)


def config_files(rounds=(1, 2, 3)) -> dict:
    """{path: text} of the Stage 1 configuration files of ``rounds`` (rounds 1-3 by default: that file set is pinned
    by the earlier tests; ``write_or_check`` covers every round). plan.json and plan_r2.json are always included."""
    d = tsg().PACK / STAGE1_DIR
    out = {d / "plan.json": json.dumps(stage1_plan(), indent=1, default=float) + "\n",
           d / "plan_r2.json": json.dumps(stage1_plan_r2(), indent=1, default=float) + "\n"}
    for arm in SCREEN_ARMS:
        if ARMS[arm].get("round", 1) in rounds:
            out[d / f"{arm}.json"] = json.dumps(arm_document(arm), indent=1, default=float) + "\n"
    if 3 in rounds:
        out[d / "be_pfn.json"] = json.dumps(pfn_document(), indent=1, default=float) + "\n"
    return out


def write_or_check(check: bool, arms=None) -> int:
    files = config_files(rounds=ALL_ROUNDS)
    if arms:
        keep = {f"{a}.json" for a in arms} | {"plan.json", "plan_r2.json"}
        files = {p: t for p, t in files.items() if p.name in keep}
    bad = []
    for path, text in files.items():
        if check:
            if not path.is_file() or path.read_text() != text:
                bad.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            print(f"wrote {path}", file=sys.stderr)
    for p in bad:
        print(f"{p} differs from the generated configurations", file=sys.stderr)
    return 1 if bad else 0


@functools.cache
def declared(arm: str) -> tuple:
    """The arm's configuration list as written in its file when present (else generated): ((cid, params), ...)."""
    path = tsg().PACK / STAGE1_DIR / f"{arm}.json"
    entries = json.loads(path.read_text())["configs"] if path.is_file() else records.jsonable(arm_entries(arm))
    return tuple((e["cid"], e["params"]) for e in entries)


def entry_cells(arm: str) -> dict:
    """{cid: factorial cell or None} of the arm's declared configurations."""
    cells = {e["cid"]: e.get("cell") for e in records.jsonable(arm_entries(arm))}
    return {cid: cells.get(cid) for cid, _ in declared(arm)}


# ============================================================================ units


def screen_key(study, arm, stem, cid, seed):
    a = ARMS[arm]
    return records.key(study, stem, a["family"], a["stage"], cid, f"s{int(seed)}")


def screen_config(arm, stem, cid, params, seed, data) -> dict:
    a = ARMS[arm]
    return dict(kind="t1_sota_stage1_screen", protocol=PROTOCOL_STAGE1, family=a["family"], stage=a["stage"],
                task=stem, candidate_id=cid, parameters=records.jsonable(params), seed=int(seed), epochs=EPOCHS,
                patience=PATIENCE, early_stop_rows=EARLY_STOP_ROWS, data=tsg().task_info(stem)["data"],
                split_sha256=tsg().split_sha(data))


def fit_family(family, params, d, seed, epochs, patience, device="cpu", log_step=None):
    """(model, info) through the family's registered fit with the grid's arguments; per-epoch numbers go to
    ``log_step`` (during training for nnknn_wide / nnknn_ac_hyg / nnknn_acd, from the history for nnknn_ac)."""
    from tools import t1_grid_search as gs
    torch.manual_seed(seed)
    np.random.seed(seed)
    if family == "nnknn_wide":
        from model.t1 import nnknn_wide as nw
        return nw.fit(params, d, seed, epochs, patience, device=device, log_step=log_step)
    if family in W2_FAMILIES:
        from model.t1 import nnknn_wide2 as w2
        return w2.fit(params, d, seed, epochs, patience, family=family, device=device, log_step=log_step)
    if family == "modernnca_q":
        from model.t1 import native_baselines as nb
        model, info = nb.fit("modernnca_q", params, d, seed, epochs, patience, gs.numeric_metrics)
        if log_step is not None:
            for rec in info.get("history", []):
                log_step(rec["epoch"], {k: v for k, v in rec.items() if k != "epoch"})
        return model, info
    if family in ("nnknn_ac_hyg", "nnknn_acd"):
        from model.t1 import allcase_hyg as hyg
        return hyg.fit(family, params, d, seed, epochs, patience, gs.nnknn_core_settings, log_step=log_step)
    model, info = gs.fit_candidate(family, params, d, seed, epochs, patience)
    if log_step is not None:
        for rec in info.get("history", []):
            log_step(rec["epoch"], {k: v for k, v in rec.items() if k != "epoch"})
    return model, info


def numeric_values(rec: dict) -> dict:
    return {k: v for k, v in records.numeric(rec).items()}


_D_NUM: dict = {}


def numeric_columns(data, seed) -> int:
    """``t1_grid_search.numeric_column_count`` (reads the raw frame's column types once per split)."""
    key = (data.name, data.task_type, int(seed), tuple(data.X_train.shape))
    if key not in _D_NUM:
        from tools import t1_grid_search as gs
        _D_NUM[key] = gs.numeric_column_count(data, int(seed))
    return _D_NUM[key]


def grid_data(arm, data, seed, params) -> dict:
    """The fit's train/validation dict: validation = half ``EARLY_STOP_ROWS`` of the seed's validation rows (early
    stopping and the best-state restore only)."""
    d = tsg().grid_dict(data)
    rows = torch.as_tensor(tsg().row_sets(data, seed)[EARLY_STOP_ROWS])
    d["X_val"], d["y_val"] = data.X_val[rows], data.y_val[rows]
    family = ARMS[arm]["family"]
    if (family == "nnknn_wide" and params.get("plr")) or family in W2_FAMILIES + ("modernnca_q",):
        d["numeric_columns"] = numeric_columns(data, seed)
    return d


def is_mnca_divergence(exc: Exception) -> bool:
    """ModernNCA's own non-finite stops (``modernnca_baseline._fit``), recorded like a diverged configuration."""
    text = str(exc)
    return "Nonfinite ModernNCA loss" in text or "ModernNCA produced no finite validation loss" in text


def screen_prediction(model, family, X, task) -> np.ndarray:
    if family in W2_FAMILIES:
        from model.t1 import nnknn_wide2 as w2
        return w2.predict(model, X)
    if family == "modernnca_q":
        from model.t1 import native_baselines as nb
        return nb.predict(model, X)
    from tools import t1_grid_search as gs
    return gs.prediction(model, family, X, task)


def diverged_scores(rows: dict) -> dict:
    """Scores of a diverged fit: error and loss inf on every row set (the worst option)."""
    return {name: dict(err=math.inf, wrong=None, loss=math.inf, n=int(len(r)) if r is not None else None)
            for name, r in rows.items()}


def finite_scores(scores: dict) -> dict:
    """A non-finite error or loss becomes inf, so the selection order stays defined."""
    out = {}
    for name, sc in scores.items():
        bad = not all(isinstance(sc.get(k), (int, float)) and math.isfinite(sc[k]) for k in ("err", "loss"))
        out[name] = dict(sc, err=math.inf, loss=math.inf) if bad else sc
    return out


def run_screen_unit(study, arm, stem, cid, params, seed, device="cpu", root=None, data=None):
    """One (configuration, seed) of a screen arm: fit on the training rows, validation half A for early stopping and
    the best-state restore, the prediction on all validation rows scored on the rows all / A / B; the test rows are
    never touched. A diverged fit is recorded with inf scores. A complete unit with the same config is read back."""
    family = ARMS[arm]["family"]
    data = data if data is not None else tsg().load_data(stem, seed)
    config = screen_config(arm, stem, cid, params, seed, data)

    def compute(run):
        from model.t1.nnknn_wide import NonFiniteLoss
        d = grid_data(arm, data, seed, params)
        rows = tsg().row_sets(data, seed)
        started = time.perf_counter()
        diverged, model, info = None, None, {}
        try:
            model, info = fit_family(family, params, d, int(seed), EPOCHS, PATIENCE, device,
                                     log_step=lambda ep, v: run.log_step(ep, numeric_values(v)))
        except NonFiniteLoss as exc:
            diverged = str(exc)
        except ValueError as exc:
            if not (family == "modernnca_q" and is_mnca_divergence(exc)):
                raise
            diverged = str(exc)
        fit_s = time.perf_counter() - started
        if model is not None:
            pred = np.asarray(screen_prediction(model, family, data.X_val, data.task_type), dtype=np.float64)
            if not np.isfinite(pred).all():
                diverged = "non-finite validation prediction"
            run.log_array("validation_prediction", pred)
            if family == "modernnca_q":   # the quantile transform and the network together (as S0-2)
                run.save_state("model", records.pack(model))
            else:
                if hasattr(model, "cpu"):
                    model = model.cpu()
                run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
        if diverged:
            rows = {k: (np.arange(len(data.y_val)) if v is None else v) for k, v in rows.items()}
            scores = diverged_scores(rows)
        else:
            scores = finite_scores(tsg().scores_of(pred, data.y_val, data.task_type, rows))
        run.log_array("validation_target", data.y_val.numpy())
        row = dict(arm=arm, family=family, task=stem, seed=int(seed), candidate_id=cid, n_train=int(len(data.y_train)),
                   n_val=int(len(data.y_val)), best_epoch=info.get("best_epoch"), epochs_run=info.get("epochs_run"),
                   fit_seconds=fit_s, device=str(info.get("device", "cpu")), val_error=scores["all"]["err"],
                   val_loss=scores["all"]["loss"], early_stop_rows=EARLY_STOP_ROWS, diverged=diverged)
        run.log_record("row", records.jsonable(row))
        run.log_record("scores", records.jsonable(scores))
        run.log_final(records.numeric(dict(val_error=row["val_error"], val_loss=row["val_loss"], fit_seconds=fit_s,
                                           best_epoch=row["best_epoch"], epochs_run=row["epochs_run"])))
    return tsg().ensure(screen_key(study, arm, stem, cid, seed), config, compute, root)


def screen_model(arm, unit):
    family = ARMS[arm]["family"]
    state = unit.load_state("model")
    if family == "nnknn_wide":
        from model.t1 import nnknn_wide as nw
        return nw.from_state(state)
    if family in W2_FAMILIES:
        from model.t1 import nnknn_wide2 as w2
        return w2.from_state(state)
    if family == "modernnca_q":
        return records.unpack(state)
    if family in ("nnknn_ac_hyg", "nnknn_acd"):
        from model.t1 import allcase_hyg as hyg
        return hyg.from_state(state)
    from tools import t1_grid_search as gs
    if family in gs.AUDIT_VOTE:   # the vote / uniform mixture: acf.from_state would rebuild a plain mixed model
        from model.t1 import audit_vote
        return audit_vote.from_state(state)
    from model.t1 import allcase_fix as acf
    return acf.from_state(state)


def retriever(arm, unit):
    """``allcase_pair_adapter.build_context``'s model interface of a screen unit's model (CPU)."""
    if ARMS[arm]["family"] == "modernnca_q":
        raise ValueError("no pair-RF arm reads mnca_s1 (S0-2 covers pair RF on ModernNCA-q)")
    model = screen_model(arm, unit)
    if ARMS[arm]["family"] in GPU_FAMILIES:
        return model
    from model.t1 import insert_clean as ic
    return ic.Retriever(model)


def screen_scores(study, arm, stem, seeds=sg.DEV_SEEDS, root=None, cids=None) -> tuple[dict, list]:
    """({seed: {cid: scores}}, missing) of the arm's declared configurations (or ``cids``)."""
    got, missing = {}, []
    for cid, _ in declared(arm):
        if cids is not None and cid not in cids:
            continue
        for s in seeds:
            u = tsg().try_unit(screen_key(study, arm, stem, cid, s), root)
            if u is None:
                missing.append(dict(arm=arm, task=stem, unit=cid, seed=int(s)))
                continue
            got.setdefault(int(s), {})[cid] = records.unordered(u.record("scores"))
    return got, missing


def finalists_by_seed(study, arm, stem, root=None) -> dict:
    """{seed: that seed's ``FINALISTS`` best configurations} (validation error, loss, declared order, on half
    ``SELECT_ROWS``; a diverged configuration is never a finalist). SystemExit when a screen unit is missing."""
    order = [c for c, _ in declared(arm)][:N_EQUAL]
    sc, missing = screen_scores(study, arm, stem, root=root, cids=set(order))
    if missing:
        raise SystemExit(f"{arm} {stem}: {len(missing)} screen units missing (first {missing[0]}); run the screen first")
    out = {}
    for s in sg.DEV_SEEDS:
        ok = [i for i in range(len(order)) if math.isfinite(sc[s][order[i]][SELECT_ROWS]["err"])]
        ranked = sorted(ok, key=lambda i: sg.selection_key(sc[s][order[i]][SELECT_ROWS], i))
        out[int(s)] = [order[i] for i in ranked[:FINALISTS]]
    return out


def finalists(study, arm, stem, root=None) -> list[str]:
    """The union of the development seeds' finalists (seed 20's first): the pair forests run on all of them on both
    seeds. SystemExit when a screen unit is missing."""
    out = []
    for cids in finalists_by_seed(study, arm, stem, root).values():
        out += [c for c in cids if c not in out]
    return out


def other_seed(seed: int) -> int:
    a, b = sg.DEV_SEEDS
    return b if int(seed) == a else a


def rf_probe(arm: str) -> str:
    return f"s1rf_{ARMS[arm]['of']}"


def run_rf(study, arm, stem, seed, root=None, only=None):
    """The pair random forest on the finalists of the arm's screen (``only``: the finalist with that index; an index
    past the list does nothing). Context K = 10 (``build_context`` directly), Heuzi's two forests, the option scores."""
    from model.t1.alternative_adaptation import retrieved_pairs
    m = tsg()
    src = ARMS[arm]["of"]
    probe = rf_probe(arm)
    fin = finalists(study, src, stem, root)
    picks = list(enumerate(fin)) if only is None else [(only, fin[only])] if only < len(fin) else []
    data = m.load_data(stem, seed)
    for _, cid in picks:
        unit = m.require(screen_key(study, src, stem, cid, seed), root, "screen unit")
        get = functools.cache(lambda u=unit: retriever(src, u))
        cu = m.ctx_unit(study, probe, stem, seed, f"{cid}_ctx", get, data, m.K_RF, dict(core=m.identity(unit)), root)
        ctx = m.load_context(cu)
        if ctx is None:
            continue
        pairs = functools.cache(lambda c=ctx: retrieved_pairs(c))
        fus = {f: m.forest_unit(study, probe, stem, seed, f"{cid}_rf_{f}", f, ctx, pairs, m.identity(cu), root)
               for f in m.FORESTS}
        m.preds_unit(study, probe, stem, seed, cu, ctx, fus, data, root, name=f"{cid}_preds")


def rf_scores(study, arm, stem, root=None) -> tuple[dict, list]:
    """({seed: {"cid|option": scores}}, missing) of the rf arm (4 adapter options per finalist)."""
    m = tsg()
    src = ARMS[arm]["of"]
    try:
        fin = finalists(study, src, stem, root)
    except SystemExit as exc:
        return {}, [dict(arm=arm, task=stem, unit=str(exc), seed=None)]
    got, missing = {}, []
    for cid in fin:
        for s in sg.DEV_SEEDS:
            cu = m.try_unit(m.ukey(study, rf_probe(arm), stem, f"{cid}_ctx", s), root)
            if cu is not None and not records.record(cu, "context")["available"]:
                continue
            u = m.try_unit(m.ukey(study, rf_probe(arm), stem, f"{cid}_preds", s), root)
            if u is None:
                missing.append(dict(arm=arm, task=stem, unit=f"{cid}_preds", seed=int(s)))
                continue
            sc = records.unordered(u.record("scores"))
            for opt in m.RF_OPTIONS:
                got.setdefault(int(s), {})[f"{cid}|{opt}"] = sc[opt]
    return got, missing


def context_available(study, arm, stem, cid, root=None) -> bool:
    """False when the finalist's adapter context is recorded unavailable on either development seed (a missing
    context counts as available: its options then stay missing and the task incomplete)."""
    m = tsg()
    for s in sg.DEV_SEEDS:
        cu = m.try_unit(m.ukey(study, rf_probe(arm), stem, f"{cid}_ctx", s), root)
        if cu is not None and not records.record(cu, "context")["available"]:
            return False
    return True


def rf_options(study, arm, stem, root=None) -> dict:
    """{scoring seed s: options} with options = (finalists of the OTHER seed whose context is available on both
    seeds) x the 4 adapter options, so no scoring seed's own rows filtered its option set; {} when the screen is
    incomplete."""
    try:
        fin = finalists_by_seed(study, ARMS[arm]["of"], stem, root)
    except SystemExit:
        return {}
    return {s: [f"{c}|{o}" for c in fin[other_seed(s)] if context_available(study, arm, stem, c, root)
                for o in tsg().RF_OPTIONS] for s in sg.DEV_SEEDS}


# ============================================================================ round 3: TabPFN v2 on the be retrieval
# DECLARATION section 13. The be configuration chosen cross-seed (the pick-1 of arm be) is loaded from its recorded
# screen unit (never retrained); for each scoring row its top-k cases by the be core's mean attention over the
# members are the context of one TabPFN v2 fit per query, exactly as S0-6 (t1_sota_gap.run_s0_6). Rows: half B of
# the seed, at most PFNRET_CAP (500) of them (sg.query_subsample on the half-B rows). k is chosen on the other seed.

DECLARATION_R3 = "configs/t1/sota_gap_20261213/DECLARATION.md#13"
PROTOCOL_R3 = dict(version=1, declaration=DECLARATION_R3, status="exploratory_our_choice_not_a_PI_decision")
PFN_PROBE = "s1pfn_be"
THRESHOLDS_R3 = dict(route=(0.98, 1.02), mix=0.98)
PFN_TIMING_ROWS = 20          # timing --arm be_pfn: the first 20 rows of the task's be_pfn rows, seed 20
PFN_QUERY_SECONDS = 0.3       # one TabPFN fit + predict per query and k (the S0-6 job estimate's guess)
ROW_SUFFIX = "@R"             # a reference arm scored on the be_pfn rows only


def pfn_rows(data, seed) -> np.ndarray:
    """The be_pfn scoring rows of a seed: its validation half B, capped at ``PFNRET_CAP`` rows by
    ``sg.query_subsample`` (seeded by the split seed; all of half B when it has at most that many rows). Sorted
    validation-row indices."""
    _, b = tsg().halves(data, seed)
    return np.asarray(b)[sg.query_subsample(len(b), int(seed), tsg().PFNRET_CAP)]


def be_picks(study, stem, root=None) -> dict:
    """{scoring seed s: the be configuration chosen for s} (the pick-1 of arm be: chosen on the other seed's half B
    among the first ``N_EQUAL`` declared configurations). SystemExit when a be screen unit is missing: be_pfn never
    trains a be unit."""
    order = [c for c, _ in declared("be")][:N_EQUAL]
    sc, missing = screen_scores(study, "be", stem, root=root, cids=set(order))
    if missing:
        raise SystemExit(f"be_pfn {stem}: {len(missing)} be screen units missing (first {missing[0]}); run --arm be "
                         "first (be_pfn loads the recorded be weights and never trains them)")
    ch = chosen(sc, order)
    return {s: ch[s]["option"] for s in sg.DEV_SEEDS}


def pfn_needed(picks: dict) -> dict:
    """{seed: configurations whose be_pfn unit is needed on that seed}: on seed s the pick for scoring seed s (to
    score) and the pick for the other scoring seed (to choose its k on seed s's rows)."""
    return {s: list(dict.fromkeys([picks[s], picks[other_seed(s)]])) for s in sg.DEV_SEEDS}


def pfn_key(study, stem, cid, seed):
    return tsg().ukey(study, PFN_PROBE, stem, f"{cid}_pfn", seed)


@torch.no_grad()
def be_topk(model, X: torch.Tensor, k: int) -> tuple[np.ndarray, np.ndarray]:
    """(top-k mean-attention weights [B, k], their case indices [B, k]) of an ``nnknn_be`` (or ``nnknn_wide2``) model
    for the rows ``X``: ``retrieve(X)["weights"]`` is the mean over the members of their attention over every stored
    case (the training rows in order); chunks of ``model.eval_rows()``."""
    was = model.training
    model.eval()
    step = model.eval_rows()
    kk = min(int(k), model.case_count())
    wk, ik = [], []
    for s in range(0, X.shape[0], step):
        w = model.retrieve(X[s:s + step])["weights"]
        v, i = w.topk(kk, dim=1)
        wk.append(v.double().cpu())
        ik.append(i.cpu())
    model.train(was)
    return torch.cat(wk).numpy(), torch.cat(ik).numpy()


def pfn_config(stem, cid, seed, be_u, data, n_rows=None) -> dict:
    m = tsg()
    return dict(kind="t1_sota_stage1_pfn", protocol=PROTOCOL_R3, arm="be_pfn", source_arm="be", task=stem,
                seed=int(seed), candidate_id=cid, be=m.identity(be_u), ks=list(m.PFNRET_KS), query_cap=m.PFNRET_CAP,
                query_salt=sg.QUERY_SALT, rows=f"validation half {SCORE_ROWS}, at most {m.PFNRET_CAP} rows",
                n_rows=None if n_rows is None else int(n_rows), n_estimators=m.PFN_ESTIMATORS,
                retrieval="be mean attention over members, top k of the training rows",
                fit="one TabPFN v2 fit per query on its top-k cases (S0-6)", split_sha256=m.split_sha(data))


def run_pfn_unit(study, stem, cid, seed, device="cuda", root=None, data=None, n_rows=None, key=None):
    """One (be configuration, seed) of be_pfn: the recorded be unit's model, the top-max(k) retrieval of the be_pfn
    rows, one TabPFN v2 fit per query and k (a constant context gives its constant, as S0-6), per-row predictions of
    every k and their scores. A be unit recorded as diverged gives inf scores for every k (as the pick-1 cell).
    ``n_rows`` / ``key``: the timing run (the first rows only, its own unit)."""
    from model.t1 import native_baselines as nb
    from model.t1 import nnknn_wide2 as w2
    m = tsg()
    data = data if data is not None else m.load_data(stem, seed)
    be_u = m.require(screen_key(study, "be", stem, cid, seed), root,
                     "be screen unit (run --arm be first; be_pfn loads its weights and never trains it)")
    if be_u.config.get("split_sha256") not in (None, m.split_sha(data)):
        raise ValueError(f"{stem} s{seed} {cid}: the be unit was fitted on another split")
    rows = pfn_rows(data, seed)
    if n_rows is not None:
        rows = rows[:int(n_rows)]
    task = data.task_type
    ks = tuple(m.PFNRET_KS)
    config = pfn_config(stem, cid, seed, be_u, data, n_rows)

    def compute(run):
        resumed = run.load_resume()
        done = m.numpy_state(dict(resumed.state["done"])) if resumed is not None else {}
        y = data.y_val.numpy()
        be_row = records.unordered(be_u.record("row"))
        diverged = be_row.get("diverged") or "model" not in be_u.states()
        dev = sg.resolve_device(device)
        info, peak = {}, None
        if diverged:
            sc = {f"k{k}": dict(err=math.inf, wrong=None, loss=math.inf, n=int(len(rows))) for k in ks}
            done = {}
        else:
            model = w2.from_state(be_u.load_state("model"), device=dev)
            if model.case_count() != len(data.y_train) or not torch.allclose(
                    model.cases.detach().cpu(), data.X_train.float()):
                raise ValueError(f"{stem} s{seed} {cid}: the be case base is not this split's training rows")
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            _, order = be_topk(model, data.X_val[torch.as_tensor(rows)], max(ks))
            del model
            kmax = order.shape[1]
            view = nb.raw_view(data, seed)
            Xtr, Xva, _, cat_idx, _ = sg.raw_matrices(view)
            ytr = data.y_train.numpy()
            classes = data.num_classes if task == "classification" else None
            est, info = sg.tabpfn_estimator(task, m.PFN_ESTIMATORS, seed, dev, cat_idx)
            for step, k in enumerate(ks):
                if str(k) in done:
                    continue
                kk = min(k, kmax)
                out = []
                t0 = time.perf_counter()
                for qi, q in enumerate(rows):
                    idx = order[qi, :kk]
                    const = sg.constant_context(ytr[idx], task, classes)
                    if const is not None:
                        out.append(const.reshape(1, -1))
                        continue
                    est.fit(Xtr[idx], ytr[idx])
                    out.append(sg.tabpfn_predict(est, Xva[q:q + 1], task, classes))
                done[str(k)] = dict(pred=np.concatenate(out), seconds=time.perf_counter() - t0, k_used=kk)
                run.save_resume(dict(done=records.storable(done)), step=step)
            if dev == "cuda":
                peak = torch.cuda.max_memory_allocated() / 1e9
            sc = finite_scores({f"k{k}": sg.score_rows(done[str(k)]["pred"], y[rows], task) for k in ks})
        run.save_state("predictions", records.storable(dict(
            rows=np.asarray(rows, dtype=np.int64), y=y[rows], diverged=bool(diverged),
            **{f"k{k}": done[str(k)]["pred"] for k in ks if str(k) in done})))
        row = dict(arm="be_pfn", task=stem, seed=int(seed), candidate_id=cid, n_rows=int(len(rows)),
                   n_val=int(len(y)), n_half_b=int(len(m.halves(data, seed)[1])), n_train=int(len(data.y_train)),
                   device=dev, diverged=bool(diverged), peak_gpu_gb=peak,
                   **{f"seconds_k{k}": done[str(k)]["seconds"] for k in ks if str(k) in done},
                   **{f"k_used_{k}": done[str(k)]["k_used"] for k in ks if str(k) in done},
                   **{k: v for k, v in info.items() if k != "device"})
        if not diverged and len(rows):
            row["seconds_per_query"] = sum(done[str(k)]["seconds"] for k in ks) / (len(ks) * len(rows))
        run.log_record("scores", records.jsonable(sc))
        run.log_record("row", records.jsonable(row))
        run.log_final(records.numeric({f"err_k{k}": sc[f"k{k}"]["err"] for k in ks}))
    return m.ensure(key or pfn_key(study, stem, cid, seed), config, compute, root)


def run_pfn_arm(a, tasks, seeds) -> int:
    """``run --arm be_pfn``: every be pick needed on the given seeds (pfn_needed); all be picks are read before any
    unit, so a missing be screen stops the run at start. One TabPFN process, a failing unit is reported and skipped."""
    m = tsg()
    if a.configs or a.finalist is not None:
        raise SystemExit("be_pfn runs the be picks of each task: no --configs / --finalist")
    device = sg.resolve_device(a.device)   # cuda without a visible GPU stops here, before any unit
    need = {}
    errors = []
    for stem in tasks:
        try:
            need[stem] = pfn_needed(be_picks(a.study, stem, a.root))
        except SystemExit as exc:
            errors.append(str(exc))
    if errors:
        raise SystemExit("\n".join(errors))
    records.check_unit_paths(a.study, [(PFN_PROBE, t, f"{c}_pfn", f"s{s}") for t in tasks for s in seeds
                                       for c in need[t][s]], a.root)
    failed = []
    for stem in tasks:
        for s in seeds:
            data = m.load_data(stem, s)
            for cid in need[stem][s]:
                try:
                    run_pfn_unit(a.study, stem, cid, s, device, a.root, data)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    failed.append(f"{stem} s{s} {cid}: {type(exc).__name__}: {exc}")
                    if device == "cuda":
                        torch.cuda.empty_cache()
    for f in failed:
        print(f"[failed] {f}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def pfn_timing_key(study, cid, device, n_rows=PFN_TIMING_ROWS):
    return records.key(study, "s1timing", TIMING_TASK, "be_pfn", f"{cid}_{device}_q{int(n_rows)}",
                       f"s{TIMING_SEED}")


def run_pfn_timing(study, device="cuda", root=None, n_rows=PFN_TIMING_ROWS) -> list[dict]:
    """``timing --arm be_pfn``: the be pick for seed 20 of the timing task on its first ``n_rows`` be_pfn rows, all
    three k (a unit of its own under s1timing). Needs the task's be screen on both development seeds."""
    dev = sg.resolve_device(device)
    cid = be_picks(study, TIMING_TASK, root)[TIMING_SEED]
    u = run_pfn_unit(study, TIMING_TASK, cid, TIMING_SEED, dev, root, n_rows=n_rows,
                     key=pfn_timing_key(study, cid, dev, n_rows))
    return [records.unordered(u.record("row"))]


def pfn_job_seconds(stem) -> float:
    """One task, both seeds, at most two be picks per seed: rows x 3 k x ``PFN_QUERY_SECONDS`` (a guess)."""
    nb_rows = min(tsg().PFNRET_CAP, tsg()._nval(stem) - tsg()._nval(stem) // 2)
    return len(sg.DEV_SEEDS) * 2 * (30.0 + nb_rows * len(tsg().PFNRET_KS) * PFN_QUERY_SECONDS)


def pfn_unit_view(study, stem, cid, seed, root=None) -> dict | None:
    """The recorded be_pfn unit: rows, targets on them, {k: prediction or None}, scores; None when missing."""
    m = tsg()
    u = m.try_unit(pfn_key(study, stem, cid, seed), root)
    if u is None:
        return None
    st = m.numpy_state(u.load_state("predictions"))
    sc = records.unordered(u.record("scores"))
    ks = tuple(m.PFNRET_KS)
    return dict(rows=np.asarray(st["rows"], dtype=np.int64), y=np.asarray(st["y"]), scores=sc,
                preds={k: (None if st.get("diverged") or f"k{k}" not in st else np.asarray(st[f"k{k}"],
                                                                                          dtype=np.float64))
                       for k in ks}, n_val=int(records.unordered(u.record("row"))["n_val"]))


def choose_k(scores: dict) -> int:
    """The k with the lowest (error, loss, declared order) on ONE seed's be_pfn rows."""
    ks = tuple(tsg().PFNRET_KS)
    return ks[min(range(len(ks)), key=lambda i: sg.selection_key(scores[f"k{ks[i]}"], i))]


def unit_prediction(study, arm, stem, cid, seed, root=None) -> tuple[np.ndarray, np.ndarray | None] | None:
    """(validation targets, validation prediction or None when diverged) of a screen unit; None when missing."""
    got = screen_predictions(study, arm, stem, [cid], root)
    if got is None:
        return None
    y, p = got[int(seed)]
    return y, p[cid]


def restricted(pred, y, rows, task) -> dict:
    """Scores of a full-validation prediction on ``rows``; inf when the prediction is missing or not finite."""
    if pred is None or not np.isfinite(np.asarray(pred, dtype=np.float64)[rows]).all():
        return dict(err=math.inf, wrong=None, loss=math.inf, n=int(len(rows)))
    return sg.score_rows(pred, y, task, rows)


def pfn_cells(study, stem, root=None, with_mnca=True) -> tuple[dict, list, list, dict]:
    """Round-3 cells of one task, every one on the same rows R_s (the be_pfn rows of scoring seed s): be_pfn (k
    chosen on the other seed's be_pfn rows with the same be configuration), be_pfn_mix (mean of the be pick-1 and
    be_pfn predictions), and the references be@R, tabpfn8_B@R, mnca_s1@R, mnca_q@R (their recorded full-validation
    predictions read on R_s). Returns (cells {arm: {seed: score}}, choice rows, missing, info)."""
    m = tsg()
    task = sg.task_type_of(stem)
    try:
        picks = be_picks(study, stem, root)
    except SystemExit as exc:
        return {}, [], [dict(arm="be_pfn", task=stem, unit=str(exc), seed=None)], {}
    views, missing = {}, []
    for s, cids in pfn_needed(picks).items():
        for cid in cids:
            v = pfn_unit_view(study, stem, cid, s, root)
            if v is None:
                missing.append(dict(arm="be_pfn", task=stem, unit=f"{cid}_pfn", seed=int(s)))
            views[(cid, s)] = v
    if missing:
        return {}, [], missing, {}
    cells, choices, info = {}, [], dict(rows={}, n_half_b={})
    mnca_pick = None
    if with_mnca and stem not in MNCA_SKIP:
        order = [c for c, _ in declared("mnca_s1")][:N_EQUAL]
        sc, miss = screen_scores(study, "mnca_s1", stem, root=root, cids=set(order))
        mnca_pick = chosen(sc, order) if not miss else None
    for s in sg.DEV_SEEDS:
        o = other_seed(s)
        cid = picks[s]
        v, vo = views[(cid, s)], views[(cid, o)]
        k = choose_k(vo["scores"])            # the other seed's rows only
        rows, y = v["rows"], v["y"]
        info["rows"][s] = len(rows)
        info["n_half_b"][s] = v["n_val"] - v["n_val"] // 2
        be = unit_prediction(study, "be", stem, cid, s, root)
        if be is None:
            missing.append(dict(arm="be", task=stem, unit=cid, seed=int(s)))
            continue
        y_full, p_be = be
        if not np.array_equal(np.asarray(y_full)[rows].reshape(len(rows), -1), np.asarray(y).reshape(len(rows), -1)):
            raise ValueError(f"{stem} s{s}: be_pfn targets differ from the be unit's on the same rows")
        pf = v["preds"][k]
        cells.setdefault("be_pfn", {})[s] = dict(v["scores"][f"k{k}"])
        choices.append(dict(arm="be_pfn", task=stem, scoring_seed=s, selected_on=o, option=f"{cid}|k{k}",
                            err=v["scores"][f"k{k}"]["err"], loss=v["scores"][f"k{k}"]["loss"], n=len(rows),
                            n_options=len(m.PFNRET_KS), rows=f"be_pfn rows R (half {SCORE_ROWS}, at most "
                                                              f"{m.PFNRET_CAP})"))
        be_r = None if p_be is None else np.asarray(p_be, dtype=np.float64)[rows]
        if be_r is None or pf is None or not np.isfinite(be_r).all() or not np.isfinite(pf).all():
            mix = dict(err=math.inf, wrong=None, loss=math.inf, n=int(len(rows)))
        else:
            mix = sg.score_rows(0.5 * (be_r.reshape(pf.shape) + pf), y, task)
        cells.setdefault("be_pfn_mix", {})[s] = mix
        cells.setdefault("be" + ROW_SUFFIX, {})[s] = restricted(p_be, y_full, rows, task)
        pu = m.try_unit(m.ukey(study, "s0_7", stem, "pfn8", s), root)
        if pu is not None:
            full = m.numpy_state(pu.load_state("predictions"))["val"]
            cells.setdefault("tabpfn8_B" + ROW_SUFFIX, {})[s] = restricted(full, y_full, rows, task)
        if mnca_pick is not None:
            mp = unit_prediction(study, "mnca_s1", stem, mnca_pick[s]["option"], s, root)
            if mp is not None:
                cells.setdefault("mnca_s1" + ROW_SUFFIX, {})[s] = restricted(mp[1], y_full, rows, task)
        qu = m.try_unit(m.ukey(study, "s0_2", stem, "preds", s), root) if with_mnca else None
        if qu is not None:
            qp = m.numpy_state(qu.load_state("val_predictions"))["none"]
            cells.setdefault("mnca_q" + ROW_SUFFIX, {})[s] = restricted(qp, y_full, rows, task)
    cells = {a: c for a, c in cells.items() if len(c) == len(sg.DEV_SEEDS)}
    return cells, choices, missing, info


def pfn_document() -> dict:
    """stage1/be_pfn.json: the round-3 arm, what it reads, its rows, k grid, selection and rules."""
    m = tsg()
    return dict(study=sg.STUDY, status=sg.STATUS, arm="be_pfn", round=3, declaration=DECLARATION_R3,
                plan_item=ARMS["be_pfn"]["plan"], role=ARMS["be_pfn"]["role"], source_arm="be",
                source_choice="the pick-1 of arm be (chosen on the other development seed's half B among its 32 "
                              "configurations); its recorded screen unit's weights, never retrained",
                retrieval="mean over the members of the be attention over every training row; top k per query",
                reuse="TabPFN v2, n_estimators 8, raw columns (S0-7 encoding), one fit per query on its top-k "
                      "cases; a single-class or constant context predicts that class or constant (S0-6)",
                ks=list(m.PFNRET_KS), query_cap=m.PFNRET_CAP, query_salt=sg.QUERY_SALT,
                rows=f"R_s = validation half {SCORE_ROWS} of seed s, at most {m.PFNRET_CAP} rows "
                     "(sg.query_subsample over the half-B rows, seeded by s)",
                k_choice="for scoring seed s, k is chosen on seed s' (the other seed) rows R_s' with the same be "
                         "configuration (error, loss, declared order); seed s is never read",
                mix="be_pfn_mix: equal-weight mean of the be pick-1 and be_pfn predictions on R_s (regression mean "
                    "value, classification mean class probability then argmax); no fitted weight",
                references="be@R, tabpfn8_B@R, mnca_s1@R, mnca_q@R: the recorded full-validation predictions of "
                           "be (pick-1), S0-7 TabPFN v2, mnca_s1 (pick-1) and mnca_q read on R_s",
                thresholds=dict(route=list(THRESHOLDS_R3["route"]), mix=THRESHOLDS_R3["mix"]),
                tasks=list(arm_tasks("be_pfn")), dev_seeds=list(sg.DEV_SEEDS),
                timing=dict(task=TIMING_TASK, seed=TIMING_SEED, rows=PFN_TIMING_ROWS))


def route_verdict(c: dict | None) -> str:
    """DECLARATION 13 rule (a): be_pfn vs tabpfn8_B@R GMR <= 0.98 keep, >= 1.02 drop, between undecided."""
    if c is None or c["gmr"] is None or not math.isfinite(c["gmr"]):
        return "incomplete"
    lo, hi = THRESHOLDS_R3["route"]
    return "keep route" if c["gmr"] <= lo else "drop route" if c["gmr"] >= hi else "undecided"


# ============================================================================ run, timing


def check_tasks(tasks):
    allt = set(tsg().stems())
    bad = [t for t in tasks if t not in allt]
    if bad:
        raise SystemExit(f"unknown tasks {bad}")


def parse_range(text: str | None, n: int) -> range:
    if not text:
        return range(n)
    a, b = text.split(":")
    return range(int(a or 0), min(n, int(b) if b else n))


def cmd_run(a) -> int:
    m = tsg()
    arm = a.arm
    tasks = list(dict.fromkeys(m.resolve_task(t) for t in a.tasks)) if a.tasks else list(arm_tasks(arm))
    seeds = [int(s) for s in a.seeds] if a.seeds else list(sg.DEV_SEEDS)
    bad = [s for s in seeds if s not in sg.DEV_SEEDS]
    if bad:
        raise SystemExit(f"Stage 1 arms run on the development seeds {sg.DEV_SEEDS} only (declared); got {bad}")
    check_tasks(tasks)
    records.check_study(a.study, a.root)
    torch.set_num_threads(a.threads)
    if ARMS[arm]["kind"] == "pfn":
        return run_pfn_arm(a, tasks, seeds)
    failed = []
    if ARMS[arm]["kind"] == "rf":
        for stem in tasks:
            for s in seeds:
                try:
                    run_rf(a.study, arm, stem, s, a.root, a.finalist)
                except Exception as exc:  # noqa: BLE001
                    import traceback
                    traceback.print_exc()
                    failed.append(f"{stem} s{s}: {type(exc).__name__}: {exc}")
    else:
        entries = declared(arm)
        family = ARMS[arm]["family"]
        if family == "modernnca_q" or arm == "wide2_par":
            bad = [t for t in tasks if t in MNCA_SKIP]
            if bad:
                raise SystemExit(f"{arm}: not applicable to {bad} (no numeric column: modernnca_q equals modernnca)")
        if arm == "wide2_par":
            if a.configs:
                raise SystemExit("wide2_par runs one option per task (the recorded ModernNCA-q winner): no --configs")
            src = getattr(a, "source_runs", None) or a.root
            picks = {}
            for stem in tasks:
                w = winner_index(stem, src)
                if w is None:
                    raise SystemExit(f"{stem}: the recorded modernnca_q winner of {m.MNCA_STUDY} is not readable "
                                     "(pass --source-runs)")
                picks[stem] = [w]
        else:
            picks = {stem: list(parse_range(a.configs, len(entries))) for stem in tasks}
        records.check_unit_paths(a.study, [(t, family, ARMS[arm]["stage"], entries[i][0], f"s{s}")
                                           for t in tasks for i in picks[t] for s in seeds], a.root)
        device = a.device if family in GPU_FAMILIES else "cpu"
        if family in GPU_FAMILIES:
            from model.t1 import nnknn_wide as nw
            device = str(nw.resolve_device(device))   # cuda without a visible GPU stops here, before any unit
        for stem in tasks:
            for s in seeds:
                data = m.load_data(stem, s)
                for i in picks[stem]:
                    cid, params = entries[i]
                    try:
                        run_screen_unit(a.study, arm, stem, cid, params, s, device, a.root, data)
                    except Exception as exc:  # noqa: BLE001
                        import traceback
                        traceback.print_exc()
                        failed.append(f"{stem} s{s} {cid}: {type(exc).__name__}: {exc}")
                        if device.startswith("cuda"):
                            torch.cuda.empty_cache()
    for f in failed:
        print(f"[failed] {f}", file=sys.stderr, flush=True)
    return 1 if failed else 0


def timing_entries(arm: str, n: int = TIMING_CONFIGS) -> list:
    """The configurations timed: for nnknn_wide one per width (128 / 256 / 512, the first of each in declared order;
    the factorial: its first configuration of each width 32 / 256 and the widest PLR one), else the first ``n``."""
    entries = list(declared(arm))
    if ARMS[arm]["family"] not in GPU_FAMILIES:
        return entries[:n]
    out = []
    for width in sorted({p["dim"] for _, p in entries}):
        out.append(next(e for e in entries if e[1]["dim"] == width))
    for e in entries:
        if len(out) >= n:
            break
        if e not in out:
            out.append(e)
    return out[:n]


def timing_key(study, arm, cid, device, epochs=TIMING_EPOCHS):
    return records.key(study, "s1timing", TIMING_TASK, arm, f"{cid}_{device}_e{int(epochs)}", f"s{TIMING_SEED}")


def _peak_rss_gb() -> float | None:
    """Keep the Linux timing convention. Windows reports its peak working set in bytes."""
    try:
        import resource
    except ImportError:
        if sys.platform != "win32":
            return None
        try:
            import psutil
        except ImportError:
            return None
        try:
            memory = psutil.Process().memory_info()
        except (psutil.Error, OSError):
            return None
        peak = getattr(memory, "peak_wset", None)
        return peak / 1e9 if peak is not None else None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def run_timing(study, arm, device="cpu", epochs=TIMING_EPOCHS, root=None, data=None):
    """Plan rule "timing before queueing": the arm's timing configurations on tabarena_363681 (seed 20, ``epochs``
    epochs, no early stop), seconds per epoch and peak memory (GPU: torch peak allocated; CPU: the process's peak
    resident set, an upper bound that includes the data). Recorded units; returns their rows."""
    from tools import t1_grid_search as gs
    m = tsg()
    family = ARMS[arm]["family"]
    if family not in GPU_FAMILIES:
        device = "cpu"
    else:
        from model.t1 import nnknn_wide as nw
        device = str(nw.resolve_device(device))
    data = data if data is not None else m.load_data(TIMING_TASK, TIMING_SEED)
    rows = []
    for cid, params in timing_entries(arm):
        config = dict(kind="t1_sota_stage1_timing", protocol=PROTOCOL_STAGE1, family=family, arm=arm, task=TIMING_TASK,
                      candidate_id=cid, parameters=records.jsonable(params), seed=TIMING_SEED, epochs=int(epochs),
                      device=device.split(":")[0], data=m.task_info(TIMING_TASK)["data"])

        def compute(run, cid=cid, params=params):
            d = grid_data(arm, data, TIMING_SEED, params)
            stamps = [time.perf_counter()]

            def log(ep, v):
                if device.startswith("cuda"):
                    torch.cuda.synchronize()
                stamps.append(time.perf_counter())
                run.log_step(ep, numeric_values(v))
            if device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            model, info = fit_family(family, params, d, TIMING_SEED, int(epochs), int(epochs), device, log_step=log)
            live = family in ("nnknn_wide", "nnknn_ac_hyg") + W2_FAMILIES   # these log each epoch as it ends
            per = np.diff(stamps) if live else None
            total = stamps[-1] - stamps[0]
            ep_run = int(info.get("epochs_run") or epochs)
            row = dict(arm=arm, family=family, candidate_id=cid, device=device, n_train=int(len(data.y_train)),
                       n_features=int(data.X_train.shape[1]), epochs_run=ep_run,
                       seconds_per_epoch=float(np.mean(per)) if per is not None and len(per) else total / max(ep_run, 1),
                       first_epoch_seconds=float(per[0]) if per is not None and len(per) else None,
                       peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else None,
                       peak_rss_gb=_peak_rss_gb(),
                       params=records.jsonable(params))
            if family == "modernnca_q":
                run.save_state("model", records.pack(model))
            else:
                if hasattr(model, "cpu"):
                    model = model.cpu()
                run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
            run.log_record("row", records.jsonable(row))
            run.log_final(records.numeric({k: v for k, v in row.items() if k != "params"}))
        u = m.ensure(timing_key(study, arm, cid, device.split(":")[0], epochs), config, compute, root)
        rows.append(records.unordered(u.record("row")))
    return rows


def cmd_timing(a) -> int:
    records.check_study(a.study, a.root)
    torch.set_num_threads(a.threads)
    if a.arm in PFN_ARMS:
        for r in run_pfn_timing(a.study, a.device, a.root):
            gpu = f", peak GPU {r['peak_gpu_gb']:.2f} GB" if r.get("peak_gpu_gb") is not None else ""
            print(f"be_pfn {r['candidate_id']} on {r['device']}: {r.get('seconds_per_query', float('nan')):.3f} s per "
                  f"query and k over {r['n_rows']} rows x {len(tsg().PFNRET_KS)} k{gpu}", flush=True)
        return 0
    rows = run_timing(a.study, a.arm, a.device, a.epochs, a.root)
    for r in rows:
        gpu = f", peak GPU {r['peak_gpu_gb']:.2f} GB" if r.get("peak_gpu_gb") is not None else ""
        rss = f"{r['peak_rss_gb']:.2f} GB" if r.get("peak_rss_gb") is not None else "unavailable"
        print(f"{r['arm']} {r['candidate_id']} on {r['device']}: {r['seconds_per_epoch']:.2f} s/epoch over "
              f"{r['epochs_run']} epochs{gpu}, process peak RSS {rss}", flush=True)
    return 0


# ============================================================================ jobs


def config_seconds(arm, stem) -> float:
    """Estimated seconds of one (configuration, seed) unit; an estimate, not measured. CPU arms: the task's recorded
    r760 nnknn_ac fit seconds (allcase_fix_20261206_r760, its winner) x 1.3 (the per-epoch validation error pass,
    other representations); hygiene configurations x 1.5 (lr_case up to 0.1, S up to 8, no early stop at the cap).
    nnknn_wide on the GPU: 120 epochs x (steps x 0.01 s + 0.02 s) + 30 s, a guess to be replaced by the timing run.
    Round 2 (guesses, to be replaced by the timing run): nnknn_wide2 150 epochs x (0.05 s + steps x 0.02 s) + 20 s
    with ModernNCA's max(2, ceil(N / 1024)) steps per epoch; nnknn_be the same x 3 (12 members on average);
    nnknn_bea (round 6) the nnknn_be per-epoch part x ``BEA_COST``;
    modernnca_q (mnca_s1, CPU, one thread): S0-2's per-epoch cost (``t1_native_baselines``' recorded accel hours of
    the task / 3 per epoch) x 110 epochs x 1.2."""
    n, _, fit, _, _ = tsg()._sizes(stem)
    family = ARMS[arm]["family"]
    if family == "nnknn_wide":
        return 30.0 + 120 * (math.ceil(n / 256) * 0.01 + 0.02)
    if family in W2_FAMILIES:
        steps = max(2, math.ceil(n / 1024))
        if family == "nnknn_bea":
            return 20.0 + 150 * (0.05 + 0.02 * steps) * 3.0 * BEA_COST
        return 20.0 + 150 * (0.05 + 0.02 * steps) * (3.0 if family == "nnknn_be" else 1.0)
    if family == "modernnca_q":
        from tools import t1_native_baselines as nbt
        per_epoch = nbt.MODERNNCA_ACCEL_HOURS.get(stem, 0.8) * 3600 * nbt.ACCEL_TO_R760 / nbt.EPOCHS_PER_JOB
        return 1.2 * 110 * per_epoch + 10.0
    return fit * 1.3 * (1.5 if family == "nnknn_ac_hyg" else 1.0)


def rf_seconds(arm, stem) -> float:
    """One finalist on one seed: context + two forests + options (Stage 0 sizing; wide features assumed 256-d)."""
    m = tsg()
    n, D, _, ev, _ = m._sizes(stem)
    if ARMS[arm]["of"] in ("wide", "wide2", "be"):
        Dc = 256
    else:
        Dc = D  # the ac finalists may use raw inputs or the 16-d MLP: raw is the larger
    return 1.5 * (1.1 * 5.5e-5 * 3 * Dc * 2 * 10 * 2 * n + 2 * ev + 30)


def job_lines(arm, study=sg.STUDY, tasks=None, timing=False) -> list[dict]:
    m = tsg()
    py, cwd, logs = m.R760["python"], m.R760["cwd"], m.R760["logs"]
    tasks = list(tasks) if tasks else list(arm_tasks(arm))
    if ARMS[arm]["kind"] == "pfn":
        if timing:
            argv = [py, "tools/t1_sota_gap.py", "timing", "--arm", arm, "--study", study, "--device", "cuda"]
            return [dict(name=f"s1_timing_{arm}_cuda", cwd=cwd, argv=argv, log=f"{logs}/{study}/s1_timing_{arm}_cuda.log",
                         est_seconds=int(60 + PFN_TIMING_ROWS * len(m.PFNRET_KS) * PFN_QUERY_SECONDS),
                         mem_gb=int(math.ceil(max(4.0, 2 * m._sizes(TIMING_TASK)[4]))))]
        tag = f"seq{len(tasks)}_{hashlib.sha256(' '.join(tasks).encode()).hexdigest()[:8]}"
        argv = [py, "tools/t1_sota_gap.py", "run", "--arm", arm, "--study", study, "--tasks", *tasks,
                "--seeds", *map(str, sg.DEV_SEEDS), "--device", "cuda"]
        return [dict(name=f"s1_{arm}_{tag}", cwd=cwd, argv=argv, log=f"{logs}/{study}/s1_{arm}__{tag}.log",
                     est_seconds=int(sum(pfn_job_seconds(t) for t in tasks)),
                     mem_gb=int(math.ceil(max(4.0, max(2 * m._sizes(t)[4] for t in tasks)))))]
    if timing:
        devices = ("cpu", "cuda") if ARMS[arm]["family"] in GPU_FAMILIES else ("cpu",)
        out = []
        rss = m._sizes(TIMING_TASK)[4]
        for dev in devices:
            est = TIMING_CONFIGS * (TIMING_EPOCHS * (60 if dev == "cpu" else 2) + 30)
            out.append(dict(name=f"s1_timing_{arm}_{dev}", cwd=cwd,
                            argv=[py, "tools/t1_sota_gap.py", "timing", "--arm", arm, "--study", study,
                                  "--device", dev], log=f"{logs}/{study}/s1_timing_{arm}_{dev}.log",
                            est_seconds=int(est), mem_gb=int(math.ceil(max(4.0, 2 * rss)))))
        return out
    seeds = sg.DEV_SEEDS
    if ARMS[arm]["kind"] == "rf":
        out = []
        for stem in tasks:
            rss = m._sizes(stem)[4]
            for s in seeds:
                for r in range(2 * FINALISTS):
                    out.append(dict(name=f"s1_{arm}_{stem}_s{s}_f{r}", cwd=cwd,
                                    argv=[py, "tools/t1_sota_gap.py", "run", "--arm", arm, "--study", study,
                                          "--tasks", stem, "--seeds", str(s), "--finalist", str(r)],
                                    log=f"{logs}/{study}/s1_{arm}__{stem}__s{s}__f{r}.log",
                                    est_seconds=int(rf_seconds(arm, stem)), mem_gb=int(math.ceil(max(2.0, 2 * rss)))))
        out.sort(key=lambda j: (-j["est_seconds"], j["name"]))
        return out
    n_cfg = 1 if arm == "wide2_par" else len(declared(arm))   # wide2_par: the recorded winner only
    if arm in GPU_ARMS:
        est = sum(config_seconds(arm, t) for t in tasks) * len(seeds) * n_cfg
        mem = max(m._sizes(t)[4] for t in tasks) * 2 + 4
        tag = f"seq{len(tasks)}_{hashlib.sha256(' '.join(tasks).encode()).hexdigest()[:8]}"
        argv = [py, "tools/t1_sota_gap.py", "run", "--arm", arm, "--study", study, "--tasks", *tasks,
                "--seeds", *map(str, seeds), "--device", "cuda"]
        return [dict(name=f"s1_{arm}_{tag}", cwd=cwd, argv=argv, log=f"{logs}/{study}/s1_{arm}__{tag}.log",
                     est_seconds=int(est), mem_gb=int(math.ceil(mem)))]
    out = []
    for stem in tasks:
        per = config_seconds(arm, stem)
        rss = m._sizes(stem)[4]
        size = max(1, min(n_cfg, int(CHUNK_SECONDS // max(per, 1.0))))
        for s in seeds:
            for lo in range(0, n_cfg, size):
                hi = min(n_cfg, lo + size)
                out.append(dict(name=f"s1_{arm}_{stem}_s{s}_c{lo}", cwd=cwd,
                                argv=[py, "tools/t1_sota_gap.py", "run", "--arm", arm, "--study", study, "--tasks",
                                      stem, "--seeds", str(s), "--configs", f"{lo}:{hi}"],
                                log=f"{logs}/{study}/s1_{arm}__{stem}__s{s}__c{lo}.log",
                                est_seconds=int(per * (hi - lo)), mem_gb=int(math.ceil(max(2.0, 1.5 * rss)))))
    out.sort(key=lambda j: (-j["est_seconds"], j["name"]))
    return out


def cmd_jobs(a) -> int:
    m = tsg()
    tasks = [m.resolve_task(t) for t in a.tasks] if a.tasks else None
    lines = job_lines(a.arm, a.study, tasks, a.timing)
    names = [j["name"] for j in lines]
    if len(names) != len(set(names)):
        raise AssertionError("duplicate job names")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("".join(json.dumps(j) + "\n" for j in lines))
    hours = sum(j["est_seconds"] for j in lines) / 3600
    gpu = (a.arm in GPU_ARMS + PFN_ARMS and not a.timing)
    if ARMS[a.arm]["kind"] == "pfn" and not a.timing:
        print(f"warning: queue the {a.arm} line only after the be screen (and S0-7, S0-2, mnca_s1 for the reference "
              "rows) of its tasks is complete; it stops at start when a be screen unit is missing", file=sys.stderr)
    if ARMS[a.arm]["kind"] == "rf" and not a.timing:
        print(f"warning: queue these {a.arm} lines only after every {ARMS[a.arm]['of']} screen unit of their tasks "
              "is complete (the queue has no dependencies; a line queued early stops with 'screen units missing')",
              file=sys.stderr)
    kind = "GPU-h, one sequential job" if gpu else "CPU-h"
    print(f"{len(lines)} jobs, {hours:.1f} {kind} estimated (not measured), peak "
          f"{max((j['mem_gb'] for j in lines), default=0)} GB per job -> {a.out}", file=sys.stderr)
    return 0


# ============================================================================ summarize


def chosen(by_seed: dict, options) -> dict | None:
    """Cross-seed choice (select on the other seed's half B, score on this seed's half B) or None when incomplete.
    ``options``: one list for both scoring seeds, or {scoring seed: list}."""
    per = options if isinstance(options, dict) else {s: options for s in sg.DEV_SEEDS}
    out = {}
    for s in sg.DEV_SEEDS:
        opts = per.get(s) or []
        if not opts or not all(x in by_seed and all(o in by_seed[x] for o in opts) for x in sg.DEV_SEEDS):
            return None
        out[s] = sg.cross_seed(by_seed, opts, SELECT_ROWS, SCORE_ROWS)[s]
    return out


SPREAD_ARMS = ("wide", "wide2", "be", "mnca_s1")   # diagnosis 5a: the spread of the 32 configurations


def screen_spread(arm, stem, sc, options) -> tuple[list[dict], dict]:
    """Diagnosis 5a of the round-1 analysis, per seed with all ``options`` recorded: diverged count, min / median / max
    of the half-B error over the options, the cross-seed pick (chosen on the other seed's half B) and its rank on this
    seed's half B, and the "oracle" (the best option on this seed's own half B, a leaky number like mnca_q's). Returns
    (rows, {seed: oracle scores})."""
    rows, oracle = [], {}
    for s in sg.DEV_SEEDS:
        if s not in sc or not all(o in sc[s] for o in options):
            continue
        errs = np.array([sc[s][o][SCORE_ROWS]["err"] for o in options], dtype=np.float64)
        fin = errs[np.isfinite(errs)]
        own = sorted(range(len(options)), key=lambda i: sg.selection_key(sc[s][options[i]][SCORE_ROWS], i))
        oracle[s] = sc[s][options[own[0]]][SCORE_ROWS]
        o = other_seed(s)
        pick = None
        if o in sc and all(x in sc[o] for x in options):
            pick = min(range(len(options)), key=lambda i: sg.selection_key(sc[o][options[i]][SELECT_ROWS], i))
        rows.append(dict(arm=arm, task=stem, seed=s, n_configs=len(options), diverged=int(len(errs) - len(fin)),
                         err_min=float(fin.min()) if len(fin) else None,
                         err_median=float(np.median(fin)) if len(fin) else None,
                         err_max=float(fin.max()) if len(fin) else None,
                         pick=options[pick] if pick is not None else None,
                         pick_rank=own.index(pick) + 1 if pick is not None else None,
                         pick_err=float(errs[pick]) if pick is not None else None, oracle=options[own[0]],
                         oracle_err=float(errs[own[0]])))
    return rows, oracle


# DECLARATION section 11: post-hoc top-k ensembles of the screen (summary only, no training)
TOPK = (3, 5, 8)
TOPK_RULE = dict(k=5, threshold=0.98)   # k = 5 for any later use unless top5 vs pick-1 GMR > 0.98 (then dropped)


def screen_predictions(study, arm, stem, options, root=None) -> dict | None:
    """{seed: (validation targets, {cid: validation prediction, None for a diverged unit})} of the ``options`` on
    the development seeds, read from the screen units' arrays; None when a unit is missing."""
    from model.common import tracking
    out = {}
    for s in sg.DEV_SEEDS:
        y, preds = None, {}
        for cid in options:
            try:
                u = tracking.load_unit(screen_key(study, arm, stem, cid, s), config=None, root=root, arrays=True)
            except (FileNotFoundError, tracking.TrackingError):
                u = None
            if u is None:
                return None
            y = u.array("validation_target") if y is None else y
            try:
                p = np.asarray(u.array("validation_prediction"), dtype=np.float64)
            except KeyError:   # a fit that diverged before a model existed logs no prediction
                p = None
            preds[cid] = p if p is not None and np.isfinite(p).all() else None
        out[int(s)] = (y, preds)
    return out


def topk_scores(sc, preds, task_type, options, k) -> dict:
    """{scoring seed s: half-B score of the mean prediction of the ``k`` best ``options`` ranked on the OTHER seed's
    half B (error, loss, declared order; diverged configurations are never ranked)}. Regression: the mean value;
    classification: the mean class probability, then argmax. As for the pick-1 choice, a kept member without a
    finite prediction on seed s (diverged there) makes the whole score inf; no member is dropped or replaced."""
    out = {}
    for s in sg.DEV_SEEDS:
        o = other_seed(s)
        ok = [i for i in range(len(options)) if math.isfinite(sc[o][options[i]][SELECT_ROWS]["err"])]
        top = [options[i] for i in sorted(ok, key=lambda i: sg.selection_key(sc[o][options[i]][SELECT_ROWS], i))[:k]]
        y, p = preds[s]
        _, b = sg.val_halves(y, task_type, s)
        if top and all(p.get(c) is not None for c in top):
            score = sg.score_rows(np.mean([p[c] for c in top], axis=0), y, task_type, b)
        else:
            score = dict(err=math.inf, wrong=None, loss=math.inf, n=int(len(b)))
        out[s] = dict(score, option=f"top{k}:" + "+".join(top), selected_on=o, members=len(top))
    return out


# DECLARATION section 12: selection rules that never read the scoring rows (seed s half B); summary only
SEL_RULES = ("selA", "selAB", "selAB_top5", "greedy")
SEL_RULE_CANDIDATES = ("top5",) + SEL_RULES   # with the cross-seed pick itself (GMR 1 vs itself, never <= 0.97)
SEL_RULE = dict(arm="wide2", threshold=0.97, guard_arm="mnca_s1", guard=1.00, fallback="top5")
GREEDY_PICKS = 10


def ranked_selection(sc, s, options, rule) -> list[int]:
    """Indices of ``options`` in the order of ``rule`` for scoring seed ``s``: ``selA`` on seed s's own half A
    (error, loss, declared order), ``selAB`` / ``selAB_top5`` on the mean of that rank and the rank on the other
    seed's half B, ties by the other seed's half-B error then declared order. Only configurations with a finite
    error on every selection row set are ranked. Seed s's half B is never read."""
    own = lambda i: sc[s][options[i]][EARLY_STOP_ROWS]   # noqa: E731
    ok = [i for i in range(len(options)) if math.isfinite(own(i)["err"])]
    by_a = sorted(ok, key=lambda i: sg.selection_key(own(i), i))
    if rule == "selA":
        return by_a
    o = other_seed(s)
    oth = lambda i: sc[o][options[i]][SELECT_ROWS]   # noqa: E731
    ok = [i for i in ok if math.isfinite(oth(i)["err"])]
    ra = {i: r for r, i in enumerate(x for x in by_a if x in ok)}
    rb = {i: r for r, i in enumerate(sorted(ok, key=lambda i: sg.selection_key(oth(i), i)))}
    return sorted(ok, key=lambda i: ((ra[i] + rb[i]) / 2, oth(i)["err"], i))


def greedy_members(sc_s, p, y, task_type, a, options) -> list[str] | None:
    """Caruana-style greedy selection with replacement on seed s's own half A (``a``): start from the best single
    configuration there (``ranked_selection`` selA order), then add the configuration that most lowers the half-A
    error of the averaged prediction (ties by declared order), at most ``GREEDY_PICKS`` picks, stop when no pick
    lowers it. The pool is every configuration with a finite half-A error; None when a pool member has no finite
    stored prediction (the cell is then inf, as in section 11), so the choice never depends on the scoring rows."""
    pool = [i for i in range(len(options)) if math.isfinite(sc_s[options[i]][EARLY_STOP_ROWS]["err"])]
    if not pool or any(p.get(options[i]) is None for i in pool):
        return None
    pool.sort(key=lambda i: sg.selection_key(sc_s[options[i]][EARLY_STOP_ROWS], i))
    pa = {i: np.asarray(p[options[i]], dtype=np.float64)[a] for i in pool}
    picks, total = [pool[0]], pa[pool[0]].copy()
    best = sg.score_rows(total, np.asarray(y)[a], task_type)["err"]
    while len(picks) < GREEDY_PICKS:
        errs = [(sg.score_rows((total + pa[i]) / (len(picks) + 1), np.asarray(y)[a], task_type)["err"], i)
                for i in sorted(pool)]
        err, i = min(errs)
        if not err < best:
            break
        picks.append(i)
        total += pa[i]
        best = err
    return [options[i] for i in picks]


def selection_scores(sc, preds, task_type, options, rule) -> dict:
    """{scoring seed s: half-B score of ``rule`` (``SEL_RULES``)}: pick-1 (selA, selAB), the mean of the best five
    (selAB_top5, averaged as ``topk_scores``) or the greedy ensemble (members repeated by their pick count). A kept
    member without a finite prediction on seed s makes the cell inf; no member is dropped or replaced."""
    out = {}
    for s in sg.DEV_SEEDS:
        y, p = preds[s]
        a, b = sg.val_halves(y, task_type, s)
        if rule == "greedy":
            members = greedy_members(sc[s], p, y, task_type, a, options)
            on = f"{s}:{EARLY_STOP_ROWS}"
        else:
            r = ranked_selection(sc, s, options, rule)
            members = [options[i] for i in r[:5 if rule.endswith("_top5") else 1]]
            on = f"{s}:{EARLY_STOP_ROWS}" if rule == "selA" else f"{s}:{EARLY_STOP_ROWS}+{other_seed(s)}:{SELECT_ROWS}"
        if members and all(p.get(c) is not None for c in members):
            score = sg.score_rows(np.mean([p[c] for c in members], axis=0), y, task_type, b)
        else:
            score = dict(err=math.inf, wrong=None, loss=math.inf, n=int(len(b)))
        out[s] = dict(score, option=f"{rule}:" + ("+".join(members) if members is not None else "unusable pool"),
                      selected_on=on, members=len(members or []))
    return out


def selection_rule_verdict(cells, tasks) -> tuple[str, str]:
    """(verdict, note) of the pre-stated section 12 rule, read literally: first take the candidate with the lowest
    GMR vs the cross-seed pick on ``SEL_RULE['arm']`` (the pick itself counts with GMR 1; ties by candidate order),
    then check it: its GMR <= the threshold and the same rule's mnca_s1 GMR <= the guard. If it fails either, top5
    stays (no second candidate is tried). "incomplete" when a needed comparison is missing. As everywhere,
    ``compare`` leaves an inf cell out of the GMR (it counts only as a W/T/L loss); the note gives how many tasks
    had a finite log ratio."""
    arm, g = SEL_RULE["arm"], SEL_RULE["guard_arm"]
    found = []
    for r in SEL_RULE_CANDIDATES:
        c = comparison(cells, f"{arm}_{r}", arm, tasks, "")
        if c is None or c["gmr"] is None or not math.isfinite(c["gmr"]):
            return "incomplete", f"{r}: comparison missing"
        found.append((c["gmr"], len(found), r, c))
    lowest = min(found, key=lambda x: x[:2])
    if 1.0 < lowest[0]:   # the cross-seed pick itself (GMR 1 vs itself) is the lowest; it never passes
        return SEL_RULE["fallback"], f"lowest is the cross-seed pick (best candidate GMR {lowest[0]:.4f})"
    gmr, _, r, c = lowest
    cg = comparison(cells, f"{g}_{r}", g, tasks, "")
    if cg is None or cg["gmr"] is None or not math.isfinite(cg["gmr"]):
        return "incomplete", f"{g}_{r}: comparison missing"

    def fin(x):
        return f"{sum(math.isfinite(t['log_ratio']) for t in x['per_task'])}/{x['tasks']} finite"
    note = f"lowest {r}: GMR {gmr:.4f} ({fin(c)}), {g}_{r} GMR {cg['gmr']:.4f} ({fin(cg)})"
    if gmr <= SEL_RULE["threshold"] and cg["gmr"] <= SEL_RULE["guard"]:
        return r, note
    return SEL_RULE["fallback"], note + "; fails"


def fact_options(cells_of: dict, factor: str, level) -> list[str]:
    return [cid for cid, cell in cells_of.items() if cell is not None and cell[factor] == level]


def comparison(cells, a, b, tasks, scope) -> dict | None:
    m = tsg()
    have = [t for t in tasks if (a, t) in cells and (b, t) in cells
            and all(s in cells[(a, t)] and s in cells[(b, t)] for s in sg.DEV_SEEDS)]
    if not have:
        return None
    c = m.gmr_wtl(cells, a, b, have)
    return dict(A=a, B=b, scope=scope, tasks=len(have), wtl=f"{c['wins']}/{c['ties']}/{c['losses']}", gmr=c["gmr"],
                per_task=c["per_task"])


def verdict(c: dict | None, threshold, low="keep", high="drop") -> str:
    """``threshold`` a number (GMR <= threshold: ``low``) or a band (lo, hi) (lo <= GMR <= hi: ``low``)."""
    if c is None or c["gmr"] is None or not math.isfinite(c["gmr"]):
        return "incomplete"
    if isinstance(threshold, (tuple, list)):
        return low if threshold[0] <= c["gmr"] <= threshold[1] else high
    return low if c["gmr"] <= threshold else high


def summarize(study, out_dir=None, root=None, tasks=None) -> int:
    """Stage 1 tables from runs/ only: per arm and task the cross-seed choice and its scoring-row error, the
    comparisons with each arm's decision rule (plan section 4.2), timing rows; writes results/t1/<study>/stage1/.
    Without ``tasks`` every arm is read on its default task list (``arm_tasks``), S1-7 and its watch table on focus +
    guard + tabarena_363705 and the other rules on focus + guard; with ``tasks`` every arm and rule uses that list."""
    m = tsg()
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study / "stage1"
    out_dir.mkdir(parents=True, exist_ok=True)
    explicit = bool(tasks)
    tasks = list(tasks) if explicit else list(dict.fromkeys(sg.FOCUS_GUARD + ACD_EXTRA))

    def scope(arm) -> tuple:
        if not explicit:
            return arm_tasks(arm)
        return tuple(t for t in tasks if not (arm in ("mnca_s1", "wide2_par") and t in MNCA_SKIP))
    cells, choice_rows, missing, spread = {}, [], [], []

    def add(name, stem, by_seed, options):
        ch = chosen(by_seed, options)
        if ch is None:
            return
        cells.setdefault((name, stem), {}).update({s: m.cell(v) for s, v in ch.items()})
        for s, v in ch.items():
            n_opt = len(options[s]) if isinstance(options, dict) else len(options)
            choice_rows.append(dict(arm=name, task=stem, scoring_seed=s, selected_on=v["selected_on"],
                                    option=v["option"], err=v["err"], loss=v["loss"], n=v["n"],
                                    n_options=n_opt, rows=f"select {SELECT_ROWS}, score {SCORE_ROWS}"))

    fact_cells_of = entry_cells("wide_fact")
    for stem in tasks:
        for arm in SCREEN_ARMS:
            if stem not in scope(arm) or arm == "wide2_par":   # wide2_par: one option per task, below
                continue
            sc, miss = screen_scores(study, arm, stem, root=root)
            missing += miss
            order = [c for c, _ in declared(arm)]
            if arm == "ac_hyg":
                add("ac_hyg", stem, sc, order[:N_EQUAL])
                add("ac_hyg100", stem, sc, order)
            elif arm == "wide_fact":
                for factor, levels in FACT_FACTORS.items():
                    for level in levels:
                        add(f"fact_{factor}_{level}", stem, sc, fact_options(fact_cells_of, factor, level))
            else:
                add(arm, stem, sc, order[:N_EQUAL])
            if arm in SPREAD_ARMS + R6_SUMMARY_ARMS:
                rows_5a, oracle = screen_spread(arm, stem, sc, order[:N_EQUAL])
                spread += rows_5a
                if len(oracle) == len(sg.DEV_SEEDS):
                    cells[(f"{arm}_oracle", stem)] = {x: m.cell(v) for x, v in oracle.items()}
                opts = order[:N_EQUAL]
                if chosen(sc, opts) is not None and (pr := screen_predictions(study, arm, stem, opts, root)):
                    for k in TOPK:   # DECLARATION 11: post-hoc top-k ensembles in place of the pick
                        tk = topk_scores(sc, pr, sg.task_type_of(stem), opts, k)
                        cells[(f"{arm}_top{k}", stem)] = {s: m.cell(v) for s, v in tk.items()}
                        choice_rows += [dict(arm=f"{arm}_top{k}", task=stem, scoring_seed=s,
                                             selected_on=v["selected_on"], option=v["option"], err=v["err"],
                                             loss=v["loss"], n=v["n"], n_options=len(opts),
                                             rows=f"select {SELECT_ROWS}, score {SCORE_ROWS}") for s, v in tk.items()]
                    for rule in SEL_RULES:   # DECLARATION 12: selection rules that never read seed s half B
                        sl = selection_scores(sc, pr, sg.task_type_of(stem), opts, rule)
                        cells[(f"{arm}_{rule}", stem)] = {s: m.cell(v) for s, v in sl.items()}
                        choice_rows += [dict(arm=f"{arm}_{rule}", task=stem, scoring_seed=s,
                                             selected_on=v["selected_on"], option=v["option"], err=v["err"],
                                             loss=v["loss"], n=v["n"], n_options=len(opts),
                                             rows=f"select {v['selected_on']}, score {SCORE_ROWS}")
                                        for s, v in sl.items()]
            if arm == "mnca_s1" and (w := par_index(study, stem, root)) is not None:
                add("mnca_s1_w", stem, sc, [order[w]])   # the recorded winner's grid point alone (no selection)
        if stem in scope("wide2_par"):
            w = par_index(study, stem, root)
            if w is None:
                missing.append(dict(arm="wide2_par", task=stem, unit="no readable modernnca_q winner and no unit",
                                    seed=None))
            else:
                cid = declared("wide2_par")[w][0]
                sc, miss = screen_scores(study, "wide2_par", stem, root=root, cids={cid})
                missing += miss
                add("wide2_par", stem, sc, [cid])
        pfn = {}
        for s in sg.DEV_SEEDS:   # S0-7 TabPFN v2 on this seed's half B: a reference line, no selection, no rule
            u = m.try_unit(m.ukey(study, "s0_7", stem, "pfn8", s), root)
            if u is not None:
                pfn[s] = records.record(u, "row")["val"][SCORE_ROWS]
        if len(pfn) == len(sg.DEV_SEEDS):
            cells[("tabpfn8_B", stem)] = {s: m.cell(v) for s, v in pfn.items()}
        for arm in RF_ARMS:
            if stem not in scope(arm):
                continue
            sc, miss = rf_scores(study, arm, stem, root)
            missing += miss
            add(arm, stem, sc, rf_options(study, arm, stem, root))
        if stem not in scope("mnca_q"):
            continue
        mn, miss = m.unit_scores(study, "s0_2", stem, "preds", sg.DEV_SEEDS, root)
        if miss:
            missing += [dict(arm="mnca_q (S0-2)", task=stem, unit="preds", seed=x["seed"]) for x in miss]
        add("mnca_q", stem, {s: {"none": v["none"]} for s, v in mn.items()}, ["none"])

    # ---- round 3 (DECLARATION section 13): be_pfn, be_pfn_mix and the references on the same rows R
    r3_rows = []
    for stem in tasks:
        if stem not in scope("be_pfn"):
            continue
        c3, ch3, miss3, info3 = pfn_cells(study, stem, root)
        missing += miss3
        choice_rows += ch3
        for arm, by_seed in c3.items():
            cells[(arm, stem)] = {x: m.cell(v) for x, v in by_seed.items()}
        for x in info3.get("rows", {}):
            r3_rows.append(dict(task=stem, seed=x, rows=info3["rows"][x], half_b=info3["n_half_b"][x]))

    comps = []

    rule_tasks = list(tasks) if explicit else list(sg.FOCUS_GUARD)
    acd_tasks = list(tasks) if explicit else list(RULE_TASKS_ACD)

    def comp(a, b, scope, rule=None, threshold=None, labels=("keep", "drop"), on=None, judge=None):
        c = comparison(cells, a, b, on or rule_tasks, scope)
        row = dict(A=a, B=b, scope=scope, tasks=c["tasks"] if c else 0, wtl=c["wtl"] if c else "-",
                   gmr=c["gmr"] if c else None, rule=rule or "reference",
                   threshold="-".join(map(str, threshold)) if isinstance(threshold, tuple) else threshold,
                   verdict=judge(c) if judge else verdict(c, threshold, *labels) if threshold else "-")
        comps.append(row)
        return c

    comp("wide_rf", "ac_rf", "S1-1 keep rule (a)", "GMR <= 0.95: keep", THRESHOLDS["wide_vs_ac_rf"])
    comp("wide_rf", "mnca_q", "S1-1 keep rule (b), mnca_q = leaky reference", "GMR <= 1.00, else another ModernNCA",
         THRESHOLDS["wide_vs_mnca"])
    comp("wide_rf", "mnca_s1", "S1-1 keep rule (b), twin vs the fair reference mnca_s1",
         "GMR <= 1.00, else another ModernNCA", THRESHOLDS["wide_vs_mnca"])
    comp("wide", "ac", "S1-1 retrieval only")
    comp("wide", "mnca_q", "S1-1 retrieval only vs ModernNCA-q (leaky reference)")
    comp("wide", "mnca_s1", "S1-1 retrieval only vs ModernNCA-q under the Stage 1 protocol (twin)")
    comp("ac_rf", "ac", "pair RF on ac (parent)")
    comp("wide_rf", "wide", "pair RF on wide")
    for factor, (off, on) in FACT_FACTORS.items():
        comp(f"fact_{factor}_{on}", f"fact_{factor}_{off}", f"S1-1 factorial: {factor}",
             "GMR <= 0.97: a component of H1", THRESHOLDS["factor"], ("component", "not shown"))
    comp("ac_hyg", "ac", "S1-4 keep rule (32 vs 32)", "GMR <= 0.98: keep", THRESHOLDS["hyg_vs_ac"])
    comp("ac_hyg100", "ac_hyg", "S1-4 budget (100 vs 32)", "GMR <= 0.97: budget matters, final comparison uses 100",
         THRESHOLDS["hyg_budget"], ("budget matters", "not shown"))
    comp("acd", "ac", "S1-7 keep rule", "GMR <= 0.98: keep", THRESHOLDS["acd_vs_ac"], on=acd_tasks)
    # ---- round 2 (DECLARATION section 10)
    lo, hi = THRESHOLDS_R2["parity"]
    band = f"{lo:.2f} <= GMR <= {hi:.2f}: at parity, else a difference remains"
    # the only parity rule: the same grid point under the same protocol. wide2_par vs mnca_s1 also carries the
    # selection difference (recorded winner, chosen on half B too, vs the cross-seed choice), so it is a reference row.
    comp("wide2_par", "mnca_s1_w", "R2 parity, same grid point (mnca_s1's unit of the recorded winner)", band,
         (lo, hi), ("parity", "difference"))
    comp("wide2_par", "mnca_s1", "R2 wide2_par (recorded winner, no choice) vs mnca_s1 (cross-seed choice): "
         "reference, includes the selection leak")
    comp("mnca_q", "mnca_s1_w", "R2 leak: early stopping on A + B vs A (same configuration)")
    comp("mnca_s1_w", "mnca_s1", "R2 leak: the winner picked on the scoring rows vs the cross-seed choice")
    comp("mnca_q", "mnca_s1", "R2 leak: both together")
    comp("wide2", "wide", "R2 retrieval only: corrected vs round-1 core")
    comp("wide2", "mnca_s1", "R2 retrieval only vs the fair reference")
    comp("wide2", "mnca_q", "R2 retrieval only vs ModernNCA-q (leaky reference)")
    comp("be", "wide2", "R2 ensemble keep rule (paired configurations)", "GMR <= 0.98: keep",
         THRESHOLDS_R2["be_vs_wide2"])
    comp("be", "mnca_s1", "R2 ensemble vs the fair reference")
    for arm, parent in (("wide2_rf", "wide2"), ("be_rf", "be")):
        comp(arm, "ac_rf", f"R2 keep rule (a) for {arm}", "GMR <= 0.95: keep", THRESHOLDS_R2["rf_vs_ac_rf"])
        comp(arm, "mnca_s1", f"R2 keep rule (b) for {arm} vs the fair reference",
             "GMR <= 1.00, else another ModernNCA", THRESHOLDS_R2["rf_vs_mnca"])
        comp(arm, "mnca_q", f"R2 {arm} vs ModernNCA-q (leaky reference)")
        comp(arm, parent, f"R2 pair RF on {parent}")
    for arm in ("wide2_rf", "be_rf", "be", "wide2"):
        comp(arm, "tabpfn8_B", f"R2 {arm} vs the S0-7 TabPFN v2 line on the same rows (reference)")
    for arm in SPREAD_ARMS:   # diagnosis 5a: best of 32 picked on the scoring rows (leaky like mnca_q)
        comp(f"{arm}_oracle", "mnca_q", f"5a: {arm} oracle (best of 32 on its own half B) vs mnca_q (both leaky)")
    # ---- DECLARATION section 11: top-k ensembles of the screen (exploratory; the one rule on k = 5)
    for arm in SPREAD_ARMS:
        for k in TOPK:
            if k == TOPK_RULE["k"]:
                comp(f"{arm}_top{k}", arm, f"11: {arm} top-{k} ensemble vs its pick-1 (cross-seed)",
                     f"GMR <= {TOPK_RULE['threshold']:.2f}: k = {k} for later use, else ensembling dropped",
                     TOPK_RULE["threshold"], ("keep k=5", "drop"))
            else:
                comp(f"{arm}_top{k}", arm, f"11: {arm} top-{k} ensemble vs its pick-1 (cross-seed)")
    for arm in ("wide2", "be"):
        for k in TOPK:
            comp(f"{arm}_top{k}", f"mnca_s1_top{k}", f"11: {arm} top-{k} vs mnca_s1 top-{k} (same treatment)")
            comp(f"{arm}_top{k}", "mnca_s1", f"11: {arm} top-{k} vs mnca_s1 (pick-1, the fair reference)")
            comp(f"{arm}_top{k}", "tabpfn8_B", f"11: {arm} top-{k} vs the S0-7 TabPFN v2 line on the same rows")
    # ---- DECLARATION section 12: selection rules that never read the scoring rows (exploratory; one rule)
    for arm in SPREAD_ARMS:
        for rule in SEL_RULES:
            comp(f"{arm}_{rule}", arm, f"12: {arm} {rule} vs its cross-seed pick-1")
            comp(f"{arm}_{rule}", f"{arm}_top5", f"12: {arm} {rule} vs its top-5 (cross-seed)")
    for arm in ("wide2", "be"):
        for rule in SEL_RULES:
            comp(f"{arm}_{rule}", f"mnca_s1_{rule}", f"12: {arm} {rule} vs mnca_s1 {rule} (same treatment)")
            comp(f"{arm}_{rule}", "mnca_q", f"12: {arm} {rule} vs ModernNCA-q (leaky reference)")
            comp(f"{arm}_{rule}", "tabpfn8_B", f"12: {arm} {rule} vs the S0-7 TabPFN v2 line on the same rows")
    for arm in ("wide", "wide2", "be"):
        comp(f"{arm}_top5", "mnca_q", f"12: {arm} top-5 vs ModernNCA-q (leaky reference)")
    # ---- DECLARATION section 13 (round 3): every row on the be_pfn rows R (half B, at most PFNRET_CAP per seed)
    R = ROW_SUFFIX
    lo3, hi3 = THRESHOLDS_R3["route"]
    comp("be_pfn", "tabpfn8_B" + R, "13 rule (a): be_pfn vs the S0-7 TabPFN v2 line, rows R",
         f"GMR <= {lo3:.2f}: hybrid route kept; >= {hi3:.2f}: dropped; between: undecided", (lo3, hi3),
         judge=route_verdict)
    comp("be_pfn", "be" + R, "13: be_pfn vs its be pick-1, rows R")
    comp("be_pfn_mix", "tabpfn8_B" + R, "13: be_pfn_mix vs the S0-7 TabPFN v2 line, rows R")
    comp("be_pfn_mix", "be" + R, "13: be_pfn_mix vs the be pick-1, rows R")
    comp("be_pfn_mix", "be_pfn", "13 rule (b): be_pfn_mix vs be_pfn, rows R",
         f"GMR <= {THRESHOLDS_R3['mix']:.2f}: be_pfn_mix kept over be_pfn", THRESHOLDS_R3["mix"],
         ("keep mix", "be_pfn"))
    comp("be_pfn", "mnca_q" + R, "13: be_pfn vs ModernNCA-q (leaky reference), rows R")
    comp("be_pfn", "mnca_s1" + R, "13: be_pfn vs mnca_s1 (pick-1, the fair reference), rows R")
    comp("be_pfn_mix", "mnca_s1" + R, "13: be_pfn_mix vs mnca_s1 (pick-1, the fair reference), rows R")
    # ---- DECLARATION section 16 (round 6): bea = be + a jointly trained adaptation step, paired configurations
    thr6 = THRESHOLDS_R6["bea_vs_be"]
    reg6 = [t for t in rule_tasks if sg.task_type_of(t) == "regression"]
    cls6 = [t for t in rule_tasks if sg.task_type_of(t) == "classification"]
    comp("bea", "be", "16 rule: bea vs be (paired configurations), all tasks",
         f"GMR <= {thr6:.2f}: keep and carry to the evaluation seeds; else H7 not supported in this form", thr6,
         ("keep", "H7 not supported"))
    comp("bea", "be", "16 secondary (pre-stated): bea vs be, regression tasks",
         f"GMR <= {thr6:.2f}: the adaptation step helps on regression (secondary reading, does not decide)", thr6,
         ("helps on regression", "not shown"), on=reg6)
    comp("bea", "be", "16: bea vs be, classification tasks (reference)", on=cls6)
    comp("bea", "mnca_s1", "16: bea vs the fair reference")
    comp("bea", "tabpfn8_B", "16: bea vs the S0-7 TabPFN v2 line on the same rows (reference)")
    for t in ("top5", "selAB_top5"):
        comp(f"bea_{t}", "tabpfn8_B", f"16: bea {t} vs the S0-7 TabPFN v2 line on the same rows (reference)")
        comp(f"bea_{t}", f"be_{t}", f"16: bea {t} vs be {t} (same treatment)")
        comp(f"bea_{t}", "tabpfn8_B", f"16: bea {t} vs the S0-7 TabPFN v2 line, regression tasks", on=reg6)
        comp(f"bea_{t}", f"be_{t}", f"16: bea {t} vs be {t} (same treatment), regression tasks", on=reg6)
    sel, note = selection_rule_verdict(cells, rule_tasks)
    comps.append(dict(A=f"{SEL_RULE['arm']}_<rule>", B=SEL_RULE["arm"], scope="12: selection rule for later rounds",
                      tasks=len(rule_tasks), wtl="-", gmr=None,
                      rule=f"take the lowest GMR vs the pick among the pick, {', '.join(SEL_RULE_CANDIDATES)}; "
                           f"it wins if that GMR <= {SEL_RULE['threshold']:.2f} and {SEL_RULE['guard_arm']}_<rule> "
                           f"vs {SEL_RULE['guard_arm']} <= {SEL_RULE['guard']:.2f}, else {SEL_RULE['fallback']}; "
                           f"inf cells are left out of a GMR ({note})",
                      threshold=SEL_RULE["threshold"], verdict=sel))

    fmt = m._f
    m.write_csv(out_dir / "choices.csv", choice_rows)
    m.write_csv(out_dir / "comparisons.csv", [{k: v for k, v in c.items()} for c in comps])
    per_task = []
    for (arm, stem), by_seed in sorted(cells.items()):
        errs = [by_seed[s]["test_error"] for s in sg.DEV_SEEDS if s in by_seed]
        per_task.append(dict(arm=arm, task=stem, scoring_error_mean=float(np.mean(errs)) if errs else None,
                             seeds=len(errs)))
    m.write_csv(out_dir / "scoring_errors.csv", per_task)
    timing = timing_rows(study, root)
    m.write_csv(out_dir / "timing.csv", timing)
    m.write_csv(out_dir / "missing.csv", missing)
    m.write_csv(out_dir / "screen_spread.csv", spread)
    m.write_csv(out_dir / "be_pfn_rows.csv", r3_rows)
    md = [f"# {study}: Stage 1 screen (development seeds, scoring rows)", "",
          f"Status: {sg.STATUS}. Every number is a development-seed validation number. Each unit early-stopped on "
          f"validation half {EARLY_STOP_ROWS} of its own seed; options are chosen on the other seed's half "
          f"{SELECT_ROWS} and scored on this seed's half {SCORE_ROWS} (the column the comparison tool names "
          "`test_error` holds that scoring-row error); the pair-RF options of a scoring seed are the other seed's "
          "finalists. No evaluation seed is run and no test row enters a choice. Nothing here may be called a win "
          "(plan section 4.0). S1-7 is read on focus + guard + tabarena_363705, the other rules on focus + guard.",
          "",
          "S1-4 covers only part of the plan's hygiene list (stop metric, case bias, learned temperature, clipping, "
          "wider ranges); the learning-rate schedule, Adam beta2 = 0.95 and the L2 penalty on per-case parameters "
          "are not in the arm (DECLARATION 9.2), so a 'drop' verdict for S1-4 does not refute H5 as the plan words "
          "it. S1-1 draws 32 wide configurations, not the plan's 48, to match the 32-configuration ac grid.", "",
          "mnca_q (the S0-2 refit of the native_baselines_20261208 winner) is a leaky reference: its configuration "
          "was chosen on all validation rows of both development seeds and it early-stopped on A + B. mnca_s1 is "
          "ModernNCA-q under the Stage 1 protocol (its own 32-point grid, early stopping on A, cross-seed choice on "
          "B) and is the fair reference of round 2 (DECLARATION section 10); mnca_s1_w is mnca_s1's unit of the "
          "recorded winner's grid point (no choice). wide2_par is nnknn_wide2 in its ModernNCA-equivalent "
          "configuration with that grid point. tabpfn8_B is the S0-7 TabPFN v2 line on the same half-B rows "
          "(no selection; a reference, no rule).", "",
          "<arm>_top3 / _top5 / _top8 (DECLARATION section 11, summary only): for scoring seed s the 32 screen "
          "configurations are ranked on the other seed's half B and the mean prediction of the best k is scored on "
          "seed s's half B (regression mean value, classification mean class probability, then argmax).", "",
          "<arm>_selA / _selAB / _selAB_top5 / _greedy (DECLARATION section 12, summary only): selA ranks on seed "
          "s's own half A (the early-stopping half, a mild optimistic reuse), selAB on the mean of that rank and the "
          "other seed's half-B rank, greedy is a Caruana ensemble (at most 10 picks with replacement) on seed s's own "
          "half A; every one is scored on seed s's half B and none reads it to choose.", "",
          f"Round 3 (DECLARATION section 13): be_pfn fits TabPFN v2 (8 estimators, raw columns) once per query on the "
          f"top-k training rows of the be pick-1's mean attention (the recorded be unit, not retrained), k in "
          f"{list(m.PFNRET_KS)} chosen on the other seed's rows with the same be configuration; be_pfn_mix is the "
          "equal-weight mean of the be pick-1 and be_pfn predictions. Its rows R_s are seed s's half B capped at "
          f"{m.PFNRET_CAP} rows (sg.query_subsample over the half-B rows, seeded by s); the cap binds on "
          f"{sum(1 for r in r3_rows if r['rows'] < r['half_b'])} of {len(r3_rows)} (task, seed) cells read. Every "
          f"round-3 row compares on R only: `<arm>{R}` is that arm's recorded full-validation prediction (be pick-1, "
          "mnca_s1 pick-1, mnca_q) scored on R; `tabpfn8_B` is the S0-7 TabPFN v2 fitted on all training rows that "
          f"predicted every validation row, and `tabpfn8_B{R}` scores that same prediction on R (the unrestricted "
          "`tabpfn8_B` rows above score it on all of half B). be_pfn uses TabPFN v2 as its reuse stage: a result is "
          "a statement about the hybrid, not about NN-kNN alone.", "",
          "Round 6 (DECLARATION section 16): bea is be plus an adaptation network delta(q, i) trained jointly with the "
          "retrieval (a learned adaptation step of the model, not a post-hoc stage): each case contributes y_i + delta "
          "(regression) or softmax(a onehot(y_i) + delta) (classification) on each member's top-K cases by attention "
          "weight. Same 32 draws as be (paired). Rule: bea vs be on all 16 tasks GMR <= 0.98 keeps it for the "
          "evaluation seeds; the regression-subset row is the pre-stated secondary reading; bea_top5 / "
          "bea_selAB_top5 are the section 11 / 12 summary-only arms of bea.", "",
          "| A | vs B | scope | tasks | W/T/L | GMR (A/B) | rule | verdict |", "|---|---|---|---:|---|---:|---|---|"]
    md += [f"| {c['A']} | {c['B']} | {c['scope']} | {c['tasks']} | {c['wtl']} | {fmt(c['gmr'])} | {c['rule']} | "
           f"{c['verdict']} |" for c in comps]
    watch = [r for r in per_task if r["arm"] in ("acd", "ac") and r["task"] in ACD_WATCH]
    if watch:
        md += ["", "S1-7 watch tasks (mean scoring-row error over the two seeds):", "",
               "| task | arm | error |", "|---|---|---:|"]
        md += [f"| {r['task']} | {r['arm']} | {fmt(r['scoring_error_mean'])} |" for r in watch]
    if timing:
        md += ["", "Timing (tabarena_363681, seed 20; plan rule: time before queueing):", "",
               "| arm | config | device | s / epoch | peak GPU GB | process peak RSS GB |", "|---|---|---|---:|---:|---:|"]
        md += [f"| {r['arm']} | {r['candidate_id']} | {r['device']} | {fmt(r['seconds_per_epoch'])} | "
               f"{fmt(r.get('peak_gpu_gb'), 2)} | {fmt(r['peak_rss_gb'], 2)} |" for r in timing]
    md += ["", f"Missing units: {len(missing)} (missing.csv)."]
    (out_dir / "summary.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out_dir}", file=sys.stderr)
    return 2 if missing else 0


def timing_rows(study, root=None, epochs=TIMING_EPOCHS) -> list[dict]:
    m = tsg()
    rows = []
    for arm in SCREEN_ARMS:
        devices = ("cpu", "cuda") if ARMS[arm]["family"] in GPU_FAMILIES else ("cpu",)
        for cid, _ in timing_entries(arm):
            for dev in devices:
                u = m.try_unit(timing_key(study, arm, cid, dev, epochs), root)
                if u is not None:
                    r = records.unordered(u.record("row"))
                    rows.append({k: v for k, v in r.items() if k != "params"})
    return rows
