"""Stage 1 arms of the 2026-12-13 SOTA-gap plan (study sota_gap_20261213_r760): S1-1 ``nnknn_wide`` with its declared
factorial, S1-4 ``nnknn_ac_hyg`` (with the 100-configuration budget curve), S1-7 ``nnknn_acd``, and their parents.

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
from pathlib import Path
import resource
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
}
SCREEN_ARMS = tuple(a for a, v in ARMS.items() if v["kind"] == "screen")
RF_ARMS = tuple(a for a, v in ARMS.items() if v["kind"] == "rf")
GPU_ARMS = tuple(a for a in SCREEN_ARMS if ARMS[a]["device"] == "cuda")
THRESHOLDS = dict(wide_vs_ac_rf=0.95, wide_vs_mnca=1.00, factor=0.97, hyg_vs_ac=0.98, hyg_budget=0.97,
                  acd_vs_ac=0.98)
ACD_WATCH = ("regression__car", "regression__tabarena_363705", "regression__wine")
ACD_EXTRA = tuple(t for t in ACD_WATCH if t not in sg.FOCUS_GUARD)   # tabarena_363705: the duplicate task of H11
ARM_TASKS = {"ac": sg.FOCUS_GUARD + ACD_EXTRA, "acd": sg.FOCUS_GUARD + ACD_EXTRA}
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


def arm_entries(arm: str) -> list[dict]:
    """The declared configuration list of a screen arm: [{cid, params, (cell, index)}], in declared (tie) order."""
    if arm in ("ac", "acd"):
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
    space = {"ac": AC_GRID, "acd": AC_GRID, "ac_hyg": HYG_SPACE, "wide": WIDE_SPACE, "wide_fact": FACT_SPACE}[arm]
    entries = arm_entries(arm)
    return dict(study=sg.STUDY, status=sg.STATUS, arm=arm, family=a["family"], stage=a["stage"], plan_item=a["plan"],
                role=a["role"], epochs=EPOCHS, patience=PATIENCE, dev_seeds=list(sg.DEV_SEEDS),
                generator_seed=GEN_SEED.get(arm), space=space, n_configs=len(entries),
                equal_count=N_EQUAL, configs=records.jsonable(entries))


def stage1_plan() -> dict:
    return dict(study=sg.STUDY, status=sg.STATUS, declaration=PROTOCOL_STAGE1["declaration"],
                arms={a: {k: v for k, v in ARMS[a].items()} for a in ARMS}, epochs=EPOCHS, patience=PATIENCE,
                dev_seeds=list(sg.DEV_SEEDS), tasks_first=list(sg.FOCUS_GUARD),
                arm_tasks={a: list(arm_tasks(a)) for a in ARMS}, equal_count=N_EQUAL, hyg_n=HYG_N,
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


def config_files() -> dict:
    """{path: text} of every Stage 1 configuration file."""
    d = tsg().PACK / STAGE1_DIR
    out = {d / "plan.json": json.dumps(stage1_plan(), indent=1, default=float) + "\n"}
    for arm in SCREEN_ARMS:
        out[d / f"{arm}.json"] = json.dumps(arm_document(arm), indent=1, default=float) + "\n"
    return out


def write_or_check(check: bool, arms=None) -> int:
    files = config_files()
    if arms:
        keep = {f"{a}.json" for a in arms} | {"plan.json"}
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
    if ARMS[arm]["family"] == "nnknn_wide" and params.get("plr"):
        d["numeric_columns"] = numeric_columns(data, seed)
    return d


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
    from tools import t1_grid_search as gs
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
        fit_s = time.perf_counter() - started
        if model is not None:
            pred = np.asarray(gs.prediction(model, family, data.X_val, data.task_type), dtype=np.float64)
            if not np.isfinite(pred).all():
                diverged = "non-finite validation prediction"
            run.log_array("validation_prediction", pred)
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
    if family in ("nnknn_ac_hyg", "nnknn_acd"):
        from model.t1 import allcase_hyg as hyg
        return hyg.from_state(state)
    from model.t1 import allcase_fix as acf
    return acf.from_state(state)


def retriever(arm, unit):
    """``allcase_pair_adapter.build_context``'s model interface of a screen unit's model (CPU)."""
    model = screen_model(arm, unit)
    if ARMS[arm]["family"] == "nnknn_wide":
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
        rng = parse_range(a.configs, len(entries))
        records.check_unit_paths(a.study, [(t, ARMS[arm]["family"], ARMS[arm]["stage"], entries[i][0], f"s{s}")
                                           for t in tasks for i in rng for s in seeds], a.root)
        device = a.device if ARMS[arm]["family"] == "nnknn_wide" else "cpu"
        if ARMS[arm]["family"] == "nnknn_wide":
            from model.t1 import nnknn_wide as nw
            device = str(nw.resolve_device(device))   # cuda without a visible GPU stops here, before any unit
        for stem in tasks:
            for s in seeds:
                data = m.load_data(stem, s)
                for i in rng:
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
    if ARMS[arm]["family"] != "nnknn_wide":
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


def run_timing(study, arm, device="cpu", epochs=TIMING_EPOCHS, root=None, data=None):
    """Plan rule "timing before queueing": the arm's timing configurations on tabarena_363681 (seed 20, ``epochs``
    epochs, no early stop), seconds per epoch and peak memory (GPU: torch peak allocated; CPU: the process's peak
    resident set, an upper bound that includes the data). Recorded units; returns their rows."""
    from tools import t1_grid_search as gs
    m = tsg()
    family = ARMS[arm]["family"]
    if family != "nnknn_wide":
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
            live = family in ("nnknn_wide", "nnknn_ac_hyg")   # these log each epoch as it ends
            per = np.diff(stamps) if live else None
            total = stamps[-1] - stamps[0]
            ep_run = int(info.get("epochs_run") or epochs)
            row = dict(arm=arm, family=family, candidate_id=cid, device=device, n_train=int(len(data.y_train)),
                       n_features=int(data.X_train.shape[1]), epochs_run=ep_run,
                       seconds_per_epoch=float(np.mean(per)) if per is not None and len(per) else total / max(ep_run, 1),
                       first_epoch_seconds=float(per[0]) if per is not None and len(per) else None,
                       peak_gpu_gb=(torch.cuda.max_memory_allocated() / 1e9) if device.startswith("cuda") else None,
                       peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                       params=records.jsonable(params))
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
    rows = run_timing(a.study, a.arm, a.device, a.epochs, a.root)
    for r in rows:
        gpu = f", peak GPU {r['peak_gpu_gb']:.2f} GB" if r.get("peak_gpu_gb") is not None else ""
        print(f"{r['arm']} {r['candidate_id']} on {r['device']}: {r['seconds_per_epoch']:.2f} s/epoch over "
              f"{r['epochs_run']} epochs{gpu}, process peak RSS {r['peak_rss_gb']:.2f} GB", flush=True)
    return 0


# ============================================================================ jobs


def config_seconds(arm, stem) -> float:
    """Estimated seconds of one (configuration, seed) unit; an estimate, not measured. CPU arms: the task's recorded
    r760 nnknn_ac fit seconds (allcase_fix_20261206_r760, its winner) x 1.3 (the per-epoch validation error pass,
    other representations); hygiene configurations x 1.5 (lr_case up to 0.1, S up to 8, no early stop at the cap).
    nnknn_wide on the GPU: 120 epochs x (steps x 0.01 s + 0.02 s) + 30 s, a guess to be replaced by the timing run."""
    n, _, fit, _, _ = tsg()._sizes(stem)
    family = ARMS[arm]["family"]
    if family == "nnknn_wide":
        return 30.0 + 120 * (math.ceil(n / 256) * 0.01 + 0.02)
    return fit * 1.3 * (1.5 if family == "nnknn_ac_hyg" else 1.0)


def rf_seconds(arm, stem) -> float:
    """One finalist on one seed: context + two forests + options (Stage 0 sizing; wide features assumed 256-d)."""
    m = tsg()
    n, D, _, ev, _ = m._sizes(stem)
    if ARMS[arm]["of"] == "wide":
        Dc = 256
    else:
        Dc = D  # the ac finalists may use raw inputs or the 16-d MLP: raw is the larger
    return 1.5 * (1.1 * 5.5e-5 * 3 * Dc * 2 * 10 * 2 * n + 2 * ev + 30)


def job_lines(arm, study=sg.STUDY, tasks=None, timing=False) -> list[dict]:
    m = tsg()
    py, cwd, logs = m.R760["python"], m.R760["cwd"], m.R760["logs"]
    tasks = list(tasks) if tasks else list(arm_tasks(arm))
    if timing:
        devices = ("cpu", "cuda") if ARMS[arm]["family"] == "nnknn_wide" else ("cpu",)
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
    n_cfg = len(declared(arm))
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
    gpu = (a.arm in GPU_ARMS and not a.timing)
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


def verdict(c: dict | None, threshold: float, low="keep", high="drop") -> str:
    if c is None or c["gmr"] is None or not math.isfinite(c["gmr"]):
        return "incomplete"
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
        return tuple(tasks) if explicit else arm_tasks(arm)
    cells, choice_rows, missing = {}, [], []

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
            if stem not in scope(arm):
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

    comps = []

    rule_tasks = list(tasks) if explicit else list(sg.FOCUS_GUARD)
    acd_tasks = list(tasks) if explicit else list(RULE_TASKS_ACD)

    def comp(a, b, scope, rule=None, threshold=None, labels=("keep", "drop"), on=None):
        c = comparison(cells, a, b, on or rule_tasks, scope)
        row = dict(A=a, B=b, scope=scope, tasks=c["tasks"] if c else 0, wtl=c["wtl"] if c else "-",
                   gmr=c["gmr"] if c else None, rule=rule or "reference",
                   threshold=threshold, verdict=verdict(c, threshold, *labels) if threshold else "-")
        comps.append(row)
        return c

    comp("wide_rf", "ac_rf", "S1-1 keep rule (a)", "GMR <= 0.95: keep", THRESHOLDS["wide_vs_ac_rf"])
    comp("wide_rf", "mnca_q", "S1-1 keep rule (b)", "GMR <= 1.00, else another ModernNCA", THRESHOLDS["wide_vs_mnca"])
    comp("wide", "ac", "S1-1 retrieval only")
    comp("wide", "mnca_q", "S1-1 retrieval only vs ModernNCA-q")
    comp("ac_rf", "ac", "pair RF on ac (parent)")
    comp("wide_rf", "wide", "pair RF on wide")
    for factor, (off, on) in FACT_FACTORS.items():
        comp(f"fact_{factor}_{on}", f"fact_{factor}_{off}", f"S1-1 factorial: {factor}",
             "GMR <= 0.97: a component of H1", THRESHOLDS["factor"], ("component", "not shown"))
    comp("ac_hyg", "ac", "S1-4 keep rule (32 vs 32)", "GMR <= 0.98: keep", THRESHOLDS["hyg_vs_ac"])
    comp("ac_hyg100", "ac_hyg", "S1-4 budget (100 vs 32)", "GMR <= 0.97: budget matters, final comparison uses 100",
         THRESHOLDS["hyg_budget"], ("budget matters", "not shown"))
    comp("acd", "ac", "S1-7 keep rule", "GMR <= 0.98: keep", THRESHOLDS["acd_vs_ac"], on=acd_tasks)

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
        devices = ("cpu", "cuda") if ARMS[arm]["family"] == "nnknn_wide" else ("cpu",)
        for cid, _ in timing_entries(arm):
            for dev in devices:
                u = m.try_unit(timing_key(study, arm, cid, dev, epochs), root)
                if u is not None:
                    r = records.unordered(u.record("row"))
                    rows.append({k: v for k, v in r.items() if k != "params"})
    return rows
