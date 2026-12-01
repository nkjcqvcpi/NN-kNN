"""tools/t1_paper_main_table.py (IJCAI-27 main table; exploratory, our choice, not a PI decision): dump of fake run units
recorded with model.common.tracking, the integer-count tie rule, the split check, the winner check, coverage, ranks,
GMR / Wilcoxon / Holm, the two wine tasks and the embargo filter. No real data.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.common import tracking as tr  # noqa: E402
from model.t1 import records  # noqa: E402
from tools import t1_paper_main_table as mt  # noqa: E402

F32_29_30 = float(np.float32(29 / 30))  # 0.9666666388511658, as the NN-kNN rows store it
TASKS = mt.load_tasks()


def split(seed: int, n: int = 30) -> dict:
    return {"train": list(range(100, 190)), "validation": list(range(200, 230)), "test": list(range(seed, seed + n)),
            "maintenance": []}


def _unit(study: str, parts: tuple, recs: dict) -> None:
    with tr.open_run(records.key(study, *parts), config={"kind": "test", "parts": list(parts)}) as run:
        for name, obj in recs.items():
            run.log_record(name, records.ordered(obj))


def row_unit(exp_dir: str, cond: str, seed: int, task: str, value: float, *, n: int = 30, pre: float | None = None,
             exp: str = "allcaseF_20261126", sp: dict | None | bool = None, manifest_n: int | None = None) -> None:
    task_type, name = task.split("__", 1)
    metric = "accuracy" if task_type == "classification" else "rmse"
    row = {"experiment": exp, "dataset": exp_dir, "dataset_name": name, "task_type": task_type, "seed": seed,
           "condition": cond, "test_n": n, f"test_{metric}_post": value,
           f"test_{metric}_pre": value if pre is None else pre}
    man = {"task": {"name": name, "task_type": task_type, "n_test": n if manifest_n is None else manifest_n}}
    if sp is not False:
        man["task"]["split_indices"] = sp or split(seed, n)
    _unit("handoff_allcaseF_r760", (exp, exp_dir, cond, f"s{seed}"), {"manifest": man, "row": row})


def trial_unit(study: str, task: str, fam: str, cid: str, seed: int, value: float | None, *, stage: str = "evaluation",
               n: int = 30, val_error: float = 0.1, val_loss: float = 0.2, sp: dict | None = None,
               test_stream: bool | None = None) -> None:
    task_type, name = task.split("__", 1)
    metrics = {} if value is None else ({"accuracy": value} if task_type == "classification" else {"rmse_standardized": value})
    trial = {"status": "completed", "family": fam, "candidate_id": cid, "seed": seed, "stage": stage,
             "validation_error": val_error, "validation_loss": val_loss, "test_stream_evaluated": stage == "evaluation" if test_stream is None else test_stream,
             "dataset": {"name": name, "task_type": task_type, "n_test": n,
                         "split_indices_sha256": mt._digest(sp or split(seed, n))}}
    if stage == "evaluation":
        trial["test_metrics"] = metrics
    _unit(study, (task, fam, stage, cid, f"s{seed}"), {"trial": trial})


@pytest.fixture
def runs(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    for name in ("NNKNN_RESUME", "NNKNN_RESUME_EVERY_SECONDS", "NNKNN_RESUME_EVERY_STEPS"):
        monkeypatch.delenv(name, raising=False)
    return root


def run_all(root: Path, out: Path, **kw) -> dict:
    mt.dump(root, out, workers=1, **kw)
    return mt.report(out)


def cells_of(out: Path) -> dict:
    return {(r["method"], r["task"]): r for r in csv.DictReader(open(out / "cells.csv"))}


def pair(out: Path, scope: str, a: str, b: str) -> dict:
    rows = [r for r in csv.DictReader(open(out / "pairwise.csv")) if (r["scope"], r["A"], r["B"]) == (scope, a, b)]
    assert rows, (scope, a, b)
    return rows[0]


# ----------------------------------------------------------------------------- (a) row and trial units, diabetes


def test_dump_reads_rows_and_trials_and_diabetes_reuse_is_F(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("iris", "tuned__F", s, "classification__iris", F32_29_30)
        row_unit("diabets", "tuned__aggregate_regression_combined", s, "regression__diabets", 0.5 + s / 1000)
        row_unit("diabets", "tuned__retrieval_only", s, "regression__diabets", 9.0, pre=0.9)
        trial_unit("baselines_r760", "classification__iris", "knn", "c0", s, 29 / 30)
        trial_unit("handoff_allcaseF_r760", "classification__iris", "knn", "c9", s, 0.5)  # small task: not this study
        trial_unit("baselines_r760", "regression__diabets", "knn", "c1", s, 0.7)
        trial_unit("handoff_tabpfn_r760", "classification__iris", "tabpfn", "fx", s, 1.0)
    trial_unit("baselines_r760", "classification__iris", "knn", "c0", 40, 0.1)  # outside the seeds: not read
    out = tmp_path / "out"
    summary = mt.dump(runs, out, workers=1, include_ro=True)
    lines = mt.load_lines(out / "units.jsonl")
    kinds = {}
    for x in lines:
        kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
    assert kinds == {"meta": 1, "row": 9, "trial": 9, "selection": 3}
    assert not any("handoff_allcaseF_r760/classification__iris" in x.get("rel", "") for x in lines)
    assert not any(x.get("rel", "").endswith("/s40") for x in lines)
    assert summary["read"] == 18
    rep = mt.report(out)
    c = cells_of(out)
    assert c["F", "regression__diabets"]["complete"] == "True"
    assert float(c["F", "regression__diabets"]["mean"]) == pytest.approx(0.551)
    assert float(c["retrieval_only", "regression__diabets"]["mean"]) == pytest.approx(0.9)  # the pre output
    assert c["knn", "classification__iris"]["wrong_s50"] == "1"
    assert c["knn", "classification__iris"]["selection_check"] == "not_in_runs"
    assert c["tabpfn", "classification__iris"]["selection_check"] == "fixed"
    assert rep["selection_counts"] == {"not_in_runs": 2, "fixed": 1}
    for name in ("cells.csv", "main_table.md", "DECLARATION.md", "pairwise.csv", "ranks.csv", "coverage.csv", "units_not_complete.csv",
                 "summary.json"):
        assert (out / name).is_file()
    assert json.loads((out / "summary.json").read_text())["choice"] == mt.CHOICE
    # a second dump reads nothing again (cache); a unit added afterwards is read
    assert mt.dump(runs, out, workers=1, include_ro=True)["read"] == 0
    trial_unit("baselines_r760", "regression__yacht", "knn", "c2", 50, 0.3)
    again = mt.dump(runs, out, workers=1, include_ro=True)
    assert (again["read"], again["cached"]) == (1, 18)


# ----------------------------------------------------------------------------- (b) float32 tie


def test_float32_accuracy_ties_with_float64_but_p1_rule_counts_a_loss(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("iris", "tuned__F", s, "classification__iris", F32_29_30)
        trial_unit("baselines_r760", "classification__iris", "knn", "c0", s, 29 / 30)
    out = tmp_path / "out"
    run_all(runs, out)
    p = pair(out, "all", "F", "knn")
    assert p["wtl"] == "0/1/0" and p["wtl_p1compat"] == "0/0/1"
    assert float(p["gmr"]) == 1.0
    c = cells_of(out)
    assert float(c["F", "classification__iris"]["mean"]) == float(c["knn", "classification__iris"]["mean"])
    assert float(c["F", "classification__iris"]["mean_raw"]) > float(c["knn", "classification__iris"]["mean_raw"])
    with pytest.raises(ValueError, match="whole number"):
        mt.wrong_count(0.95, 30)


# ----------------------------------------------------------------------------- (c) split check


def test_split_digest_mismatch_raises(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("iris", "tuned__F", s, "classification__iris", F32_29_30)
        trial_unit("baselines_r760", "classification__iris", "knn", "c0", s, 29 / 30,
                   sp=split(s + 7) if s == 51 else None)
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1)
    with pytest.raises(ValueError, match="splits disagree") as err:
        mt.report(out)
    assert "classification__iris s51" in str(err.value) and "s50" not in str(err.value)


# ----------------------------------------------------------------------------- (d) winner check


def test_two_candidates_under_evaluation_raise(runs, tmp_path):
    trial_unit("baselines_r760", "classification__iris", "knn", "c0", 50, 1.0)
    trial_unit("baselines_r760", "classification__iris", "knn", "c1", 51, 1.0)
    with pytest.raises(ValueError, match="2 candidate dirs"):
        mt.dump(runs, tmp_path / "out", workers=1)


def test_refit_ranking_match_and_mismatch(runs, tmp_path):
    t = "classification__tabarena_363702"  # transfer task: refit in baselines_r760, evaluation in handoff_allcaseF_r760
    for fam, winner in (("knn", "good"), ("mlp", "bad")):
        for cid, ve in (("good", 0.1), ("bad", 0.2)):
            for s in (20, 21):
                trial_unit("baselines_r760", t, fam, cid, s, None, stage="refit", val_error=ve)
        for s in mt.SEEDS:
            trial_unit("handoff_allcaseF_r760", t, fam, winner, s, 0.9)
    out = tmp_path / "out"
    summary = mt.dump(runs, out, workers=1)
    assert summary["selection_mismatch"] == 1
    sel = {x["family"]: x for x in mt.load_lines(out / "units.jsonl") if x["kind"] == "selection"}
    assert sel["knn"]["selection_check"] == "match" and sel["knn"]["refit_ranked"] == ["good", "bad"]
    assert sel["mlp"]["selection_check"] == "MISMATCH" and sel["knn"]["refit_seeds"] == [20, 21]
    rep = mt.report(out)
    assert rep["selection_mismatch"] == 1
    assert "SELECTION MISMATCH" in (out / "main_table.md").read_text()
    assert cells_of(out)["mlp", t]["selection_check"] == "MISMATCH"


# ----------------------------------------------------------------------------- (e) coverage


def test_partial_and_missing_cells(runs, tmp_path):
    for s in mt.SEEDS:
        for task, acc in (("classification__iris", 28 / 30), ("classification__balance", 27 / 30)):
            row_unit(task.split("__")[1], "tuned__F", s, task, float(np.float32(acc)))
        trial_unit("baselines_r760", "classification__iris", "knn", "k", s, 29 / 30)
        trial_unit("handoff_allcaseF_r760", "classification__balance", "knn", "k", s, 26 / 30)
        trial_unit("handoff_allcaseF_r760", "classification__balance", "mlp", "m", s, 25 / 30)
        if s != 52:
            trial_unit("baselines_r760", "classification__iris", "mlp", "m", s, 25 / 30)
    # a failed unit is listed, not used
    with pytest.raises(RuntimeError):
        with tr.open_run(records.key("baselines_r760", "classification__iris", "mlp", "evaluation", "m", "s52"),
                         config={"kind": "test"}):
            raise RuntimeError("boom")
    out = tmp_path / "out"
    run_all(runs, out)
    c = cells_of(out)
    assert c["mlp", "classification__iris"]["n_seeds"] == "2" and c["mlp", "classification__iris"]["complete"] == "False"
    p = pair(out, "all", "mlp", "knn")
    assert p["tasks_paired"] == "1" and p["wtl"] == "0/0/1"  # balance only: 5 vs 4 wrong
    assert pair(out, "all", "F", "knn")["tasks_paired"] == "2"
    cov = {(r["scope"], r["method"]): r for r in csv.DictReader(open(out / "coverage.csv"))}
    assert (cov["all", "mlp"]["complete"], cov["all", "mlp"]["partial"], cov["all", "mlp"]["missing"]) == ("1", "1", "27")
    nc = list(csv.DictReader(open(out / "units_not_complete.csv")))
    assert len(nc) == 1 and nc[0]["status"] == "failed" and nc[0]["rel"].endswith("mlp/evaluation/m/s52")
    md = (out / "main_table.md").read_text()
    assert "(n=2)" in md
    cells, _, _, _ = mt.build(mt.load_lines(out / "units.jsonl"), TASKS)
    rk = mt.ranks(cells, TASKS, {"X": (["F", "knn", "mlp"], ["classification__balance", "classification__iris"])}, mt.SEEDS)
    r = {x["method"]: x for x in rk}
    assert r["F"]["tasks_used"] == 1 and r["F"]["tasks_dropped"] == "classification__iris"
    assert (r["F"]["mean_rank"], r["knn"]["mean_rank"], r["mlp"]["mean_rank"]) == (1.0, 2.0, 3.0)
    assert math.isnan(r["F"]["friedman_p"])


def test_rank_ties_use_integer_counts():
    cells = {}
    for m, acc in (("F", F32_29_30), ("knn", 29 / 30), ("mlp", 28 / 30)):
        cells[m, "classification__iris"] = {s: dict(zip(("err", "raw", "wrong"), mt.unit_error(
            {"kind": "trial", "task_type": "classification", "n_test": 30, "test_metrics": {"accuracy": acc}})), n=30)
            for s in mt.SEEDS}
    r = {x["method"]: x["mean_rank"] for x in mt.ranks(cells, TASKS, {"X": (["F", "knn", "mlp"], ["classification__iris"])},
                                                          mt.SEEDS)}
    assert r == {"F": 1.5, "knn": 1.5, "mlp": 3.0}


# ----------------------------------------------------------------------------- (f) statistics on a hand example


def test_holm_wilcoxon_gmr_hand_example():
    assert mt.holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert mt.holm({"a": 0.5, "b": 0.6}) == pytest.approx({"a": 1.0, "b": 1.0})
    stat, p, nz = mt.wilcoxon([1, 2, 3, 4, 5])
    assert (stat, nz) == (0.0, 5) and p == pytest.approx(2 / 32)
    assert all(math.isnan(v) for v in mt.wilcoxon([0, 0, 0])[:2]) and math.isnan(mt.wilcoxon([1.0])[1])

    def cell(errs, n=None, wrong=None):
        return {s: {"err": e, "raw": e, "wrong": None if wrong is None else wrong[i], "n": n} for i, (s, e) in
                enumerate(zip(mt.SEEDS, errs))}
    r1, r2, c1 = "regression__yacht", "regression__airfoil", "classification__iris"
    cells = {("A", r1): cell([0.5] * 3), ("B", r1): cell([1.0] * 3),
             ("A", r2): cell([2.0] * 3), ("B", r2): cell([1.0] * 3),
             ("A", c1): cell([0.0] * 3, 30, [0] * 3), ("B", c1): cell([0.1] * 3, 30, [3] * 3)}
    reg = mt.compare(cells, TASKS, "A", "B", [r1, r2], mt.SEEDS)
    assert reg["gmr"] == pytest.approx(1.0) and reg["wtl"] == "1/0/1"
    cls = mt.compare(cells, TASKS, "A", "B", [c1], mt.SEEDS)  # eps = 0.5 / 30
    assert cls["gmr"] == pytest.approx((1 / 60) / (0.1 + 1 / 60)) and cls["wtl"] == "1/0/0"
    # a zero regression error makes that task's log ratio non-finite: left out of the GMR and counted
    cells["A", r1] = cell([0.0] * 3)
    reg = mt.compare(cells, TASKS, "A", "B", [r1, r2], mt.SEEDS)
    assert reg["n_nonfinite"] == 1 and reg["gmr"] == pytest.approx(2.0) and math.isnan(reg["p"])


# ----------------------------------------------------------------------------- (g) the two wines


def test_regression_and_classification_wine_stay_separate(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("wine", "tuned__F", s, "classification__wine", float(np.float32(35 / 36)), n=36)
        row_unit("regression__wine", "tuned__F", s, "regression__wine", 0.8, n=320)
        trial_unit("baselines_r760", "classification__wine", "knn", "k", s, 34 / 36, n=36)
        trial_unit("handoff_allcaseF_r760", "regression__wine", "knn", "k", s, 0.9, n=320)
    out = tmp_path / "out"
    run_all(runs, out)
    c = cells_of(out)
    assert c["F", "classification__wine"]["n_test"] == "36;36;36" and c["F", "regression__wine"]["n_test"] == "320;320;320"
    assert float(c["F", "regression__wine"]["mean"]) == pytest.approx(0.8)
    assert float(c["F", "classification__wine"]["mean"]) == pytest.approx(1 / 36)
    assert pair(out, "classification", "F", "knn")["wtl"] == "1/0/0"
    assert pair(out, "regression", "F", "knn")["wtl"] == "1/0/0"


# ----------------------------------------------------------------------------- (h) embargo


def test_embargoed_paths_are_skipped(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("iris", "tuned__F", s, "classification__iris", F32_29_30)
    src = runs / "t1" / "handoff_allcaseF_r760" / "allcaseF_20261126" / "iris" / "tuned__F" / "s50"
    for bad in ("held_out_iris", "Sel_Fresh"):
        dst = runs / "t1" / "handoff_allcaseF_r760" / "allcaseF_20261126" / bad / "tuned__F" / "s50"
        dst.mkdir(parents=True)
        for f in src.iterdir():
            if f.is_file():
                shutil.copy(f, dst / f.name)
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1)
    text = (out / "units.jsonl").read_text().lower()
    assert "held_out" not in text and "sel_fresh" not in text
    assert sum(1 for x in mt.load_lines(out / "units.jsonl") if x["kind"] == "row") == 3
    assert mt._embargoed("a/HELD_OUT/b") and not mt._embargoed("a/b")


def test_tasks_are_the_prereg_29():
    assert len(TASKS) == 29 and "regression__tabarena_363697" not in TASKS
    assert sum(v["group"] == "transfer" for v in TASKS.values()) == 9
    assert len(mt.scopes(TASKS)["tabpfn24"]) == 24


# ----------------------------------------------------------------------------- review fixes (2026-12-01)


def test_equal_digest_with_different_n_test_raises(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("iris", "tuned__F", s, "classification__iris", F32_29_30)
        # s52: same split digest as F, but n_test 31; only the n part of the split check can catch it
        if s == 52:
            trial_unit("baselines_r760", "classification__iris", "knn", "c0", s, 30 / 31, n=31, sp=split(s, 30))
        else:
            trial_unit("baselines_r760", "classification__iris", "knn", "c0", s, 29 / 30)
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1)
    with pytest.raises(ValueError, match="splits disagree") as err:
        mt.report(out)
    assert "classification__iris s52" in str(err.value)


def test_row_test_n_must_match_manifest(runs, tmp_path):
    row_unit("iris", "tuned__F", 50, "classification__iris", F32_29_30, manifest_n=31)
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1)
    with pytest.raises(ValueError, match="manifest n_test"):
        mt.report(out)


def test_two_units_disagree_for_one_cell_raise(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("iris", "tuned__F", s, "classification__iris", F32_29_30)
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1)
    lines = mt.load_lines(out / "units.jsonl")
    dup = dict(next(x for x in lines if x["kind"] == "row" and x["seed"] == 50))
    dup["rel"] = dup["rel"].replace("allcaseF_20261126", "allcaseF_copy")
    dup["fields"] = {**dup["fields"], "test_accuracy_post": 28 / 30}
    with pytest.raises(ValueError, match="two units disagree"):
        mt.build(lines + [dup], TASKS)
    same = dict(dup, fields=next(x for x in lines if x["kind"] == "row" and x["seed"] == 50)["fields"])
    mt.build(lines + [same], TASKS)  # an identical duplicate is fine


def test_evaluation_trial_without_test_stream_is_not_complete(runs, tmp_path):
    for s in mt.SEEDS:
        trial_unit("baselines_r760", "classification__iris", "knn", "c0", s, 29 / 30, test_stream=(s != 51))
    out = tmp_path / "out"
    run_all(runs, out)
    nc = list(csv.DictReader(open(out / "units_not_complete.csv")))
    assert len(nc) == 1 and nc[0]["rel"].endswith("/s51") and "test=False" in nc[0]["reason"]
    assert cells_of(out)["knn", "classification__iris"]["n_seeds"] == "2"


def test_wilcoxon_drops_zero_differences():
    stat, p, nz = mt.wilcoxon([0.0, 1, 2, 3, 4, 5])
    assert nz == 5 and stat == 0.0 and p == pytest.approx(2 / 32)  # zero_method wilcox: as if the 0 were absent
    with_zero, without = mt.wilcoxon([0.0, -1, 2, 3, 4, 5, 6]), mt.wilcoxon([-1, 2, 3, 4, 5, 6])
    assert with_zero == pytest.approx(without) and with_zero[0] == 1.0  # pratt would rank the 0 and give 2.0


def test_units_without_split_digest_are_counted(runs, tmp_path):
    for s in mt.SEEDS:
        row_unit("iris", "tuned__F", s, "classification__iris", F32_29_30, sp=False if s == 50 else None)
    out = tmp_path / "out"
    rep = run_all(runs, out)
    assert len(rep["units_without_split_digest"]) == 1 and rep["units_without_split_digest"][0].endswith("/s50")
    assert "without a split digest (split not checked): 1" in (out / "main_table.md").read_text()


def test_holm_families_do_not_depend_on_ablation_columns():
    def cell(e):
        return {s: {"err": e * (1 + s / 1000), "raw": e * (1 + s / 1000), "wrong": None, "n": None} for s in mt.SEEDS}
    regs = [t for t in TASKS if t.startswith("regression__")][:6]
    cells = {}
    for i, t in enumerate(regs):
        for m, f in (("F", 0.8), ("knn", 1.0), ("mlp", 0.9 + 0.05 * i), ("retrieval_only", 1.1), ("maskedF", 0.85)):
            cells[m, t] = cell(f + 0.01 * i)
    for i, t in enumerate(regs):
        for m, f in (("pairrf_F", 0.7), ("pairrf_core", 0.75), ("pairrf_direct", 0.95)):
            cells[m, t] = cell(f + 0.02 * i)
    base = mt.pairwise(cells, TASKS, ["F", "knn", "mlp"], mt.SEEDS)
    more = mt.pairwise(cells, TASKS, ["F", "knn", "mlp", "maskedF", "retrieval_only"], mt.SEEDS)
    most = mt.pairwise(cells, TASKS, ["F", "knn", "mlp", "maskedF", "retrieval_only", *mt.PAIRRF], mt.SEEDS)
    key = lambda r: (r["scope"], r["reference"], r["A"], r["B"])  # noqa: E731
    b = {key(r): r for r in base}
    m = {key(r): r for r in more}
    assert set(b) <= set(m)
    for k, r in b.items():
        assert m[k]["holm_family_size"] == r["holm_family_size"], k
        assert repr(m[k]["p_holm"]) == repr(r["p_holm"]), k
    assert b["regression", "knn", "F", "knn"]["holm_family_size"] == 2 and math.isfinite(b["regression", "knn", "F", "knn"]["p"])
    abl = [r for r in more if r["reference"] == "F_ablation" and r["scope"] == "regression"]
    assert {(r["A"], r["B"]) for r in abl} == {("F", "maskedF"), ("F", "retrieval_only")}
    assert all(r["holm_family_size"] == 2 for r in abl)
    assert not any(r["reference"] in ("knn", "F") and {r["A"], r["B"]} & {"maskedF", "retrieval_only"} for r in more)
    # pair-RF columns: the main and F_ablation families keep their p_holm; pairrf families are adjusted on their own
    k_most = {key(r): r for r in most}
    for k, r in m.items():
        assert repr(k_most[k]["p_holm"]) == repr(r["p_holm"]) and k_most[k]["holm_family_size"] == r["holm_family_size"], k
    prf = [r for r in most if r["reference"] == "pairrf" and r["scope"] == "regression"]
    assert {r["B"] for r in prf} == {"F", "knn", "mlp"} and all(r["holm_family_size"] == 3 for r in prf)
    pab = [r for r in most if r["reference"] == "pairrf_ablation" and r["scope"] == "regression"]
    assert {r["B"] for r in pab} == {"pairrf_core", "pairrf_direct", "retrieval_only"}
    assert all(r["holm_family_size"] == 3 for r in pab)
    assert not any(r["reference"] in ("knn", "F", "F_ablation") and {r["A"], r["B"]} & set(mt.PAIRRF) for r in most)


def test_refit_check_uses_development_seeds_only(runs, tmp_path):
    t = "classification__tabarena_363702"
    for cid, ve in (("good", 0.1), ("bad", 0.2)):
        for s in (20, 21):
            trial_unit("baselines_r760", t, "knn", cid, s, None, stage="refit", val_error=ve)
    trial_unit("baselines_r760", t, "knn", "bad", 22, None, stage="refit", val_error=0.2)  # stray seed, one candidate
    for s in mt.SEEDS:
        trial_unit("handoff_allcaseF_r760", t, "knn", "good", s, 0.9)
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1)
    sel = next(x for x in mt.load_lines(out / "units.jsonl") if x["kind"] == "selection")
    assert sel["selection_check"] == "match" and sel["refit_seeds"] == [20, 21] and sel["refit_other_seed_units"] == 1


def test_subset_dump_into_default_out_is_refused(runs):
    (runs / "t1").mkdir()
    with pytest.raises(ValueError, match="force-subset"):
        mt.dump(runs, mt.DEFAULT_OUT, workers=1, tasks=["classification__iris"])


# ----------------------------------------------------------------------------- pair-RF columns (2026-12-01)

PAIRRF_TASKS = (("classification__iris", "iris", 30), ("regression__yacht", "yacht", 31), ("regression__diabets", "diabets", 89))


def pairrf_sha(seed: int, n: int) -> str:
    """The pair-RF tool's own split digest encoding (tools/t1_allcase_pair_rf.split_sha256: train/validation/test only)."""
    import hashlib
    sp = split(seed, n)
    return hashlib.sha256(json.dumps({k: sp[k] for k in ("train", "validation", "test")}, sort_keys=True).encode()).hexdigest()


def pairrf_unit(task: str, dirname: str, arm: str, family: str, seed: int, err: float, *, n: int = 30,
                sha: str | None = None) -> None:
    """A selected (eval / deval) unit as tools/t1_allcase_pair_rf.evaluate_selected records it: rec selection, rec row."""
    task_type = task.split("__", 1)[0]
    unit = f"{arm}_{'eval' if family == 'pair' else 'deval'}"
    key = records.key("handoff_pairrf_r760", "pairrf_v1", dirname, unit, f"s{seed}")
    cand, mode = ("l1", "res") if family == "pair" else ("d1", "final")
    chosen = dict(candidate=cand, mode=mode, unit="u", val_error=0.1, val_task_loss=0.2)
    row = dict(task=task, task_type=task_type, seed=seed, arm=arm, K=10, family=family,
               method="pair_random_forest" if family == "pair" else "direct_extra_trees", selected_candidate=cand,
               selected_mode=mode, selected_leaf=20, val_error=0.1, val_task_loss=0.2, unit=key.run_id,
               candidate_unit="u", core_hash="h", split_indices_sha256=sha or pairrf_sha(seed, n),
               test_retrieval_error=err + 0.01, test_ren_base_error=err + 0.02, test_topk_mass_mean=0.5,
               test_error=err, test_task_loss=err * err, test_n=n, test_helped=0, test_harmed=0)
    with tr.open_run(key, config={"kind": "test", "unit": unit}) as run:
        run.log_record("selection", dict(chosen=chosen, options=[chosen]))
        run.log_record("row", row)
        run.log_final({k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})


def pairrf_world(skip=()):
    """F rows, kNN trials and pair-RF units on iris (classification), yacht and diabetes (no F arm)."""
    for s in mt.SEEDS:
        for task, d, n in PAIRRF_TASKS:
            cls = task.startswith("classification")
            if task == "regression__diabets":
                row_unit(d, "tuned__aggregate_regression_combined", s, task, 0.6, n=n)
            else:
                row_unit(d, "tuned__F", s, task, float(np.float32(28 / 30)) if cls else 0.5, n=n)
            row_unit(d, "tuned__retrieval_only", s, task, 0.0, pre=float(np.float32(25 / 30)) if cls else 0.9, n=n)
            trial_unit("baselines_r760", task, "knn", "k", s, 27 / 30 if cls else 0.8, n=n)
            units = [("core", "pair", 2 / 30 if cls else 0.45 + s / 1000), ("core", "direct", 0.7)]
            if task != "regression__diabets":
                units += [("F", "pair", 1 / 30 if cls else 0.4), ("F", "direct", 3 / 30 if cls else 0.7)]
            for arm, fam, err in units:
                if (task, arm, fam) not in skip:
                    pairrf_unit(task, d, arm, fam, s, err, n=n)


def test_pairrf_columns_and_diabets_fallback(runs, tmp_path):
    pairrf_world()
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1, include_ro=True, include_pairrf=True)
    lines = mt.load_lines(out / "units.jsonl")
    assert sum(x["kind"] == "pairrf" for x in lines) == 3 * (3 + 3 + 2)  # core_deval is read on diabetes only
    rep = mt.report(out, include_pairrf=True)
    c = cells_of(out)
    iris, yacht, diab = (t for t, _, _ in PAIRRF_TASKS)
    assert [c["pairrf_F", iris][f"wrong_s{s}"] for s in mt.SEEDS] == ["1"] * 3
    assert float(c["pairrf_F", iris]["mean"]) == pytest.approx(1 / 30) and c["pairrf_F", iris]["n_test"] == "30;30;30"
    assert float(c["pairrf_core", iris]["mean"]) == pytest.approx(2 / 30)
    assert c["pairrf_direct", iris]["wrong_s51"] == "3" and c["pairrf_F", iris]["selected_cid"] == "l1/res"
    assert float(c["pairrf_F", yacht]["mean"]) == pytest.approx(0.4) and c["pairrf_F", yacht]["wrong_s50"] == ""
    # diabetes: no F arm, the core arm stands for F (pair RF and the direct control)
    assert float(c["pairrf_F", diab]["mean"]) == pytest.approx(0.501)
    assert c["pairrf_F", diab]["err_s52"] == c["pairrf_core", diab]["err_s52"]
    assert float(c["pairrf_direct", diab]["mean"]) == pytest.approx(0.7) and c["pairrf_F", diab]["complete"] == "True"
    assert len(rep["units_without_split_digest"]) == 3 * 8  # the pair-RF digest has another encoding
    p = pair(out, "all", "pairrf_F", "F")
    assert p["reference"] == "pairrf" and p["wtl"] == "3/0/0" and p["tasks_paired"] == "3"
    assert pair(out, "classification", "pairrf_F", "pairrf_core")["wtl"] == "1/0/0"
    assert pair(out, "regression", "pairrf_F", "pairrf_core")["wtl"] == "1/1/0"  # diabetes: same unit, a tie
    fams = {(r["scope"], r["reference"]): int(r["holm_family_size"]) for r in csv.DictReader(open(out / "pairwise.csv"))}
    assert set(r["B"] for r in csv.DictReader(open(out / "pairwise.csv")) if r["reference"] == "pairrf_ablation") \
        == {"pairrf_core", "pairrf_direct", "retrieval_only"}
    assert ("all", "pairrf") in fams and ("all", "pairrf_ablation") in fams
    rk = {(r["rank_set"], r["method"]): r for r in csv.DictReader(open(out / "ranks.csv"))}
    assert ("R29_pairrf", "pairrf_F") in rk and ("R29_pairrf", "F") not in rk and ("R24_pairrf", "tabpfn") in rk
    assert ("R29", "pairrf_F") not in rk
    md = (out / "main_table.md").read_text()
    assert "NN-kNN + pair-RF (F retrieval)" in md and "Direct ExtraTrees control" in md and "R29_pairrf" in md
    assert "Diabetes has no F arm" in md


def test_pairrf_flag_off_leaves_outputs_identical_and_cache_is_reused(runs, tmp_path):
    pairrf_world()
    plain, withrf = tmp_path / "plain", tmp_path / "withrf"
    first = mt.dump(runs, plain, workers=1, include_ro=True)
    mt.report(plain)
    mt.dump(runs, withrf, workers=1, include_ro=True, include_pairrf=True)
    mt.report(withrf)  # flag off in the report: pair-RF lines are ignored
    for name in ("main_table.md", "cells.csv", "pairwise.csv", "ranks.csv", "coverage.csv", "units_not_complete.csv"):
        assert (plain / name).read_bytes() == (withrf / name).read_bytes(), name
    # the earlier cache is reused: only the new pair-RF units are read
    again = mt.dump(runs, plain, workers=1, include_ro=True, include_pairrf=True)
    assert (again["cached"], again["read"]) == (first["units"], 24)
    on = mt.report(plain, include_pairrf=True)
    off_rows = {(r["scope"], r["reference"], r["A"], r["B"]): r for r in csv.DictReader(open(withrf / "pairwise.csv"))}
    for r in on["pairwise"]:
        k = (r["scope"], r["reference"], r["A"], r["B"])
        if r["reference"] in ("knn", "F", "F_ablation"):
            assert repr(float(off_rows[k]["p_holm"])) == repr(r["p_holm"]) or (
                math.isnan(float(off_rows[k]["p_holm"])) and math.isnan(r["p_holm"])), k


def test_pairrf_missing_arm_in_coverage_and_checks(runs, tmp_path):
    pairrf_world(skip={("regression__yacht", "core", "pair")})
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1, include_pairrf=True)
    mt.report(out, include_pairrf=True)
    cov = {(r["scope"], r["method"]): r for r in csv.DictReader(open(out / "coverage.csv"))}
    assert cov["all", "pairrf_core"]["missing_tasks"].split(";").count("regression__yacht") == 1
    assert "regression__yacht" not in cov["all", "pairrf_F"]["missing_tasks"].split(";")
    assert cov["all", "pairrf_F"]["complete"] == "3" and cov["all", "pairrf_core"]["complete"] == "2"
    md = (out / "main_table.md").read_text()
    assert "| NN-kNN + pair-RF (core retrieval) | 2/29 |" in md
    lines = mt.load_lines(out / "units.jsonl")
    one = next(x for x in lines if x["kind"] == "pairrf" and x["method"] == "pairrf_F" and x["seed"] == 50
               and x["task"] == "classification__iris")
    # n_test is checked against the other methods
    with pytest.raises(ValueError, match="splits disagree"):
        mt.build([x for x in lines if x is not one] + [dict(one, n_test=31, fields={**one["fields"], "test_error": 1 / 31})],
                 TASKS)
    # the pair-RF digests must agree between the pair-RF units of a (task, seed)
    with pytest.raises(ValueError, match="pair-RF digests"):
        mt.build([x for x in lines if x is not one] + [dict(one, split_sha256_pairrf="0" * 64)], TASKS)
    # a unit of another arm under a pair-RF column is refused
    with pytest.raises(ValueError, match="arm/family"):
        mt.build([x for x in lines if x is not one] + [dict(one, arm="core")], TASKS)


def test_exclude_tasks_recomputes_without_them(runs, tmp_path):
    pairrf_world()
    for s in mt.SEEDS:
        for z in ("classification__zebra", "classification__zebra_special"):
            row_unit(z.split("__")[1], "tuned__F", s, z, float(np.float32(29 / 30)))
            trial_unit("baselines_r760", z, "knn", "k", s, 20 / 30)
    out = tmp_path / "out"
    mt.dump(runs, out, workers=1, include_pairrf=True)
    full = mt.report(out, include_pairrf=True)
    ex = mt.report(out, include_pairrf=True, exclude_tasks=["classification__zebra_special", "classification__zebra"])
    sub = out / "excl_zebra+zebra_special"
    assert (sub / "main_table.md").is_file() and ex["excluded_tasks"] == ["classification__zebra", "classification__zebra_special"]
    assert pair(out, "all", "F", "knn")["tasks_paired"] == "5" and pair(sub, "all", "F", "knn")["tasks_paired"] == "3"
    assert pair(sub, "all", "F", "knn")["tasks_in_scope"] == "27"
    assert not any("zebra" in r["task"] for r in csv.DictReader(open(sub / "cells.csv")))
    rk = {(r["rank_set"], r["method"]): r for r in csv.DictReader(open(sub / "ranks.csv"))}
    assert rk["R29_pairrf", "pairrf_F"]["tasks_in_scope"] == "27"
    assert "Tasks excluded: classification__zebra, classification__zebra_special" in (sub / "main_table.md").read_text()
    assert (out / "main_table.md").read_text() != (sub / "main_table.md").read_text()
    assert len(full["pairwise"]) == len(ex["pairwise"])
    mt.report(out, exclude_tasks=["classification__zebra"], exclude_tag_="noz")
    assert (out / "excl_noz" / "pairwise.csv").is_file()
    with pytest.raises(ValueError, match="unknown task"):
        mt.report(out, exclude_tasks=["classification__nope"])
