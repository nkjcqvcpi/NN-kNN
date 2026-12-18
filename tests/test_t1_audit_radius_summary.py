"""Synthetic run records for radius selection. No fits or data downloads."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from model.common import tracking
from model.t1 import records, sota_gap as sg
from tools import t1_audit_radius as radius
from tools import t1_audit_radius_summary as summary
from tools import t1_sota_stage2 as s2

CLS, REG = "classification__iris", "regression__yacht"


@pytest.fixture
def units(monkeypatch):
    store = {}
    for stem in (CLS, REG):
        for seed in sg.EVAL_SEEDS:
            old = s2.declared("aca_eval", stem)
            for i, (cid, p) in enumerate(old + radius.options(stem)):
                fresh = i >= len(old)
                key = (radius.unit_key("new", stem, cid, seed) if fresh else
                       s2.unit_key("old", "aca_eval", stem, cid, seed))
                # First new entry wins on both validation halves but is wrong on
                # both test rows. Other new entries are last on validation.
                err = 0.0 if i == 32 else (i + 1) / 40
                half = dict(err=err, loss=err, n=2)
                scores = dict(A=half, B=half, test=dict(err=1.0 if i == 32 else 0.0))
                row = dict(task=stem, candidate_id=cid, seed=seed, split_sha256="split",
                           split_sha256_trvt="trvt", n_test=2, best_epoch=3, epochs_run=4,
                           radius=dict(B=1., scale=1., k=5, tau=.125, divisor=8.))
                if stem == CLS:
                    y = np.array([0, 1])
                    pred = np.eye(2)[::-1] if i == 32 else np.array([[.55, .45], [.45, .55]])
                else:
                    y = np.array([1., 2.])
                    pred = (y + (6 if i == 32 else 1))[:, None]
                arrays = dict(test_prediction=pred, test_target=y, validation_target=np.tile(y, 2))
                data = dict(row=row, scores=scores)
                store[key] = SimpleNamespace(config=dict(parameters=p, split_sha256="split", k=5,
                                                         epochs=300, patience=40, early_stop_rows="A"),
                                             record=data.__getitem__, array=arrays.__getitem__, arrays=arrays)
    monkeypatch.setattr(tracking, "load_unit", lambda key, **kwargs: store.get(key))
    return store


def test_fixed_and_combined_arms(units):
    tables = summary.task_rows("new", "old", CLS)
    assert len(tables["cells"]) == 13 * 3
    assert len(tables["chosen"]) == 25 * 3
    per = {r["arm"]: r for r in tables["per_task"]}
    assert per["radius_pick1"]["accuracy_mean"] == 0
    assert per["radius_raw_s1"]["reference"] == "fixed_raw_s1"
    assert per["radius_raw_s1"]["delta_error"] == 1
    assert per["radius_raw_s1"]["accuracy_delta_pp"] == pytest.approx(-100.)
    assert per["combined_top5"]["test_error_mean"] == 1  # mean probabilities beats majority vote
    assert per["aca_eval_top5"]["test_error_mean"] == 0
    old = [c for c, _ in s2.declared("aca_eval", CLS)]
    new = radius.options(CLS)[0][0]
    cells = {r["arm"]: r for r in tables["cells"] if r["seed"] == 50}
    assert cells["aca_eval_pick1"]["members"] == old[0]
    assert cells["combined_pick1"]["members"] == new
    assert cells["combined_top5"]["members"].split("+") == [new] + old[:4]
    assert cells["combined_top5"]["n_radius"] == 1
    assert cells["matched_pick1"]["members"] == new
    assert cells["matched_top5"]["reference"] == "aca_eval_top5"
    for r in tables["chosen"]:
        if r["arm"].startswith("fixed_"):
            assert (r["tau"], r["lr_case"], r["source_study"]) == (.25, .01, "old")
            assert r["arm"] == f"fixed_{r['representation']}_s{r['glocal_fw_set_num']}"
        if r["source_study"] == "new":
            assert (r["B"], r["tau"], r["divisor"]) == (1., .125, 8.)


def test_ties_keep_round9_first_and_regression_averages_values(units):
    key = radius.unit_key("new", REG, radius.options(REG)[0][0], 50)
    scores = units[key].record("scores")
    scores["A"] = scores["B"] = dict(err=.025, loss=.025, n=2)
    per = {r["arm"]: r for r in summary.task_rows("new", "old", REG)["per_task"]}
    assert per["combined_pick1"]["test_error_s50"] == 1.
    assert per["combined_pick1"]["test_error_s51"] == 6.
    assert per["combined_top5"]["test_error_mean"] == 2.
    assert per["combined_top5"]["accuracy_mean"] is None
    assert per["combined_top5"]["rmse_delta"] == pytest.approx(1.)


@pytest.mark.parametrize("fault", ["split", "test_target", "validation_target", "old", "new", "k", "tau"])
def test_mismatches_and_partial_grids_fail(units, fault):
    key = radius.unit_key("new", CLS, radius.options(CLS)[2][0], 50)
    if fault == "old":
        del units[s2.unit_key("old", "aca_eval", CLS, s2.declared("aca_eval", CLS)[-1][0], 50)]
    elif fault == "new":
        del units[key]
    elif fault == "split":
        units[key].record("row")["split_sha256_trvt"] = "other"
    elif fault == "k":
        units[key].config["k"] = 1
    elif fault == "tau":
        units[key].record("row")["radius"]["tau"] = 0.25
    else:
        units[key].arrays[fault] = units[key].arrays[fault][::-1]
    with pytest.raises(ValueError, match="mismatch|incomplete"):
        summary.seed_rows("new", "old", CLS, 50)


def test_cli_separate_and_full_output(units, monkeypatch, tmp_path):
    monkeypatch.setattr(records, "RESULTS", tmp_path)
    monkeypatch.setattr(summary.tsg, "stems", lambda: (CLS, REG))
    args = ["--root", str(tmp_path), "--study", "new", "--baseline-study", "old"]
    assert summary.main(args + ["--tasks", CLS]) == 0
    out = tmp_path / "t1" / "new"
    assert not (out / "cells.csv").exists()
    assert summary.main(args) == 0
    for table in ("cells.csv", "per_task.csv", "chosen.csv"):
        with (out / table).open(newline="") as fh:
            full = list(csv.DictReader(fh))
        with (out / "by_task" / CLS / table).open(newline="") as fh:
            part = list(csv.DictReader(fh))
        assert {r["task"] for r in full} == {CLS, REG}
        assert part == [r for r in full if r["task"] == CLS]


def test_overview_groups_zebra_separately():
    tables = dict(cells=[], per_task=[])
    for t in summary.tsg.stems():
        cls = t.startswith("classification__")
        for arm in ("old", "new"):
            gain = arm == "new" and t in s2.ZEBRA_TASKS
            err = 0. if gain else .2
            tables["per_task"].append(dict(arm=arm, task=t, test_error_mean=err,
                                           reference="old" if arm == "new" else None))
            for s in sg.EVAL_SEEDS:
                tables["cells"].append(dict(arm=arm, task=t, seed=s, n=10, test_error=err,
                                            wrong=int(10 * err) if cls else None))
    rows = {r["arm"]: r for r in summary.overview(tables)}
    assert rows["new"]["acc14"] > rows["old"]["acc14"]
    assert rows["old"]["acc12"] == rows["new"]["acc12"] == 80.
    assert rows["new"]["noz27_wtl"] == "0/27/0"
    assert rows["new"]["all29_wtl"] == "2/27/0"
    assert rows["new"]["rmse_delta"] == 0.
    assert rows["new"]["accuracy_delta_pp"] == pytest.approx(40/14)
