"""Native-input baselines 2026-12-08 (configs/t1/native_baselines_20261208/): model/t1/native_baselines.py and
tools/t1_native_baselines.py (exploratory, our choice, not a PI decision). Configs equal the recorded grids and
splits; raw rows reproduce make_splits' tensors; CatBoost gets cat_features and NaN; TabM gets quantile-normal numerics,
PLE and categorical codes fitted on training rows only; the recorded job protocol end to end with reload and resume;
the summary statistics, rank sets and the not-applicable fill; job list and r760 unit paths.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.t1 import data as data_module  # noqa: E402
from model.t1 import native_baselines as nb  # noqa: E402
from model.t1 import records  # noqa: E402
from tools import t1_native_baselines as tnb  # noqa: E402

SPLITS = dict(test_frac=.2, val_frac=.2, maint_frac=0.0, reg_cohort_bins=5)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _frame(task, n=150, seed=0, missing=True):
    """3 numeric columns (one with NaN), a 5-category column with NaN (target-related), a binary category column."""
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, 5, n)
    a = rng.normal(size=n)
    frame = pd.DataFrame({"a": a, "b": rng.exponential(size=n), "c": rng.integers(0, 2, n).astype(float),
                          "k": np.array(list("vwxyz"), dtype=object)[cat],
                          "s": np.array(["p", "q"], dtype=object)[rng.integers(0, 2, n)]})
    if missing:
        frame.loc[rng.choice(n, 10, replace=False), "b"] = np.nan
        frame.loc[rng.choice(n, 8, replace=False), "k"] = None
    if task == "classification":
        y = ((cat + (a > 0)) % 3).astype(np.int64)
    else:
        y = (a - 0.5 * cat + 0.1 * rng.normal(size=n)).astype(np.float32)
    return frame, np.asarray(y)


def _patch(monkeypatch, task, **kw):
    X, y = _frame(task, **kw)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return X, y


# --------------------------------------------------------------------------- configs


def test_configs_copy_the_recorded_grids_splits_and_budget():
    assert tnb.main(["configs", "--check"]) == 0
    tasks = tnb.all_tasks()
    assert len(tasks) == 29 and sum(v["group"] == "transfer" for v in tasks.values()) == 9
    for name in tnb.CONFIGS:
        mine = yaml.safe_load((tnb.PACK / f"{name}.yaml").read_text())
        rec = yaml.safe_load((tnb.SOURCE_PACK / f"{name}.yaml").read_text())
        src = yaml.safe_load(tnb.SOURCE_GRID[name.split("_")[0]].read_text())
        for k in ("datasets", "splits", "development_seeds", "evaluation_seeds", "screen_epochs", "screen_patience",
                  "refit_epochs", "refit_patience", "finalists", "torch_threads"):
            assert mine[k] == rec[k], (name, k)
        assert mine["grids"]["catboost_native"] == src["grids"]["catboost"]
        assert mine["grids"]["tabm_native"] == src["grids"]["tabm"]
        assert mine["grids"]["modernnca_q"] == rec["grids"]["modernnca"]
        assert src["screen_epochs"] == mine["screen_epochs"] and src["refit_epochs"] == mine["refit_epochs"]
        assert src["development_seeds"] == mine["development_seeds"] and src["finalists"] == mine["finalists"]
        for fam in nb.FAMILIES:
            from tools.t1_grid_search import expand_grid
            assert len(expand_grid(mine["grids"][fam])) == 32
    from tools import t1_paper_main_table as tpm
    assert set(tasks) == set(tpm.load_tasks())
    assert tnb.DECLARED_CATEGORICAL <= set(tasks) and len(tnb.DECLARED_CATEGORICAL) == 11


# --------------------------------------------------------------------------- raw rows


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_raw_view_reproduces_make_splits_and_detects_other_rows(monkeypatch, task):
    X, y = _patch(monkeypatch, task)
    full = data_module.make_splits("fake", task, 50, **SPLITS)
    raw = nb.raw_view(full, 50)
    assert raw.numeric == ["a", "b", "c"] and raw.categorical == ["k", "s"]
    idx = full.meta["split_indices"]
    assert raw.train["a"].tolist() == X["a"].iloc[idx["train"]].tolist()
    assert raw.summary["numeric_missing_train"] > 0 and raw.summary["categorical_missing_train"] > 0
    shuffled = X.sample(frac=1.0, random_state=1).reset_index(drop=True)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (shuffled, y, {}))
    with pytest.raises(ValueError, match="do not reproduce"):
        nb.raw_view(full, 50)


def test_raw_view_of_an_array_task_is_all_numeric(monkeypatch):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(100, 4)).astype(np.float32), rng.normal(size=100).astype(np.float32)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    full = data_module.make_splits("fake", "regression", 51, **SPLITS)
    raw = nb.raw_view(full, 51)
    assert raw.categorical == [] and len(raw.numeric) == 4 and not raw.from_frame
    assert np.allclose(raw.train.to_numpy(), X[full.meta["split_indices"]["train"]])


# --------------------------------------------------------------------------- catboost_native


def _data(full, raw, test=False):
    d = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
             classes=full.num_classes, raw=raw)
    return d


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_catboost_native_uses_cat_features_and_nan(monkeypatch, task):
    from tools import t1_grid_search as gs
    _patch(monkeypatch, task)
    full = data_module.make_splits("fake", task, 50, **SPLITS)
    raw = nb.raw_view(full, 50)
    params = dict(depth=4, learning_rate=0.1, l2_leaf_reg=1.0, random_strength=0.0, iterations=50)
    model, info = nb.fit("catboost_native", params, _data(full, raw), 50, 2, 10, gs.numeric_metrics)
    assert info["catboost_cat_feature_indices"] == [3, 4]
    frame = model.frame(raw.train, raw.numeric, raw.categorical)
    assert frame["n1"].isna().any()  # NaN left to CatBoost
    assert (frame["c0"] == nb.MISSING).any()  # a missing category is its own category
    p = nb.predict(model, None, raw.test)
    assert p.shape == ((len(full.y_test), 3) if task == "classification" else (len(full.y_test),))
    unseen = raw.test.copy()
    unseen.loc[0, "k"] = "never-seen"
    assert np.isfinite(nb.predict(model, None, unseen)).all()


# --------------------------------------------------------------------------- tabm_native


def test_tabm_preprocessor_is_fitted_on_training_rows_only():
    X, _ = _frame("regression")
    X["const"] = 1.0
    numeric = ["a", "b", "c", "const"]
    tr, other = X.iloc[:100].reset_index(drop=True), X.iloc[100:].reset_index(drop=True)
    pre = nb.TabMPreprocessor(numeric, ["k", "s"], 7).fit(tr)
    pre2 = nb.TabMPreprocessor(numeric, ["k", "s"], 7).fit(tr)
    shifted = other.copy()
    shifted["a"] = shifted["a"] * 100.0
    a1, _ = pre.transform(other)
    pre.transform(shifted)
    a2, _ = pre.transform(other)
    assert torch.equal(a1, a2) and torch.equal(pre2.transform(other)[0], a1)
    assert pre.d_num == 3 and pre.summary()["dropped_constant"] == 1  # the constant column is dropped
    xn, xc = pre.transform(tr)
    assert abs(float(xn[:, 0].mean())) < 0.3 and 0.6 < float(xn[:, 0].std()) < 1.4  # quantile-normal
    assert not torch.isnan(xn).any()
    levels = pre.levels[0]
    assert nb.MISSING in levels and pre.cardinalities == [len(levels) + 1, 3]
    assert int(xc.max(0).values[0]) < len(levels)  # training rows never use the spare code
    unseen = other.copy()
    unseen.loc[0, "k"] = "never-seen"
    assert int(pre.transform(unseen)[1][0, 0]) == len(levels)
    assert pre.transform(other)[1].dtype == torch.long


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_tabm_native_fits_with_ple_and_categoricals(monkeypatch, task):
    from rtdl_num_embeddings import PiecewiseLinearEmbeddings
    from tools import t1_grid_search as gs
    _patch(monkeypatch, task)
    full = data_module.make_splits("fake", task, 50, **SPLITS)
    raw = nb.raw_view(full, 50)
    params = dict(d_block=64, n_blocks=1, lr=0.003, weight_decay=0.0, k=8)
    model, info = nb.fit("tabm_native", params, _data(full, raw), 50, 3, 1, gs.numeric_metrics)
    assert isinstance(model.net.num_module, PiecewiseLinearEmbeddings)
    assert model.net.cat_module is not None and info["inputs"]["cat_cardinalities"][1] == 3
    assert info["n_bins"] == 48 and 1 <= info["epochs_run"] <= 3
    p = nb.predict(model, None, raw.test)
    if task == "classification":
        assert p.shape == (len(full.y_test), 3) and np.allclose(p.sum(1), 1, atol=1e-5)
    else:
        assert p.shape == (len(full.y_test),)
    again, _ = nb.fit("tabm_native", params, _data(full, raw), 50, 3, 1, gs.numeric_metrics)
    assert np.array_equal(nb.predict(again, None, raw.test), p)  # deterministic for a seed


# --------------------------------------------------------------------------- modernnca_q


def test_modernnca_q_transforms_the_numeric_block_only(monkeypatch):
    _patch(monkeypatch, "classification", missing=False)
    full = data_module.make_splits("fake", "classification", 50, **SPLITS)
    q = nb.QuantileNumeric(3, 50).fit(full.X_train)
    out = q.transform(full.X_val)
    assert torch.equal(out[:, 3:], full.X_val[:, 3:])
    assert not torch.allclose(out[:, :3], full.X_val[:, :3])
    assert torch.equal(nb.QuantileNumeric(0, 50).fit(full.X_train).transform(full.X_val), full.X_val)


# --------------------------------------------------------------------------- the job end to end


def _config(tmp_path, task):
    cfg = tnb.build_configs()["legacy_classification"]
    cfg = dict(cfg, development_seeds=[20, 21], evaluation_seeds=[50], screen_epochs=2, screen_patience=1,
               refit_epochs=3, refit_patience=1, finalists=3, splits=SPLITS,
               datasets=[dict(name="fake", task_type=task)],
               grids={"catboost_native": dict(depth=[4], learning_rate=[0.1, 0.3], l2_leaf_reg=[1.0, 3.0],
                                              random_strength=[0.0], iterations=[30]),
                      "tabm_native": dict(d_block=[32], n_blocks=[1], lr=[0.003, 0.01], weight_decay=[0.0, 0.001],
                                          k=[4]),
                      "modernnca_q": dict(dim=[16], n_blocks=[0], dropout=[0.1], lr=[0.01, 0.001],
                                          sample_rate=[0.3, 0.5], d_block=[16], weight_decay=[0.0002],
                                          temperature=[1.0], n_frequencies=[8], frequency_scale=[0.0443],
                                          d_embedding=[4])})
    path = tmp_path / f"{task}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_job_records_reloads_resumes_and_summarises(tmp_path, monkeypatch, request, task):
    from model.common.tracking import iter_runs, load_run, load_state
    from tools import t1_grid_search as gs
    from tools import t1_paper_main_table as tpm
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    (tmp_path / "runs").mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    _patch(monkeypatch, task)
    path = _config(tmp_path, task)
    key = f"{task}__fake"
    for fam in nb.FAMILIES:
        with _quiet():
            res = tnb.run_job(path, "fake", fam, "A", tmp_path / "grid")
        assert res["status"] == "completed"
        sel = json.loads((tmp_path / "grid" / key / fam / "selection.json").read_text())
        assert sel["test_stream_used"] is False
        units = list(iter_runs(tmp_path / "runs/t1/A" / key / fam / "evaluation"))
        assert len(units) == 1
        run = load_run(units[0].path)
        row = records.unordered(run.record("trial"))
        assert row["native_recipe"] == nb.RECIPE and row["status"] == "completed"
        if fam != "modernnca_q":
            assert row["native_inputs"]["n_categorical"] == 2
        model = gs.trial_model(units[0].path)
        full = data_module.make_splits("fake", task, 50, **SPLITS)
        assert torch.equal(load_state(units[0].path, "data")["X_test"], full.X_test)
        frame = nb.raw_view(full, 50).test if fam != "modernnca_q" else None
        assert np.array_equal(np.asarray(nb.predict(model, full.X_test, frame), dtype=np.float64),
                              np.asarray(run.array("test_prediction"), dtype=np.float64))
    # resume: every unit is complete, so nothing is fitted again
    (tmp_path / "grid" / key / "tabm_native" / "completed.json").unlink()
    monkeypatch.setattr(nb, "fit", lambda *a, **k: (_ for _ in ()).throw(AssertionError("refitted")))
    with _quiet():
        assert tnb.run_job(path, "fake", "tabm_native", "A", tmp_path / "grid")["status"] == "completed"
    with pytest.raises(SystemExit):
        tnb.run_job(path, "nope", "tabm_native", "A", tmp_path / "grid")
    with pytest.raises(SystemExit):
        tnb.run_job(path, "fake", "catboost", "A", tmp_path / "grid")
    # summary readers on these units: dump-format lines, refit check, split digests through tpm.build
    monkeypatch.setattr(tnb, "SEEDS", (50,))
    tasks = {key: {"task_type": task, "group": "legacy"}}
    lines, comp, inputs = tnb.unit_lines("A", tasks)
    assert len(lines) == 3 and all(c["status"] == "ok" for c in comp), comp
    cells, not_complete, _, _ = tpm.build(lines, tasks, (50,))
    assert not not_complete and {m for m, _ in cells} == set(nb.FAMILIES)
    assert inputs[key]["catboost_native"]["n_categorical"] == 2


# --------------------------------------------------------------------------- statistics, ranks, fill


def _cells(values: dict, task_type: dict, n=100):
    cells = {}
    for (m, t), errs in values.items():
        cells[m, t] = {}
        for s, e in zip((50, 51, 52), errs):
            w = round(e * n) if task_type[t] == "classification" else None
            cells[m, t][s] = {"err": (w / n) if w is not None else e, "raw": e, "wrong": w, "n": n, "split": None}
    return cells


def test_analyse_fill_and_rank_sets():
    tasks = {"classification__a": {"task_type": "classification", "group": "legacy"},
             "regression__b": {"task_type": "regression", "group": "legacy"},
             "classification__tabarena_363702": {"task_type": "classification", "group": "transfer"},
             "classification__zebra": {"task_type": "classification", "group": "legacy"}}
    tt = {t: v["task_type"] for t, v in tasks.items()}
    methods = [tnb.PAIRRF, *tnb.RECORDED, *nb.FAMILIES]
    values = {}
    for i, t in enumerate(tasks):
        for j, m in enumerate(methods):
            if (m, t) in tnb.NOT_APPLICABLE:
                continue
            values[m, t] = [0.1 + 0.01 * j + 0.001 * i] * 3
    # native catboost better than recorded on every task
    for t in tasks:
        values["catboost_native", t] = [0.05] * 3
    cells = _cells(values, tt)
    filled = tnb.fill_not_applicable(cells)
    assert filled == ["modernnca_q classification__tabarena_363702 = modernnca"]
    assert cells["modernnca_q", "classification__tabarena_363702"][50]["err"] == cells["modernnca", "classification__tabarena_363702"][50]["err"]
    res = tnb.analyse(cells, tasks, {"classification__tabarena_363702"})
    row = next(r for r in res["primary"] if r["scope"] == "all" and r["A"] == "catboost_native")
    assert row["wtl"] == "4/0/0" and row["gmr"] < 1 and row["holm_family_size"] <= 3
    cat = next(r for r in res["primary"] if r["scope"] == "categorical" and r["A"] == "catboost_native")
    assert cat["tasks_paired"] == 1
    nz = next(r for r in res["primary"] if r["scope"] == "all_no_zebra" and r["A"] == "catboost_native")
    assert nz["tasks_paired"] == 3
    names = {r["rank_set"] for r in res["ranks"]}
    assert {"R29_F=pairrf", "R29_F=pairrf_native", "R29_F=pairrf_native_cb_tabm", "R29_F=pairrf_both",
            "R29_F=pairrf_no_zebra", "R29_F=pairrf_native_no_zebra"} <= names
    nat = {r["method"]: r["mean_rank"] for r in res["ranks"] if r["rank_set"] == "R29_F=pairrf_native"}
    assert "catboost" not in nat and nat["catboost_native"] == 1.0
    tie = next(r for r in res["primary"] if r["scope"] == "all" and r["A"] == "modernnca_q")
    assert tie["ties"] >= 1  # the filled task ties exactly


# --------------------------------------------------------------------------- jobs and paths


def test_job_list_and_r760_unit_paths(tmp_path):
    from model.common.tracking import MAX_PATH
    assert tnb.main(["jobs", "--out", str(tmp_path / "jobs_r760_1.jsonl")]) == 0
    jobs = [json.loads(x) for x in (tmp_path / "jobs_r760_1.jsonl").read_text().splitlines()]
    assert len(jobs) == 29 * 3 - 1 and len({j["name"] for j in jobs}) == len(jobs)
    for j in jobs:
        assert set(j) == {"name", "cwd", "argv", "log", "est_seconds", "mem_gb"}
        assert "--study" in j["argv"] and j["argv"][j["argv"].index("--study") + 1] == tnb.DEFAULT_STUDY
        assert (REPO / j["argv"][3]).is_file()
    assert not any("tabarena_363702__modernnca_q" in j["name"] for j in jobs)
    assert tnb.main(["jobs", "--phase", "2", "--out", str(tmp_path / "jobs_r760_2.jsonl")]) == 0
    root = tmp_path / "r"
    root.mkdir()
    units = [(t, f, "evaluation", "0" * 16, "s52") for t in tnb.all_tasks() for f in nb.FAMILIES]
    longest = max(records.event_path_length(tnb.DEFAULT_STUDY, *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20


def test_declaration_states_the_choice_and_budget_table():
    text = (tnb.PACK / "DECLARATION.md").read_text()
    assert "exploratory, our choice, not a pi decision" in text.lower()
    for fam in ("catboost_native", "tabm_native", "modernnca_q", "NN-kNN", "pair-RF", "kNN", "MLP", "RF", "Linear"):
        assert fam in text
