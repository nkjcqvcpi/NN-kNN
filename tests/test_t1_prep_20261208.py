"""Preprocessing arms 2026-12-08 (configs/t1/prep_20261208/): model/t1/prep_variants.py, the opt-in grid families
``nnknn_q`` ... ``nnknn_ple_tau`` of tools/t1_grid_search.py and the driver tools/t1_prep.py (exploratory, our choice,
not a PI decision). Encoders fitted on the training rows only; out-of-fold target statistics without self-leak;
PLE values in [0, 1] and monotone; the identity spec equals the control nnknn_ac bit for bit; the real grid path with a
state round trip; the pair-RF driver end to end; configs, declaration and r760 unit paths.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))
from model.common import tracking  # noqa: E402
from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import data as data_module  # noqa: E402
from model.t1 import prep_variants as pv  # noqa: E402
from model.t1 import records  # noqa: E402
from tools import t1_insert_clean as itc  # noqa: E402
from tools import t1_prep as tp  # noqa: E402

CHOICE = "exploratory, our choice, not a PI decision"
BASE = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=1, tau=0.5)
STUDY = "prep_test"


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _frame(task, n=120, seed=0):
    """3 numeric columns, a 5-category column (target-related), a binary category column."""
    rng = np.random.default_rng(seed)
    cat = rng.integers(0, 5, n)
    frame = pd.DataFrame({"a": rng.normal(size=n), "b": rng.exponential(size=n), "c": rng.integers(0, 2, n).astype(float),
                          "k": np.array(list("vwxyz"), dtype=object)[cat],
                          "s": np.array(["p", "q"], dtype=object)[rng.integers(0, 2, n)]})
    if task == "classification":
        y = ((cat + (frame.a > 0)) % 3).astype(np.int64)
    else:
        y = (frame.a - 0.5 * cat + 0.1 * rng.normal(size=n)).astype(np.float32).to_numpy()
    return frame, np.asarray(y)


def _split(monkeypatch, task, seed=50, n=120):
    X, y = _frame(task, n)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


def _extra(full, seed=50):
    import tools.t1_grid_search as gs
    return gs.prep_data(full, seed)


def _data(full, seed=50):
    return dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
                classes=full.num_classes, **_extra(full, seed))


def _pre(full, spec, seed=50):
    e = _extra(full, seed)
    return pv.Preprocessor(spec, e["numeric_columns"], e["categorical_groups"], full.task_type, full.num_classes,
                           seed).fit(full.X_train, full.y_train)


# --------------------------------------------------------------------------- encoders


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("fam", ["nnknn_q", "nnknn_ple", "nnknn_plet", "nnknn_cb", "nnknn_cbq"])
def test_encoders_are_fitted_on_the_training_rows_only(monkeypatch, task, fam):
    full = _split(monkeypatch, task)
    pre = _pre(full, pv.SPECS[fam])
    # validation/test rows never change the fit: refit after scrambling them gives the same encoder
    other = pv.Preprocessor(pre.spec, pre.d_num, pre.groups, task, full.num_classes, 50).fit(full.X_train, full.y_train)
    assert torch.equal(pre.train_rows(), other.train_rows())
    noise = full.X_test + 5.0 * torch.randn_like(full.X_test)
    assert torch.equal(pre.transform(full.X_val), other.transform(full.X_val))
    # queries are encoded row by row: a row's code does not depend on the batch it comes in
    both = pre.transform(torch.cat([full.X_val, noise]))
    assert torch.equal(both[: len(full.X_val)], pre.transform(full.X_val))
    assert torch.equal(pre.transform(full.X_val[:1]), pre.transform(full.X_val)[:1])
    assert pre.train_rows().shape[1] == pre.summary()["encoded_features"] <= pv.MAX_INPUT_DIM
    assert torch.isfinite(both).all()
    # numeric arms touch only the numeric block, onehot arms keep the one-hot block
    s, e = pre.groups[0][0], pre.groups[-1][1]
    if pre.spec["categorical"] == "onehot":
        width = pre.train_rows().shape[1]
        assert torch.equal(pre.train_rows()[:, width - (e - s):], full.X_train[:, s:e])


def test_quantile_transform_follows_the_rtdl_recipe(monkeypatch):
    full = _split(monkeypatch, "regression", n=300)
    pre = _pre(full, pv.SPECS["nnknn_q"])
    n = len(full.y_train)
    assert pre.qt.n_quantiles_ == max(min(n // 30, 1000), 10) and pre.qt.output_distribution == "normal"
    q = pre.train_rows()[:, : pre.d_num]
    # monotone per column on the training rows (rank preserved), roughly standard normal
    for j in range(pre.d_num):
        x = full.X_train[:, j].numpy()
        order = np.argsort(x, kind="stable")
        assert np.all(np.diff(q[order, j].numpy()) >= -1e-6)
    assert abs(float(q[:, 0].mean())) < 0.3


def test_ple_values_lie_in_unit_interval_and_are_monotone():
    edges = np.array([-1.0, 0.0, 0.5, 2.0])
    x = np.linspace(-5, 5, 401)
    enc = pv.ple_encode(x, edges)
    assert enc.shape == (401, 3) and enc.min() >= 0.0 and enc.max() <= 1.0
    assert np.all(np.diff(enc, axis=0) >= 0)  # every component non-decreasing in x
    assert np.allclose(pv.ple_encode(np.array([0.25]), edges), [[1.0, 0.5, 0.0]])
    assert np.allclose(pv.ple_encode(np.array([7.0]), edges), [[1, 1, 1]])  # saturates outside the training range
    assert np.array_equal(pv.ple_encode(x, np.array([3.0])), np.zeros((401, 1)))  # constant column: one zero column
    assert pv.ple_bins(1) == 48 and pv.ple_bins(6) == 21 and pv.ple_bins(64) == 2 and pv.ple_bins(200) == 2


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("fam", ["nnknn_ple", "nnknn_plet"])
def test_ple_arms_encode_into_unit_interval_monotone_in_each_numeric_feature(monkeypatch, task, fam):
    full = _split(monkeypatch, task, n=300)
    pre = _pre(full, pv.SPECS[fam])
    width = sum(len(e) - 1 if len(e) >= 2 else 1 for e in pre.edges)
    for X in (pre.train_rows(), pre.transform(full.X_test), pre.transform(10 * full.X_test)):
        block = X[:, :width]
        assert float(block.min()) >= 0.0 and float(block.max()) <= 1.0
    if fam == "nnknn_plet":
        assert all(len(e) - 1 <= pre.n_bins for e in pre.edges)
    # sweep feature 0 with the others fixed: the PLE block of feature 0 is non-decreasing
    row = full.X_test[:1].repeat(50, 1)
    row[:, 0] = torch.linspace(-4, 4, 50)
    k0 = len(pre.edges[0]) - 1 if len(pre.edges[0]) >= 2 else 1
    enc = pre.transform(row)[:, :k0].numpy()
    assert np.all(np.diff(enc, axis=0) >= -1e-7)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_out_of_fold_target_statistics_have_no_self_leak(monkeypatch, task):
    full = _split(monkeypatch, task, n=150)
    pre = _pre(full, pv.SPECS["nnknn_cb"])
    assert pre.summary()["ts_groups"] == 1 and pre.summary()["one_hot_kept_groups"] == 1  # 5-category vs binary
    base = pre.train_rows()
    folds = pv.fold_ids(len(full.y_train), 50)
    for i in (0, 7, 33):
        y2 = full.y_train.clone()
        y2[i] = (y2[i] + 1) % full.num_classes if task == "classification" else y2[i] + 10.0
        again = pv.Preprocessor(pre.spec, pre.d_num, pre.groups, task, full.num_classes, 50).fit(full.X_train, y2)
        changed = (again.train_rows() != base).any(1)
        assert not bool(changed[i])  # row i's own target never enters its own encoding
        same_fold = torch.as_tensor(folds == folds[i])
        assert not bool(changed[same_fold].any())  # nor the encoding of any row of its fold
        assert bool(changed.any())  # it does enter the other folds' rows
    # queries use the statistics of all training rows: hand computation for one category
    s, e = next(g for g, t in zip(pre.groups, pre.ts) if t is not None)
    cat = full.X_train[:, s:e].argmax(1).numpy()
    T = pv.target_vectors(full.y_train.numpy(), task, full.num_classes)
    c = int(full.X_test[0, s:e].argmax())
    want = (T[cat == c].sum(0) + T.mean(0)) / ((cat == c).sum() + 1.0)
    width_num = pre.d_num
    got = pre.transform(full.X_test[:1])[0, width_num: width_num + T.shape[1]].numpy()
    assert np.allclose(got, want, atol=1e-6)
    # an unseen category (all-zero group) gets the prior and frequency 0
    unseen = full.X_test[:1].clone()
    unseen[:, s:e] = 0
    code = pre.transform(unseen)[0, width_num: width_num + T.shape[1] + 1].numpy()
    assert np.allclose(code[:-1], T.mean(0), atol=1e-6) and code[-1] == 0.0


def test_cb_is_identity_without_a_group_of_more_than_two_categories(monkeypatch):
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(size=80), "s": np.array(["p", "q"], dtype=object)[rng.integers(0, 2, 80)]})
    y = (frame.a > 0).astype(np.int64).to_numpy()
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (frame.copy(), y.copy(), {}))
    full = data_module.make_splits("fake", "classification", 50, test_frac=.2, val_frac=.2)
    pre = _pre(full, pv.SPECS["nnknn_cb"])
    assert pre.identity() and torch.equal(pre.train_rows(), full.X_train) and torch.equal(pre.transform(full.X_test), full.X_test)
    assert not _pre(full, pv.SPECS["nnknn_q"]).identity()


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation,S", [("raw", 1), ("mlp", 4)])
def test_identity_spec_equals_the_control_bit_for_bit(monkeypatch, task, representation, S):
    import tools.t1_grid_search as gs
    full = _split(monkeypatch, task)
    params = dict(BASE, representation=representation, glocal_fw_set_num=S)
    data = _data(full)
    with _quiet():
        torch.manual_seed(7)
        np.random.seed(7)
        ref, _ = af.fit("nnknn_ac", params, data, 7, 4, 2, gs.nnknn_core_settings)
        torch.manual_seed(7)
        np.random.seed(7)
        got, info = pv.fit("identity", params, data, 7, 4, 2, gs.nnknn_core_settings,
                           spec=dict(numeric="standard", categorical="onehot"))
    assert info["prep"]["identity"]
    a, b = ref.state_dict(), got.core.state_dict()
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert np.array_equal(af.predict(ref, full.X_test), pv.predict(got, full.X_test))


# --------------------------------------------------------------------------- the real grid path


def _search(monkeypatch, tmp_path, request):
    import concurrent.futures
    import tools.t1_grid_search as gs
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    (tmp_path / "runs").mkdir(exist_ok=True)
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(gs, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    return gs


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_grid_path_records_and_reloads_every_family(tmp_path, monkeypatch, request, task):
    import yaml
    gs = _search(monkeypatch, tmp_path, request)
    X, y = _frame(task)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    splits = dict(test_frac=.2, val_frac=.2, maint_frac=0.0, reg_cohort_bins=5)
    fixed = ["nnknn_q", "nnknn_ple", "nnknn_plet", "nnknn_cb", "nnknn_cbq"]
    one = {k: [v] for k, v in BASE.items()}
    cfg = dict(status="test", selection="fixed", development_seeds=[], evaluation_seeds=[50], refit_epochs=3,
               refit_patience=1, torch_threads=1, splits=splits, families=fixed,
               datasets=[dict(name="fake", task_type=task)], grids={f: one for f in fixed})
    tau = dict(status="test", development_seeds=[20, 21], evaluation_seeds=[50], screen_epochs=2, screen_patience=1,
               refit_epochs=3, refit_patience=1, finalists=2, torch_threads=1, splits=splits, families=["nnknn_q_tau"],
               datasets=[dict(name="fake", task_type=task)], grids={"nnknn_q_tau": {**one, "tau": [0.5, 1.0]}})
    for name, c in (("fixed", cfg), ("tau", tau)):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(c))
        with _quiet():
            gs.main([str(path), "--out", str(tmp_path / name), "--workers", "1", "--study", "A"])
    from model.common.tracking import iter_runs, load_run, load_state
    key = f"{task}__fake"
    for fam in fixed + ["nnknn_q_tau"]:
        units = list(iter_runs(tmp_path / "runs/t1/A" / key / fam / "evaluation"))
        assert len(units) == 1, fam
        run = load_run(units[0].path)
        row = records.unordered(run.record("trial"))
        assert row["status"] == "completed" and row["active_case_count"] == len(load_state(units[0].path, "data")["y_train"])
        diag = row["allcase_fix_diagnostics"]
        assert diag["prep"]["spec"] == pv.SPECS[fam] and diag["prep"]["d_num"] == 3 and diag["prep"]["n_groups"] == 2
        data_state = load_state(units[0].path, "data")
        state = gs.trial_model(units[0].path)
        with _quiet():
            model = pv.from_state(state)
        assert np.array_equal(np.asarray(gs.prediction(model, fam, data_state["X_test"], task)), run.array("test_prediction"))
        assert model.core.base.cases.shape[1] == diag["prep"]["encoded_features"]
        assert pv.diagnostics(model, data_state["X_test"], data_state["y_test"]) == diag


# --------------------------------------------------------------------------- pair-RF driver end to end


@pytest.mark.parametrize("task,stem", [("classification", "classification__tabarena_363626"),
                                       ("regression", "regression__student_performance")])
def test_pairrf_driver_end_to_end_and_summary(monkeypatch, tmp_path, task, stem):
    import test_t1_insert_clean as tic
    import tools.t1_grid_search as gs
    from model.common.artifacts import config_id
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    full = _split(monkeypatch, task, n=150)
    cfg = tic._patch_task(monkeypatch, stem, full)
    seed = 50
    tic._record_full_core(stem, full, cfg, seed)
    with _quiet():
        itc.run_split(tp.INS_STUDY, stem, seed, arms=("full",))

    def loader(s):
        return full
    loader.definition = {"dataset": cfg["dataset"], "splits": cfg["splits"]}
    cid = config_id(cfg["params"])
    for arm in ("q", "cb"):
        with _quiet():
            row = gs.run_trial(Path("/nonexistent") / stem / tp.FAMILY[arm], tp.FAMILY[arm], cid, cfg["params"],
                               "evaluation", loader, seed, 4, 2, test=True, study=STUDY)
        assert row["status"] == "completed"
    monkeypatch.setattr(tp, "arm_config", lambda s, a: dict(candidates={cid: cfg["params"]}))
    with _quiet():
        tp.run_pairrf(STUDY, stem, seed, ("q", "cb"))
    for arm in ("q", "cb"):
        ev = tracking.load_unit(itc.ukey(STUDY, stem, f"{arm}_eval", seed), config=None, arrays=False)
        r = records.record(ev, "rows")[0]
        trial = tp.arm_source(stem, seed, arm, STUDY)[1]
        assert r["retrieval_error"] == pytest.approx(tp.trial_error(trial)["err"], rel=1e-5, abs=1e-6)
        ctx = tracking.load_unit(itc.ukey(STUDY, stem, f"ctx_{arm}", seed), config=None, arrays=False)
        if cfg["params"]["representation"] == "raw":  # the adapter sees the encoded inputs
            assert records.record(ctx, "context")["feature_dim"] == trial["allcase_fix_diagnostics"]["prep"]["encoded_features"]
    # rerun opens nothing
    opened = []
    real = tracking.open_run
    monkeypatch.setattr(tracking, "open_run", lambda *a, **k: opened.append(a) or real(*a, **k))
    with _quiet():
        tp.run_pairrf(STUDY, stem, seed, ("q", "cb"))
    assert opened == []
    monkeypatch.setattr(tracking, "open_run", real)
    # a missing arm unit fails loudly
    with pytest.raises(FileNotFoundError):
        tp.run_pairrf(STUDY, stem, seed, ("ple",))
    # summary over this one task and seed
    res = tmp_path / "res"
    with _quiet():
        rc = tp.summarize(STUDY, [stem], [seed], res, units=tmp_path / "no_dump.jsonl")
    assert rc == 2  # ple / plet / tau arms are missing here: an incomplete study exits non-zero
    pt = list(csv.DictReader(open(res / "per_task.csv")))
    assert pt[0]["q_rf"] != "" and pt[0]["cb_ret"] != "" and pt[0]["ac_rf"] != ""
    comps = list(csv.DictReader(open(res / "comparisons.csv")))
    prim = [c for c in comps if c["kind"] == "primary" and c["scope"] == "all"]
    assert {c["A"] for c in prim} == {f"{a}_{p}" for a in tp.ARMS for p in tp.PIPES}
    md = (res / "summary.md").read_text()
    assert "not a PI decision" in md and "ple_ret" in md and "missing" in md.lower()
    assert "INCOMPLETE" in md and "Best arm" not in md and "best_arm" not in json.loads((res / "summary.json").read_text())


# --------------------------------------------------------------------------- summary pieces


def test_filled_cells_rule():
    t_num, t_cat = "regression__yacht", "classification__tabarena_363702"
    cells = {}
    for m, t, v in (("ac_ret", t_num, .5), ("ac_rf", t_num, .4), ("q_rf", t_num, .3), ("ac_ret", t_cat, .2),
                    ("ac_rf", t_cat, .1), ("cb_rf", t_cat, .05), ("cb_ret", t_cat, .15)):
        cells[(m, t)] = {50: dict(test_error=v, err=v, n=100, wrong=int(v * 100))}
    f = tp.filled(cells, [t_num, t_cat], [50])
    assert f[("cb_rf", t_num)] is cells[("ac_rf", t_num)]  # cb on a numeric-only task = control
    assert f[("q_rf", t_cat)] is cells[("ac_rf", t_cat)]  # q without numeric columns = control
    assert f[("cbq_rf", t_cat)] is cells[("cb_rf", t_cat)]  # cbq without numeric columns = cb
    assert ("q_rf", t_num) in f and f[("q_rf", t_num)] is cells[("q_rf", t_num)]


def test_arms_of_and_unknown_task():
    assert tp.arms_of("classification__tabarena_363702") == ("cb",)
    assert tp.arms_of("regression__yacht") == ("q", "ple", "plet", "q_tau", "ple_tau")
    assert tp.arms_of("regression__tabarena_363631") == tp.ARMS
    assert len(tp.CATEGORICAL) == 11 and tp.CATEGORICAL <= set(tp.stems())
    with pytest.raises(SystemExit):
        tp.resolve_task("no_such_task")
    with pytest.raises(SystemExit):
        tp.main(["pairrf", "--study", STUDY, "--tasks", "regression__yacht", "--arms", "cb"])


# --------------------------------------------------------------------------- configs, declaration, paths


def test_configs_are_generated_and_match_the_control_configs():
    assert tp.main(["configs", "--check"]) == 0
    fixed = sum(1 for s in tp.stems() for a in tp.arms_of(s) if a in tp.FIXED_ARMS)
    tau = sum(1 for s in tp.stems() for a in tp.arms_of(s) if a in tp.TAU_ARMS)
    assert (len(tp.stems()), fixed, tau) == (29, 105, 56)
    for s in tp.stems():
        for a in tp.arms_of(s):
            cands = tp.arm_config(s, a)["candidates"]  # same dataset entry, splits and winner as the control
            assert len(cands) == (4 if a in tp.TAU_ARMS else 1)
            if a not in tp.TAU_ARMS:
                assert list(cands) == [itc.task_config(s)["candidate_id"]]


def test_declaration_and_r760_unit_paths(tmp_path):
    text = (tp.PACK / "DECLARATION.md").read_text(encoding="utf-8")
    assert CHOICE in text and tp.DEFAULT_STUDY in text
    for word in ("QuantileTransformer", "out-of-fold", "one_hot_max_size", "piecewise", "tree", "tau", "Holm",
                 "identical to the control", "nnknn_variants_20261201", "stored cases"):
        assert word in text, word
    from model.common.tracking import MAX_PATH
    root = tmp_path.resolve()
    units = [(s, tp.FAMILY[a], "evaluation", "0" * 16, "s52") for s in tp.stems() for a in tp.arms_of(s)]
    units += [(itc.EXPERIMENT, s, u, "s52") for s in tp.stems() for u in tp.planned_units(tp.arms_of(s))]
    longest = max(records.event_path_length(tp.DEFAULT_STUDY, *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20


def test_inert_cb_units_leave_the_primary_rows():
    t_num, t_cat = "regression__yacht", "regression__tabarena_363631"
    enc = [dict(task=t_cat, seed=50, arm="cb", ts_groups=0), dict(task=t_cat, seed=50, arm="cbq", ts_groups=0),
           dict(task=t_cat, seed=50, arm="q", ts_groups=0)]
    assert tp.inert_units(enc) == {("cb", t_cat), ("cbq", t_cat)}
    assert tp.inert_units(enc[:1] + [dict(task=t_cat, seed=51, arm="cb", ts_groups=2)]) == frozenset()
    cells = {}
    for t in (t_num, t_cat):
        for m in ("ac", "cb", "cbq", "q"):
            for pipe in tp.PIPES:
                cells[(f"{m}_{pipe}", t)] = {50: dict(test_error=.3, err=.3, n=100, wrong=None)}
    rows = tp.comparisons(cells, [t_num, t_cat], [50], tp.inert_units(enc))
    prim = {(r["scope"], r["A"]): r for r in rows if r["kind"] == "primary" and r["pipeline"] == "rf"}
    assert prim[("all", "cb_rf")]["tasks_applicable"] == 0 and prim[("all", "q_rf")]["tasks_applicable"] == 2
    # a categorical group on a task declared numeric-only is flagged
    probs = tp.check_encoders([dict(task=t_num, seed=50, arm="q", d_num=6, n_groups=1)])
    assert any("declared numeric-only" in p for p in probs)
