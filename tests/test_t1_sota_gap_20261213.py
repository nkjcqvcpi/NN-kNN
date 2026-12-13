"""Stage 0 probes of the SOTA-gap plan (model/t1/sota_gap.py, tools/t1_sota_gap.py) on small synthetic data; no
dataset or recorded run is read (exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import csv
import functools
import io
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from model.common import tracking  # noqa: E402
from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import allcase_pair_adapter as adapter  # noqa: E402
from model.t1 import data as data_module  # noqa: E402
from model.t1 import insert_clean as ic  # noqa: E402
from model.t1 import records  # noqa: E402
from model.t1 import sota_gap as sg  # noqa: E402
from tools import t1_sota_gap as tsg  # noqa: E402

BASE = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=2, tau=0.5)
REG, CLS = "regression__airfoil", "classification__tabarena_363681"   # stems of the declared sets; data are fake


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _fake_xy(task, n=90, d=3, seed=0, dup=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 3.0 * y
        if dup:
            X[:6] = X[6:12]  # exact duplicates (labels may differ)
    else:
        if dup:
            X[:6] = X[6:12]
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Two tasks (one regression, one classification) with fake data, tiny budgets and a temporary run root."""
    xy = {t: _fake_xy(t) for t in ("classification", "regression")}
    monkeypatch.setattr(data_module, "_load_raw", lambda name, task, seed: (xy[task][0].copy(), xy[task][1].copy(), {}))
    from model.common.artifacts import config_id
    from tools import t1_insert_clean as itc
    cfg = {}
    for stem in (REG, CLS):
        ds = {"name": "fake", "task_type": sg.task_type_of(stem)}
        cfg[stem] = dict(dataset=ds, splits={"test_frac": .2, "val_frac": .2}, params=dict(BASE),
                         candidate_id=config_id(dict(BASE)), epochs=4, patience=2, torch_threads=1)
    monkeypatch.setattr(itc, "task_config", lambda s: cfg[s])

    @functools.cache
    def load(stem, seed):
        return data_module.make_splits("fake", sg.task_type_of(stem), int(seed), test_frac=.2, val_frac=.2)
    monkeypatch.setattr(tsg, "load_data", load)
    monkeypatch.setattr(tsg, "stems", lambda: (CLS, REG))
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    return SimpleNamespace(load=load, root=root, tmp=tmp_path)


def _core(full, seed=7, epochs=3, patience=1):
    """A trained nnknn_ac core on the split ``full`` (grid settings)."""
    from tools.t1_grid_search import nnknn_core_settings
    d = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
             classes=full.num_classes)
    with _quiet():
        model, _ = ic.fit_core(BASE, d, seed, epochs, patience, nnknn_core_settings)
    return model


def _split(monkeypatch, task, seed=20, dup=True):
    X, y = _fake_xy(task, dup=dup)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


# --------------------------------------------------------------------------- row splits and selection


def test_val_halves_are_disjoint_covering_stratified_and_seeded():
    y = np.arange(41) % 3
    a, b = sg.val_halves(y, "classification", 20)
    assert len(a) == 20 and len(b) == 21 and not set(a) & set(b) and set(a) | set(b) == set(range(41))
    assert np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0)
    assert abs(np.bincount(y[a]) - np.bincount(y[b])).max() <= 1
    a2, _ = sg.val_halves(y, "classification", 20)
    assert np.array_equal(a, a2) and not np.array_equal(a, sg.val_halves(y, "classification", 21)[0])
    ar, br = sg.val_halves(np.random.default_rng(0).normal(size=30), "regression", 20)
    assert len(ar) == 15 and len(br) == 15
    with pytest.raises(ValueError):
        sg.val_halves(np.arange(3), "regression", 20)


def test_query_subsample_caps_and_is_seeded():
    assert np.array_equal(sg.query_subsample(10, 20, 50), np.arange(10))
    r = sg.query_subsample(1000, 20, 50)
    assert len(r) == 50 and len(set(r)) == 50 and np.all(np.diff(r) > 0)
    assert np.array_equal(r, sg.query_subsample(1000, 20, 50)) and not np.array_equal(r, sg.query_subsample(1000, 21, 50))


def _s(err, loss=0.0, n=10, wrong=None):
    return {"all": dict(err=err, loss=loss, n=n, wrong=wrong), "B": dict(err=err + 1, loss=loss, n=n, wrong=wrong)}


def test_cross_seed_selects_on_the_other_seed_and_scores_on_this_one():
    scores = {20: {"x": _s(0.1), "y": _s(0.3)}, 21: {"x": _s(0.5), "y": _s(0.2)}}
    out = sg.cross_seed(scores, ("x", "y"), "all", "all")
    # seed 20 is scored with the option chosen on seed 21 (y), and vice versa (x)
    assert out[20]["option"] == "y" and out[20]["err"] == 0.3 and out[20]["selected_on"] == 21
    assert out[21]["option"] == "x" and out[21]["err"] == 0.5 and out[21]["selected_on"] == 20
    out_b = sg.cross_seed(scores, ("x", "y"), "all", "B")
    assert out_b[20]["err"] == pytest.approx(1.3)
    # ties: loss first, then the declared order
    tie = {20: {"x": _s(0.2, 0.5), "y": _s(0.2, 0.4)}, 21: {"x": _s(0.2), "y": _s(0.2)}}
    assert sg.cross_seed(tie, ("x", "y"), "all", "all")[21]["option"] == "y"
    assert sg.cross_seed(tie, ("x", "y"), "all", "all")[20]["option"] == "x"
    # an option missing on one seed is not eligible
    assert sg.cross_seed({20: {"x": _s(0.9)}, 21: {"x": _s(0.1), "y": _s(0.0)}}, ("x", "y"), "all", "all")[20][
        "option"] == "x"
    with pytest.raises(ValueError):
        sg.cross_seed({20: {}, 21: {}}, ("x",), "all", "all")
    with pytest.raises(ValueError):
        sg.cross_seed(scores, ("x",), "all", "all", seeds=(20,))


def test_score_rows_classification_regression_and_direction():
    p = np.array([[.9, .1], [.2, .8], [.6, .4]])
    s = sg.score_rows(p, np.array([0, 0, 0]), "classification")
    assert s["wrong"] == 1 and s["err"] == pytest.approx(1 / 3) and s["n"] == 3
    assert s["loss"] == pytest.approx(-np.mean(np.log([.9, .2, .6])))
    assert sg.score_rows(p, np.array([0, 0, 0]), "classification", rows=[1])["wrong"] == 1
    y = np.array([1.0, 2.0, 3.0, 4.0])
    base = np.array([0.0, 2.5, 3.0, 4.0])
    pred = np.array([0.5, 3.0, 3.0, 3.0])
    r = sg.score_rows(pred, y, "regression", base=base)
    assert r["err"] == pytest.approx(np.sqrt(np.mean((pred - y) ** 2)))
    # moved rows: 0 (right direction), 1 (wrong: y < base, moved up), 3 (wrong: y == base counts wrong)
    assert r["moved"] == 3 and r["dir_wrong"] == pytest.approx(2 / 3)


# --------------------------------------------------------------------------- contexts and the adapter rules


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_truncate_context_equals_build_context(monkeypatch, task):
    full = _split(monkeypatch, task, dup=False)  # tied weights may order differently
    m = _core(full)
    big = adapter.build_context(ic.Retriever(m), full, 30)
    small = adapter.build_context(ic.Retriever(m), full, 10)
    cut = sg.truncate_context(big, 10)
    for split in ("train", "val", "test"):
        for k in ("indices", "w_raw", "weights", "mass", "p0", "p0_all", "query_z", "total"):
            np.testing.assert_allclose(cut[split][k], small[split][k], rtol=1e-9, atol=1e-12)
    assert cut["K"] == 10
    with pytest.raises(ValueError):
        sg.truncate_part(big["val"], 31, big["case_targets"])


def _forest(context, seed=0, leaf="l0"):
    from model.t1.alternative_adaptation import retrieved_pairs
    from model.t1.pairwise_training import fit_forest
    return fit_forest(context, retrieved_pairs(context), tsg.heuzi_pair()[leaf], seed=seed, run=tracking.NullRun())[0]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_combine_with_forest_values_equals_predict_modes(monkeypatch, task):
    full = _split(monkeypatch, task)
    ctx = adapter.build_context(ic.Retriever(_core(full)), full, 10)
    forest = _forest(ctx)
    ref = adapter.predict_modes(forest, ctx, ctx["val"])
    values = sg.case_values(forest, ctx, ctx["val"])
    for mode in ("res", "ren"):
        np.testing.assert_allclose(sg.combine(ctx, ctx["val"], values, mode), ref[mode], rtol=1e-12, atol=1e-12)


# --------------------------------------------------------------------------- S0-3 local linear


def _hand_context(x, y, q, w):
    """One query over hand-made cases (regression), all cases in the top K."""
    order = np.argsort(-w)
    part = dict(query_z=np.asarray(q, np.float32)[None], indices=order[None], w_raw=w[order][None].astype(np.float64),
                total=np.array([w.sum()]), p0_all=np.array([[float(w @ y) / w.sum()]]), target=np.zeros(1))
    part["weights"] = part["w_raw"] / part["w_raw"].sum(1, keepdims=True)
    part["mass"] = np.ones(1)
    part["p0"] = (part["weights"][..., None] * y.reshape(-1, 1)[part["indices"]]).sum(1)
    return dict(task_type="regression", K=len(y), case_z=np.asarray(x, np.float32),
                case_targets=y.reshape(-1, 1).astype(np.float32), val=part)


def test_local_linear_recovers_a_linear_function_and_matches_primal_ridge():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    gamma = np.array([1.0, -2.0, 0.5])
    y = x @ gamma + 0.3
    q = np.array([0.2, -0.1, 0.4])
    w = rng.uniform(0.1, 1.0, size=40)
    ctx = _hand_context(x, y, q, w)
    p0k, corr = sg.local_linear(ctx, ctx["val"], 40, 1e-9)
    assert float(p0k[0, 0] + corr[0, 0]) == pytest.approx(float(q @ gamma + 0.3), abs=1e-5)
    # primal form on the top-k cases with renormalised weights
    k, lam = 16, 0.3
    p = sg.truncate_part(ctx["val"], k, ctx["case_targets"])
    i, wt = p["indices"][0], p["weights"][0]
    xs, ys = x[i], y[i]
    xbar, ybar = wt @ xs, wt @ ys
    U = np.sqrt(wt)[:, None] * (xs - xbar)
    v = np.sqrt(wt) * (ys - ybar)
    g = np.linalg.solve(U.T @ U + lam * np.eye(3), U.T @ v)
    p0k, corr = sg.local_linear(ctx, ctx["val"], k, lam)
    assert float(p0k[0, 0]) == pytest.approx(ybar, abs=1e-6)
    assert float(corr[0, 0]) == pytest.approx(float((q - xbar) @ g), abs=1e-5)
    # a huge ridge leaves the top-k retrieval
    assert abs(float(sg.local_linear(ctx, ctx["val"], k, 1e9)[1][0, 0])) < 1e-6
    with pytest.raises(ValueError):
        sg.local_linear(ctx, ctx["val"], k, 0.0)
    with pytest.raises(ValueError):
        sg.local_linear(dict(ctx, task_type="classification"), ctx["val"], k, 1.0)


# --------------------------------------------------------------------------- S0-4 replacement and diff forest


def test_random_and_deranged_cases():
    r = sg.random_cases(50, 10, 7, 20, 0)
    assert r.shape == (50, 10) and r.min() >= 0 and r.max() < 7
    assert np.array_equal(r, sg.random_cases(50, 10, 7, 20, 0)) and not np.array_equal(r, sg.random_cases(50, 10, 7, 20, 1))
    rng = np.random.default_rng(3)
    for n in (2, 3, 5, 50):
        for _ in range(20):
            p = sg.derangement(n, rng)
            assert sorted(p) == list(range(n)) and not np.any(p == np.arange(n))
    with pytest.raises(ValueError):
        sg.derangement(1, rng)
    idx = np.arange(40).reshape(10, 4)
    d = sg.deranged_cases(idx, 20, 0)
    assert sorted(map(tuple, d)) == sorted(map(tuple, idx)) and not any(np.array_equal(d[i], idx[i]) for i in range(10))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_replace_cases_recomputes_both_retrievals(monkeypatch, task):
    full = _split(monkeypatch, task)
    m = _core(full)
    ctx = adapter.build_context(ic.Retriever(m), full, 10)
    part = ctx["val"]
    same = sg.replace_cases(ctx, part, part["indices"])
    np.testing.assert_allclose(same["p0_all"], part["p0_all"], atol=1e-12)
    np.testing.assert_allclose(same["p0"], part["p0"], atol=1e-12)
    new = sg.random_cases(len(part["indices"]), ctx["K"], len(ctx["case_z"]), 20, 0)
    sw = sg.replace_cases(ctx, part, new)
    # direct: the full weights with the top-K case labels swapped
    with torch.no_grad():
        w = ic.Retriever(m).retrieve(full.X_val)["weights"].double().numpy()
    labels = np.asarray(ctx["case_targets"], dtype=np.float64)
    direct = w @ labels
    for qi in range(len(w)):
        for j, c in enumerate(part["indices"][qi]):
            direct[qi] += w[qi, c] * (labels[new[qi, j]] - labels[c])
    direct = direct / w.sum(1, keepdims=True)
    np.testing.assert_allclose(sw["p0_all"], direct, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(sw["p0"], (part["weights"][..., None] * labels[new]).sum(1), atol=1e-12)
    if task == "classification":
        np.testing.assert_allclose(sw["p0_all"].sum(1), 1.0, atol=1e-9)
    with pytest.raises(ValueError):
        sg.replace_cases(ctx, part, new[:, :3])


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_diff_forest_uses_difference_and_label_only(monkeypatch, task):
    from model.t1.alternative_adaptation import retrieved_pairs
    full = _split(monkeypatch, task)
    ctx = adapter.build_context(ic.Retriever(_core(full)), full, 10)
    pairs = retrieved_pairs(ctx)
    forest = sg.fit_diff_forest(ctx, pairs, tsg.heuzi_pair()["l0"], 0)
    D = ctx["case_z"].shape[1]
    C = np.asarray(ctx["case_targets"]).shape[1]
    assert forest.n_features_in_ == D + C
    x = sg.diff_features(np.ones((2, D)), np.zeros((2, D)), np.ones((2, C)))
    assert np.array_equal(x, np.concatenate([np.ones((2, D)), np.ones((2, C))], 1))
    v = sg.diff_values(forest, ctx, ctx["val"])
    assert v.shape == ctx["val"]["indices"].shape and np.isfinite(v).all()
    if task == "classification":
        assert v.min() >= 0 and v.max() <= 1
    # shifting the query and every case by the same vector leaves the inputs, hence the values, unchanged
    c = np.full(D, 0.25, dtype=np.float32)
    shifted = dict(ctx, case_z=ctx["case_z"] + c)
    part = dict(ctx["val"], query_z=ctx["val"]["query_z"] + c)
    np.testing.assert_allclose(sg.diff_values(forest, shifted, part), v, atol=1e-6)
    p = sg.combine(ctx, ctx["val"], v, "res")
    assert p.shape[0] == len(ctx["val"]["target"])


# --------------------------------------------------------------------------- S0-10 cross-fitting


def test_folds_cover_and_stratify():
    y = np.arange(53) % 3
    f = sg.folds(y, "classification", 20)
    assert set(f) == set(range(5)) and f.min() == 0
    for j in range(5):
        assert abs(np.bincount(y[f == j], minlength=3) - np.bincount(y, minlength=3) / 5).max() <= 1
    assert np.array_equal(f, sg.folds(y, "classification", 20)) and not np.array_equal(f, sg.folds(y, "classification", 21))
    fr = sg.folds(np.random.default_rng(0).normal(size=23), "regression", 20)
    assert np.bincount(fr).tolist() == [5, 5, 5, 4, 4]


def test_oof_part_maps_fold_retrievals_back_without_leakage():
    n, K = 20, 3
    fold = np.arange(n) % 4
    train = dict(query_z=np.zeros((n, 2), np.float32), target=np.arange(n).astype(np.float32),
                 indices=np.zeros((n, K), int), w_raw=np.ones((n, K)), total=np.ones(n))
    per = {}
    for j in range(4):
        rows = np.flatnonzero(fold == j)
        subset = np.flatnonzero(fold != j)
        idx = np.tile(np.arange(K), (len(rows), 1))       # the first K cases of the fold core
        per[j] = dict(rows=rows, subset=subset, indices=idx, w_raw=np.full((len(rows), K), .2),
                      total=np.full(len(rows), 1.0))
    out = sg.oof_part(train, fold, per)
    for q in range(n):
        assert not np.isin(out["indices"][q], np.flatnonzero(fold == fold[q])).any()
        assert np.array_equal(out["indices"][q], np.flatnonzero(fold != fold[q])[:K])
    np.testing.assert_allclose(out["weights"].sum(1), 1.0)
    np.testing.assert_allclose(out["mass"], 0.6)
    assert np.array_equal(out["target"], train["target"])
    bad = dict(per)
    bad[0] = dict(per[0], subset=np.arange(n))
    with pytest.raises(ValueError):
        sg.oof_part(train, fold, bad)
    with pytest.raises(ValueError):
        sg.oof_part(train, fold, {j: per[j] for j in range(3)})


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_part_pairs_on_the_train_part_equal_retrieved_pairs(monkeypatch, task):
    from model.t1.alternative_adaptation import retrieved_pairs
    full = _split(monkeypatch, task)
    ctx = adapter.build_context(ic.Retriever(_core(full)), full, 10)
    ref = retrieved_pairs(ctx)
    got = sg.part_pairs(ctx, ctx["train"])
    for k in ("a", "b", "target", "weight", "case_index"):
        np.testing.assert_allclose(got[k], ref[k], rtol=1e-6, atol=1e-6)
    rows = np.array([0, 3, 5])
    v = sg.part_pairs(ctx, ctx["val"], rows)
    assert set(v["query_index"]) <= set(rows)
    mass = np.bincount(v["query_index"], weights=v["weight"], minlength=len(ctx["val"]["target"]))[rows]
    np.testing.assert_allclose(mass, mass[0], rtol=1e-5)   # every query has the same total pair weight


# --------------------------------------------------------------------------- S0-11 curves


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_curve_run_records_the_error_and_leaves_training_unchanged(monkeypatch, tmp_path, task):
    from tools.t1_grid_search import nnknn_core_settings
    full = _split(monkeypatch, task)
    d = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
             classes=full.num_classes)
    with _quiet():
        ref, ref_info = ic.fit_core(BASE, d, 7, 6, 2, nnknn_core_settings)
    root = tmp_path / "runs"
    root.mkdir()
    key = records.key("sg_test", "base", "t", "core", "s20")
    with tracking.open_run(key, config={"a": 1}, root=root) as run:
        m, info, curve = sg.fit_core_with_curves(BASE, d, 7, 6, 2, nnknn_core_settings, run)
    assert info["history"] == ref_info["history"] and info["best_epoch"] == ref_info["best_epoch"]
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in m.state_dict().items())
    assert [c["epoch"] for c in curve] == [h["epoch"] for h in info["history"]]
    unit = tracking.load_unit(key, config={"a": 1}, root=root, arrays=False)
    err = dict(unit.series("val_error"))
    assert sorted(err) == [h["epoch"] for h in info["history"]]
    assert dict(unit.series("val_loss")) == {h["epoch"]: h["val_loss"] for h in info["history"]}
    if task == "classification":
        assert all(isinstance(v, int) for v in dict(unit.series("val_wrong")).values())
    # the last epoch's error equals the error of the final weights only when the best epoch is the last; the best
    # epoch's error equals the restored model's
    best = info["best_epoch"]
    got = sg.val_metrics(af.predict(m, full.X_val), full.y_val, task)["val_error"]
    assert err[best] == pytest.approx(got, abs=1e-9)


def test_stopping_mismatch_rule():
    ep = [1, 2, 3, 4, 5]
    loss = [0.9, 0.5, 0.6, 0.7, 0.8]
    wrong = [30, 20, 18, 19, 25]
    m = sg.stopping_mismatch(ep, loss, [w / 100 for w in wrong], wrong)
    assert m["epoch_loss_min"] == 2 and m["epoch_err_min"] == 3 and m["drops_after"] and m["gap_epochs"] == 1
    assert m["err_at_loss_min"] == pytest.approx(0.2) and m["err_min_after_loss_min"] == pytest.approx(0.18)
    m2 = sg.stopping_mismatch(ep, loss, [0.3, 0.18, 0.18, 0.19, 0.25], [30, 18, 18, 19, 25])
    assert not m2["drops_after"] and m2["epoch_err_min"] == 2
    m3 = sg.stopping_mismatch(ep, loss, [w / 100 for w in wrong], wrong, best_epoch=4)
    assert m3["epoch_loss_min"] == 4 and m3["drops_after"] is False
    last = sg.stopping_mismatch([1, 2], [0.9, 0.1], [0.3, 0.2])
    assert last["err_min_after_loss_min"] is None and not last["drops_after"]
    with pytest.raises(ValueError):
        sg.stopping_mismatch([2, 1], [0.1, 0.2], [0.1, 0.2])


# --------------------------------------------------------------------------- S0-12 duplicates


def test_duplicate_stats_floor_and_test_side():
    Xtr = np.array([[0, 0], [0, 0], [0, 0], [1, 1], [1, 1], [2, 2]], dtype=np.float32)
    ytr = np.array([0, 0, 1, 1, 1, 0])
    Xte = np.array([[0, 0], [1, 1], [5, 5], [-0.0, 0]], dtype=np.float32)
    yte = np.array([1, 1, 0, 0])
    s = sg.duplicate_stats(Xtr, ytr, Xte, yte, "classification", min_groups=1)
    assert s["dup_groups"] == 2 and s["dup_rows_share"] == pytest.approx(5 / 6)
    # group {0,0,1}: LOO majority of the others -> row0: others {0,1} tie -> 0.5; row1 same; row2: others {0,0} -> wrong
    # group {1,1}: both right -> floor = (0.5 + 0.5 + 1 + 0 + 0) / 5
    assert s["floor_err"] == pytest.approx(2 / 5)
    assert s["test_dup_share"] == pytest.approx(3 / 4)   # -0.0 equals 0.0
    assert s["test_dup_label_disagree"] == pytest.approx(1 / 3)  # (0,0)->majority 0, y 1: wrong; (1,1): right; -0: right
    assert math.isnan(sg.duplicate_stats(Xtr, ytr, Xte, yte, "classification", min_groups=3)["floor_err"])
    yr = np.array([1.0, 2.0, 3.0, 5.0, 7.0, 0.0])
    r = sg.duplicate_stats(Xtr, yr, Xte, np.array([2.0, 6.0, 0.0, 0.0]), "regression", min_groups=1)
    assert r["floor_rmse"] == pytest.approx(math.sqrt((1 + 0 + 1 + 1 + 1) / (2 + 1)))
    assert r["test_dup_label_disagree"] == pytest.approx(math.sqrt((0 ** 2 + 0 ** 2 + 2 ** 2) / 3))


def test_skewness_and_spearman():
    assert sg.skewness(np.array([1.0, 2.0, 3.0])) == pytest.approx(0.0)
    assert sg.skewness(np.array([0.0, 0.0, 0.0, 10.0])) > 1
    assert math.isnan(sg.skewness(np.ones(4)))
    rho, p, n = sg.spearman([1, 2, 3, 4, 5], [2, 4, 6, 8, 10])
    assert rho == pytest.approx(1.0) and n == 5
    assert math.isnan(sg.spearman([1, 2], [1, 2])[0])


# --------------------------------------------------------------------------- S0-2 ModernNCA retrieval

MNCA = dict(dim=16, d_block=16, n_blocks=1, dropout=0.0, temperature=1.0, sample_rate=0.8, lr=0.01,
            weight_decay=1e-5, n_frequencies=4, frequency_scale=0.1, d_embedding=4)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_mnca_retriever_reproduces_the_model_and_leaves_self_out(monkeypatch, task):
    from model.t1 import native_baselines as nb
    from tools import t1_grid_search as gs
    full = _split(monkeypatch, task)
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=task,
                   classes=full.num_classes, numeric_columns=3)
    model, _ = nb.fit("modernnca_q", MNCA, allowed, 20, 3, 1, gs.numeric_metrics)
    r = sg.MncaRetriever(model, full.X_train, full.y_train, task, full.num_classes)
    out = r.retrieve(full.X_val)
    pred = (out["weights"] @ r.labels).numpy()
    ref = nb.predict(model, full.X_val).reshape(len(pred), -1)
    np.testing.assert_allclose(pred, ref, rtol=1e-4, atol=1e-5)
    ids = torch.arange(5)
    w = r.retrieve(full.X_train[:5], query_case_ids=ids)["weights"]
    assert torch.all(w[torch.arange(5), ids] == 0) and torch.allclose(w.sum(1), torch.ones(5))
    ctx = adapter.build_context(r, full, 10)
    np.testing.assert_allclose(ctx["val"]["p0_all"].reshape(len(pred), -1), ref, rtol=1e-4, atol=1e-5)


# --------------------------------------------------------------------------- S0-7 raw inputs


def test_raw_matrices_ordinal_categoricals():
    import pandas as pd
    from model.t1.native_baselines import RawView
    tr = pd.DataFrame({"a": [1.0, np.nan, 3.0], "c": ["x", "y", None]})
    va = pd.DataFrame({"a": [2.0], "c": ["z"]})
    te = pd.DataFrame({"a": [4.0], "c": ["y"]})
    view = RawView(tr, va, te, ["a"], ["c"], True)
    Xtr, Xva, Xte, cat, summ = sg.raw_matrices(view)
    assert cat == [1] and summ["levels"] == [3] and summ["unseen_val"] == 1
    assert np.isnan(Xtr[1, 0]) and Xtr[0, 0] == 1.0
    # sorted training categories: "__nan__" < "x" < "y"
    assert Xtr[:, 1].tolist() == [1.0, 2.0, 0.0] and np.isnan(Xva[0, 1]) and Xte[0, 1] == 2.0


def test_constant_context_and_regime():
    c = sg.constant_context(np.array([2, 2, 2]), "classification", 4)
    assert c.tolist() == [[0, 0, 1, 0]]
    assert sg.constant_context(np.array([1, 2]), "classification", 4) is None
    assert sg.constant_context(np.array([0.5, 0.5]), "regression", None).tolist() == [[0.5]]
    assert sg.pfn_in_regime(10001, 5, None) and sg.pfn_in_regime(100, 501, None) and sg.pfn_in_regime(100, 5, 11)
    assert sg.pfn_in_regime(3977, 7, None) is None


# --------------------------------------------------------------------------- end to end (no TabPFN)


def _units(study, probe, stem, seed):
    return {u: tracking.load_unit(tsg.ukey(study, p, stem, u, seed), config=None, arrays=False)
            for p, u in tsg.planned_units(probe)}


def test_probes_end_to_end_idempotent_and_summary(fake, monkeypatch):
    study = "sg_test"
    monkeypatch.setattr(tsg, "mnca_winner", lambda stem, root=None: ("c" * 16, dict(MNCA)))
    with _quiet():
        for stem in (CLS, REG):
            for seed in sg.DEV_SEEDS:
                tsg.run_base(study, stem, seed)
                tsg.run_s0_12(study, stem, seed)
                tsg.run_s0_4(study, stem, seed)
                tsg.run_s0_10(study, stem, seed)
                tsg.run_s0_2(study, stem, seed)
        for seed in sg.DEV_SEEDS:
            tsg.run_s0_3(study, REG, seed)
    for probe in ("base", "s0_12", "s0_4", "s0_10", "s0_2"):
        for stem in (CLS, REG):
            u = _units(study, probe, stem, 20)
            assert all(v is not None for v in u.values()), (probe, [k for k, v in u.items() if v is None])
    sc = records.unordered(_units(study, "base", REG, 20)["preds"].record("scores"))
    assert set(sc) == set(tsg.RF_OPTIONS) | {tsg.NONE} and set(sc[tsg.NONE]) == {"all", "A", "B"}
    # 'none' is the core's own validation prediction
    core_row = records.record(_units(study, "base", REG, 20)["core"], "row")
    assert sc[tsg.NONE]["all"]["err"] == pytest.approx(core_row["val_err"], rel=1e-5)
    ll = records.unordered(_units(study, "s0_3", REG, 20)["ll"].record("scores"))
    assert any(k.startswith("ll_k") for k in ll) and any(k.startswith("llrf_") for k in ll)
    perm = records.unordered(_units(study, "s0_4", CLS, 21)["perm"].record("scores"))
    assert f"l0_res__rand{sg.PERM_REPEATS - 1}" in perm and "none__der0" in perm
    # a rerun opens nothing
    opened = []
    real = tracking.open_run
    monkeypatch.setattr(tracking, "open_run", lambda *a, **k: opened.append(a) or real(*a, **k))
    with _quiet():
        tsg.run_base(study, REG, 20)
        tsg.run_s0_10(study, CLS, 21)
    assert opened == []
    monkeypatch.setattr(tracking, "open_run", real)
    # probes need base: a missing base unit fails loudly and trains nothing
    with pytest.raises(SystemExit, match="run --probe base first"):
        tsg.run_s0_4("sg_other", REG, 20)
    out = fake.tmp / "res"
    with _quiet():
        code = tsg.summarize(study, out)
    assert code == 2  # s0_7 / s0_6 units are absent (TabPFN not run here)
    md = (out / "summary.md").read_text()
    for head in ("S0-7", "S0-9", "S0-3", "S0-4", "S0-10", "S0-2", "S0-6", "S0-11", "S0-12", "not a PI decision"):
        assert head in md
    comps = list(csv.DictReader(open(out / "comparisons.csv")))
    got = {(c["probe"], c["A"], c["B"]) for c in comps if int(c["tasks"]) > 0}
    assert ("s0_9", "rf5", "rf4") in got and ("s0_3", "ll", "rf4") in got and ("s0_10", "cf", "rf4_s10") in got
    assert ("s0_2", "mnca_pairrf", "mnca_q") in got and ("s0_4", "diff", "rf4") in got
    s11 = list(csv.DictReader(open(out / "s0_11.csv")))
    assert {r["task"] for r in s11} == {CLS} and len(s11) == 2
    with _quiet():
        assert tsg.main(["curves", "--study", study, "--tasks", CLS, "--out", str(out)]) == 0
    assert len(list(csv.DictReader(open(out / "s0_11_1tasks.csv")))) == 2
    summary = json.loads((out / "summary.json").read_text())
    assert summary["verdicts"]["s0_11"] == "not computable"  # one of the three H10 tasks only
    missing = list(csv.DictReader(open(out / "missing.csv")))
    assert {m["probe"] for m in missing} == {"s0_7", "s0_6"}
    # the evaluation seeds are never read by the summary: no s50 unit is asked for except the S0-7 reference
    assert all(m["probe"] == "s0_7" for m in missing if m["seed"] in ("50", "51", "52"))


def test_run_refuses_eval_seeds_and_undeclared_tasks(fake):
    with pytest.raises(SystemExit, match="development seeds"):
        tsg.main(["run", "--probe", "base", "--study", "sg_test", "--tasks", REG, "--seeds", "50"])
    with pytest.raises(SystemExit, match="declared set"):
        tsg.main(["run", "--probe", "s0_3", "--study", "sg_test", "--tasks", CLS, "--seeds", "20"])
    with pytest.raises(SystemExit):
        tsg.main(["run", "--probe", "base", "--tasks", REG])   # --study is required


def test_jobs_and_plan(tmp_path):
    for probe in tsg.PROBES + ("summary",):
        out = tmp_path / f"{probe}.jsonl"
        with contextlib.redirect_stderr(io.StringIO()):
            assert tsg.main(["jobs", "--probe", probe, "--out", str(out)]) == 0
        lines = [json.loads(x) for x in out.read_text().splitlines()]
        assert lines and len({j["name"] for j in lines}) == len(lines)
        for j in lines:
            assert j["argv"][2] in ("run", "summarize") and "--study" in j["argv"]
            assert j["argv"][j["argv"].index("--study") + 1] == sg.STUDY
            assert j["est_seconds"] > 0 and j["mem_gb"] >= 1
            assert "gpu" not in j
            if probe not in ("s0_7", "summary"):
                seeds = j["argv"][j["argv"].index("--seeds") + 1:]
                assert all(int(s) in sg.DEV_SEEDS for s in seeds if s.isdigit())
    for probe, seeds in (("s0_7", ["20", "21", "50", "51", "52"]), ("s0_6", ["20", "21"])):
        gl = [json.loads(x) for x in (tmp_path / f"{probe}.jsonl").read_text().splitlines()]
        assert len(gl) == 1   # one sequential TabPFN job: one process on the shared GPU at a time
        argv = gl[0]["argv"]
        assert argv[-2:] == ["--device", "cuda"] and argv.count("--device") == 1
        assert argv[argv.index("--seeds") + 1:-2] == seeds
        assert argv[argv.index("--tasks") + 1:argv.index("--seeds")] == list(tsg.probe_tasks(probe))
        per = 1 if probe == "s0_7" else len(seeds)
        assert gl[0]["est_seconds"] == sum(per * tsg.job_estimate(probe, t)[0] for t in tsg.probe_tasks(probe))
    assert len((tmp_path / "s0_3.jsonl").read_text().splitlines()) == 30   # 15 regression tasks x 2 seeds
    assert len((tmp_path / "s0_10.jsonl").read_text().splitlines()) == 32  # focus 12 + guard 4, 2 seeds
    assert len((tmp_path / "s0_2.jsonl").read_text().splitlines()) == 30   # minus tabarena_363702
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0


def test_gpu_run_without_a_gpu_fails_at_start(fake, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    called = []
    monkeypatch.setattr(tsg, "run_s0_7", lambda *a, **k: called.append(a))
    with pytest.raises(RuntimeError, match="no GPU"):
        tsg.main(["run", "--probe", "s0_7", "--study", "sg_test", "--tasks", CLS, REG, "--device", "cuda"])
    assert not called


def test_sequential_gpu_job_skips_a_failing_unit_and_exits_1(fake, monkeypatch):
    done = []

    def fake_s0_7(study, stem, seed, device, root=None):
        if stem == CLS and seed == 21:
            raise RuntimeError("CUDA out of memory")
        done.append((stem, seed))
    monkeypatch.setattr(tsg, "run_s0_7", fake_s0_7)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        code = tsg.main(["run", "--probe", "s0_7", "--study", "sg_test", "--tasks", CLS, REG, "--seeds", "20", "21",
                         "--device", "cpu"])
    assert code == 1 and done == [(CLS, 20), (REG, 20), (REG, 21)]


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_topk_retrieval_equals_one_retrieve_call(monkeypatch, task):
    full = _split(monkeypatch, task)
    model = _core(full)
    monkeypatch.setattr(af, "ELEMENT_BUDGET", 3 * model.case_count() * model.base.feature_dim)  # 3 rows per chunk
    wk, ik, tot = tsg.topk_retrieval(model, full.X_val, 7)
    with torch.no_grad():
        w = model.retrieve(full.X_val)["weights"]
    v, i = w.topk(7, dim=1)
    assert np.array_equal(ik, i.numpy()) and np.allclose(wk, v.double().numpy())
    assert np.allclose(tot, w.double().sum(1).numpy())


def test_event_paths_stay_short(tmp_path):
    root = tmp_path / "mnt" / "largedata" / "NN-KNN" / "runs"   # at least as long as r760's run root
    root.mkdir(parents=True)
    for probe in tsg.PROBES:
        records.check_unit_paths(sg.STUDY, [(p, t, u, "s52") for t in tsg.stems() for p, u in tsg.planned_units(probe)],
                                 root)


# --------------------------------------------------------------------------- TabPFN (skipped without the checkpoint)


def _have_tabpfn():
    try:
        from model.t1 import tabpfn_baseline as tp
        tp.check_version()
        tp.checkpoint("classification")
        tp.checkpoint("regression")
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.mark.skipif(not _have_tabpfn(), reason="TabPFN v2 checkpoint or package missing")
def test_tabpfn_probes_end_to_end(fake, monkeypatch):
    monkeypatch.setattr(tsg, "PFN_ESTIMATORS", 1)
    monkeypatch.setattr(tsg, "PFNRET_CAP", 4)
    monkeypatch.setattr(tsg, "PFNRET_KS", (8, 32))
    study = "sg_test"
    with _quiet():
        for stem in (CLS, REG):
            for seed in sg.DEV_SEEDS:
                tsg.run_s0_7(study, stem, seed, "cpu")
                tsg.run_base(study, stem, seed)
                tsg.run_s0_6(study, stem, seed, "cpu")
    u = tracking.load_unit(tsg.ukey(study, "s0_7", CLS, "pfn8", 20), config=None, arrays=False)
    row = records.record(u, "row")
    pred = tsg.numpy_state(u.load_state("predictions"))
    assert pred["val"].shape == (row["n_val"], 3) and row["device"] == "cpu" and not row["eval_seed"]
    assert row["val"]["all"]["err"] == pytest.approx(sg.score_rows(pred["val"], pred["y_val"], "classification")["err"])
    s6 = records.unordered(tracking.load_unit(tsg.ukey(study, "s0_6", REG, "pfnret", 21), config=None,
                                              arrays=False).record("scores"))
    assert set(s6) == {"pfnret_k8", "pfnret_k32", "pfn_full"} and s6["pfn_full"]["sub"]["n"] == 4


def test_s0_6_resumes_from_the_saved_context_sizes(fake, monkeypatch):
    """An s0_6 unit interrupted after its first k reads that k back from the resume checkpoint (records.storable ->
    numpy_state) and fits only the remaining ones (a fake in-context model stands in for TabPFN)."""
    monkeypatch.setattr(tsg, "PFNRET_CAP", 5)
    monkeypatch.setattr(tsg, "PFNRET_KS", (8, 32))
    monkeypatch.setenv("NNKNN_IGNORE_BUSY", "1")
    fits, fail = [], {"on": None}

    class Mean:
        def fit(self, X, y):
            if len(X) == fail["on"]:
                raise RuntimeError("interrupted")
            fits.append(len(X))
            self.m = float(np.mean(y)) + 0.001 * len(X)

        def predict(self, X):
            return np.full(len(X), self.m)
    monkeypatch.setattr(sg, "tabpfn_estimator", lambda *a, **k: (Mean(), dict(device="cpu")))
    study = "sg_test"
    with _quiet():
        for seed in sg.DEV_SEEDS:
            tsg.run_s0_7(study, REG, seed, "cpu")
            tsg.run_base(study, REG, seed)
        fail["on"] = 32
        with pytest.raises(RuntimeError, match="interrupted"):
            tsg.run_s0_6(study, REG, 20, "cpu")
        first = [n for n in fits if n == 8]
        assert len(first) > 0
        fits.clear()
        fail["on"] = None
        tsg.run_s0_6(study, REG, 20, "cpu")
    assert fits and set(fits) == {32}   # k = 8 was read back, not refitted
    u = tracking.load_unit(tsg.ukey(study, "s0_6", REG, "pfnret", 20), config=None, arrays=False)
    pred = tsg.numpy_state(u.load_state("predictions"))
    assert pred["k8"].shape == (5, 1) and pred["k32"].shape == (5, 1) and np.isfinite(pred["k8"]).all()
    assert set(records.unordered(u.record("scores"))) == {"pfnret_k8", "pfnret_k32", "pfn_full"}
