"""NN-kNN variants 2026-12-01 (configs/t1/nnknn_variants_20261201/): opt-in families ``nnknn_emb``, ``nnknn_ens``,
``nnknn_samp``, ``nnknn_ts`` and ``nnknn_plus`` of tools/t1_grid_search.py (model/t1/nnknn_variants.py), tuned
through the grid's own screen/refit/select protocol. Existing families (nnknn, knn, mlp, catboost, tabm, tabpfn, rf,
linear, modernnca) keep their unit identity and their numbers (checked against a hard-coded trial config and against
the module at commit b03e162, the parent of the commit that added the variants).
"""
from __future__ import annotations

import concurrent.futures
import contextlib
import importlib.util
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.t1 import data as data_module  # noqa: E402
from model.t1 import nnknn_variants as nv  # noqa: E402
from model.t1 import records  # noqa: E402

PACK = REPO / "configs/t1/nnknn_variants_20261201"
CHOICE = "exploratory, our choice, not a PI decision"
STUDY = "nnknn_variants_20261201_r760"
VARIANTS = ["nnknn_emb", "nnknn_ens", "nnknn_samp", "nnknn_ts", "nnknn_plus"]
PACK_FAMILIES = ["nnknn", *VARIANTS]
BASE_COMMIT = "b03e162"  # the parent of the commit that added the variants
CATEGORICAL_TASKS = {
    "classification__tabarena_363614", "classification__tabarena_363626", "regression__student_performance",
    "regression__tabarena_363675", "classification__tabarena_363702", "classification__tabarena_363704",
    "classification__tabarena_363681", "classification__tabarena_363623", "classification__tabarena_363711",
    "regression__tabarena_363686", "regression__tabarena_363631"}
BASE = dict(representation="raw", top_k=3, lr_case=0.01, glocal_fw_set_num=1, tau=0.5)
SWITCHES = dict(nnknn={}, nnknn_emb=dict(emb_bins=4), nnknn_ens=dict(ens_members=3), nnknn_samp=dict(sample_rate=0.3),
                nnknn_ts=dict(ts_prior_weight=1.0),
                nnknn_plus=dict(emb_bins=4, ens_members=3, sample_rate=0.3, ts_prior_weight=1.0))


def _params(fam, **base):
    return {**BASE, **base, **SWITCHES[fam]}


def _tiny_grid(fam):
    return {**{k: [v] for k, v in BASE.items()}, "tau": [0.5, 1.0], **{k: [v] for k, v in SWITCHES[fam].items()}}


def _fake_xy(task, n=60, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 4.0 * y
    else:
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _fake_frame(task, n=60, seed=0):
    """Two numeric columns and one categorical column (3 levels): preprocessed to 2 standardised numeric columns
    first, then a 3-column one-hot block (model/t1/data.py)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    colour = np.array(["red", "green", "blue"])[rng.integers(0, 3, size=n)]
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        a = a + 4.0 * y
    else:
        y = (a - 0.5 * b + (colour == "red") + 0.1 * rng.normal(size=n)).astype(np.float32)
    return pd.DataFrame(dict(a=a, colour=colour, b=b)), y


def _split(monkeypatch, task, frame=True, seed=50):
    X, y = _fake_frame(task) if frame else _fake_xy(task)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


def _allowed(full, fam, seed=50):
    import tools.t1_grid_search as search
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
                   classes=full.num_classes)
    if fam in search.NNKNN_VARIANTS:
        allowed.update(search.variant_data(fam, full, seed))
    return allowed


def _fit(fam, full, seed=7, epochs=3, patience=1, **base):
    import tools.t1_grid_search as search
    with contextlib.redirect_stdout(io.StringIO()):
        return search.fit_candidate(fam, _params(fam, **base), _allowed(full, fam), seed, epochs, patience)


def _predict(model, fam, X, task):
    import tools.t1_grid_search as search
    return np.asarray(search.prediction(model, fam, X, task))


def _search(monkeypatch, tmp_path, request):
    import tools.t1_grid_search as search
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    (tmp_path / "runs").mkdir(exist_ok=True)
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(search, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    return search


# --------------------------------------------------------------------------- the real grid path


@pytest.mark.parametrize("mode", ["grid", "fixed"])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_grid_path_and_fixed_selection_evaluate_and_reload(tmp_path, monkeypatch, request, task, mode):
    search = _search(monkeypatch, tmp_path, request)
    X, y = _fake_frame(task)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    splits = dict(test_frac=.2, val_frac=.2, maint_frac=0.0, reg_cohort_bins=5)
    test_sets = {s: data_module.make_splits("fake", task, s, **splits).X_test for s in (20, 21, 50, 51)}
    job_root = tmp_path / "out"
    fit_original, predict_original = search.fit_candidate, search.prediction
    fitted = []

    def fit(family, params, allowed, seed, epochs, patience, **kw):
        # only training and validation rows reach a fit, never a test row (variants: plus column facts)
        extra = nv.data_requirements(family) if family in VARIANTS else set()
        assert set(allowed) == {"X_train", "y_train", "X_val", "y_val", "task", "classes"} | extra
        if extra:
            assert allowed["numeric_columns"] == 2
        if "categorical_groups" in extra:
            assert allowed["categorical_groups"] == [[2, 5]]
        rows = {tuple(r) for r in allowed["X_train"].tolist()} | {tuple(r) for r in allowed["X_val"].tolist()}
        assert not rows & {tuple(r) for r in test_sets[seed].tolist()}
        fitted.append((family, seed))
        return fit_original(family, params, allowed, seed, epochs, patience, **kw)

    def predict(model, family, Xq, task_, *extra):
        if any(Xq.shape == t.shape and torch.equal(Xq, t) for s, t in test_sets.items() if s >= 50):
            assert (job_root / f"{task}__fake" / family / "selection.json").exists()
        return predict_original(model, family, Xq, task_, *extra)

    monkeypatch.setattr(search, "fit_candidate", fit)
    monkeypatch.setattr(search, "prediction", predict)
    study = dict(status="test", development_seeds=[20, 21], evaluation_seeds=[50, 51], screen_epochs=3,
                 screen_patience=1, refit_epochs=4, refit_patience=1, finalists=2, torch_threads=1, splits=splits,
                 families=PACK_FAMILIES, datasets=[dict(name="fake", task_type=task)],
                 grids={f: _tiny_grid(f) for f in PACK_FAMILIES})
    if mode == "fixed":  # the pack's protocol: one candidate per family, evaluation seeds only
        study.update(selection="fixed", development_seeds=[],
                     grids={f: {k: v[:1] for k, v in _tiny_grid(f).items()} for f in PACK_FAMILIES})
    config = tmp_path / "grid.yaml"
    config.write_text(yaml.safe_dump(study))
    search.main([str(config), "--out", str(job_root), "--workers", "1", "--study", "V"])
    from model.common.tracking import iter_runs, load_run, load_state
    key = f"{task}__fake"
    for fam in PACK_FAMILIES:
        job = job_root / key / fam
        done = json.loads((job / "completed.json").read_text())
        stages = {st: len(list(iter_runs(tmp_path / "runs/t1/V" / key / fam / st))) for st in ("screen", "refit", "evaluation")}
        if mode == "grid":
            assert done["status"] == "completed" and done["screen_successes"] == 4
            assert stages == {"screen": 4, "refit": 4, "evaluation": 2}
            assert sum(f == fam for f, _ in fitted) == 10
        else:
            assert done["status"] == "completed" and done["screen_successes"] == 0
            assert stages == {"screen": 0, "refit": 0, "evaluation": 2}
            assert sum(f == fam for f, _ in fitted) == 2
            assert json.loads((job / "selection.json").read_text())["selection"] == "fixed"
        for unit in iter_runs(tmp_path / "runs/t1/V" / key / fam / "evaluation"):
            run = load_run(unit.path)
            row = records.unordered(run.record("trial"))
            recorded = run.array("test_prediction")
            data_state = load_state(unit.path, "data")
            Xt = data_state["X_test"]
            assert row["active_case_count"] == len(data_state["y_train"])
            if task == "classification":
                assert recorded.shape == (len(Xt), 3) and np.allclose(recorded.sum(1), 1, atol=1e-5)
            else:
                assert recorded.shape == (len(Xt), 1)
            if fam == "nnknn":
                continue
            state = search.trial_model(unit.path)
            assert set(state) == {"model_state", "info"} and state["info"]["spec"]["family"] == fam
            model = nv.from_state(state)
            # the case base is the training rows (transformed), never a test row
            assert model.base.cases.shape[0] == len(data_state["y_train"])
            assert torch.equal(model.base.cases, model.transform(data_state["X_train"]))
            again = search.prediction(model, fam, Xt, task)
            assert np.array_equal(np.asarray(again), recorded)
            # what a reuse stage (pair-RF adapter) needs from the unit: re-encoded inputs and the retrieval weights
            X_train, y_train = data_state["X_train"], data_state["y_train"]
            r = model.retrieval(model.transform(Xt))
            n_train = len(y_train)
            assert r["weights"].shape == (len(Xt), n_train) and torch.equal(r["case_indices"], torch.arange(n_train))
            assert torch.allclose(r["weights"].sum(1), torch.ones(len(Xt)), atol=1e-5)
            assert len(r["members"]) == model.members == (SWITCHES[fam].get("ens_members") or 1)
            for m in r["members"]:
                assert m["weights"].shape == (len(Xt), n_train) and m["query_features"].shape[0] == len(Xt)
                assert m["case_features"].shape[0] == n_train
            assert np.allclose(nv.aggregate(model.base, r["weights"]).numpy(), recorded, atol=1e-5)
            Xq = model.training_query_inputs(X_train, y_train)
            assert Xq.shape == model.base.cases.shape
            if model.stats is None:
                assert torch.equal(Xq, model.base.cases)
            else:  # ordered statistics of the recorded seed, as in the fit
                order = np.random.default_rng(nv.stream_seed(row["seed"], "ts_permutation")).permutation(n_train)
                assert torch.equal(Xq[:, -model.stats.width:],
                                   model.stats.ordered(X_train, y_train, task, data_state["num_classes"], order))
            loo = model.retrieval(Xq, query_case_ids=torch.arange(n_train))["weights"]
            assert torch.all(loo[torch.arange(n_train), torch.arange(n_train)] == 0)


# --------------------------------------------------------------------------- parameters and refusal


def test_parameters_are_exactly_the_plain_grid_plus_the_switches():
    import tools.t1_grid_search as search
    assert search.NNKNN_VARIANTS == frozenset(nv.FAMILIES) == frozenset(VARIANTS)
    for fam in VARIANTS:
        base, sw = nv.check_parameters(fam, _params(fam))
        assert base == BASE and sw == SWITCHES[fam]
        with pytest.raises(ValueError, match="exactly"):
            nv.check_parameters(fam, BASE)
        with pytest.raises(ValueError, match="exactly"):
            nv.check_parameters(fam, {**_params(fam), "batch_size": 64})
    for bad in (dict(sample_rate=0.0), dict(sample_rate=1.5)):
        with pytest.raises(ValueError, match="sample_rate"):
            nv.check_parameters("nnknn_samp", {**BASE, **bad})
    with pytest.raises(ValueError, match="ens_members"):
        nv.check_parameters("nnknn_ens", {**BASE, "ens_members": 0})
    with pytest.raises(ValueError, match="emb_bins"):
        nv.check_parameters("nnknn_emb", {**BASE, "emb_bins": True})
    with pytest.raises(ValueError, match="ts_prior_weight"):
        nv.check_parameters("nnknn_ts", {**BASE, "ts_prior_weight": 0})


def test_nnknn_ts_refuses_a_task_without_categorical_features(monkeypatch):
    import tools.t1_grid_search as search
    full = _split(monkeypatch, "classification", frame=False)
    allowed = _allowed(full, "nnknn_ts")
    assert allowed["categorical_groups"] == [] and allowed["numeric_columns"] == 3
    with pytest.raises(ValueError, match="no categorical feature"):
        search.fit_candidate("nnknn_ts", _params("nnknn_ts"), allowed, 7, 2, 1)
    # nnknn_plus on such a task is emb + ens + samp, without target statistics
    with contextlib.redirect_stdout(io.StringIO()):
        model, info = search.fit_candidate("nnknn_plus", _params("nnknn_plus"), _allowed(full, "nnknn_plus"), 7, 2, 1)
    assert model.stats is None and info["spec"]["ts"] is None and model.encoder is not None
    with pytest.raises(ValueError, match="needs data"):
        search.fit_candidate("nnknn_ts", _params("nnknn_ts"), _allowed(full, "nnknn_samp"), 7, 2, 1)


def test_one_hot_groups_from_training_rows():
    X = torch.tensor([[0.3, 1, 0, 0, 0, 1], [0.1, 0, 1, 0, 1, 0], [0.2, 0, 0, 1, 0, 1]], dtype=torch.float32)
    assert nv.one_hot_groups(X, 1, 2) == [[1, 4], [4, 6]]
    with pytest.raises(ValueError, match="expected"):
        nv.one_hot_groups(X, 1, 3)
    with pytest.raises(ValueError, match="does not close"):
        nv.one_hot_groups(torch.tensor([[1., 1.], [0., 0.]]), 0, 1)


# --------------------------------------------------------------------------- piecewise-linear encoding


def test_ple_edges_come_from_the_training_rows_and_follow_the_formula():
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(200, 1)), dtype=torch.float32)
    enc = nv.PiecewiseLinearEncoding.fit(x, 16)
    edges = np.unique(np.quantile(x[:, 0].numpy().astype(np.float64), np.linspace(0, 1, 17)).astype(np.float32))
    assert int(enc.bins[0]) == 16 and np.array_equal(enc.edges[0, :17].numpy(), edges)
    q = torch.linspace(-4, 4, 301)[:, None]
    out = enc(q).numpy()
    v = (q.numpy() - edges[:-1]) / (edges[1:] - edges[:-1])
    v[:, 0] = np.minimum(v[:, 0], 1)
    v[:, 1:-1] = np.clip(v[:, 1:-1], 0, 1)
    v[:, -1] = np.maximum(v[:, -1], 0)
    assert out.shape == (301, 16) and np.allclose(out, v, atol=1e-6)
    # monotone: every component and their sum are non-decreasing in x
    assert (np.diff(out, axis=0) >= -1e-6).all() and (np.diff(out.sum(1)) > 0).all()
    # inside the training range: the number of full bins plus the fraction of the current one
    inside = (q[:, 0] >= edges[0]) & (q[:, 0] <= edges[-1])
    assert ((out[inside.numpy()] >= -1e-6) & (out[inside.numpy()] <= 1 + 1e-6)).all()


def test_ple_fewer_bins_for_few_values_constant_columns_and_one_hot_passthrough():
    X = torch.tensor([[0., 5., 1., 0.], [1., 5., 0., 1.], [2., 5., 1., 0.], [0., 5., 0., 1.]])
    enc = nv.PiecewiseLinearEncoding.fit(X[:, :2], 16)
    assert enc.bins.tolist() == [2, 0] and enc.out_features == 3  # 3 values -> 2 bins; constant -> one zero column
    out = nv.transform_rows(X, 2, enc, None)
    assert out.shape == (4, 5)
    assert torch.equal(out[:, 3:], X[:, 2:])  # the one-hot columns pass through unchanged
    assert torch.equal(out[:, 2], torch.zeros(4))
    # training values 0, 1, 2, 0: quantile edges 0, 0.5, 2
    assert torch.equal(enc.edges[0, :3], torch.tensor([0., 0.5, 2.]))
    assert torch.allclose(out[:, :2], torch.tensor([[0., 0.], [1., 1 / 3], [1., 1.], [0., 0.]]))
    assert nv.PiecewiseLinearEncoding.fit(X[:, :0], 16).out_features == 0  # no numeric column: nothing encoded
    assert torch.equal(nv.transform_rows(X[:, 2:], 0, nv.PiecewiseLinearEncoding.fit(X[:, :0], 16), None), X[:, 2:])


def test_emb_fit_encodes_with_training_edges_only(monkeypatch):
    full = _split(monkeypatch, "regression")
    seen = []
    original = nv.PiecewiseLinearEncoding.fit.__func__

    def spy(cls, X_num, n_bins):
        seen.append(X_num.clone())
        return original(cls, X_num, n_bins)

    monkeypatch.setattr(nv.PiecewiseLinearEncoding, "fit", classmethod(spy))
    model, info = _fit("nnknn_emb", full)
    assert len(seen) == 1 and torch.equal(seen[0], full.X_train[:, :2])
    assert info["spec"]["d_num"] == 2 and model.base.cases.shape[1] == model.encoder.out_features + 3
    assert torch.equal(model.base.cases[:, -3:], full.X_train[:, 2:])


# --------------------------------------------------------------------------- ensemble


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_ensemble_shapes_mean_aggregation_and_seeded_determinism(monkeypatch, task):
    full = _split(monkeypatch, task, frame=False)
    model, info = _fit("nnknn_ens", full)
    n, d = full.X_train.shape
    assert model.ens_scale.shape == (3, d) and model.ens_bias.shape == (3, n)
    model.eval()
    with torch.no_grad():
        members = model.member_outputs(full.X_test)
        mean = model(full.X_test)
    assert len(members) == 3 and all(m.shape == mean.shape for m in members)
    assert mean.shape == ((len(full.X_test), 3) if task == "classification" else (len(full.X_test), 1))
    assert torch.allclose(mean, torch.stack(members).mean(0))
    assert not torch.allclose(members[0], members[1])  # members differ
    if task == "classification":
        assert torch.allclose(mean.sum(1), torch.ones(len(mean)), atol=1e-5)
    pred = _predict(model, "nnknn_ens", full.X_test, task)
    assert np.allclose(pred, mean.numpy())
    again, _ = _fit("nnknn_ens", full)
    other, _ = _fit("nnknn_ens", full, seed=8)
    assert np.array_equal(_predict(again, "nnknn_ens", full.X_test, task), pred)
    assert not np.array_equal(_predict(other, "nnknn_ens", full.X_test, task), pred)


def test_ensemble_initialisation_and_member_bias():
    torch.manual_seed(0)
    X = torch.randn(30, 4)
    y = (X[:, 0] > 0).long()
    data = dict(X_train=X, y_train=y, X_val=X[:6], y_val=y[:6], task="classification", classes=2)
    import tools.t1_grid_search as search
    with contextlib.redirect_stdout(io.StringIO()):
        model, info = nv.fit("nnknn_ens", {**BASE, "ens_members": 8}, data, 3, 1, 0, search.nnknn_core_settings)
        twin, _ = nv.fit("nnknn_ens", {**BASE, "ens_members": 8}, data, 3, 1, 0, search.nnknn_core_settings)
    assert model.ens_scale.shape == (8, 4) and torch.equal(model.ens_scale, twin.ens_scale)
    # a member's own bias shifts only its own retrieval
    model.eval()
    with torch.no_grad():
        before = model.member_outputs(X[:5])
        model.ens_bias[2].add_(torch.linspace(-3, 3, 30))
        after = model.member_outputs(X[:5])
    assert all(torch.equal(before[m], after[m]) for m in range(8) if m != 2)
    assert not torch.equal(before[2], after[2])


@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_build_base_is_build_model_up_to_rounding(representation):
    import tools.t1_grid_search as search
    from model.common.core import CoreConfig, build_model
    X, y = _fake_xy("classification", n=50)
    X, y = torch.tensor(X), torch.tensor(y)
    cc = CoreConfig(task_type="classification", seed=4, **search.nnknn_core_settings({**BASE,
                                                                                      "representation": representation}))
    with contextlib.redirect_stdout(io.StringIO()):
        plain = build_model(X, y, cc, 3)
        ours = nv.build_base(X, y, cc, 3)
    assert math.isclose(ours.case_default_bias, plain.case_default_bias, rel_tol=1e-5)
    assert ours.t1_bias_init["rule"] == "knn_mean" and ours.t1_bias_init["k"] == plain.t1_bias_init["k"]
    for (k, a), b in zip(plain.state_dict().items(), ours.state_dict().values()):
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), k


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation", ["raw", "mlp"])
@pytest.mark.parametrize("glocal", [1, 4])
def test_matrix_form_retrieval_equals_the_model_forward(monkeypatch, task, representation, glocal):
    """retrieval_output is NN_KNN_Model.forward(..., exclude_identical=False)[0] of the grid's core, with LOO ids, a
    case mask and the pre-top-k mask, up to float rounding; also after training moved the biases and weights."""
    full = _split(monkeypatch, task, frame=False)
    model, _ = _fit("nnknn_samp", full, epochs=3, patience=5, representation=representation, glocal_fw_set_num=glocal,
                    top_k=10)
    base = model.base
    ids = torch.arange(0, len(full.y_train), 3)
    mask = torch.rand(len(full.y_train), generator=torch.Generator().manual_seed(1)) > 0.4
    for train_mode in (True, False):
        base.train(train_mode)
        model.train(train_mode)
        with torch.no_grad():
            for kw in ({}, dict(query_case_ids=ids), dict(query_case_ids=ids, case_mask=mask)):
                Xq = full.X_train[ids] if kw else full.X_test
                ours = nv.retrieval_output(base, Xq, base.cases, base.biases, **kw)
                theirs = base(Xq, exclude_identical=False, **kw)[0]
                assert ours.shape == theirs.shape
                assert torch.allclose(ours, theirs, atol=1e-5), (train_mode, kw)


# --------------------------------------------------------------------------- candidate sampling


def test_candidate_mask_size_and_seed():
    g = torch.Generator().manual_seed(0)
    assert int(nv.candidate_mask(100, 0.3, 3, g).sum()) == 30
    assert int(nv.candidate_mask(10, 0.3, 3, g).sum()) == 4      # ceil(3.0) = 3 < top_k + 1
    assert int(nv.candidate_mask(10, 0.3, 10, g).sum()) == 10    # at most every case
    assert int(nv.candidate_mask(7, 1.0, 3, g).sum()) == 7
    a = nv.candidate_mask(50, 0.3, 3, torch.Generator().manual_seed(5))
    b = nv.candidate_mask(50, 0.3, 3, torch.Generator().manual_seed(5))
    assert torch.equal(a, b) and not torch.equal(a, nv.candidate_mask(50, 0.3, 3, torch.Generator().manual_seed(6)))


def test_sampling_is_training_only_excludes_the_own_case_and_is_seeded(monkeypatch):
    full = _split(monkeypatch, "classification", frame=False)
    n = len(full.y_train)
    calls = []
    original = nv.NNKNNVariant.member_output

    def spy(self, m, Xt, **kw):
        calls.append((self.training, len(Xt), kw.get("case_mask"), kw.get("query_case_ids")))
        return original(self, m, Xt, **kw)

    monkeypatch.setattr(nv.NNKNNVariant, "member_output", spy)
    model, info = _fit("nnknn_samp", full, epochs=2, patience=5)
    train_calls = [c for c in calls if c[0]]
    assert train_calls and all(c[2] is not None and c[2].shape == (n,) and int(c[2].sum()) == max(-(-3 * n // 10), 4)
                               for c in train_calls)
    assert all(c[3] is not None for c in train_calls)  # identity LOO: each query's own case id
    assert all(c[2] is None for c in calls if not c[0])  # validation: every case
    calls.clear()
    pred = _predict(model, "nnknn_samp", full.X_test, "classification")
    assert calls and all(c[2] is None for c in calls)  # test: every case
    # in a masked training retrieval the own case and every unsampled case get weight 0
    mask, ids = train_calls[0][2], train_calls[0][3]
    model.train()
    r = model.base.retrieve(full.X_train[ids], exclude_identical=False, case_mask=mask, query_case_ids=ids)
    w = r["weights"]
    assert torch.all(w[:, ~mask] == 0)
    assert torch.all(w[torch.arange(len(ids)), ids] == 0)
    assert torch.allclose(w.sum(1), torch.ones(len(ids)))
    monkeypatch.setattr(nv.NNKNNVariant, "member_output", original)
    again, _ = _fit("nnknn_samp", full, epochs=2, patience=5)
    assert np.array_equal(_predict(again, "nnknn_samp", full.X_test, "classification"), pred)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_variant_loop_with_nothing_switched_on_equals_plain_nnknn(monkeypatch, task, representation):
    """sample_rate 1 keeps every case: the variants' training loop then trains the plain nnknn model (up to the float
    rounding of the matrix-form distance)."""
    import tools.t1_grid_search as search
    full = _split(monkeypatch, task, frame=False)
    base = dict(representation=representation)
    with contextlib.redirect_stdout(io.StringIO()):
        plain, pinfo = search.fit_candidate("nnknn", {**BASE, **base}, _allowed(full, "nnknn"), 7, 6, 2)
        variant, vinfo = search.fit_candidate("nnknn_samp", {**BASE, **base, "sample_rate": 1.0},
                                              _allowed(full, "nnknn_samp"), 7, 6, 2)
    assert pinfo["best_epoch"] == vinfo["best_epoch"] and pinfo["epochs_run"] == vinfo["epochs_run"]
    assert all(torch.allclose(a, b, atol=1e-4) for a, b in zip(plain.state_dict().values(),
                                                               variant.base.state_dict().values()))
    assert np.allclose(_predict(plain, "nnknn", full.X_test, task), _predict(variant, "nnknn_samp", full.X_test, task),
                       atol=1e-4)


# --------------------------------------------------------------------------- ordered target statistics


def test_ordered_statistics_never_use_the_own_target():
    rng = np.random.default_rng(0)
    cats = rng.integers(0, 3, size=(40, 2))
    targets = rng.normal(size=(40, 1))
    order = rng.permutation(40)
    prior = np.array([0.25])
    out = nv.ordered_statistics(cats, targets, order, prior, 1.0, [3, 3])
    for p, i in enumerate(order):
        for g in range(2):
            before = [j for j in order[:p] if cats[j, g] == cats[i, g]]
            expect = (targets[before, 0].sum() + prior[0]) / (len(before) + 1.0)
            assert np.isclose(out[i, g], expect)
    assert np.allclose(out[order[0]], prior[0])  # the first row sees only the prior
    for i in range(40):  # changing a row's own target never changes its own statistic
        changed = targets.copy()
        changed[i] += 100.0
        assert np.array_equal(nv.ordered_statistics(cats, changed, order, prior, 1.0, [3, 3])[i], out[i])


def test_case_and_query_statistics_use_all_training_rows_with_smoothing():
    # groups: columns 1-3 (3 categories) after one numeric column
    X = torch.tensor([[0., 1, 0, 0], [0., 1, 0, 0], [0., 0, 1, 0], [0., 0, 0, 1], [0., 1, 0, 0]])
    y = torch.tensor([1, 0, 1, 1, 1])
    stats = nv.TargetStatistics.fit(X, y, "classification", 2, [[1, 4]], 1.0)
    prior = 4 / 5
    assert np.isclose(float(stats.prior), prior) and stats.width == 1  # two classes: the class-1 rate only
    full = stats.full(X).numpy()[:, 0]
    expect = {0: (2 + prior) / (3 + 1), 1: (1 + prior) / (1 + 1), 2: (1 + prior) / (1 + 1)}
    assert np.allclose(full, [expect[c] for c in (0, 0, 1, 2, 0)])
    unseen = torch.tensor([[0., 0, 0, 0]])  # a category the training rows never had (all-zero one-hot)
    assert np.isclose(float(stats.full(unseen)), prior)
    multi = nv.TargetStatistics.fit(X, torch.tensor([0, 1, 2, 2, 0]), "classification", 3, [[1, 4]], 2.0)
    assert multi.width == 3
    assert np.allclose(multi.full(X[:1]).numpy(), (np.array([2, 1, 0]) + 2.0 * np.array([.4, .2, .4])) / (3 + 2))
    reg = nv.TargetStatistics.fit(X, torch.tensor([1., -1., 2., 0., 3.]), "regression", None, [[1, 4]], 1.0)
    assert reg.width == 1 and np.isclose(float(reg.full(X[2:3])), (2. + 1.) / 2.)
    # the ordered statistics of a training row differ from its case statistic: they exclude its own target
    order = np.arange(5)
    ordered = stats.ordered(X, y, "classification", 2, order).numpy()[:, 0]
    assert np.isclose(ordered[0], prior) and np.isclose(ordered[1], (1 + prior) / 2) and np.isclose(ordered[4], (1 + prior) / 3)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_ts_fit_uses_ordered_queries_and_full_cases(monkeypatch, task):
    full = _split(monkeypatch, task)
    calls = []
    original = nv.NNKNNVariant.member_output

    def spy(self, m, Xt, **kw):
        calls.append((self.training, Xt.clone(), kw.get("query_case_ids")))
        return original(self, m, Xt, **kw)

    monkeypatch.setattr(nv.NNKNNVariant, "member_output", spy)
    model, info = _fit("nnknn_ts", full)
    stats = model.stats
    width = 3 if task == "classification" else 1
    assert info["spec"]["ts"]["groups"] == [[2, 5]] and stats.width == width
    cases = model.base.cases
    assert cases.shape[1] == 5 + width and torch.equal(cases[:, :5], full.X_train)
    assert torch.allclose(cases[:, 5:], stats.full(full.X_train))
    order = np.random.default_rng(nv.stream_seed(7, "ts_permutation")).permutation(len(full.y_train))
    ordered = stats.ordered(full.X_train, full.y_train, task, full.num_classes, order)
    train_calls = [c for c in calls if c[0]]
    assert train_calls
    for _, Xt, ids in train_calls:
        assert torch.equal(Xt[:, 5:], ordered[ids]) and torch.equal(Xt[:, :5], full.X_train[ids])
    # the statistics of all rows are computed from the training rows only
    tr = full.y_train.numpy()
    if task == "regression":
        assert np.isclose(float(stats.prior), tr.mean())


# --------------------------------------------------------------------------- state round trip


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("fam", VARIANTS)
@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_state_round_trip_gives_identical_predictions(tmp_path, monkeypatch, fam, task, representation):
    full = _split(monkeypatch, task)
    model, info = _fit(fam, full, representation=representation)
    state = records.storable(dict(model_state=model.state_dict(), info=info))
    torch.save(state, tmp_path / "s.pt")
    with contextlib.redirect_stdout(io.StringIO()):
        back = nv.from_state(torch.load(tmp_path / "s.pt", weights_only=True))
    assert np.array_equal(_predict(back, fam, full.X_test, task), _predict(model, fam, full.X_test, task))
    assert back.case_count() == model.case_count() == len(full.y_train)


# --------------------------------------------------------------------------- existing families unchanged


# trial_config of a plain nnknn candidate, taken from tools/t1_grid_search.py at b03e162 before the variants existed
EXPECTED_NNKNN_TRIAL_CONFIG = {
    "kind": "t1_grid_trial", "task": "classification__iris", "family": "nnknn", "candidate_id": "d29e4c1ca62b28d3",
    "parameters": {"representation": "raw", "top_k": 3, "lr_case": 0.001, "glocal_fw_set_num": 1, "tau": 0.5},
    "stage": "evaluation", "seed": 50, "epochs": 300, "patience": 40, "test": True,
    "data": {"dataset": {"name": "iris", "task_type": "classification"},
             "splits": {"test_frac": 0.2, "val_frac": 0.2, "maint_frac": 0.0, "reg_cohort_bins": 5}},
    "runtime": {"torch_threads": 1, "deterministic_algorithms": False}}
EXPECTED_NNKNN_IDENTITY = "62a11ab39dc34d3eb40e20c5e83fc4b62ee852105f8b0be1346c4583760c7b8a"


def test_plain_nnknn_trial_config_is_unchanged(monkeypatch):
    import tools.t1_grid_search as search
    from model.common.artifacts import config_id
    from model.common.tracking import config_identity
    monkeypatch.delenv("NNKNN_DETERMINISTIC", raising=False)
    src = yaml.safe_load((REPO / "configs/t1/grid_search_20261009.yaml").read_text())
    params = {k: v[0] for k, v in src["grids"]["nnknn"].items()}
    assert config_id(params) == "d29e4c1ca62b28d3"
    loader = search.split_loader(dict(splits=src["splits"]), dict(name="iris", task_type="classification"))
    config = search.trial_config("/x/o/classification__iris/nnknn", "nnknn", config_id(params), params, "evaluation",
                                 loader, 50, 300, 40, True, torch_threads=1)
    assert config == EXPECTED_NNKNN_TRIAL_CONFIG
    assert config_identity(config) == EXPECTED_NNKNN_IDENTITY
    assert search.nnknn_core_settings(params) == {**params, "batch_size": 64, "lr_glocal": 0.001, "lr_feature": 0.0001}


def _base_module(tmp_path):
    try:
        text = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:tools/t1_grid_search.py"], check=True,
                              capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git {BASE_COMMIT} not readable: {exc}")
    assert "nnknn_emb" not in text
    path = tmp_path / "base" / "tools" / "t1_grid_search_base.py"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("t1_grid_search_base", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


def test_existing_families_keep_unit_identity_and_numbers(tmp_path, request, monkeypatch):
    import tools.t1_grid_search as search
    from model.common.tracking import config_identity
    old = _base_module(tmp_path)
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    src = yaml.safe_load((REPO / "configs/t1/grid_search_20261009.yaml").read_text())
    pack = yaml.safe_load((REPO / "configs/t1/baselines_20261130/legacy_classification.yaml").read_text())
    tabpfn = dict(model_version="v2", n_estimators=4, max_train_rows=3000, max_features=500)
    grids = {**src["grids"], **pack["grids"]}
    loader = search.split_loader(dict(splits=src["splits"]), dict(name="iris", task_type="classification"))
    for fam in ("nnknn", "knn", "mlp", "catboost", "tabm", "tabpfn", "rf", "linear", "modernnca"):
        params = tabpfn if fam == "tabpfn" else {k: v[0] for k, v in grids[fam].items()}
        for stage, seed, test in (("screen", 20, False), ("evaluation", 50, True)):
            args = (tmp_path / "o" / "classification__iris" / fam, fam, "c" * 16, params, stage, loader, seed, 60, 15, test)
            new, before = search.trial_config(*args), old.trial_config(*args)
            assert new == before and config_identity(new) == config_identity(before)
        assert search.extra_classes(fam, loader(50)) == old.extra_classes(fam, loader(50))
    for families in (src["families"], ["tabpfn"], pack["families"]):
        assert search.baseline_environment(families) == old.baseline_environment(families)
    full = loader(50)
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task="classification",
                   classes=full.num_classes)
    for fam, params in (("nnknn", {k: v[0] for k, v in src["grids"]["nnknn"].items()}),
                        ("nnknn", {k: v[-1] for k, v in src["grids"]["nnknn"].items()}),
                        ("knn", {k: v[0] for k, v in src["grids"]["knn"].items()})):
        preds = []
        for module in (search, old):
            with contextlib.redirect_stdout(io.StringIO()):
                model, info = module.fit_candidate(fam, params, allowed, 50, 4, 1)
            preds.append(np.asarray(module.prediction(model, fam, full.X_test, "classification",
                                                      *module.extra_classes(fam, full))))
        assert np.array_equal(preds[0], preds[1]), fam


# --------------------------------------------------------------------------- pack configs


def _configs():
    return {f.stem: (f.read_text(encoding="utf-8"), yaml.safe_load(f.read_text(encoding="utf-8")))
            for f in sorted(PACK.glob("*.yaml"))}


def test_pack_configs_are_the_generated_fixed_winner_configs_of_the_29_tasks(monkeypatch):
    import tools.t1_grid_search as search
    import tools.t1_nnknn_variants_configs as gen
    assert gen.main(["--check"]) == 0  # committed configs are exactly the generator's output
    assert gen.CATEGORICAL == CATEGORICAL_TASKS and gen.STUDY == STUDY
    configs = _configs()
    confirm = {p.stem for p in (REPO / "configs/t1/confirm_final_20261013").glob("*.yaml")} - {"regression__tabarena_363697"}
    assert set(configs) == confirm and len(confirm) == 29
    sources = {"legacy": yaml.safe_load((REPO / "configs/t1/grid_search_20261009.yaml").read_text()),
               "transfer": yaml.safe_load((REPO / "configs/t1/grid_transfer_20261013.yaml").read_text())}
    for key, (text, cfg) in configs.items():
        assert CHOICE in text and STUDY in text
        assert len(cfg["datasets"]) == 1
        ds = cfg["datasets"][0]
        assert search.task_key(ds) == key
        group = "legacy" if ds in sources["legacy"]["datasets"] else "transfer"
        src = sources[group]
        assert ds in src["datasets"] and cfg["splits"] == src["splits"]
        assert cfg["splits"].get("max_train") == (3000 if group == "transfer" else None)
        assert cfg["selection"] == "fixed" and search.fixed_selection(cfg)
        assert cfg["development_seeds"] == [] and cfg["evaluation_seeds"] == [50, 51, 52]
        assert (cfg["refit_epochs"], cfg["refit_patience"], cfg["torch_threads"]) == (
            src["refit_epochs"], src["refit_patience"], 1)
        expected_families = [f for f in PACK_FAMILIES if f != "nnknn_ts" or key in CATEGORICAL_TASKS]
        assert cfg["families"] == expected_families and list(cfg["grids"]) == expected_families
        # the plain nnknn winner of the task's source grid, as frozen in confirm_final_20261013
        frozen = yaml.safe_load((REPO / "configs/t1/confirm_final_20261013" / f"{key}.yaml").read_text())
        core = frozen["core_by_dataset"][key]
        win = {k: core[k] for k in nv.BASE_PARAMETERS}
        assert search.nnknn_core_settings(win) == core
        for k, v in win.items():
            assert v in src["grids"]["nnknn"][k]  # a candidate of the plain grid
        for fam in expected_families:
            cands = search.expand_grid(cfg["grids"][fam])
            assert len(cands) == 1
            switches = {"nnknn": {}, "nnknn_emb": dict(emb_bins=8), "nnknn_ens": dict(ens_members=4),
                        "nnknn_samp": dict(sample_rate=0.3), "nnknn_ts": dict(ts_prior_weight=1.0),
                        "nnknn_plus": dict(emb_bins=8, ens_members=4, sample_rate=0.3, ts_prior_weight=1.0)}[fam]
            assert cands[0] == {**win, **switches}, (key, fam)
            if fam != "nnknn":
                nv.check_parameters(fam, cands[0])
    # the plain nnknn candidate id is the source grid's winner id
    from model.common.artifacts import config_id
    cfg = configs["regression__tabarena_363631"][1]
    assert config_id(search.expand_grid(cfg["grids"]["nnknn"])[0]) == config_id(
        dict(representation="mlp", top_k=3, lr_case=0.01, glocal_fw_set_num=1, tau=1.0))


def test_pack_declaration_and_r760_unit_paths(tmp_path):
    text = (PACK / "DECLARATION.md").read_text(encoding="utf-8")
    assert CHOICE in text and STUDY in text
    for word in ("split_indices_sha256", "piecewise-linear", "BatchEnsemble", "ordered", "deviation",
                 "selection: fixed", "confirm_final_20261013"):
        assert word in text, word
    for task in CATEGORICAL_TASKS:
        assert task.split("__")[1] in text
    from model.common.tracking import MAX_PATH
    root = tmp_path.resolve()
    units = [(f"{d['task_type']}__{d['name']}", fam, "evaluation", "0" * 16, "s52")
             for _, cfg in _configs().values() for d in cfg["datasets"] for fam in cfg["families"]]
    longest = max(records.event_path_length(STUDY, *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20
