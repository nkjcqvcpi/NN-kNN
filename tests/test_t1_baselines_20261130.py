"""Comparison baselines 2026-11-30 (configs/t1/baselines_20261130/): opt-in families ``rf``, ``linear`` and
``modernnca`` of tools/t1_grid_search.py, tuned through the grid's own screen/refit/select protocol. Existing families
(nnknn, knn, mlp, catboost, tabm, tabpfn) keep their unit identity and their numbers (checked against the module at
git HEAD).
"""
from __future__ import annotations

import concurrent.futures
import importlib.util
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
from model.t1 import modernnca_baseline as mn  # noqa: E402
from model.t1 import records  # noqa: E402

PACK = REPO / "configs/t1/baselines_20261130"
CHOICE = "exploratory, our choice, not a PI decision"
FAMILIES = ["rf", "linear", "modernnca"]
MNCA_TINY = dict(dim=[8, 16], n_blocks=[1], dropout=[0.1], lr=[0.01], sample_rate=[0.5], d_block=[16],
                 weight_decay=[0.0002], temperature=[1.0], n_frequencies=[4], frequency_scale=[0.0443], d_embedding=[3])
MNCA_DEFAULT = dict(dim=128, n_blocks=0, dropout=0.1, lr=0.01, sample_rate=0.5, d_block=512, weight_decay=0.0002,
                    temperature=1.0, n_frequencies=77, frequency_scale=0.04431360576139521, d_embedding=34)


def _one(grid):
    return {k: v[0] for k, v in grid.items()}


def _tiny_grids(task):
    linear = (dict(C=[0.1, 1.0], class_weight=[None], max_iter=[2000]) if task == "classification"
              else dict(alpha=[0.1, 10.0]))
    rf = dict(n_estimators=[20], max_features=["sqrt", 1.0], min_samples_leaf=[1], min_samples_split=[2])
    return dict(rf=rf, linear=linear, modernnca=MNCA_TINY)


def _fake_xy(task, n=60, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 4.0 * y  # learnable
    else:
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _allowed(full, classes=None, fam=None):
    """The grid's data dict of a fit (fit_trial); ``modernnca`` also gets the count of leading numeric columns (all
    columns of the ndarray fakes)."""
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
                   classes=full.num_classes if classes is None else classes)
    if fam == "modernnca":
        allowed["numeric_columns"] = int(full.X_train.shape[1])
    return allowed


def _fake_frame(task, n=60, seed=0):
    """A frame with two numeric columns and one categorical column (3 levels): the preprocessed features are the 2
    standardised numeric columns first, then a 3-column one-hot block (model/t1/data.py)."""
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


def _search(monkeypatch, tmp_path, request):
    import tools.t1_grid_search as search
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    (tmp_path / "runs").mkdir(exist_ok=True)
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(search, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    return search


# --------------------------------------------------------------------------- the real grid path


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_grid_path_screen_refit_select_evaluate(tmp_path, monkeypatch, request, task):
    search = _search(monkeypatch, tmp_path, request)
    X, y = _fake_xy(task)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X, y, {}))
    splits = dict(test_frac=.2, val_frac=.2, maint_frac=0.0, reg_cohort_bins=5)
    test_sets = {s: data_module.make_splits("fake", task, s, **splits).X_test for s in (20, 21, 50, 51)}
    job_root = tmp_path / "out"
    fit_original, predict_original = search.fit_candidate, search.prediction
    fitted = []

    def fit(family, params, allowed, seed, epochs, patience, **kw):
        # only training and validation rows reach a fit, never a test row (modernnca: plus a column count)
        extra = {"numeric_columns"} if family == "modernnca" else set()
        assert set(allowed) == {"X_train", "y_train", "X_val", "y_val", "task", "classes"} | extra
        if family == "modernnca":
            assert allowed["numeric_columns"] == allowed["X_train"].shape[1] == 3  # ndarray: every column numeric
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
                 families=FAMILIES, datasets=[dict(name="fake", task_type=task)], grids=_tiny_grids(task))
    config = tmp_path / "grid.yaml"
    config.write_text(yaml.safe_dump(study))
    search.main([str(config), "--out", str(job_root), "--workers", "1", "--study", "B"])
    env = json.loads((job_root / "study.json").read_text())["environment"]
    assert env["vendored_code"]["modernnca"]["commit"] == mn.SOURCE["commit"]
    assert "threadpoolctl" in env["baseline_packages"]
    from model.common.tracking import iter_runs, load_run, load_state
    key = f"{task}__fake"
    for fam in FAMILIES:
        job = job_root / key / fam
        done = json.loads((job / "completed.json").read_text())
        assert done["status"] == "completed" and done["screen_successes"] == 4
        assert json.loads((job / "selection.json").read_text())["development_seeds"] == [20, 21]
        assert len(json.loads((job / "shortlist.json").read_text())["candidate_ids"]) == 2
        stages = {st: len(list(iter_runs(tmp_path / "runs/t1/B" / key / fam / st))) for st in ("screen", "refit", "evaluation")}
        assert stages == {"screen": 4, "refit": 4, "evaluation": 2}
        assert sum(f == fam for f, _ in fitted) == 10
        for unit in iter_runs(tmp_path / "runs/t1/B" / key / fam / "evaluation"):
            run = load_run(unit.path)
            row = records.unordered(run.record("trial"))
            recorded = run.array("test_prediction")
            data_state = load_state(unit.path, "data")
            Xt = data_state["X_test"]
            if task == "classification":
                assert recorded.shape == (len(Xt), 3) and (recorded >= 0).all()
                assert np.allclose(recorded.sum(1), 1, atol=1e-5)
                assert set(row["test_metrics"]) == {"accuracy", "loss"} and row["test_metrics"]["accuracy"] > 0.5
            else:
                assert recorded.shape == (len(Xt),)
            assert row["active_case_count"] == (len(data_state["y_train"]) if fam == "modernnca" else None)
            # the saved unit reloads and reproduces the recorded test predictions
            model = search.trial_model(unit.path)
            if fam == "modernnca":
                state = model
                assert set(state) == {"model_state", "info"}
                model = mn.from_state(state)
                # the candidate set is the training rows exactly, never a test row
                assert torch.equal(state["model_state"]["candidate_x"], data_state["X_train"])
                assert torch.equal(state["model_state"]["candidate_y"], data_state["y_train"])
            again = search.prediction(model, fam, Xt, task, *((3,) if task == "classification" else ()))
            assert np.array_equal(np.asarray(again), recorded)


# --------------------------------------------------------------------------- per-family behaviour


def _params(fam, task):
    return _one(_tiny_grids(task)[fam])


@pytest.mark.parametrize("fam", FAMILIES)
def test_probabilities_cover_classes_missing_from_training(monkeypatch, fam):
    import tools.t1_grid_search as search
    X, y = _fake_xy("classification", n=80)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X, y, {}))
    full = data_module.make_splits("fake", "classification", 50, test_frac=.2, val_frac=.2)
    assert set(full.y_train.tolist()) == {0, 1, 2}
    model, _ = search.fit_candidate(fam, _params(fam, "classification"), _allowed(full, classes=4, fam=fam), 50, 3, 1)
    # the task has 4 classes; class 3 never occurs in training (as a class absent from a training split)
    p = search.prediction(model, fam, full.X_test, "classification", *((4,) if fam != "modernnca" else ()))
    assert p.shape == (len(full.y_test), 4) and np.all(p[:, 3] == 0) and (p >= 0).all()
    assert np.allclose(p.sum(1), 1, atol=1e-5)
    full.num_classes = 4
    assert search.extra_classes(fam, full) == (() if fam == "modernnca" else (4,))


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("fam", FAMILIES)
def test_fit_is_deterministic_for_a_seed(monkeypatch, fam, task):
    import tools.t1_grid_search as search
    X, y = _fake_xy(task)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X, y, {}))
    full = data_module.make_splits("fake", task, 50, test_frac=.2, val_frac=.2)
    params = _params(fam, task)
    preds = []
    for seed in (7, 7, 8):
        model, _ = search.fit_candidate(fam, params, _allowed(full, fam=fam), seed, 4, 1)
        preds.append(np.asarray(search.prediction(model, fam, full.X_test, task, *search.extra_classes(fam, full))))
    assert np.array_equal(preds[0], preds[1])
    if fam != "linear":  # lbfgs logistic regression and Ridge do not depend on the seed
        assert not np.array_equal(preds[0], preds[2])


def test_sklearn_comparators_are_the_declared_estimators(monkeypatch):
    import tools.t1_grid_search as search
    for task in ("classification", "regression"):
        X, y = _fake_xy(task)
        monkeypatch.setattr(data_module, "_load_raw", lambda *a, X=X, y=y: (X, y, {}))
        full = data_module.make_splits("fake", task, 50, test_frac=.2, val_frac=.2)
        rf, _ = search.fit_candidate("rf", dict(n_estimators=300, max_features=0.5, min_samples_leaf=2,
                                                min_samples_split=8), _allowed(full), 50, 0, 0)
        assert rf.n_estimators == 300 and rf.random_state == 50 and rf.n_jobs == 1 and rf.max_features == 0.5
        linear_params = (dict(C=0.1, class_weight="balanced", max_iter=2000) if task == "classification"
                         else dict(alpha=3.0))
        lin, _ = search.fit_candidate("linear", linear_params, _allowed(full), 50, 0, 0)
        if task == "classification":
            assert type(lin).__name__ == "LogisticRegression" and lin.solver == "lbfgs" and lin.l1_ratio == 0.0
            assert lin.max_iter == 2000 and lin.class_weight == "balanced" and lin.C == 0.1
        else:
            assert type(lin).__name__ == "Ridge" and lin.alpha == 3.0
        with pytest.raises(ValueError):
            search.fit_candidate("linear", {"alpha": 1.0} if task == "classification" else {"C": 1.0},
                                 _allowed(full), 50, 0, 0)
    with pytest.raises(ValueError):
        search.fit_candidate("rf", dict(n_estimators=3), _allowed(full), 50, 0, 0)


# --------------------------------------------------------------------------- ModernNCA


def _plr_np(net, x):
    """Official input of the encoder: PLR-lite embeddings of the d_num leading (numeric) columns, the other (one-hot)
    columns appended unchanged; no embedding when d_num is 0."""
    d_num = net.d_num
    if d_num == 0:
        return x
    f = net.num_embeddings[0].frequencies.detach().double().numpy()        # (d_num, k)
    lin = net.num_embeddings[1]
    W, b = lin.weight.detach().double().numpy(), lin.bias.detach().double().numpy()
    z = 2 * np.pi * f[None] * x[:, :d_num, None]                            # (n, d_num, k)
    z = np.concatenate([np.cos(z), np.sin(z)], -1)                          # (n, d_num, 2k)
    emb = np.maximum(z @ W.T + b, 0).reshape(len(x), -1)                    # (n, d_num * d_embedding)
    return np.concatenate([emb, x[:, d_num:]], 1)


def _encode_np(net, x):
    h = _plr_np(net, x)
    h = h @ net.encoder.weight.detach().double().numpy().T + net.encoder.bias.detach().double().numpy()
    if net.n_blocks > 0:  # eval mode: BatchNorm with running statistics, dropout off, no skip connection (official)
        def bn(m, v):
            return ((v - m.running_mean.double().numpy()) / np.sqrt(m.running_var.double().numpy() + m.eps)
                    * m.weight.detach().double().numpy() + m.bias.detach().double().numpy())
        for block in net.post_encoder[:-1]:
            norm, l1, _, _, l2 = block.block
            v = bn(norm, h)
            v = np.maximum(v @ l1.weight.detach().double().numpy().T + l1.bias.detach().double().numpy(), 0)
            h = v @ l2.weight.detach().double().numpy().T + l2.bias.detach().double().numpy()
        h = bn(net.post_encoder[-1], h)
    return h


def _softmax(a):
    a = a - a.max(1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(1, keepdims=True)


@pytest.mark.parametrize("d_num", [3, 2, 0])
@pytest.mark.parametrize("d_out", [3, 1])
@pytest.mark.parametrize("n_blocks", [0, 1])
def test_modernnca_forward_matches_the_official_formula(d_out, n_blocks, d_num):
    torch.manual_seed(0)
    spec = mn.model_spec({**MNCA_DEFAULT, "dim": 6, "d_block": 5, "n_blocks": n_blocks, "n_frequencies": 3,
                          "d_embedding": 2, "temperature": 0.7, "frequency_scale": 0.5, "sample_rate": 0.5}, 3, d_out,
                         d_num)
    net = mn.ModernNCA(**spec).eval()
    # official encoder width: d_num * d_embedding + (d_in - d_num)
    assert net.encoder.in_features == d_num * 2 + 3 - d_num
    if n_blocks:  # non-trivial running statistics
        for m in net.modules():
            if isinstance(m, torch.nn.BatchNorm1d):
                m.running_mean.uniform_(-.5, .5)
                m.running_var.uniform_(.5, 2.)
    x = torch.randn(4, 3)
    cx = torch.randn(7, 3)
    x[:, d_num:], cx[:, d_num:] = (torch.rand(4, 3 - d_num) > .5).float(), (torch.rand(7, 3 - d_num) > .5).float()
    cy = torch.tensor([0, 1, 2, 1, 0, 2, 2]) if d_out > 1 else torch.randn(7)
    onehot = np.eye(3)[cy.numpy()] if d_out > 1 else cy.double().numpy()[:, None]
    # evaluation: every candidate, no mask
    w = _softmax(-np.linalg.norm(_encode_np(net, x.double().numpy())[:, None] - _encode_np(net, cx.double().numpy())[None],
                                 axis=-1) / 0.7)
    expected = w @ onehot
    with torch.no_grad():
        out = net(x, None, cx, cy, False).double().numpy()
        mix = net.predict_mixture(x, cx, cy, chunk=3).double().numpy()
    if d_out > 1:
        assert np.allclose(out, np.log(expected + 1e-7), atol=1e-5)
    else:
        assert np.allclose(out, expected[:, 0], atol=1e-5)
    assert np.allclose(mix, expected, atol=1e-5)
    if n_blocks:
        return
    # training: a subsample of int(len * sample_rate) candidates (global generator), the batch joined in front,
    # each row's own distance masked
    yb = cy[:4]
    torch.manual_seed(11)
    with torch.no_grad():
        out = net(x, yb, cx, cy, True).double().numpy()
    torch.manual_seed(11)
    idx = torch.randperm(7)[:int(7 * 0.5)].numpy()
    keys = np.concatenate([x.double().numpy(), cx.double().numpy()[idx]])
    labels = np.concatenate([np.eye(3)[yb.numpy()] if d_out > 1 else yb.double().numpy()[:, None], onehot[idx]])
    dist = np.linalg.norm(_encode_np(net, x.double().numpy())[:, None] - _encode_np(net, keys)[None], axis=-1) / 0.7
    dist[np.arange(4), np.arange(4)] = np.inf
    expected = _softmax(-dist) @ labels
    assert np.allclose(out, np.log(expected + 1e-7) if d_out > 1 else expected[:, 0], atol=1e-5)


def test_modernnca_official_behaviour_when_the_batch_is_the_whole_training_set():
    """With an empty pool outside the batch (official batch 1024 >= N) the candidates are the batch itself with the
    diagonal masked: leave-one-out over the training rows, whatever sample_rate is."""
    torch.manual_seed(0)
    net = mn.ModernNCA(**mn.model_spec({**MNCA_DEFAULT, "dim": 4, "n_frequencies": 3, "d_embedding": 2}, 2, 2, 2))
    X = torch.randn(6, 2)
    y = torch.tensor([0, 1, 0, 1, 1, 0])
    with torch.no_grad():
        mix = net.mixture(X, y, X[:0], y[:0], True).numpy()
        enc = net.encode(X).double().numpy()
    dist = np.linalg.norm(enc[:, None] - enc[None], axis=-1)
    np.fill_diagonal(dist, np.inf)
    assert np.allclose(mix, _softmax(-dist) @ np.eye(2)[y.numpy()], atol=1e-6)


def test_modernnca_small_n_rule_with_20_training_rows():
    assert [mn.batch_count(n) for n in (4, 20, 66, 1024, 2048, 2049, 3000)] == [2, 2, 2, 2, 2, 3, 3]
    with pytest.raises(ValueError, match="at least 4"):
        mn.batch_count(3)
    torch.manual_seed(0)
    parts = mn.batches(67, mn.batch_count(67))
    assert sorted(len(p) for p in parts) == [33, 34]  # near-equal, never a batch of one row
    assert sorted(torch.cat(parts).tolist()) == list(range(67))
    assert max(len(p) for p in mn.batches(3000, 3)) <= mn.MAX_BATCH
    # 20 training rows: 2 batches of 10, a pool of 10 other rows, a subsample of int(10 * 0.3) = 3
    spec = mn.model_spec({**MNCA_DEFAULT, "n_blocks": 1, "sample_rate": 0.3}, 3, 2, 3)
    assert mn.check_pool(20, 2, spec) == 3
    with pytest.raises(ValueError, match="BatchNorm"):
        mn.check_pool(8, 2, spec)   # pool 4 -> subsample 1
    assert mn.check_pool(8, 2, {**spec, "n_blocks": 0}) == 1
    rng = np.random.default_rng(3)
    X = torch.tensor(rng.normal(size=(20, 3)), dtype=torch.float32)
    y = (X[:, 0] > 0).long()
    data = dict(X_train=X, y_train=y, X_val=X[:5], y_val=y[:5], task="classification", classes=2, numeric_columns=3)
    seen = []
    net_forward = mn.ModernNCA.forward

    def spy(self, x, yb, cx, cy, is_train):
        if is_train:
            seen.append((len(x), len(cx)))
            assert not set(map(tuple, x.tolist())) & set(map(tuple, cx.tolist()))  # the pool excludes the batch
        return net_forward(self, x, yb, cx, cy, is_train)

    mn.ModernNCA.forward = spy
    try:
        params = {**MNCA_DEFAULT, "n_blocks": 1, "sample_rate": 0.3}
        model, info = mn.fit(params, data, 0, 3, 5, lambda m: float(len(seen)))
    finally:
        mn.ModernNCA.forward = net_forward
    assert seen == [(10, 10)] * 6
    assert info["batches_per_epoch"] == 2 and info["max_batch_rows"] == 10 and info["smallest_subsample"] == 3
    assert info["best_epoch"] == 1 and info["epochs_run"] == 3
    assert mn.predict(model, X).shape == (20, 2)


def test_modernnca_state_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    X = torch.tensor(rng.normal(size=(30, 4)), dtype=torch.float32)
    y = torch.tensor(rng.normal(size=30), dtype=torch.float32)
    params = {**MNCA_DEFAULT, "dim": 16, "n_blocks": 1, "d_block": 8, "n_frequencies": 5, "d_embedding": 3}
    model, info = mn.fit(params, dict(X_train=X, y_train=y, X_val=X[:6], y_val=y[:6], task="regression", classes=None,
                                      numeric_columns=3),
                         5, 3, 1, lambda m: float(((mn.predict(m, X[:6]) - y[:6].numpy()) ** 2).mean()))
    assert info["spec"]["d_num"] == 3 and model.net.encoder.in_features == 3 * 3 + 1
    state = records.storable(dict(model_state=model.state_dict(), info=info))
    torch.save(state, tmp_path / "s.pt")
    back = mn.from_state(torch.load(tmp_path / "s.pt", weights_only=True))
    Xq = torch.tensor(rng.normal(size=(9, 4)), dtype=torch.float32)
    assert np.array_equal(mn.predict(back, Xq), mn.predict(model, Xq))
    assert info["spec"]["num_embeddings"] == dict(type="PLREmbeddings", n_frequencies=5, frequency_scale=0.04431360576139521,
                                                  d_embedding=3, lite=True)
    with pytest.raises(ValueError, match="exactly"):
        mn.check_parameters({**params, "batch_size": 64})


def test_modernnca_embeds_the_numeric_columns_only(monkeypatch):
    """d_num is the count of leading numeric columns of the preprocessed features (official tabr_ohe: PLR embeddings
    on the numeric columns, one-hot columns to the encoder unchanged); a mismatch with the training rows raises."""
    import tools.t1_grid_search as search
    X, y = _fake_frame("classification")
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    full = data_module.make_splits("fake", "classification", 50, test_frac=.2, val_frac=.2)
    assert full.X_train.shape[1] == 5
    assert search.numeric_column_count(full, 50) == 2
    onehot = full.X_train[:, 2:]
    assert bool(((onehot == 0) | (onehot == 1)).all()) and bool((onehot.sum(1) == 1).all())
    full.meta["nominal_coverage"] = {}  # inconsistent with the raw frame's categorical column
    with pytest.raises(ValueError, match="do not match"):
        search.numeric_column_count(full, 50)
    Xa, ya = _fake_xy("classification")
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (Xa, ya, {}))
    plain = data_module.make_splits("fake", "classification", 50, test_frac=.2, val_frac=.2)
    assert search.numeric_column_count(plain, 50) == 3  # an ndarray loader: every column numeric
    params = _params("modernnca", "classification")
    with pytest.raises(ValueError, match="numeric_columns"):
        mn.fit(params, _allowed(plain), 0, 1, 1, lambda m: 0.0)
    for bad in (-1, 4, True):
        with pytest.raises(ValueError, match="d_num"):
            mn.model_spec(params, 3, 3, bad)
    spec = mn.model_spec(params, 5, 3, 0)
    net = mn.ModernNCA(**spec)
    assert net.encoder.in_features == 5  # d_num 0: no embedding is used (official), the one-hot columns as they are


def test_modernnca_fit_leaves_the_global_generator_unchanged():
    rng = np.random.default_rng(4)
    X = torch.tensor(rng.normal(size=(24, 3)), dtype=torch.float32)
    y = (X[:, 0] > 0).long()
    data = dict(X_train=X, y_train=y, X_val=X[:6], y_val=y[:6], task="classification", classes=2, numeric_columns=3)
    params = {**MNCA_DEFAULT, "dim": 8, "n_blocks": 1, "d_block": 8, "n_frequencies": 4, "d_embedding": 3}
    torch.manual_seed(123)
    before = torch.get_rng_state()
    first, _ = mn.fit(params, data, 9, 2, 1, lambda m: 1.0)
    assert torch.equal(torch.get_rng_state(), before)
    torch.manual_seed(999)  # another caller state: same model for the same seed
    second, _ = mn.fit(params, data, 9, 2, 1, lambda m: 1.0)
    assert all(torch.equal(a, b) for a, b in zip(first.state_dict().values(), second.state_dict().values()))


def test_rf_grid_holds_at_most_24_distinct_models():
    """Declared: with min_samples_leaf >= 5, min_samples_split 2 and 8 grow the same trees (a node with fewer than
    2 * leaf rows is a leaf before min_samples_split is checked), and few features collapse max_features values."""
    from sklearn.ensemble import RandomForestClassifier
    grid = yaml.safe_load((PACK / "legacy_classification.yaml").read_text())["grids"]["rf"]

    def resolved(mf, n):
        return max(1, int(math.sqrt(n))) if mf == "sqrt" else max(1, int(mf * n))

    def distinct(n):
        return len({(resolved(mf, n), leaf, max(split, 2 * leaf)) for mf in grid["max_features"]
                    for leaf in grid["min_samples_leaf"] for split in grid["min_samples_split"]})

    assert max(distinct(n) for n in range(1, 400)) == 24 and distinct(2) == 12
    text = (PACK / "DECLARATION.md").read_text(encoding="utf-8")
    assert "at most 24 distinct" in text
    X, y = _fake_xy("classification", n=150)
    for leaf, same in ((5, True), (10, True)):
        preds = [RandomForestClassifier(n_estimators=20, min_samples_leaf=leaf, min_samples_split=split,
                                        random_state=3, n_jobs=1).fit(X, y).predict_proba(X) for split in (2, 8)]
        assert np.array_equal(*preds) == same


_KILLED_GRID = """
import concurrent.futures, os, pickle, sys
sys.path.insert(0, sys.argv[1])
import tools.t1_grid_search as search
from model.t1 import data as data_module
X, y = pickle.loads(open(sys.argv[2], "rb").read())
data_module._load_raw = lambda *a: (X.copy(), y.copy(), {})
search.ProcessPoolExecutor = concurrent.futures.ThreadPoolExecutor
original = search.fit_candidate
def killing(family, params, allowed, seed, epochs, patience, **kw):
    if epochs == int(sys.argv[4]):
        os._exit(9)  # the process dies at its first refit trial, after the whole screen stage
    with open(sys.argv[3], "a") as log:
        log.write(f"{epochs}\\n")
    return original(family, params, allowed, seed, epochs, patience, **kw)
search.fit_candidate = killing
search.main(sys.argv[5:])
"""


@pytest.mark.parametrize("fam", FAMILIES)
def test_interrupted_grid_resumes_without_refitting_finished_units(tmp_path, monkeypatch, request, fam):
    from model.common.tracking import iter_runs, load_run, load_state
    search = _search(monkeypatch, tmp_path, request)
    X, y = _fake_frame("classification")
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    study = dict(status="test", development_seeds=[20, 21], evaluation_seeds=[50, 51], screen_epochs=3,
                 screen_patience=1, refit_epochs=4, refit_patience=1, finalists=2, torch_threads=1,
                 splits=dict(test_frac=.2, val_frac=.2, maint_frac=0.0, reg_cohort_bins=5), families=[fam],
                 datasets=[dict(name="fake", task_type="classification")], grids={fam: _tiny_grids("classification")[fam]})
    config = tmp_path / "grid.yaml"
    config.write_text(yaml.safe_dump(study))
    key = "classification__fake"
    original, calls = search.fit_candidate, []

    def counting(family, params, allowed, seed, epochs, patience, **kw):
        calls.append(epochs)
        if family == "modernnca":
            assert allowed["numeric_columns"] == 2  # two numeric columns, then the 3-column one-hot block
        return original(family, params, allowed, seed, epochs, patience, **kw)

    monkeypatch.setattr(search, "fit_candidate", counting)
    search.main([str(config), "--out", str(tmp_path / "a"), "--workers", "1", "--study", "A"])
    assert calls == [3] * 4 + [4] * 4 + [4] * 2
    calls.clear()
    # a real kill: a grid process that dies (os._exit) at its first refit trial, leaving that unit begun
    import pickle
    (tmp_path / "xy.pkl").write_bytes(pickle.dumps((X, y)))
    (tmp_path / "killed.py").write_text(_KILLED_GRID)
    done = subprocess.run([sys.executable, str(tmp_path / "killed.py"), str(REPO), str(tmp_path / "xy.pkl"),
                           str(tmp_path / "fits.log"), str(study["refit_epochs"]), str(config), "--out",
                           str(tmp_path / "b"), "--workers", "1", "--study", "B"], capture_output=True, text=True)
    assert done.returncode == 9, done.stderr[-3000:]
    assert (tmp_path / "fits.log").read_text().split() == ["3"] * 4
    assert not (tmp_path / "b" / key / fam / "selection.json").exists()
    assert (tmp_path / "b" / key / fam / "shortlist.json").exists()
    monkeypatch.setattr(search, "fit_candidate", counting)
    search.main([str(config), "--out", str(tmp_path / "b"), "--workers", "1", "--study", "B"])
    assert calls == [4] * 4 + [4] * 2  # no screen unit fitted again; the killed refit and the rest fitted once
    selection = [json.loads((tmp_path / d / key / fam / "selection.json").read_text()) for d in ("a", "b")]
    assert selection[0] == selection[1]
    runs = {}
    for name in ("A", "B"):
        root = tmp_path / "runs/t1" / name / key / fam
        runs[name] = {str(u.path.relative_to(root)): u.path for u in iter_runs(root)}
    assert sorted(runs["A"]) == sorted(runs["B"]) and len(runs["A"]) == 4 + 4 + 2
    for rel, path in runs["A"].items():
        a, b = load_run(path), load_run(runs["B"][rel])
        for array in ("validation_prediction",) + (("test_prediction",) if rel.startswith("evaluation") else ()):
            assert np.array_equal(a.array(array), b.array(array)), (rel, array)
        if fam == "modernnca" and rel.startswith("evaluation"):
            assert search.trial_model(path)["info"]["spec"]["d_num"] == 2
            assert load_state(path, "data")["X_train"].shape[1] == 5


# --------------------------------------------------------------------------- existing families unchanged


def _head_module(tmp_path):
    try:
        text = subprocess.run(["git", "-C", str(REPO), "show", "HEAD:tools/t1_grid_search.py"], check=True,
                              capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git HEAD not readable: {exc}")
    if "modernnca" in text:
        pytest.skip("HEAD already contains the comparison families; nothing to compare against")
    path = tmp_path / "head" / "tools" / "t1_grid_search_head.py"
    path.parent.mkdir(parents=True)
    path.write_text(text)
    saved = list(sys.path)
    try:
        spec = importlib.util.spec_from_file_location("t1_grid_search_head", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


def test_existing_families_keep_unit_identity_and_numbers(tmp_path, request):
    import tools.t1_grid_search as search
    from model.common.tracking import config_identity
    head = _head_module(tmp_path)
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    src = yaml.safe_load((REPO / "configs/t1/grid_search_20261009.yaml").read_text())
    tabpfn = dict(model_version="v2", n_estimators=4, max_train_rows=3000, max_features=500)
    study = dict(splits=src["splits"])
    ds = dict(name="iris", task_type="classification")
    loader = search.split_loader(study, ds)
    for fam in ("nnknn", "knn", "mlp", "catboost", "tabm", "tabpfn"):
        params = tabpfn if fam == "tabpfn" else _one(src["grids"][fam])
        for stage, seed, test in (("screen", 20, False), ("evaluation", 50, True)):
            args = (tmp_path / "o" / "classification__iris" / fam, fam, "c" * 16, params, stage, loader, seed, 60, 15, test)
            new, old = search.trial_config(*args), head.trial_config(*args)
            assert new == old and config_identity(new) == config_identity(old)
        assert search.extra_classes(fam, loader(50)) == head.extra_classes(fam, loader(50))
    assert search.baseline_environment(src["families"]) == head.baseline_environment(src["families"])
    assert search.baseline_environment(["tabpfn"]) == head.baseline_environment(["tabpfn"])
    # fitted numbers of the trained families are bit-identical
    full = loader(50)
    allowed = _allowed(full)
    for fam in ("knn", "mlp", "tabm", "catboost"):
        params = _one(src["grids"][fam])
        if fam == "catboost":
            params = {**params, "iterations": 30}
        preds = []
        for module in (search, head):
            model, _ = module.fit_candidate(fam, params, allowed, 50, 3, 1)
            preds.append(np.asarray(module.prediction(model, fam, full.X_test, "classification",
                                                      *module.extra_classes(fam, full))))
        assert np.array_equal(preds[0], preds[1]), fam


# --------------------------------------------------------------------------- pack configs


def _configs():
    return {f.stem: (f.read_text(encoding="utf-8"), yaml.safe_load(f.read_text(encoding="utf-8")))
            for f in sorted(PACK.glob("*.yaml"))}


def test_pack_configs_cover_the_29_f_group_tasks_with_the_source_splits():
    from tools.t1_grid_search import expand_grid
    configs = _configs()
    assert sorted(configs) == ["legacy_classification", "legacy_regression", "transfer_classification",
                               "transfer_regression"]
    sources = {"legacy": yaml.safe_load((REPO / "configs/t1/grid_search_20261009.yaml").read_text()),
               "transfer": yaml.safe_load((REPO / "configs/t1/grid_transfer_20261013.yaml").read_text())}
    tasks = []
    for name, (text, cfg) in configs.items():
        group, task = name.split("_")
        src = sources[group]
        assert CHOICE in text and "baselines_20261130_r760" in text
        assert cfg["splits"] == src["splits"]
        assert cfg["splits"].get("max_train") == (3000 if group == "transfer" else None)
        for k in ("screen_epochs", "screen_patience", "refit_epochs", "refit_patience", "finalists", "torch_threads"):
            assert cfg[k] == src[k], k
        assert "selection" not in cfg  # the grid's validation-selected protocol
        assert cfg["development_seeds"] == [20, 21] and cfg["evaluation_seeds"] == [50, 51, 52]
        assert cfg["families"] == FAMILIES and set(cfg["grids"]) == set(FAMILIES)
        for d in cfg["datasets"]:
            assert d in src["datasets"] and d["task_type"] == task
            tasks.append(f"{d['task_type']}__{d['name']}")
        excluded = {"legacy": {"califonia_housing", "bike_sharing"}, "transfer": {"tabarena_363697"}}[group]
        assert cfg["datasets"] == [d for d in src["datasets"] if d["task_type"] == task and d["name"] not in excluded]
        for fam in FAMILIES:
            assert len(expand_grid(cfg["grids"][fam])) == 32, (name, fam)
        assert cfg["grids"]["rf"] == dict(n_estimators=[300], max_features=["sqrt", 0.33, 0.5, 1.0],
                                          min_samples_leaf=[1, 2, 5, 10], min_samples_split=[2, 8])
        assert isinstance(cfg["grids"]["rf"]["max_features"][3], float)  # 1.0 = all features, not one feature
        if task == "classification":
            lin = dict(cfg["grids"]["linear"])  # the yaml holds literals; np.logspace differs by 1 ulp across hosts
            np.testing.assert_allclose(lin.pop("C"), np.logspace(-3, 3, 16), rtol=1e-12, atol=0)
            assert lin == dict(class_weight=[None, "balanced"], max_iter=[2000])
        else:
            lin = dict(cfg["grids"]["linear"])
            np.testing.assert_allclose(lin.pop("alpha"), np.logspace(-4, 4, 32), rtol=1e-12, atol=0)
            assert lin == {}
        grid = cfg["grids"]["modernnca"]
        assert {k: v for k, v in grid.items() if len(v) == 2} == dict(
            dim=[128, 512], n_blocks=[0, 1], dropout=[0.1, 0.3], lr=[0.01, 0.001], sample_rate=[0.3, 0.5])
        for cand in expand_grid(grid):
            mn.check_parameters(cand)
            assert {k: cand[k] for k in ("d_block", "weight_decay", "temperature", "n_frequencies", "frequency_scale",
                                         "d_embedding")} == {k: MNCA_DEFAULT[k] for k in (
                "d_block", "weight_decay", "temperature", "n_frequencies", "frequency_scale", "d_embedding")}
    confirm = {p.stem for p in (REPO / "configs/t1/confirm_final_20261013").glob("*.yaml")} - {"regression__tabarena_363697"}
    assert len(tasks) == len(set(tasks)) == 29 and set(tasks) == confirm


def test_pack_declaration_and_r760_unit_paths(tmp_path):
    text = (PACK / "DECLARATION.md").read_text(encoding="utf-8")
    assert CHOICE in text and "baselines_20261130_r760" in text and mn.SOURCE["commit"] in text
    for word in ("split_indices_sha256", "sample_rate", "small-N", "float32", "deviation"):
        assert word in text, word
    # the deepest unit of every task under the r760 run root (/mnt/largedata/NN-KNN/runs) stays below the event path
    # limit, with 20 characters to spare for a longer host name than this one
    from model.common.tracking import MAX_PATH
    root = tmp_path.resolve()
    units = [(f"{d['task_type']}__{d['name']}", fam, "evaluation", "0" * 16, "s52")
             for _, cfg in _configs().values() for d in cfg["datasets"] for fam in FAMILIES]
    longest = max(records.event_path_length("baselines_20261130_r760", *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20
