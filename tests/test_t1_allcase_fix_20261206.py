"""All-case audit fixes 2026-12-06 (configs/t1/allcase_fix_20261206/): opt-in families ``nnknn_ac``, ``nnknn_acg``,
``nnknn_acl``, ``nnknn_acr``, ``nnknn_acf``, ``nnknn_acft`` of tools/t1_grid_search.py (model/t1/allcase_fix.py), the
config generator and the summary tool (exploratory, our choice, not a PI decision). The fixes on hand-built examples,
the control against core.build_model + core.train_retrieval, the real grid path with a state round trip, the existing
families' unit identity and numbers against the grid module at commit 76ec052 (before these families), the configs.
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
from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import data as data_module  # noqa: E402
from model.t1 import records  # noqa: E402

PACK = REPO / "configs/t1/allcase_fix_20261206"
CHOICE = "exploratory, our choice, not a PI decision"
STUDY = "allcase_fix_20261206_r760"
FIXED = ["nnknn_ac", "nnknn_acg", "nnknn_acl", "nnknn_acr", "nnknn_acf"]
FAMILIES = FIXED + ["nnknn_acft"]
BASE_COMMIT = "76ec052"  # the parent of the commit that added these families
BASE = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=1, tau=0.5)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _fake_xy(task, n=60, d=3, seed=0, duplicate=False):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 4.0 * y
    else:
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    if duplicate:
        X[1] = X[0]
        y[1] = y[0]
    return X, y


def _split(monkeypatch, task, seed=50, **kw):
    X, y = _fake_xy(task, **kw)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


def _data(full):
    return dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
                classes=full.num_classes)


def _fit(fam, full, seed=7, epochs=4, patience=2, **base):
    import tools.t1_grid_search as search
    with _quiet():
        return search.fit_candidate(fam, {**BASE, **base}, _data(full), seed, epochs, patience)


def _model(task="classification", S=4, n=12, d=3, family="nnknn_ac", seed=0, X=None, y=None):
    """A built (untrained) AllCaseFix on fake rows."""
    from model.common.core import CoreConfig
    from tools.t1_grid_search import nnknn_core_settings
    if X is None:
        Xn, yn = _fake_xy(task, n=n, d=d, seed=seed)
        X, y = torch.tensor(Xn), torch.tensor(yn)
    params = {**BASE, "glocal_fw_set_num": S}
    cc = CoreConfig(task_type=task, seed=seed, epochs=2, patience=1, **nnknn_core_settings(params))
    spec = dict(family=family, task=task, classes=3 if task == "classification" else None, seed=seed, **af.SWITCHES[family])
    with _quiet():
        return af.build(X, y, cc, 3 if task == "classification" else None, spec)


# --------------------------------------------------------------------------- the fixes on hand-built examples


def test_glocal_fix_weights_are_nonnegative_with_mean_one_and_independent_patterns():
    m = _model(S=4, family="nnknn_acg")
    base = m.base
    # initial state: the model's own initialisation (F ~ U[0, 1) per pattern, G = 1/S everywhere: equal logits)
    G0 = base.glocal_weights.detach()
    assert torch.allclose(G0, torch.full_like(G0, 0.25))
    F0 = base.glocal_weightor.feature_weights.detach()
    patterns = torch.nn.functional.softplus(F0) / torch.nn.functional.softplus(F0).mean(-1, keepdim=True)
    assert not torch.allclose(patterns[0], patterns[1])  # independent initial profiles
    W0 = af.effective_weights(base, "glocal_fix")
    assert torch.allclose(W0, patterns.mean(0).expand_as(W0))
    # any raw values, negative ones included: non-negative, every case's weights have mean one
    with torch.no_grad():
        base.glocal_weightor.feature_weights.copy_(torch.randn(4, 3) * 3)
        base.glocal_weights.copy_(torch.randn(base.case_count(), 4) * 3)
    W = af.effective_weights(base, "glocal_fix")
    assert (W >= 0).all() and torch.allclose(W.mean(1), torch.ones(W.shape[0]), atol=1e-6)
    # S = 1: exactly ones at the start (one constant pattern, proportion 1)
    one = _model(S=1, family="nnknn_acg")
    assert torch.allclose(af.effective_weights(one.base, "glocal_fix"), torch.ones(12, 3))


def test_glocal_fix_mixing_gets_a_gradient_at_initialisation():
    m = _model(S=4, family="nnknn_acg")
    m.base.train()
    Xq = m.base.cases[:4] + 0.3
    r = m.retrieve(Xq, query_case_ids=torch.arange(4))
    loss, _ = m.task_loss(r, torch.tensor([0, 1, 2, 0]))
    loss.backward()
    assert m.base.glocal_weights.grad.abs().sum() > 0
    assert m.base.glocal_weightor.feature_weights.grad.abs().sum() > 0


def test_log_space_loss_keeps_the_gradient_where_the_floored_loss_vanishes():
    """The audit's example: two cases, temperature 1, the correct case scores 40 below the wrong one (float32)."""
    from model.nnknn_model import classification_class_mass_loss
    labels = torch.tensor([0, 1])  # case 0 is of the correct class 0
    y = torch.tensor([0])
    s = torch.tensor([[-40.0, 0.0]], requires_grad=True)
    loss, skipped = af.log_space_class_loss(s, None, labels, y, 1.0)
    loss.backward()
    assert skipped == 0 and math.isclose(float(s.grad[0, 0]), -1.0, abs_tol=1e-6)
    assert math.isclose(float(loss.detach()), 40.0, rel_tol=1e-5)
    s2 = torch.tensor([[-40.0, 0.0]], requires_grad=True)
    p = torch.softmax(s2, 1) @ torch.nn.functional.one_hot(labels, 2).float()
    floored = classification_class_mass_loss(p, y)
    floored.backward()
    assert abs(float(s2.grad[0, 0])) < 1e-8 and math.isclose(float(floored.detach()), -math.log(1e-8 / (1 + 2e-8)), rel_tol=1e-4)


def test_log_space_loss_equals_exact_nll_and_leaves_out_queries_without_their_class():
    torch.manual_seed(0)
    s = torch.randn(5, 6, dtype=torch.float64, requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    y = torch.tensor([0, 1, 2, 0, 1])
    tau = 0.7
    loss, skipped = af.log_space_class_loss(s, None, labels, y, tau)
    p = torch.softmax(s / tau, 1) @ torch.nn.functional.one_hot(labels, 3).double()
    assert skipped == 0 and torch.allclose(loss, -torch.log(p[torch.arange(5), y]).mean())
    # query 0 has its two class-0 cases excluded: left out, no NaN anywhere in the gradient
    excluded = torch.zeros(5, 6, dtype=torch.bool)
    excluded[0, :2] = True
    excluded[1, 3] = True  # query 1 keeps case 2 of its class
    s.grad = None
    loss, skipped = af.log_space_class_loss(s, excluded, labels, y, tau)
    loss.backward()
    assert skipped == 1 and torch.isfinite(s.grad).all() and (s.grad[0] == 0).all() and s.grad[1, 3] == 0
    pm = torch.softmax((s / tau).masked_fill(excluded, float("-inf")), 1) @ torch.nn.functional.one_hot(labels, 3).double()
    assert torch.allclose(loss, -torch.log(pm[torch.arange(1, 5), y[1:]]).mean())
    zero, sk = af.log_space_class_loss(s[:1], excluded[:1], labels, y[:1], tau)
    assert sk == 1 and float(zero.detach()) == 0.0


def test_leave_one_out_by_id_or_by_learned_distance():
    X, y = _fake_xy("classification", n=12, duplicate=True)  # case 1 is an exact duplicate of case 0
    m = _model(S=1, family="nnknn_acf", X=torch.tensor(X), y=torch.tensor(y))
    m.base.train()
    q = m.base.cases[:1]
    by_id = m.retrieve(q, query_case_ids=torch.tensor([0]))
    assert by_id["weights"][0, 0] == 0 and by_id["weights"][0, 1] > 0 and by_id["distances"][0, 1] == 0
    both = m.retrieve(q, query_case_ids=torch.tensor([0]), distance_exclusion=True)
    assert both["weights"][0, 0] == 0 and both["weights"][0, 1] == 0
    assert torch.isclose(both["weights"].sum(), torch.tensor(1.0))
    assert both["excluded"][0, :2].all() and not both["excluded"][0, 2:].any()


def test_training_uses_the_distance_exclusion_only_in_the_fix_arms():
    import tools.t1_grid_search as search
    X, y = _fake_xy("classification", n=40, duplicate=True)  # training rows 0 and 1 are exact duplicates
    Xv, yv = _fake_xy("classification", n=12, seed=1)
    data = dict(X_train=torch.tensor(X), y_train=torch.tensor(y), X_val=torch.tensor(Xv), y_val=torch.tensor(yv),
                task="classification", classes=3)
    for fam, expected in (("nnknn_acf", 2 * 2), ("nnknn_ac", 0)):  # both rows, both epochs; none in the control
        with _quiet():
            _, info = search.fit_candidate(fam, dict(BASE), data, 7, 2, 5)
        assert sum(h["train_distance_excluded_pairs"] for h in info["history"]) == expected, fam


def test_relu_clamp_arm_and_the_control_weights():
    m = _model(S=1, family="nnknn_acr")
    base = m.base
    with torch.no_grad():
        base.glocal_weightor.feature_weights.copy_(torch.tensor([[-1.0, 1.0, 0.5]]))
        base.glocal_weights[3] = -0.05
    leaky = af.effective_weights(base, "leaky")
    relu = af.effective_weights(base, "relu")
    assert (leaky < 0).any() and (relu >= 0).all()
    assert torch.equal(relu, torch.relu(base.glocal_weights[:12]) @ torch.relu(base.glocal_weightor.feature_weights))
    # the audit's example under the maintained weights: F = (-1, 1), G = 1, Delta = (1, 0) gives u = -0.001 -> d = 0
    q = base.cases[:1].clone()
    c = base.cases[:1] + torch.tensor([[1.0, 0.0, 0.0]])
    W = af.effective_weights(base, "leaky")[:1]
    assert float(af.weighted_distance(c, q, W).detach()) == 0.0
    assert float(af.weighted_distance(c, q, af.effective_weights(base, "relu")[:1]).detach()) == 0.0  # clamped: weight 0
    # relu with G_i < 0 (S = 1): the whole row is 0, case 3 at distance 0 from every query (recorded as rows<=0)
    assert (relu[3] == 0).all()
    d = m.retrieve(base.cases[:5] + 7.0)["distances"]
    assert (d[:, 3] == 0).all()
    # the control's weights are GlocalFeatureWeight.forward's, bit for bit
    el = torch.rand(2, 12, 3)
    assert torch.equal(base.glocal_weightor(el, base.glocal_weights[:12]), el * leaky.unsqueeze(0))


def test_distances_are_exactly_nonnegative_and_zero_for_identical_inputs():
    m = _model(S=4, family="nnknn_acg", n=40, d=5)
    with torch.no_grad():
        m.base.glocal_weightor.feature_weights.copy_(torch.randn(4, 5) * 2)
        m.base.glocal_weights.copy_(torch.randn(40, 4))
        m.base.cases.mul_(1000.0)  # large values: a matrix expansion would cancel badly here
    d = m.retrieve(m.base.cases)["distances"]
    assert (d >= 0).all() and torch.equal(torch.diagonal(d), torch.zeros(40))


def test_bias_penalties_and_inert_lambda():
    m = _model(family="nnknn_acf")
    with torch.no_grad():
        m.base.biases.copy_(torch.arange(12, dtype=torch.float32))
    b = torch.arange(12, dtype=torch.float32)
    assert torch.isclose(m.bias_penalty(0.5), 0.5 * ((b - b.mean()) ** 2).mean())
    with torch.no_grad():
        m.base.biases.add_(100.0)
    assert torch.isclose(m.bias_penalty(0.5), 0.5 * ((b - b.mean()) ** 2).mean(), rtol=1e-5)  # shift invariant
    plain = _model(family="nnknn_ac")
    with torch.no_grad():
        plain.base.biases.copy_(b)
    assert torch.isclose(plain.bias_penalty(0.5), 0.5 * (b ** 2).mean())


def test_family_switches_parameters_and_classification_only_family(monkeypatch):
    import tools.t1_grid_search as search
    assert search.ALLCASE_FIX == frozenset(af.FAMILIES) == frozenset(FAMILIES)
    assert af.SWITCHES["nnknn_acf"] == af.SWITCHES["nnknn_acft"]
    assert {f: s["weighting"] for f, s in af.SWITCHES.items()} == dict(
        nnknn_ac="leaky", nnknn_acg="glocal_fix", nnknn_acl="leaky", nnknn_acr="relu", nnknn_acf="glocal_fix",
        nnknn_acft="glocal_fix")
    with pytest.raises(ValueError, match="pre_topk_mask"):
        af.check_parameters("nnknn_ac", {**BASE, "pre_topk_mask": True})
    with pytest.raises(ValueError, match="exactly"):
        af.check_parameters("nnknn_ac", {**BASE, "emb_bins": 8})
    full = _split(monkeypatch, "regression")
    with pytest.raises(ValueError, match="equals nnknn_ac"):
        _fit("nnknn_acl", full)
    _, info = _fit("nnknn_acf", full, epochs=2)
    assert info["spec"]["bias_penalty_active"] is False and info["core"]["lambda_case_bias"] == 0.0


# --------------------------------------------------------------------------- the control is standard training


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation,S", [("raw", 1), ("raw", 4), ("mlp", 4)])
def test_control_equals_build_model_and_train_retrieval(monkeypatch, task, representation, S):
    from model.common.core import CoreConfig, build_model, train_retrieval
    from tools.t1_grid_search import nnknn_core_settings
    full = _split(monkeypatch, task)
    params = {**BASE, "representation": representation, "glocal_fw_set_num": S}
    with _quiet():
        torch.manual_seed(7)
        np.random.seed(7)
        cc = CoreConfig(task_type=task, seed=7, epochs=6, patience=2, **nnknn_core_settings(params))
        ref = build_model(full.X_train, full.y_train, cc, full.num_classes)
        tr = train_retrieval(ref, full.X_train, full.y_train, full.X_val, full.y_val, cc)
    model, info = _fit("nnknn_ac", full, epochs=6, patience=2, representation=representation, glocal_fw_set_num=S)
    assert info["case_default_bias"] == ref.case_default_bias
    assert (info["best_epoch"], info["epochs_run"]) == (tr.best_epoch, tr.epochs_run)
    assert [h["val_loss"] for h in info["history"]] == [h["val_loss"] for h in tr.history]
    got, want = model.base.state_dict(), ref.state_dict()
    assert set(got) == set(want) and all(torch.allclose(got[k].float(), want[k].float(), atol=1e-6) for k in want)
    ref.eval()
    with torch.no_grad():
        expect = ref(full.X_test, exclude_identical=False)[0]
    assert torch.allclose(af.predict_tensor(model, full.X_test), expect, atol=1e-6)


# --------------------------------------------------------------------------- the real grid path and the state


def _search(monkeypatch, tmp_path, request):
    import tools.t1_grid_search as search
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    (tmp_path / "runs").mkdir(exist_ok=True)
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(search, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    return search


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_grid_path_fixed_and_tau_grid_record_diagnostics_and_reload(tmp_path, monkeypatch, request, task):
    search = _search(monkeypatch, tmp_path, request)
    X, y = _fake_xy(task)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    splits = dict(test_frac=.2, val_frac=.2, maint_frac=0.0, reg_cohort_bins=5)
    fams = [f for f in FIXED if f != "nnknn_acl" or task == "classification"]
    one = {k: [v] for k, v in BASE.items()}
    fixed = dict(status="test", selection="fixed", development_seeds=[], evaluation_seeds=[50, 51], refit_epochs=4,
                 refit_patience=1, torch_threads=1, splits=splits, families=fams,
                 datasets=[dict(name="fake", task_type=task)], grids={f: one for f in fams})
    grid = dict(status="test", development_seeds=[20, 21], evaluation_seeds=[50, 51], screen_epochs=3,
                screen_patience=1, refit_epochs=4, refit_patience=1, finalists=2, torch_threads=1, splits=splits,
                families=["nnknn_acft"], datasets=[dict(name="fake", task_type=task)],
                grids={"nnknn_acft": {**one, "tau": [0.25, 0.5, 1.0, 2.0]}})
    for name, cfg in (("fixed", fixed), ("acft", grid)):
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg))
        with _quiet():
            search.main([str(path), "--out", str(tmp_path / name), "--workers", "1", "--study", "A"])
    from model.common.tracking import iter_runs, load_run, load_state
    key = f"{task}__fake"
    stages = {st: len(list(iter_runs(tmp_path / "runs/t1/A" / key / "nnknn_acft" / st))) for st in ("screen", "refit")}
    assert stages == {"screen": 8, "refit": 4}
    for fam in fams + ["nnknn_acft"]:
        units = list(iter_runs(tmp_path / "runs/t1/A" / key / fam / "evaluation"))
        assert len(units) == 2
        for unit in units:
            run = load_run(unit.path)
            row = records.unordered(run.record("trial"))
            recorded = run.array("test_prediction")
            data_state = load_state(unit.path, "data")
            Xt, yt = data_state["X_test"], data_state["y_test"]
            assert row["active_case_count"] == len(data_state["y_train"])
            diag = row["allcase_fix_diagnostics"]
            assert diag["n_queries"] == len(Xt) and diag["n_cases"] == len(data_state["y_train"])
            assert diag["weighting"] == af.SWITCHES[fam]["weighting"]
            if af.SWITCHES[fam]["weighting"] != "leaky":
                assert diag["w_neg_entry_share"] == 0.0
            if task == "classification":
                assert math.isclose(diag["test_nll"], row["test_metrics"]["loss"], rel_tol=1e-5)
            else:
                assert diag["test_nll"] is None
            state = search.trial_model(unit.path)
            assert set(state) == {"model_state", "info"} and state["info"]["spec"]["family"] == fam
            with _quiet():
                model = af.from_state(state)
            assert torch.equal(model.base.cases, data_state["X_train"])
            assert np.array_equal(np.asarray(search.prediction(model, fam, Xt, task)), recorded)
            # what a reuse stage needs: retrieval weights over the training cases, in order
            r = af.retrieval(model, Xt)
            n_train = len(data_state["y_train"])
            assert r["weights"].shape == (len(Xt), n_train) and torch.equal(r["case_indices"], torch.arange(n_train))
            assert torch.allclose(r["weights"].sum(1), torch.ones(len(Xt)), atol=1e-5)
            assert np.allclose(model.aggregate(r["weights"]).numpy(), recorded, atol=1e-6)
            loo = af.retrieval(model, data_state["X_train"], query_case_ids=torch.arange(n_train))["weights"]
            assert torch.all(loo[torch.arange(n_train), torch.arange(n_train)] == 0)
            again = af.diagnostics(model, Xt, yt)
            assert again == diag


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("fam", FAMILIES)
@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_state_round_trip_gives_identical_predictions(tmp_path, monkeypatch, fam, task, representation):
    if fam == "nnknn_acl" and task == "regression":
        pytest.skip("classification-only family")
    full = _split(monkeypatch, task)
    model, info = _fit(fam, full, representation=representation, glocal_fw_set_num=4)
    state = records.storable(dict(model_state=model.state_dict(), info=info))
    torch.save(state, tmp_path / "s.pt")
    with _quiet():
        back = af.from_state(torch.load(tmp_path / "s.pt", weights_only=True))
    assert np.array_equal(af.predict(back, full.X_test), af.predict(model, full.X_test))
    assert back.case_count() == model.case_count() == len(full.y_train)
    assert torch.equal(af.retrieval(back, full.X_test)["weights"], af.retrieval(model, full.X_test)["weights"])


# --------------------------------------------------------------------------- existing families unchanged


def _base_module(tmp_path):
    try:
        text = subprocess.run(["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:tools/t1_grid_search.py"], check=True,
                              capture_output=True, text=True).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        pytest.skip(f"git {BASE_COMMIT} not readable: {exc}")
    assert "nnknn_acg" not in text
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
    monkeypatch.delenv("NNKNN_DETERMINISTIC", raising=False)
    src = yaml.safe_load((REPO / "configs/t1/grid_search_20261009.yaml").read_text())
    pack = yaml.safe_load((REPO / "configs/t1/baselines_20261130/legacy_classification.yaml").read_text())
    variants = yaml.safe_load((REPO / "configs/t1/nnknn_variants_20261201/classification__iris.yaml").read_text())
    tabpfn = dict(model_version="v2", n_estimators=4, max_train_rows=3000, max_features=500)
    grids = {**src["grids"], **pack["grids"], **variants["grids"]}
    loader = search.split_loader(dict(splits=src["splits"]), dict(name="iris", task_type="classification"))
    families = ("nnknn", "knn", "mlp", "catboost", "tabm", "tabpfn", "rf", "linear", "modernnca",
                "nnknn_emb", "nnknn_ens", "nnknn_samp", "nnknn_plus")
    for fam in families:
        params = tabpfn if fam == "tabpfn" else {k: v[0] for k, v in grids[fam].items()}
        for stage, seed, test in (("screen", 20, False), ("evaluation", 50, True)):
            args = (tmp_path / "o" / "classification__iris" / fam, fam, "c" * 16, params, stage, loader, seed, 60, 15, test)
            new, before = search.trial_config(*args), old.trial_config(*args)
            assert new == before and config_identity(new) == config_identity(before)
        assert search.extra_classes(fam, loader(50)) == old.extra_classes(fam, loader(50))
    assert search.NNKNN_VARIANTS == old.NNKNN_VARIANTS and search.SKLEARN_COMPARATORS == old.SKLEARN_COMPARATORS
    for fams in (src["families"], ["tabpfn"], pack["families"], variants["families"]):
        assert search.baseline_environment(fams) == old.baseline_environment(fams)
    full = loader(50)
    allowed = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task="classification",
                   classes=full.num_classes)
    for fam, params in (("nnknn", {k: v[0] for k, v in src["grids"]["nnknn"].items()}),
                        ("nnknn", {**{k: v[-1] for k, v in src["grids"]["nnknn"].items()}, "pre_topk_mask": False}),
                        ("knn", {k: v[0] for k, v in src["grids"]["knn"].items()}),
                        ("nnknn_samp", {k: v[0] for k, v in variants["grids"]["nnknn_samp"].items()})):
        preds = []
        for module in (search, old):
            with _quiet():
                model, info = module.fit_candidate(fam, params, allowed, 50, 4, 1)
            preds.append(np.asarray(module.prediction(model, fam, full.X_test, "classification",
                                                      *module.extra_classes(fam, full))))
        assert np.array_equal(preds[0], preds[1]), fam


# --------------------------------------------------------------------------- pack configs and declaration


def _configs():
    return {f.stem: (f.read_text(encoding="utf-8"), yaml.safe_load(f.read_text(encoding="utf-8")))
            for f in sorted(PACK.glob("*.yaml"))}


def test_pack_configs_are_the_generated_allcase_winner_configs_of_the_29_tasks():
    import tools.t1_allcase_fix_configs as gen
    import tools.t1_grid_search as search
    from model.common.artifacts import config_id
    assert gen.main(["--check"]) == 0  # committed configs are exactly the generator's output
    assert gen.STUDY == STUDY and tuple(gen.FIXED) == tuple(FIXED)
    configs = _configs()
    selection = json.loads((REPO / "configs/t1/handoff_20261126/p1-allcase/allcase_grid_selection.json").read_text())
    keys = set(selection["tasks"])
    assert len(keys) == 29 and set(configs) == keys | {f"{k}__acft" for k in keys}
    sources = {"legacy": yaml.safe_load((REPO / "configs/t1/grid_search_20261009.yaml").read_text()),
               "transfer": yaml.safe_load((REPO / "configs/t1/grid_transfer_20261013.yaml").read_text())}
    for name, (text, cfg) in configs.items():
        key = name.removesuffix("__acft")
        acft = name.endswith("__acft")
        assert CHOICE in text and STUDY in text
        assert len(cfg["datasets"]) == 1
        ds = cfg["datasets"][0]
        assert search.task_key(ds) == key
        group = "legacy" if ds in sources["legacy"]["datasets"] else "transfer"
        src = sources[group]
        assert ds in src["datasets"] and cfg["splits"] == src["splits"]
        assert cfg["evaluation_seeds"] == [50, 51, 52] and cfg["torch_threads"] == 1
        assert (cfg["refit_epochs"], cfg["refit_patience"]) == (src["refit_epochs"], src["refit_patience"]) == (300, 40)
        win = selection["tasks"][key]["parameters"]
        assert win["pre_topk_mask"] is False and set(win) == af.BASE_PARAMETERS
        assert search.nnknn_core_settings(win) == selection["tasks"][key]["core_by_dataset_entry"]
        if acft:
            assert not search.fixed_selection(cfg) and cfg["families"] == ["nnknn_acft"]
            assert cfg["development_seeds"] == src["development_seeds"] == [20, 21]
            assert (cfg["screen_epochs"], cfg["screen_patience"], cfg["finalists"]) == (
                src["screen_epochs"], src["screen_patience"], src["finalists"])
            cands = search.expand_grid(cfg["grids"]["nnknn_acft"])
            assert sorted(c["tau"] for c in cands) == [0.25, 0.5, 1.0, 2.0]
            assert all({k: v for k, v in c.items() if k != "tau"} == {k: v for k, v in win.items() if k != "tau"}
                       for c in cands)
            assert config_id(win) in {config_id(c) for c in cands}  # the winner's own tau is a candidate
        else:
            assert cfg["selection"] == "fixed" and search.fixed_selection(cfg) and cfg["development_seeds"] == []
            expected = [f for f in FIXED if f != "nnknn_acl" or key.startswith("classification__")]
            assert cfg["families"] == expected and list(cfg["grids"]) == expected
            for fam in expected:
                cands = search.expand_grid(cfg["grids"][fam])
                assert cands == [win] and af.check_parameters(fam, cands[0]) == win
    n_acl = sum("nnknn_acl" in cfg["families"] for name, (_, cfg) in configs.items())
    assert n_acl == 14


def test_pack_declaration_and_r760_unit_paths(tmp_path):
    text = (PACK / "DECLARATION.md").read_text(encoding="utf-8")
    assert CHOICE in text and STUDY in text
    for word in ("softplus", "log_softmax", "1e-8", "lambda_case_bias", "inert", "weight decay", "NOT covered",
                 "allcase_grid_selection.json", "selection: fixed", "deviation", "nnknn_acft", "elementwise"):
        assert word in text, word
    from model.common.tracking import MAX_PATH
    root = tmp_path.resolve()
    units = [(f"{d['task_type']}__{d['name']}", fam, "evaluation", "0" * 16, "s52")
             for _, cfg in _configs().values() for d in cfg["datasets"] for fam in cfg["families"]]
    longest = max(records.event_path_length(STUDY, *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20


# --------------------------------------------------------------------------- summary tool on synthetic dump lines


def _line(fam, task, seed, value, *, nll=0.3, n=30, params=None, diag=None):
    from tools import t1_allcase_fix_summary as fs
    tt, name = task.split("__", 1)
    metrics = {"accuracy": value, "loss": nll} if tt == "classification" else {"rmse_standardized": value, "loss": value ** 2}
    return {"kind": "trial", "source": "allcase_fix", "method": fam, "role": "test", "status": "complete",
            "rel": f"{fs.STUDY}/{task}/{fam}/evaluation/c1/s{seed}", "task": task, "task_type": tt,
            "dataset_name": name, "seed": seed, "stage": "evaluation", "trial_status": "completed",
            "test_stream_evaluated": True, "candidate_id": "c1", "n_test": n, "split_sha256": "abc",
            "test_metrics": metrics, "parameters": params or dict(BASE),
            "diag": diag or {"n_queries": n, "n_cases": 100, "w_neg_entry_share": 0.2 if fam in ("nnknn_ac", "nnknn_acl") else 0.0,
                             "test_top1_collapsed": 3 if fam == "nnknn_ac" else 0, "test_pairs_duplicate": 0,
                             "test_pairs_collapsed_nondup": 6 if fam == "nnknn_ac" else 0, "test_nll": nll},
            "fit": {"best_epoch": 10, "epochs_run": 51, "history_len": 51, "epochs_budget": 300, "patience": 40},
            "extra": {"training_seconds": 2.0}}


def test_summary_report_on_synthetic_dump(tmp_path):
    from tools import t1_allcase_fix_summary as fs
    tasks = fs.tpm.load_tasks()
    lines = [{"kind": "meta", "study": fs.STUDY, "run_root": "/x", "git_head": "76ec052", "written": "now"}]
    for t in sorted(tasks):
        cls = tasks[t]["task_type"] == "classification"
        for s in fs.SEEDS:
            for fam in fs.FAMILIES:
                if t not in fs.expected_tasks(fam, tasks):
                    continue
                v = 0.8 if cls else 0.5
                if fam in ("nnknn_acf", "nnknn_acft"):
                    v += (2 / 30) if cls else -0.05  # acf: two more right (classification), lower RMSE (regression)
                params = dict(BASE, tau=1.0) if fam == "nnknn_acft" else None
                lines.append(_line(fam, t, s, v, nll=0.25 if fam == "nnknn_acl" else 0.3, params=params))
    lines.append(_line("nnknn_acg", "classification__iris", 50, 0.9, params=dict(BASE, top_k=3)) | {
        "rel": f"{fs.STUDY}/classification__iris/nnknn_acg/evaluation/c1/s53", "seed": 53})  # a seed outside 50-52
    units = tmp_path / "u.jsonl"
    units.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    summ = fs.report(units, tmp_path / "out")
    md = (tmp_path / "out" / "allcase_fix_summary.md").read_text()
    assert CHOICE.lower() in md.lower() and "omitted" in md
    comp = {r["family"]: r for r in summ["completeness"]}
    assert comp["nnknn_acl"]["units_expected"] == 42 and comp["nnknn_acl"]["units_complete"] == 42
    assert comp["nnknn_ac"]["units_expected"] == 87 and not summ["split_problems"] and not summ["parameter_problems"]
    pw = {(r["scope"], r["A"]): r for r in summ["pairwise"]}
    assert pw["classification", "nnknn_acf"]["wtl"] == "14/0/0" and pw["regression", "nnknn_acf"]["wtl"] == "15/0/0"
    assert pw["all", "nnknn_acg"]["wtl"] == "0/29/0" and ("regression", "nnknn_acl") not in pw
    assert pw["no_zebra", "nnknn_acf"]["tasks_paired"] == 27 and pw["all", "nnknn_acf"]["holm_family_size"] == 2
    pn = {(r["scope"], r["A"]): r for r in summ["pairwise_nll"]}
    assert pn["classification", "nnknn_acl"]["wtl"] == "14/0/0" and pn["classification", "nnknn_acl"]["gmr"] < 1
    assert pn["classification", "nnknn_acg"]["wtl"] == "0/14/0"
    diag = {(r["family"], r["task_type"]): r for r in summ["diagnostics"]}
    assert math.isclose(diag["nnknn_ac", "all"]["pooled_test_top1_collapsed_share"], 0.1)
    assert diag["nnknn_acf", "all"]["units_with_negative_weights"] == 0
    assert {r["tau_acft"] for r in summ["acft_tau"]} == {1.0}
    assert ("nnknn_acg", "classification__iris") in [tuple(x) for x in summ["identical_to_control"]]
    # an acft unit with a tau outside its grid or another key changed is reported
    bad = fs.parameter_check({("nnknn_ac", "t", 50): {"parameters": dict(BASE)},
                              ("nnknn_acft", "t", 50): {"parameters": dict(BASE, tau=3.0)},
                              ("nnknn_acr", "t", 50): {"parameters": dict(BASE, top_k=3)}})
    assert {r["method"] for r in bad} == {"nnknn_acft", "nnknn_acr"}
