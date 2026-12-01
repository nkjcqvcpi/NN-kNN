"""All-case retrieved-pairs forest adapter (model/t1/allcase_pair_adapter.py, tools/t1_allcase_pair_rf.py).

Run (from the worktree root): ../main/.venv/bin/python -m pytest tests/test_t1_allcase_pair_rf.py --basetemp /var/tmp/nkpr/pt
"""
import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from model.common import tracking
from model.t1 import allcase_pair_adapter as adapter
from model.t1.alternative_adaptation import retrieved_pairs
from model.t1.data import T1Data
from model.t1.pairwise_adaptation import metrics, pair_features, predict_pairs


class FakeRetrieval:
    """Dense softmax retrieval over all training cases (optionally truncated to the ``sparse`` heaviest)."""

    def __init__(self, X, labels, sparse=None, tau=2.):
        self.cases, self.labels, self.sparse, self.tau = X, labels, sparse, tau
        self.case_ids = torch.arange(len(X))

    def eval(self):
        return self

    def requires_grad_(self, flag):
        return self

    def state_dict(self):
        return {"cases": self.cases}

    def retrieve(self, x, exclude_identical=False, query_case_ids=None):
        score = -torch.cdist(x, self.cases).square() / self.tau
        if query_case_ids is not None:
            score[torch.arange(len(x)), query_case_ids] = -torch.inf
        w = torch.softmax(score, 1)
        if self.sparse:
            top, idx = w.topk(self.sparse, 1)
            w = torch.zeros_like(w).scatter(1, idx, top / top.sum(1, keepdim=True))
        return dict(weights=w, case_indices=torch.arange(len(self.cases)), query_features=x, case_features=self.cases)


def fake(kind, n=40, d=3, sparse=None, seed=0, n_val=9, n_test=7):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n + n_val + n_test, d, generator=g)
    if kind == "classification":
        y = (X[:, 0] > 0).long() + (X[:, 1] > .5).long()
        labels = torch.nn.functional.one_hot(y[:n], 3).float()
    else:
        y = X[:, 0] - .5 * X[:, 1] ** 2 + .1 * torch.randn(len(X), generator=g)
        labels = y[:n, None].clone()
    s = (slice(0, n), slice(n, n + n_val), slice(n + n_val, None))
    data = T1Data("fake", kind, X[s[0]], y[s[0]], X[s[1]], y[s[1]], X[s[2]], y[s[2]],
                  num_classes=3 if kind == "classification" else None)
    data.meta["split_indices"] = dict(train=list(range(n)), validation=list(range(n, n + n_val)),
                                      test=list(range(n + n_val, len(X))))
    return FakeRetrieval(X[s[0]], labels, sparse), data


class ConstantForest:
    """δ = 0 (regression) or P(same class) = 1 (classification): every case keeps its own solution."""
    classes_ = np.array([0, 1])

    def predict(self, x):
        return np.zeros(len(x))

    def predict_proba(self, x):
        return np.tile([0., 1.], (len(x), 1))


def fitted_forest(context, seed=0):
    pairs = retrieved_pairs(context)
    x = np.concatenate((pair_features(pairs["a"], pairs["b"]), pair_features(pairs["b"], pairs["a"])))
    y = pairs["target"].reshape(-1)
    if context["task_type"] == "classification":
        return RandomForestClassifier(8, max_depth=4, random_state=seed).fit(x, np.concatenate((y, y)).astype(int))
    return RandomForestRegressor(8, max_depth=4, random_state=seed).fit(x, np.concatenate((y, -y)))


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_context_dense_weights_no_self_pair_and_p0_all(kind):
    model, data = fake(kind)
    context = adapter.build_context(model, data, 5)
    train = context["train"]
    assert train["indices"].shape == (40, 5)
    assert not ((train["indices"] == np.arange(40)[:, None]) & (train["w_raw"] > 0)).any()
    assert np.all(train["mass"] < 1) and np.all(train["mass"] > 0)
    np.testing.assert_allclose(train["weights"].sum(1), 1., atol=1e-12)
    pairs = retrieved_pairs(context)
    assert not np.any(pairs["query_index"] == pairs["case_index"])
    for split in ("val", "test"):  # p0_all is the dense retrieval prediction (model.common.core.evaluate)
        w = model.retrieve(getattr(data, "X_" + split))["weights"].double()
        expected = (w @ model.labels.double()).numpy()
        np.testing.assert_allclose(context[split]["p0_all"], expected, atol=1e-6)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_unchanged_cases_reproduce_retrieval_exactly(kind):
    model, data = fake(kind)
    context = adapter.build_context(model, data, 5)
    for split in ("val", "test"):
        out = adapter.predict_modes(ConstantForest(), context, context[split])
        if kind == "regression":
            assert np.array_equal(out["res"], context[split]["p0_all"])
        else:
            np.testing.assert_allclose(out["res"], context[split]["p0_all"], atol=1e-12)
        np.testing.assert_allclose(out["ren"], context[split]["p0"], atol=1e-12)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_full_topk_mass_makes_res_equal_ren(kind):
    model, data = fake(kind, sparse=5)
    context = adapter.build_context(model, data, 5)
    forest = fitted_forest(context)
    for split in ("val", "test"):
        np.testing.assert_allclose(context[split]["mass"], 1., atol=1e-6)
        out = adapter.predict_modes(forest, context, context[split])
        np.testing.assert_allclose(out["res"], out["ren"], atol=1e-6)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_ren_is_heuzis_predict_pairs_and_distributions_are_valid(kind):
    model, data = fake(kind)
    context = adapter.build_context(model, data, 5)
    forest = fitted_forest(context)
    for split in ("val", "test"):
        out = adapter.predict_modes(forest, context, context[split])
        assert np.array_equal(out["ren"], predict_pairs(forest, context, context[split], family="pair_trees"))
        if kind == "classification":
            for mode in adapter.MODES:
                assert np.all(out[mode] >= 0)
                np.testing.assert_allclose(out[mode].sum(1), 1., atol=1e-12)


def test_selection_order():
    rows = [dict(candidate="l1", mode="res", val_error=.1, val_task_loss=.2),
            dict(candidate="l0", mode="ren", val_error=.1, val_task_loss=.2),
            dict(candidate="l0", mode="res", val_error=.1, val_task_loss=.2),
            dict(candidate="l1", mode="ren", val_error=.1, val_task_loss=.1)]
    assert min(rows, key=adapter.selection_key) == rows[3]
    assert min(rows[:3], key=adapter.selection_key) == rows[2]


def test_driver_records_reuses_and_scores_test_after_selection(tmp_path, monkeypatch):
    from tools import t1_allcase_pair_rf as driver
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    model, data = fake("regression")
    reference = adapter.build_context(model, data, 10)
    row = {f"{s}_rmse_pre": metrics(reference[s]["p0_all"], reference[s]["target"], "regression")["error"]
           for s in ("val", "test")}
    loads = []

    ids = dict(source=dict(unit="t1/src/core", identity="x"), parity=dict(unit="t1/src/ro", identity="y"),
               control_retrieval_only=dict(unit="t1/src/ro", identity="y"),
               control_reuse=dict(unit="t1/src/reuse", identity="z"))
    reuse_row = dict(val_rmse_post=.5, test_rmse_post=.6, val_rmse_pre=row["val_rmse_pre"],
                     test_rmse_pre=row["test_rmse_pre"])
    controls = dict(retrieval_only=dict(label="tuned__retrieval_only", unit="t1/src/ro", row=row),
                    reuse=dict(label="tuned__aggregate_regression_combined", unit="t1/src/reuse", row=reuse_row))

    def source_for(task, seed, arm, root):
        def load():
            loads.append(arm)
            return model, data
        return dict(ids=ids, parity_unit="t1/src/ro", parity_row=row, controls=controls, load=load)

    source_calls = []
    monkeypatch.setattr(driver, "source_for", lambda *a: source_calls.append(a) or source_for(*a))
    monkeypatch.setattr(driver, "source_ids", lambda *a: ids)
    monkeypatch.setattr(driver, "dataset_key", lambda task: "fake")
    small = dict(n_estimators=8, tree_step=4, max_depth=4, max_features=.7, forest_kind="random_forest", bootstrap=True)
    grids = dict(driver.heuzi())
    grids["pair"] = {"l0": dict(small, min_samples_leaf=2), "l1": dict(small, min_samples_leaf=5)}
    grids["direct"] = {f"d{i}": dict(n_estimators=8, tree_step=4, max_depth=4, max_features=.7, min_samples_leaf=v)
                       for i, v in enumerate((1, 5))}
    monkeypatch.setattr(driver, "heuzi", lambda: grids)
    events = []
    original_log = tracking.Run.log_record

    def log_record(self, name, obj):
        events.append(("record", name))
        return original_log(self, name, obj)

    monkeypatch.setattr(tracking.Run, "log_record", log_record)
    original_modes, original_point = adapter.predict_modes, driver.point_predict
    n_test = len(data.y_test)

    def modes(m, context, part, **kw):
        events.append(("predict", "test" if len(part["query_z"]) == n_test else "other"))
        return original_modes(m, context, part, **kw)

    def point(m, z, kind, dim):
        events.append(("predict", "test" if len(z) == n_test else "other"))
        return original_point(m, z, kind, dim)

    monkeypatch.setattr(adapter, "predict_modes", modes)
    monkeypatch.setattr(driver, "point_predict", point)
    driver.run_split("smoke_t", "regression__fake", 50, arms=("core",), K=driver.DEFAULT_K)
    assert loads == ["core"]
    tests = [i for i, e in enumerate(events) if e == ("predict", "test")]
    selections = [i for i, e in enumerate(events) if e == ("record", "selection")]
    assert len(tests) == 4 and len(selections) == 2  # two families: test once plus the determinism re-check
    assert selections[0] < tests[0] < tests[1] < selections[1] < tests[2] < tests[3]
    eval_unit = tracking.load_unit(driver.ukey("smoke_t", "regression__fake", "core_eval", 50), config=None, arrays=False)
    out = eval_unit.load_state("test_predictions")
    assert out["final"].shape == (n_test, 1)
    for cid in ("l0", "l1"):
        candidate = tracking.load_unit(driver.ukey("smoke_t", "regression__fake", f"core_{cid}", 50), config=None,
                                       arrays=False)
        assert "test_predictions" not in candidate.states()
    # second run: everything is recorded, nothing is loaded or fitted again
    def refuse(*a, **k):
        raise AssertionError("refitted a recorded unit")
    monkeypatch.setattr(driver, "fit_forest", refuse)
    monkeypatch.setattr(driver, "fit_point_forests", refuse)
    driver.run_split("smoke_t", "regression__fake", 50, arms=("core",), K=driver.DEFAULT_K)
    assert loads == ["core"] and len(source_calls) == 1  # the recorded context was found without a source pass
    # summary: reads only this study's units; control rows come from the context unit
    out = tmp_path / "summary"
    driver.summarize("smoke_t", ["regression__fake"], [50], ("core",), driver.DEFAULT_K, out_dir=out)
    import csv
    (summary_row,) = list(csv.DictReader(open(out / "pairrf_rows.csv")))
    assert float(summary_row["reuse_test_error"]) == .6
    assert float(summary_row["retrieval_only_test_error"]) == pytest.approx(float(summary_row["base_test_error"]))
    assert summary_row["ren_base_test_error"] != ""
    assert "ren_base_test_error" in (out / "pairrf_summary.md").read_text()


def _driver_with_fake_source(tmp_path, monkeypatch, row_shift=0.):
    from tools import t1_allcase_pair_rf as driver
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir(exist_ok=True)
    model, data = fake("regression")
    reference = adapter.build_context(model, data, 10)
    row = {f"{s}_rmse_pre": metrics(reference[s]["p0_all"], reference[s]["target"], "regression")["error"]
           + (row_shift if s == "test" else 0.) for s in ("val", "test")}
    ids = dict(source=dict(unit="t1/src/core", identity="x"), parity=dict(unit="t1/src/ro", identity="y"))
    monkeypatch.setattr(driver, "source_ids", lambda *a: ids)
    monkeypatch.setattr(driver, "source_for", lambda *a: dict(ids=ids, parity_unit="t1/src/ro", parity_row=row,
                                                              controls={}, load=lambda: (model, data)))
    monkeypatch.setattr(driver, "dataset_key", lambda task: "fake")
    return driver


def test_parity_mismatch_aborts_before_any_context_or_candidate(tmp_path, monkeypatch):
    driver = _driver_with_fake_source(tmp_path, monkeypatch, row_shift=1e-3)
    def refuse(*a, **k):
        raise AssertionError("fitted a forest after a failed parity check")
    monkeypatch.setattr(driver, "fit_forest", refuse)
    monkeypatch.setattr(driver, "fit_point_forests", refuse)
    with pytest.raises(AssertionError, match="does not reproduce the recorded row"):
        driver.run_split("smoke_t", "regression__fake", 50, arms=("core",), K=driver.DEFAULT_K)
    key = driver.ukey("smoke_t", "regression__fake", "ctx_core", 50)
    assert tracking.load_unit(key, config=None, arrays=False) is None
    info = tracking.run_status(tracking.unit_dir(key))
    assert info.status == "failed"
    assert not tracking.unit_dir(driver.ukey("smoke_t", "regression__fake", "core_l0", 50)).exists()


def test_split_mismatch_with_the_recorded_manifest_aborts(monkeypatch):
    from tools import t1_allcase_pair_rf as driver
    _, data = fake("regression")

    class Probe:
        def data_for(self, ds, seed):
            return data

    monkeypatch.setattr(driver, "task_setup", lambda task: (Probe(), {}, "fake"))
    splits = {k: list(v) for k, v in data.meta["split_indices"].items()}
    assert driver.load_data("regression__fake", 50, dict(task=dict(split_indices=splits))) is data
    splits["test"] = splits["test"][::-1]
    with pytest.raises(AssertionError, match="test split differs"):
        driver.load_data("regression__fake", 50, dict(task=dict(split_indices=splits)))


class ScaledRetrieval(FakeRetrieval):
    """Weights that do not sum to one (total 0.8): pins the regression ``res`` formula with raw weights."""

    def retrieve(self, x, **kw):
        out = super().retrieve(x, **kw)
        return dict(out, weights=out["weights"] * .8)


def test_regression_res_uses_raw_weights_when_total_is_not_one():
    base, data = fake("regression")
    model = ScaledRetrieval(base.cases, base.labels)
    context = adapter.build_context(model, data, 5)
    forest = fitted_forest(context)
    for split in ("val", "test"):
        part = context[split]
        np.testing.assert_allclose(part["total"], .8, atol=1e-6)
        out = adapter.predict_modes(forest, context, part)
        for q in range(len(part["target"])):
            w_all = model.retrieve(getattr(data, "X_" + split)[q:q + 1])["weights"].double().numpy()[0]
            p0 = float(w_all @ model.labels.double().numpy()[:, 0])
            a = np.repeat(part["query_z"][q:q + 1], 5, 0)
            b = context["case_z"][part["indices"][q]]
            delta = forest.predict(pair_features(a, b)) - forest.predict(pair_features(b, a))
            expected = p0 + float((part["w_raw"][q] * delta / 2).sum())
            assert out["res"][q, 0] == pytest.approx(expected, abs=1e-6)


def _write_unit(root, run_id="t1/s/e/d/u/s1"):
    with tracking.open_run(run_id, config=dict(a=1), root=root) as run:
        run.log_record("row", dict(x=1.5))
        run.log_records("events", [dict(i=i, v=float(i) / 3) for i in range(7000)])
        run.log_final(dict(score=.25))
    return tracking.unit_dir(run_id, root)


def test_header_checked_reader_verifies_like_tensorboard(tmp_path):
    from tools import t1_allcase_pair_rf as driver
    path = _write_unit(tmp_path)
    ref = tracking.run_status(path)
    with driver.header_checked_reading():
        fast = tracking.run_status(path)
    assert "RawEventFileLoader" not in vars(tracking) or tracking.RawEventFileLoader is not \
        driver._HeaderCheckedLoader
    assert ref.status == fast.status == "complete"
    assert (ref.result_digest, ref.n_exact, ref.config_identity) == (fast.result_digest, fast.n_exact,
                                                                     fast.config_identity)
    key = tracking._as_key("t1/s/e/d/u/s1")
    assert driver.header_identity(key, tmp_path) == ref.config_identity
    # a changed payload byte (CRC not checked) is still caught by the unit's result digest
    (event,) = tracking._event_files(path)
    blob = bytearray(event.read_bytes())
    pos = blob.find(b'"x":1.5')
    assert pos >= 0 and blob.count(b'"x":1.5') == 1
    blob[pos + 4:pos + 7] = b"2.5"
    event.write_bytes(bytes(blob))
    with driver.header_checked_reading():
        assert tracking.run_status(path).status == "invalid"
