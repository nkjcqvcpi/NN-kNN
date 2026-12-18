"""Synthetic checks for Pair-RF on frozen AC-Audit predictions."""
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.common import tracking  # noqa: E402
from model.t1 import ac_audit as ac, allcase_pair_adapter as adapter, records  # noqa: E402
from model.t1.alternative_adaptation import retrieved_pairs  # noqa: E402
from model.t1.data import T1Data  # noqa: E402
from model.t1.insert_clean import Retriever  # noqa: E402
from model.t1.pairwise_training import fit_forest  # noqa: E402
from tools import t1_ac_pair_rf as rf  # noqa: E402
from tools import t1_ac_pair_check as check, t1_pair_random_forest as ar3  # noqa: E402


@pytest.fixture(params=["classification", "regression"])
def frozen(request, monkeypatch):
    kind, n = request.param, 32
    x = 1 + torch.rand(n + 14, 4, generator=torch.Generator().manual_seed(41))
    # Same features, different labels and case IDs, in different retrieval batches.
    x[0] = x[n - 1] = 0.
    params = dict(representation="raw", glocal_fw_set_num=1, tau=1., lr_bias=0.002,
                  lr_weights=0.01, lr_feature=None, lambda_case_bias=0.1)
    if kind == "classification":
        y, classes = torch.arange(len(x)) % 3, 3
    else:
        y, classes = x[:, 0] - 0.5 * x[:, 1].square(), None
        y[n - 1] = 0.25
        params["lambda_expdist"] = 0.
    data = T1Data("toy", kind, x[:n], y[:n], x[n:n + 8], y[n:n + 8],
                  x[n + 8:], y[n + 8:], num_classes=classes)
    monkeypatch.setattr(ac, "EPOCHS", 1)
    model, _ = ac.fit(params, dict(task=kind, classes=classes, X_train=data.X_train,
                                  y_train=data.y_train, X_val=data.X_val, y_val=data.y_val), 7)
    ctx = adapter.build_context(Retriever(model), data, rf.K, batch_size=7)
    return model, data, ctx


def test_training_excludes_only_own_id_and_keeps_equal_query_mass(frozen):
    model, data, ctx = frozen
    n, train = len(data.y_train), ctx["train"]
    assert ctx["K"] == 10
    assert train["indices"].shape == (n, 10)
    assert not (train["indices"] == np.arange(n)[:, None]).any()
    assert n - 1 in train["indices"][0] and 0 in train["indices"][n - 1]
    np.testing.assert_allclose(train["weights"].sum(1), 1.)
    assert ((0 < train["mass"]) & (train["mass"] < 1)).all()
    pairs = retrieved_pairs(ctx)
    q, c = pairs["query_index"], pairs["case_index"]
    assert len(q) == 10 * n and (q != c).all()
    np.testing.assert_allclose(np.bincount(q, weights=pairs["weight"]), 10., atol=1e-6)
    y = data.y_train.numpy()
    expected = (y[q] == y[c]) if data.task_type == "classification" else y[q] - y[c]
    np.testing.assert_array_equal(pairs["target"].reshape(-1), expected)
    for split in ("val", "test"):
        pred = ac.predict(model, getattr(data, "X_" + split))
        np.testing.assert_allclose(ctx[split]["p0_all"], pred, rtol=1e-5, atol=1e-6)


def test_parallel_forest_matches_serial_trees_history_and_predictions(frozen, monkeypatch):
    _, data, ctx = frozen
    fit_ctx = {k: v for k, v in ctx.items() if k != "test"}
    pairs = retrieved_pairs(fit_ctx)
    config = dict(rf.itc.heuzi_pair()["l0"], tree_step=4, n_estimators=8)
    cls = RandomForestClassifier if data.task_type == "classification" else RandomForestRegressor
    original, jobs, saved = cls.fit, [], []

    def watch(self, *args, **kwargs):
        jobs.append(self.n_jobs)
        return original(self, *args, **kwargs)

    def snapshot(state, *, step):
        checkpoint = records.unpack(state["model"])
        saved.append((step, checkpoint.n_jobs))

    monkeypatch.setattr(cls, "fit", watch)
    run = tracking.NullRun()
    run.save_resume = snapshot
    serial, first = fit_forest(fit_ctx, pairs, config, seed=19, run=run, fit_jobs=1)
    parallel, second = fit_forest(fit_ctx, pairs, config, seed=19, run=run, fit_jobs=2)
    assert jobs == [1, 1, 2, 2]
    assert saved == [(4, 1), (8, 1)] * 2
    assert first == second
    assert serial.n_jobs == parallel.n_jobs == 1
    assert len(serial.estimators_) == len(parallel.estimators_) == 8
    for left, right in zip(serial.estimators_, parallel.estimators_):
        assert left.random_state == right.random_state
        for field in ("feature", "threshold", "children_left", "children_right", "value"):
            np.testing.assert_array_equal(getattr(left.tree_, field), getattr(right.tree_, field))
    for part in ("val", "test"):
        a = adapter.predict_modes(serial, ctx, ctx[part])
        b = adapter.predict_modes(parallel, ctx, ctx[part])
        for mode in ("res", "ren"):
            np.testing.assert_array_equal(a[mode], b[mode])


def test_classification_scores_accept_column_labels_without_broadcasting():
    y = np.arange(3)
    pred = np.eye(3)
    before = pred[::-1]
    row = rf.metrics(pred, y[:, None], "classification", before)
    assert row == rf.metrics(pred, y, "classification", before)
    assert row["error"] == 0 and row["helped"] == 2 and row["harmed"] == 0
    with pytest.raises(ValueError, match="one classification label"):
        rf.metrics(pred, pred, "classification")


def test_reference_one_shot_forest_and_bootstrap_audit(frozen):
    _, data, ctx = frozen
    cls = data.task_type == "classification"
    fit_ctx = {k: v for k, v in ctx.items() if k != "test"}
    x, target, weight = check.design(fit_ctx)
    pairs = ar3.training_pairs(fit_ctx, "local_pair_random_forest", 19)
    models = []
    for i in (0, 1):
        model, _ = fit_forest(fit_ctx, pairs, rf.settings(f"l{i}"), seed=19, run=tracking.NullRun(), fit_jobs=2)
        models.append(model)
        reference = (RandomForestClassifier if cls else RandomForestRegressor)(
            random_state=19, n_estimators=64, max_depth=12, min_samples_leaf=(5, 20)[i],
            max_features=.7, bootstrap=True, n_jobs=1).fit(x, target.astype(int) if cls else target,
                                                          sample_weight=weight)
        for a, b in zip(model.estimators_, reference.estimators_):
            for field in ("feature", "threshold", "value"):
                np.testing.assert_array_equal(getattr(a.tree_, field), getattr(b.tree_, field))
        p = adapter.predict_modes(model, ctx, ctx["test"])
        assert check.verify_modes(ctx, reference, ctx["test"], **p) < 1e-12
    assert check.check_trees(models, x, target, weight, cls, 19)["n_trees"] == 128
    with pytest.raises(AssertionError):
        check.check_trees(models, x, target, weight[::-1], cls, 19)


def test_mixed_control_changes_only_pair_sampling(frozen):
    _, _, ctx = frozen
    for i in (0, 1):
        assert rf.settings(f"l{i}") == rf.settings(f"m{i}")
    mix = ar3.training_pairs(ctx, "pair_random_forest", 50)
    q, i, w = (mix[k] for k in ("query_index", "case_index", "weight"))
    n = len(ctx["case_z"])
    assert np.all(q != i)
    assert len(w) == (rf.K + 8) * n
    for ix in (slice(None, -8*n), slice(-8*n, None)):
        np.testing.assert_allclose(np.bincount(q[ix], weights=w[ix]), w.sum()/(2*n), rtol=1e-6)


def _option(cid, mode, error=0.2, loss=0.4):
    return dict(candidate=cid, mode=mode, val_error=error, val_task_loss=loss)


@pytest.mark.parametrize("error,loss,expected", [
    (0.19, 1., False), (0.21, 0.01, True), (0.2, 0.3, False), (0.2, 0.4, True), (0.2, 0.5, True),
])
def test_choose_orders_by_error_then_loss_and_keeps_rf_on_tie(error, loss, expected):
    options = [_option("l0", "res", 0.21, 0.01), _option("l0", "ren", loss=0.5),
               _option("l1", "res"), _option("l1", "ren", loss=0.45)]
    winner, use_rf = rf.choose(options, dict(error=error, task_loss=loss))
    assert winner == options[2] == min(options, key=adapter.selection_key)
    assert use_rf is expected


def test_choose_breaks_ties_by_candidate_then_mode():
    bare = dict(error=0.2, task_loss=0.4)
    options = [_option(cid, mode) for cid in ("l1", "l0") for mode in ("ren", "res")]
    assert rf.choose(options, bare) == (_option("l0", "res"), True)
    assert rf.choose(options[:-1], bare) == (_option("l0", "ren"), True)


def test_guard_compares_with_full_retrieval_on_validation_only():
    target = np.array([0, 1])
    perfect = np.eye(2)
    val = dict(target=target, p0_all=perfect, p0=perfect[::-1])
    ctx = dict(task_type="classification", val=val)
    forests = {}
    for cid in ("l0", "l1"):
        row = dict(candidate=cid, val_error_res=0.5, val_error_ren=1.,
                   val_task_loss_res=0.7, val_task_loss_ren=0.9)
        forests[cid] = SimpleNamespace(record=lambda name, row=row: row)
    decision = rf.decision(ctx, forests)
    assert len(decision["options"]) == 4
    assert decision["bare"]["error"] == 0 and not decision["use_rf"]
    assert decision["winner"] == _option("l0", "res", 0.5, 0.7)
    ctx["test"] = dict(val, target=target[::-1])
    unit = SimpleNamespace(record=lambda name: dict(scale=1.))
    scored = rf.score(unit, ctx | {"test": dict(ctx["test"], mass=np.array([0.3, 0.4]))},
                      perfect[::-1], decision)
    assert scored["guard"] == scored["base"] and scored["base"]["test_error"] == 1.
    assert scored["pair"]["test_error"] == scored["top10"]["test_error"] == 0.
    assert scored["leaf"] == 5


def test_switching_bound_is_separate_from_validation_policy():
    from tools.t1_ac_pair_summary import routing_bound

    rows = [dict(task="classification__zebra", task_type="classification", base=0., pair=0., use_rf=False),
            dict(task="classification__iris", task_type="classification", base=.1, pair=.2, use_rf=True),
            dict(task="regression__car", task_type="regression", base=.3, pair=.1, use_rf=False)]
    bounds = {r["scope"]: r for r in routing_bound(rows)}
    assert bounds["cls14"]["accuracy_pct_upper_bound"] == pytest.approx(95)
    assert bounds["cls12"]["accuracy_pct_upper_bound"] == pytest.approx(90)
    assert bounds["cls12"]["enabled_worsened"] == 1
    assert bounds["reg15"]["error_lower_bound"] == pytest.approx(.1)
    assert bounds["reg15"]["missed_improvements"] == 1
    assert bounds["reg15"]["accuracy_pct_upper_bound"] is None


def test_summary_requires_all_seeds_and_intersects_external_coverage():
    from tools import t1_ac_pair_summary as summary

    rows = []
    for seed in summary.SEEDS:
        r = dict(task="classification__iris", seed=seed, cap_changed=False, leaf=5, mode="res", use_rf=True,
                 n_train=90, n=30, mass=.5, helped=1, harmed=0)
        for name in summary.METHODS:
            if name == "mnca_pick1" and seed == summary.SEEDS[0]:
                continue
            r[name + "_wrong"] = 1 if name == "pair" else 2
            r[name] = r[name + "_wrong"] / r["n"]
        rows.append(r)
    with pytest.raises(ValueError, match="Missing Pair-RF seed"):
        summary._task_rows(rows[:-1])
    tasks, cells = summary._task_rows(rows)
    t = rows[0]["task"]
    assert tasks[t]["pair_wrong"] == 3
    assert tasks[t]["mnca_pick1"] is None
    match = summary._compare(tasks, cells, "all", [t], "pair", "base")
    assert match["wtl"] == "1/0/0"
    missing = summary._compare(tasks, cells, "all", [t], "pair", "mnca_pick1")
    assert missing["n_tasks"] == 0 and missing["missing_tasks"] == t
