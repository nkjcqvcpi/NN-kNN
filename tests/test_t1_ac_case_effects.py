"""Mathematical identities and controls for the difference-based AC-Audit release."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.t1 import ac_case_effects as ce, ac_contrast as cc, ac_delta_release as release
from tools import t1_ac_case_effects as runner, t1_ac_effect_check as controls


def test_antisymmetry_identity_and_anchored_residual():
    x = np.array([[2.0], [4.0], [-1.0]])
    y = np.array([[3.0], [-2.0], [1.0]])
    w = np.array([[0.5, 0.2, 0.3], [0.1, 0.6, 0.3]])
    q = np.array([[1.0], [2.0]])
    query_effect = q[:, None, :] - x[None, :, :]
    ref = np.einsum("ab,abc->ac", w, query_effect + y)
    got = ce.effects(w @ y, q[:, None, :], (w @ x)[:, None, :], False)[:, 0]
    np.testing.assert_allclose(got, ref)
    np.testing.assert_allclose(got, q + w @ (y - x))
    t = x[:, None] - x[None]
    np.testing.assert_array_equal(t, -t.transpose(1, 0, 2))
    np.testing.assert_allclose(cc.transfer(w @ y, q[:, None, :], q[:, None, :])[:, 0], w @ y)


def test_simplex_and_class_permutation():
    original = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
    effect = np.array([[[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]])
    a = np.array([[[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]])
    p = ce.effects(original, effect, a, True)
    assert p.min() >= 0
    np.testing.assert_allclose(p.sum(2), 1.0)
    perm = [1, 2, 0]
    np.testing.assert_allclose(
        ce.effects(original[:, perm], effect[:, :, perm], a[:, :, perm], True), p[:, :, perm]
    )
    np.testing.assert_allclose(cc.prob(-np.ones((1, 3))), np.full((1, 3), 1.0 / 3))


@pytest.mark.parametrize("cls", [False, True])
def test_weights_learned_from_validation_without_test_targets(cls):
    rng = np.random.default_rng(20)
    labels = rng.integers(0, 2, 100) if cls else rng.normal(size=100)
    goal = np.eye(2)[labels] if cls else labels[:, None]
    bad = goal[::-1].copy()
    good = goal.copy()
    val = dict(
        standalone={"linear": good, "boost": bad},
        orig={"base": bad},
        anchored={"base": bad, "linear": good, "boost": bad},
        external={},
    )
    w = runner.fit(val, labels, cls)
    assert w["fixed"]["base"] == 0.25 and np.isclose(sum(w["fixed"].values()), 1.0)
    assert w["fixed"]["linear"] > w["fixed"]["boost"]
    assert all(min(v.values()) >= 0 for v in w.values())
    val["perm"] = val["anchored"]
    val["standalone"]["linear"][:] = 0.0
    assert w["fixed"]["linear"] > w["fixed"]["boost"]
    pred = runner.predict(val, w)
    np.testing.assert_allclose(pred["fixed"], ce.mixture(val["anchored"], w["fixed"]))
    assert set(controls.fit_control(val, labels, cls)) == {"reweight", "smooth"}


def test_reject_misaligned_mixture():
    with pytest.raises(ValueError):
        ce.mixture({"linear": 0}, {"missing": 1})
    with pytest.raises(ValueError):
        ce.mixture({"a": 1, "b": 2}, {"a": -0.1, "b": 1.1})
    with pytest.raises(ValueError):
        cc.transfer(np.ones((2, 1)), np.ones((2, 2, 1)), np.ones((2, 1, 1)))


@pytest.mark.parametrize("kind", ["gauss", "matern", "poly"])
def test_training_kernel_translation_of_targets(kind):
    rng = np.random.default_rng(4)
    x = rng.normal(size=(24, 4))
    y = rng.normal(size=(24, 1))
    a, b = [cc.fit_kernel(x, t, kind, [0.01, 0.1, 1.0]) for t in (y, y + 2)]
    assert a["ridge"] == b["ridge"]
    np.testing.assert_allclose(a["coef"], b["coef"], atol=1e-10)
    np.testing.assert_allclose(b["mean"] - a["mean"], 2.0)


class Toy:
    def __init__(self):
        self.spec = {}
        self.base = SimpleNamespace(
            case_count=lambda: 3,
            task_type="regression",
            feature_dim=1,
            labels=torch.tensor([[1.0], [4.0], [2.0]]),
            cases=torch.tensor([[3.0], [-1.0], [5.0]]),
        )

    def eval(self):
        return self

    def retrieve(self, x):
        return {"weights": torch.tensor([[0.1, 0.7, 0.2]]).repeat(len(x), 1)}


def test_all_case_inference_without_labels_and_permutation():
    from sklearn.linear_model import LinearRegression

    m = Toy()
    x = m.base.cases.numpy().astype(np.float64)
    heads = {"linear": LinearRegression().fit(x, x.ravel())}
    weights = {"base": 0.25, "linear": 0.75}
    X = torch.tensor([[1.0], [2.0], [3.0]])
    model = release.DifferenceReuse(m, heads, weights, "fixed")
    actual = model.predict(X)
    vote = 0.1 + 4 * 0.7 + 0.2 * 2
    np.testing.assert_allclose(actual, vote + 0.75 * (X.numpy() - (0.3 - 0.7 + 1.0)), rtol=1e-6)
    out = cc.predict_features(m, heads, m.base.cases, X, False, 50)
    same = ce.anchored(out["vote"], out["estimate"], out["anchors"], heads, False)
    np.testing.assert_allclose(actual, ce.mixture(same, weights))
    assert not np.array_equal(out["perm_anchors"], out["anchors"])
    with pytest.raises(ValueError):
        model.predict(torch.empty(0, 1))


@pytest.mark.parametrize("cls", [False, True])
def test_feedback_is_optional_and_uses_only_prefix(cls):
    from tools import t1_ac_feedback_weights as fw

    n = 18
    y = np.arange(n) % 2
    p = np.eye(2)[y] if cls else y[:, None].astype(float)
    a = {"linear": p, "boost": 1.0 - p}
    b = {"base": 0.5 * np.ones_like(p)}
    batch = dict(standalone=a, anchored={**a, **b}, orig=b)
    old = dict(base=0.25, linear=0.375, boost=0.375)
    outcomes = fw.update(batch, y, batch, y, old, cls)
    changed = fw.update(batch, y, batch, 1 - y, old, cls)
    assert changed["frozen"] == outcomes["frozen"] == old
    assert changed["pseudo"] == outcomes["pseudo"]
    assert changed["verified"]["linear"] < outcomes["verified"]["linear"]
    predictions = fw.propose(batch, outcomes)
    np.testing.assert_allclose(predictions["bounded"], (predictions["frozen"] + predictions["verified"]) / 2)
    assert set(predictions) == set(fw.ARMS)
    matched = fw.matched(batch, y, batch, y, old, cls)
    changed = fw.matched(batch, y, batch, 1 - y, old, cls)
    assert matched["joint"] == outcomes["joint"]
    assert changed["joint"] != matched["joint"]
    for k in ("self_labels", "validation_only"):
        assert matched[k] == changed[k]


def test_resampling_keeps_task_pairs():
    from tools import t1_ac_effect_summary as report

    rows = []
    for kind in ("classification", "regression"):
        for i in range(3):
            rows.append(
                dict(
                    task=kind + str(i),
                    task_type=kind,
                    fixed=i * 0.1,
                    base=i * 0.1 + 0.01,
                    correct=0.0,
                    same=0.0,
                    tabm_top5=0.0,
                    tabpfn8=0.0,
                    ext_prior=0.0,
                    ext_mixed=0.0,
                )
            )
    intervals = report.intervals(rows, repeats=50)
    for row in intervals:
        if row["reference"] == "base":
            expected = -0.01 if row["scope"] == "reg15" else 1.0
            for k in ("estimate", "lower95", "upper95"):
                assert row[k] == pytest.approx(expected)
