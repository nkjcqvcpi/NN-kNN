"""Synthetic tests for AC-Audit validation-only multivote."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import t1_ac_multivote as mv


class _Unit:
    def __init__(self, kind, offset):
        y = np.arange(12) % 2 if kind == "classification" else np.arange(12)*.2
        p = np.eye(2)[y]*(1-offset)+offset*.5 if kind == "classification" else y[:, None]+offset
        self.arrays = dict(validation_target=y, validation_prediction=p,
                           test_target=y[:7].copy(), test_prediction=p[:7].copy())

    def array(self, key):
        return self.arrays[key].copy()


def _pool(kind):
    arms = ["a", "b", "c", "d"]
    cfg = dict(task=kind+"__toy", seed=51, arms=arms, release={"arm": "a"},
               split_sha256="toy", scale=2. if kind == "regression" else 1.,
               n_train=25, sources={a: {"source": a} for a in arms})
    units = {a: _Unit(kind, r) for a, r in zip(arms, [.05, .2, .35, .6])}
    return cfg, units


def test_reliability_invariance_and_ties():
    x = np.array([[2., .5, 1.], [2.5, 1., 1.5], [5., 2., 4.]])
    w, _ = mv.reliability(x)
    assert w[1] > w[2] > w[0] >= 0
    np.testing.assert_allclose(w, mv.reliability(11*x + np.arange(3)[:, None])[0])
    np.testing.assert_allclose(w, mv.reliability(x[:, ::-1])[0][::-1])
    np.testing.assert_allclose(mv.reliability(np.zeros_like(x))[0], np.full(3, 1/3))
    with pytest.raises(ValueError):
        mv.reliability(np.array([[1., np.nan], [2., 1.]]))


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_test_data_cannot_change_selection_or_validation(kind):
    cfg, units = _pool(kind)
    sel, pred, row = mv.evaluate(cfg, units)
    weights = np.asarray(sel["weights"]["multi"])
    assert weights.min() >= mv.SHRINK / len(units)
    assert weights.sum() == pytest.approx(1.)
    assert row["guard_choice"] == "base"
    for part in ("validation", "test"):
        p = np.stack([u.array(part + "_prediction") for u in units.values()])
        np.testing.assert_array_equal(pred[part+"_base"], p[0])
        np.testing.assert_allclose(pred[part+"_mean"], p.mean(axis=0))
        np.testing.assert_allclose(pred[part+"_top3"], p[:3].mean(axis=0))
        np.testing.assert_allclose(pred[part+"_multi"], np.average(p, axis=0, weights=weights))
    if kind == "regression":
        assert row["base"]["test_error"] == pytest.approx(.1)
        assert row["base"]["test_error_native"] == pytest.approx(.05)
    else:
        np.testing.assert_allclose(pred["test_multi"].sum(1), 1.)
    for u in units.values():
        u.arrays["test_target"] = 1-u.arrays["test_target"]
        u.arrays["test_prediction"] = 1-u.arrays["test_prediction"]
    after, new, _ = mv.evaluate(cfg, units)
    assert after == sel
    np.testing.assert_array_equal(new["validation_multi"], pred["validation_multi"])


def test_misaligned_or_stale_pool_refused():
    cfg, units = _pool("regression")
    units["b"].arrays["test_target"][0] += 1.
    with pytest.raises(ValueError, match="test"):
        mv.evaluate(cfg, units)
    cfg["release"]["arm"] = "b"
    with pytest.raises(ValueError, match="released selection"):
        mv.evaluate(cfg, units)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_persist_and_replay(monkeypatch, tmp_path, kind):
    cfg, units = _pool(kind)
    monkeypatch.setattr(mv, "pool", lambda *args: (cfg, units))
    args = ("toy", cfg["task"], 51, tmp_path)
    run_id = mv.run_seed(*args)
    assert run_id == f"t1/toy/{cfg['task']}/eval/s51"
    assert mv.run_seed(*args) == run_id
    row = mv.read_seed(*args)
    assert row["guard"] == row["base"]
    assert row["multi"]["n"] == 7
    assert row["selection"]["order"] == list(units)
