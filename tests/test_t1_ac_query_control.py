"""Feature controls and migration of shared inputs for AC-Audit reuse."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.t1 import ac_audit_reuse as reuse, insert_clean
from tools import t1_ac_oof as oo, t1_ac_query_control as ctl


def test_restore_input_stats_without_touching_first_generation_runs(monkeypatch):
    data = SimpleNamespace(X_train=torch.tensor([[2., 0.], [4., 0.], [6., 0.]]),
                           X_val=torch.tensor([[12., 0.]]), X_test=torch.tensor([[8., 1.]]))
    z, stats = oo.standardize(data)
    state = {p: dict(query_z=arr) for p, arr in z.items()}
    state.update(case_z=z["train"], feature_mean=np.ones(7), feature_std=np.ones(7))
    unit = SimpleNamespace(load_state=lambda _: state)
    monkeypatch.setattr(oo.records, "record", lambda *_: dict(split_sha256="a"))
    monkeypatch.setattr(oo.gap, "split_sha", lambda _: "a")
    ctx = oo.shared_context(unit, data)
    assert ctx["feature_space"] == "common_input"
    np.testing.assert_array_equal(ctx["feature_mean"], [4., 0.])
    np.testing.assert_allclose(ctx["feature_std"], [np.sqrt(8./3), 1.])
    assert state["feature_mean"].shape == (7,)
    state["test"]["query_z"] = np.zeros_like(z["test"])
    with pytest.raises(AssertionError):
        oo.shared_context(unit, data)
    monkeypatch.setattr(oo.gap, "split_sha", lambda _: "b")
    with pytest.raises(ValueError, match="split"):
        oo.shared_context(unit, data)


def test_mlp_reuse_on_unlabelled_inputs_and_blind_controls():
    class Toy:
        cases = torch.tensor([[0.], [2.], [4.]])
        labels = torch.tensor([[0.], [2.], [4.]])
        def __init__(self):
            self.base = self
        def case_count(self):
            return 3
        def eval(self):
            return self
        def retrieve(self, x):
            return dict(case_indices=torch.arange(3), weights=torch.tensor([[.1, .7, .2]]).repeat(len(x), 1),
                        case_features=self.cases.repeat(1, 4), query_features=x.repeat(1, 4))
    template = dict(task_type="regression", K=2, feature_space="common_input",
                    feature_mean=np.array([2.]), feature_std=np.array([2.]))
    ctx = insert_clean.extend_context(template, Toy(), torch.tensor([[1.], [3.]]))
    part = ctx["test"]
    assert "target" not in part
    np.testing.assert_array_equal(ctx["case_z"], [[-1.], [0.], [1.]])
    np.testing.assert_array_equal(ctl.feature(ctx, part, True), [[-.5], [.5]])
    before = ctl.feature(ctx, part, False)
    part["p0_all"] += .5
    assert not np.array_equal(before, ctl.feature(ctx, part, False))
    np.testing.assert_array_equal(ctl.feature(ctx, part, True), [[-.5], [.5]])


def test_alphas_and_class_alignment():
    x = np.zeros((2, 1))
    model = SimpleNamespace(classes_=np.array([0, 2]), predict_proba=lambda _: np.array([[.2, .8], [.6, .4]]))
    p = ctl.predict(model, x, (2, 3), "classification")
    np.testing.assert_array_equal(p, [[.2, 0, .8], [.6, 0, .4]])
    assert ctl.select(x, x+2., x+1., "regression")["alpha"] == .5
    assert ctl.select(x, x, x, "regression")["alpha"] == .25


def test_unseen_identity_and_unknown_adapter(monkeypatch):
    monkeypatch.setattr(reuse.ac_audit, "predict", lambda _, x: x.numpy())
    model = reuse.Reuse(None, "base", None)
    np.testing.assert_array_equal(model.predict(torch.ones(3, 1)), np.ones((3, 1)))
    with pytest.raises(ValueError, match="non-empty"):
        model.predict(torch.empty(0, 1))
    with pytest.raises(ValueError, match="correct or cross"):
        reuse.load("unknown", 50, method="unknown")
