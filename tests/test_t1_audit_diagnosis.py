"""Frozen diagnostics use paired data, no fitting or test-conditioned parameters."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import t1_audit_diagnosis as dx, t1_audit_diagnosis_summary as summary  # noqa: E402


def test_duplicate_conflict_requires_no_matching_training_target():
    x, y = np.array([[1.], [1.], [2.]]), np.array([0, 1, 1])
    q, target = np.array([[1.], [1.], [2.], [4.]]), np.array([1, 2, 0, 1])
    out = dx.duplicate_rows(x, y, q, target)
    assert out["duplicate"].tolist() == [True, True, True, False]
    assert out["conflict"].tolist() == [False, True, True, False]


@pytest.mark.parametrize("cls", [True, False])
def test_local_stats_are_attention_ranked(cls):
    w, d = torch.eye(2), torch.tensor([[1., 0.], [1., 0.]])
    out = dx.local_stats(w, d, torch.tensor([0, 1]), torch.tensor([2, 1]), cls)
    assert out["bias_flip"].tolist() == [True, False]
    assert out["neff"].tolist() == [1., 1.]
    # Top 10 falls back to both cases for tiny synthetic data.
    assert out["absent10" if cls else "outside10"].tolist() == [True, False]


def test_external_requires_matching_order_and_split(monkeypatch):
    y = np.array([0., 1.])
    view = dict(y=y[::-1], pred=y[:, None], split="S", n=2)
    monkeypatch.setattr(summary.metrics, "read_line", lambda *a: (view, None))
    args = ("study", "regression__wine", 50, "tabpfn8", y, "S", None)
    with pytest.raises(AssertionError):
        summary.external(*args)
    view.update(y=y.copy(), split="other")
    with pytest.raises(ValueError, match="split"):
        summary.external(*args)
    view.update(split="S")
    assert summary.flat(summary.external(*args), False).shape == (2,)


def _base():
    z = dict(y=np.array([0, 1, 1]), final=np.array([0, 0, 1]), anchor=np.array([1, 1, 1]))
    for k in (*summary.LINES, *dx.VIEWS):
        z[k] = z["anchor"]
    for k in ("duplicate", "conflict", "far", "bias_flip", "unseen"):
        z[k] = np.zeros(3, dtype=bool)
    z.update(neff=np.ones(3), mass10=np.ones(3))
    return z


def test_paired_counts_include_both_directions_and_perfect_models():
    z = _base()
    z.update(minority=z["y"] == 0, prior=np.ones(3), absent10=z["far"],
             margin=np.ones(3), confidence=np.ones(3), nearest_y=z["final"], top_y=z["final"])
    row = summary.part_summary(z, True, "pfn")
    assert (row["fixed"], row["broken"], row["common"], row["all_wrong"]) == (1, 1, 0, 0)
    z.update(final=z["y"])
    row = summary.part_summary(z, True, "cat")
    assert row["wrong"] == 0 and row["error_neff"] is None


def test_regression_uses_per_seed_scale_before_squaring():
    z = _base()
    z.update(scale=np.array([1., 3., 1.]), low=z["y"] == 0, high=z["y"] > 0, tail=z["y"] > 0,
             outside=z["far"], outside10=z["far"], floor2=np.zeros(3), collision=np.zeros(3))
    row = summary.part_summary(z, False, "tabm")
    assert row["sse"] == 9. and row["ref_sse"] == 1.
    assert row["floor_share"] == 0. and row["tail_share"] == 1.
    assert row["high_mean_res"] == -1.5


def test_identical_input_floor_is_within_split_variation():
    grouped = summary.collision_floor(np.array([[1., 0.], [1., 0.], [1., 2.]]), np.array([2., 6., 3.]))
    np.testing.assert_array_equal(grouped, [4., 4., 0.])


def test_unseen_is_a_missing_one_hot_activation(monkeypatch):
    from types import SimpleNamespace

    data = SimpleNamespace(meta=dict(nominal_coverage={"color": "nominal"}),
                           X_train=torch.tensor([[4., 0., 1.], [5., 1., 0.]]),
                           X_test=torch.tensor([[0., 0., 1.], [1., 0., 0.]]))
    monkeypatch.setattr(summary.native_baselines, "raw_view",
                        lambda *_: SimpleNamespace(numeric=["x"], categorical=["color"]))
    assert summary.unseen_categories(data, 50).tolist() == [False, True]
