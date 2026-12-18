"""Synthetic checks of the out-of-fold, all-case correction heads."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.t1 import oof_adaptation as oof, records  # noqa: E402


def _context(kind, n=80):
    # Successive rows belong to different folds. Each query sees two
    # neighbours from other folds with opposite labels to each other.
    row = np.arange(n)
    x = np.column_stack((2 * (row % 2) - 1, row / n)).astype(np.float32)
    idx = (row[:, None] + np.array([1, 2])) % n
    weights = np.tile([.625, .375], (n, 1))
    if kind == "classification":
        target = row % 2
        y = np.eye(2)[target]
        p = .6 * y + .4 * y[:, ::-1]
    else:
        target = x[:, 0]
        y = target[:, None]
        p = -.125 * y
    top = (weights[..., None] * y[idx]).sum(1)
    train = dict(query_z=x, indices=idx, weights=weights, w_raw=.4 * weights, total=np.ones(n),
                 mass=np.full(n, .4), target=target, p0_all=p, p0=top)
    return dict(task_type=kind, case_z=x, case_targets=y, train=train)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_heads_correct_the_full_vote_and_round_trip_without_query_targets(kind):
    ctx = _context(kind)
    # Only the training rows are available when the adapter is fitted.
    model = oof.fit(ctx, 53)
    restored = records.unpack(records.pack(model))
    part = {k: v[:7] for k, v in ctx["train"].items() if k != "target"}
    inference = {k: ctx[k] for k in ("task_type", "case_z", "case_targets")}
    got = oof.predict(restored, inference, part)
    original = oof.predict(model, ctx, dict(part, target=object()))
    assert tuple(got) == oof.CANDIDATES == ("local", "context")
    for name, pred in got.items():
        assert pred.shape == part["p0_all"].shape
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(pred, original[name], atol=1e-12)
        if kind == "classification":
            np.testing.assert_allclose(pred.sum(1), 1.)
            assert (pred > 0).all()
        y = ctx["case_targets"][:7]
        assert np.square(pred - y).mean() < np.square(part["p0_all"] - y).mean()


def test_zero_correction_preserves_full_regression_prediction():
    ctx = _context("regression")
    ctx["train"]["p0_all"] = ctx["case_targets"].copy()
    model = oof.fit(ctx, 51)
    # The ten-case analogue p0 is deliberately far from the full vote.
    part = dict(ctx["train"], p0_all=np.full((80, 1), 2.25))
    for pred in oof.predict(model, ctx, part).values():
        np.testing.assert_allclose(pred, part["p0_all"], atol=1e-12)


def test_same_value_contrast_is_exact_zero_even_for_inexact_sum():
    ctx = _context("regression")
    part = ctx["train"]
    ctx["case_z"][:, 0] = 1.
    part["weights"][:] = [.5, np.nextafter(.5, 0.) - np.finfo(float).eps]
    _, local, tree = oof._features(ctx, part)
    np.testing.assert_array_equal(local[:, 0], 0.)
    np.testing.assert_array_equal(tree[:, 0], 0.)
    _, old, _ = oof._features(ctx, part, centered=False)
    assert (old[:, 0] != 0.).all()
    # Models fitted before adding the centered flag still use their old inputs.
    fitted = oof.fit(ctx, 51, centered=False)
    assert "centered" not in fitted
    assert oof.fit(ctx, 51)["centered"] is True


def test_unobserved_class_and_zero_vote_have_finite_log_loss():
    ctx = _context("classification", 10)
    ctx["case_targets"] = np.pad(ctx["case_targets"], ((0, 0), (0, 1)))
    part = ctx["train"]
    part["p0_all"] = ctx["case_targets"].copy()
    part["p0"] = np.pad(part["p0"], ((0, 0), (0, 1)))
    model = oof.fit(ctx, 52)
    for pred in oof.predict(model, ctx, part).values():
        assert pred.shape == (10, 3)
        assert np.isfinite(np.log(pred)).all()
        np.testing.assert_allclose(pred.sum(1), 1.)


def test_fit_does_not_use_holdouts_and_predictions_ignore_neighbour_order():
    ctx = _context("classification")
    train = ctx["train"]
    augmented = dict(ctx, val=object(), test=object())
    model = oof.fit(augmented, 51)
    reference = oof.predict(oof.fit(ctx, 51), ctx, train)
    reversed_part = dict(train, **{k: train[k][:, ::-1] for k in ("indices", "weights", "w_raw")})
    for name, pred in oof.predict(model, ctx, reversed_part).items():
        np.testing.assert_allclose(pred, reference[name], atol=1e-12)


def test_fit_rejects_a_self_pair_or_misaligned_labels():
    ctx = _context("regression")
    ctx["train"]["indices"][0, 0] = 0
    with pytest.raises(ValueError, match="self pair"):
        oof.fit(ctx, 50)
    ctx = _context("classification")
    ctx["train"]["target"] = ctx["train"]["target"][::-1]
    with pytest.raises(ValueError, match="case order"):
        oof.fit(ctx, 51)


@pytest.mark.parametrize("field", ["weights", "indices", "p0_all", "mass"])
def test_invalid_case_statistics_are_rejected(field):
    ctx = _context("classification")
    ctx["train"][field].flat[0] = -1
    with pytest.raises(ValueError):
        oof.fit(ctx, 50)
