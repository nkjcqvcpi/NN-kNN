"""Strict locality and numerical properties of the case-dependent adapter."""

import numpy as np
import pytest

from model.t1 import ac_local_transfer as local


def test_matches_constrained_system_and_changes_the_vote():
    x = np.array([[0., 0.], [1., 0.], [0., 1.]])
    q = np.array([[.25, .2]])
    y = np.array([1., 4., 2.])
    w = np.array([.3, .5, .2])
    result = local.predict(x, q, y, np.array([[0, 1, 2]]), w[None], False)
    assert set(result) == {"local_matern", "local_smooth", "local_linear"}
    z = (x - q) / np.sqrt(w @ np.sum((x - q) ** 2, axis=1))
    for name, prediction in result.items():
        if name == "local_linear":
            kernel = z @ z.T
            target = np.zeros(3)
        else:
            distance = np.sqrt(3.) * np.linalg.norm(z[:, None, :] - z, axis=-1)
            kernel = (1 + distance) * np.exp(-distance)
            radius = np.sqrt(3.) * np.linalg.norm(z, axis=-1)
            target = (1 + radius) * np.exp(-radius)
        # Solve the equality-constrained problem directly via the KKT matrix.
        kkt = np.ones((4, 4))
        kkt[-1, -1] = 0.
        kkt[:3, :3] = kernel + local.RIDGES[name] * np.diag(w.max() / w)
        v = np.linalg.solve(kkt, np.r_[target, 1.])[:3]
        assert np.linalg.norm(v, ord=1) < 2.
        assert prediction.shape == (1, 1)
        assert prediction.item() == pytest.approx(v @ y, abs=1e-10)
        assert abs(prediction.item() - w @ y) > .01


def test_zero_mass_and_cases_outside_cutoff_are_irrelevant():
    rng = np.random.default_rng(27)
    x = rng.normal(size=(67, 3))
    q = rng.normal(size=(3, 3))
    ids = np.tile(np.arange(64), (3, 1))
    w = np.ones_like(ids, dtype=float)
    w[:, 7] = 0.
    # A nonfinite value would expose an unintended dependence on ignored cases.
    x[7] = x[local.NEIGHBORS:] = np.nan
    y = np.ones((len(x), 1))
    y[7] = y[local.NEIGHBORS:] = np.nan
    for value in (2.125, -13.):
        y[np.isfinite(y)] = value
        for pred in local.predict(x, q, y, ids, w, False).values():
            np.testing.assert_array_equal(pred, np.full((3, 1), value))


def test_permutations_rotation_translation_and_batch_independence():
    rng = np.random.default_rng(123)
    x, q = rng.normal(size=(24, 5)), rng.normal(size=(5, 5))
    ids = np.array([rng.permutation(len(x)) for _ in q])
    w = rng.random(ids.shape)
    y = np.eye(4)[np.arange(len(x)) % 3]
    p = local.predict(x, q, y, ids, w, True)
    rotation, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    perm = [2, 3, 0, 1]
    changed = local.predict(x @ rotation + 3., q @ rotation + 3., y[:, perm],
                            ids[:, ::-1], w[:, ::-1] * 10., True)
    single = local.predict(x, q[:1], y, ids[:1], w[:1], True)
    for name, out in p.items():
        assert out.min() >= 0
        np.testing.assert_allclose(out.sum(1), 1.)
        np.testing.assert_array_equal(out[:, 3], 0.)
        np.testing.assert_allclose(changed[name], out[:, perm], atol=1e-10)
        np.testing.assert_allclose(single[name], out[:1], atol=1e-10)


def test_duplicate_inputs_recover_weighted_answers():
    x = np.ones((3, 2))
    y = np.array([[2.], [4.], [8.]])
    ids = np.tile(np.arange(3), (3, 1))
    w = np.array([[.8, .1, .1], [1., 1e-290, 0.], [0., 0., 1.]])
    for out in local.predict(x, x, y, ids, w, False).values():
        np.testing.assert_allclose(out, w @ y, atol=1e-10)


def test_bounded_extrapolation_outside_one_sided_neighborhood():
    z = np.array([[[1.], [1.01]]])
    v = local._coefficients(z @ z.swapaxes(1, 2), np.zeros((1, 2)), np.full((1, 2), .5), 1e-7)
    np.testing.assert_allclose(v.sum(1), 1.)
    assert v.min() < 0
    assert np.abs(v).sum() <= 2. + 1e-12


@pytest.mark.parametrize("weights", [[0., 0.], [1., -.1], [np.nan, .5]])
def test_invalid_retrieval_rejected(weights):
    with pytest.raises(ValueError, match="weight"):
        local.predict(np.ones((2, 3)), np.ones((1, 3)), np.ones(2), [[0, 1]], [weights], False)
