"""Check case-only adaptation, matched controls and the two retrieval orders."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model.t1 import ac_case_only as case
from tools import t1_ac_case_only as runner, t1_ac_neighborhood as cache


def test_empty_anchor_set_is_rejected():
    d = np.zeros((1, 10, 1))
    w = np.zeros((1, 10))
    w[0, -1] = 1.
    with pytest.raises(ValueError, match="anchor"):
        case.analogies(d, d, w, False)


def test_transfer_direction_and_anchor_exclusion(monkeypatch):
    # Only the first case is an anchor. Among the two admissible directed
    # pairs, 3 -> 2 is parallel to 1 -> 0, while 2 -> 3 points away.
    monkeypatch.setitem(case.SETTINGS, "anchors", 1)
    d = np.array([[[1.], [3.], [2.]]])
    y = np.array([[[10.], [20.], [24.]]])
    w = np.array([[.5, .3, .2]])
    prior = np.exp(-1. / case.SETTINGS["bandwidth"])
    expected = 10 + 4 * .06 / (.06 * (1 + np.exp(-4 / case.SETTINGS["bandwidth"])) + prior)
    assert case.analogies(d, y, w, False).item() == pytest.approx(expected)
    # For the same problem the anchor must retain its actual answer.
    d[:, 0] = 0.
    assert case.analogies(d, y, w, False).item() == 10.
    # No distinct pair exists when only the anchor and one other case remain.
    assert case.analogies(d[:, :2], y[:, :2], w[:, :2], False).item() == 10.


def test_analogy_cutoffs_and_coincident_cases():
    n, m = case.SETTINGS["cases"], case.SETTINGS["anchors"]
    d = np.zeros((1, n + 1, 2))
    y = np.arange(n + 1, dtype=float)[None, :, None]
    w = np.arange(n + 1, 0, -1, dtype=float)[None]
    w /= w.sum()
    expected = np.average(y[0, :m, 0], weights=w[0, :m])
    assert case.analogies(d, y, w, False).item() == pytest.approx(expected)
    d = np.random.default_rng(137).normal(size=d.shape)
    original = case.analogies(d, y, w, False)
    d[:, n] = 1.e4
    y[:, n] = -1.e6
    np.testing.assert_allclose(case.analogies(d, y, w, False), original, atol=1e-12)


@pytest.mark.parametrize("cls", [False, True])
def test_predictions_use_only_retrieved_solutions_and_relative_coordinates(cls):
    rng = np.random.default_rng(113)
    train, q = rng.normal(size=(30, 4)), rng.normal(size=(4, 4))
    ids = np.array([rng.permutation(20) for _ in q])
    w = np.sort(rng.random(ids.shape), axis=1)[:, ::-1].copy()
    w[:, -1] = 0.
    w /= w.sum(1, keepdims=True)
    y = np.eye(4)[np.arange(len(train)) % 3] if cls else rng.normal(size=(len(train), 1))
    predictions = case.candidates(train, q, y, ids, w, cls)
    # The unretrieved tail can change its geometry and answers arbitrarily.
    train[20:] *= 80.
    y[20:] = [0., 0., 0., 1.] if cls else 1.e4
    rot, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    perm = [2, 0, 3, 1]
    transformed = case.candidates(train @ rot - 3, q @ rot - 3, y[:, perm] if cls else 7 - 2 * y, ids, w, cls)
    for name, values in predictions.items():
        assert np.isfinite(values).all()
        if cls:
            assert (values >= 0).all()
            np.testing.assert_allclose(values.sum(1), 1.)
            np.testing.assert_array_equal(values[:, 3], 0.)
        expected = values[:, perm] if cls else 7 - 2 * values
        np.testing.assert_allclose(transformed[name], expected, atol=1e-10)


def test_no_class_mass_from_unseen_or_zero_activation_cases():
    x = np.arange(9, dtype=float)[:, None]
    y = np.eye(3)[[0, 0, 0, 1, 1, 1, 2, 2, 2]]
    ids = np.array([[0, 1, 2, 6], [3, 4, 5, 0]])
    w = np.array([[.4, .3, .3, 0.], [.5, .4, .1, 0.]])
    pred = case.candidates(x, np.array([[2.], [5.]]), y, ids, w, True)
    for value in pred.values():
        np.testing.assert_allclose(value, np.eye(3)[:2], atol=1e-12)
    # Identical branches leave only the shrinkage term in the weight fit.
    weights = case.fit(pred, np.array([1, 2]), True)
    assert weights["vote"] == pytest.approx(case.SETTINGS["vote_prior"])
    assert sum(weights.values()) == pytest.approx(1.)


@pytest.mark.parametrize("n,k", [(6, 3), (7, 3), (131, 64), (4, 4)])
def test_shortlist_matches_stable_sort_even_across_cutoff(n, k):
    d = np.random.default_rng(71).normal(size=(4, n))
    d[0] = 0.
    d[1] = np.arange(n) % 3
    d[2, ::2] = -4.
    np.testing.assert_array_equal(cache.shortlist(d, k), np.argsort(d, axis=1, kind="stable")[:, :k])
    with pytest.raises(ValueError):
        cache.shortlist(d, n + 1)
    d[0, 0] = np.nan
    with pytest.raises(ValueError):
        cache.shortlist(d, k)


def test_extract_uses_scores_for_order_and_activations_for_mass(monkeypatch):
    monkeypatch.setattr(cache, "K", 3)
    monkeypatch.setattr(cache.acf, "eval_rows", lambda *a, **kw: 1)
    scores = torch.tensor([[1., 0., 3., 1., 2., 1., -2.], [-900., -902., 0., -903., -901., -904., -905.]])
    activation = torch.softmax(scores, dim=1)

    def retrieve(x):
        assert len(x) == 1
        row = x[:, 0].long()
        return dict(scores=scores[row], weights=activation[row])

    model = SimpleNamespace(base=SimpleNamespace(feature_dim=1), spec={}, retrieve=retrieve)
    # No test or training labels are available to this ranking call.
    data = SimpleNamespace(X_train=torch.arange(7)[:, None], X_test=torch.arange(2)[:, None])
    z = dict(train=np.arange(7.)[:, None], test=np.array([[1.], [4.5]]))
    out = cache.extract(model, data, z, "test")
    ids = np.array([[2, 4, 0], [2, 0, 4]])
    np.testing.assert_array_equal(out["ids"], ids)
    np.testing.assert_array_equal(out["eu"], [[1, 0, 2], [4, 5, 3]])
    np.testing.assert_allclose(out["distance"], [[0., 1., 1.], [.5, .5, 1.5]])
    kept = np.take_along_axis(activation.numpy(), ids, 1).astype(float)
    np.testing.assert_allclose(out["mass"], kept.sum(1))
    np.testing.assert_allclose(out["weights"], kept / kept.sum(1, keepdims=True))


def test_matched_retrieval_controls_reuse_identical_branch_coefficients():
    groups = {name: dict(vote=np.array([[1.]]), analogy=np.array([[2. + i]]))
              for i, name in enumerate(("ac", "flat", "eu", "dist"))}
    groups["full"] = dict(base=np.array([[30.]]), **groups["ac"])
    weights = {name: dict(vote=1., analogy=0.) for name in groups}
    weights["ac"] = dict(vote=.25, analogy=.75)
    weights["full"] = dict(base=1., vote=0., analogy=0.)
    predictions = runner.output(groups, weights)
    assert predictions["full"].item() == 30.
    assert predictions["ac"].item() == 1.75
    for name in ("flat", "eu", "dist"):
        assert predictions[name].item() == 1.
        assert predictions[name + "_matched"].item() == .25 + .75 * groups[name]["analogy"].item()
