"""Intervention integrity, diagnostic controls and pair-network replay."""

import numpy as np
import pytest
import torch

from model.nn_cdh import NNCDHAdapter
from model.t1 import ac_cdh_pair_probe as pair, ac_neural_cdh as cdh
from tools import t1_ac_cdh_probe as probe, t1_ac_case_summary as summary


def test_pair_features_recover_query():
    cases = torch.tensor([[-1., 2.], [3., 4.]])
    q = torch.tensor([[8., 10.], [8., 10.]])
    old = NNCDHAdapter.build_pair_features(cases, q)
    torch.testing.assert_close(old[:, :2] + old[:, 2:], q)


def test_mismatch_preserves_query_and_nothing_else():
    def rows(n):
        z = np.arange(n)[:, None]
        return dict(query_z=z, target=object(), indices=z, weights=z+1, mass=z+2, p0=z+3, p0_all=z+4)
    v, t = rows(10), rows(16)
    variants = list(probe.interventions(v, t, 50))
    assert len(variants) == 6
    for key, donor, idx in variants:
        result = probe.replace(t, donor, idx)
        assert result["query_z"] is t["query_z"]
        assert "target" not in result
        for name in ("indices", "weights", "mass", "p0", "p0_all"):
            np.testing.assert_array_equal(result[name], donor[name][idx])
        if key == "wrong":
            assert donor is t and not (idx == np.arange(16)).any()
            np.testing.assert_array_equal(np.sort(idx), np.arange(16))
        else:
            assert donor is v and len(np.unique(idx)) == 1


@pytest.mark.parametrize("cls", [True, False])
def test_only_query_varies_without_retrieval(cls):
    q = np.random.default_rng(3).normal(size=(10, 4)).astype("float32")
    kind, classes = ("classification", 3) if cls else ("regression", 1)
    ctx, (only,) = probe.origin(kind, 4, classes, [dict(query_z=q, target=object())])
    for name, (features, vote) in cdh.features(ctx, only).items():
        np.testing.assert_array_equal(features[:, :4], q)
        assert torch.all(vote == vote[0])
        if name == "interaction":
            assert torch.all(features[:, 4:] == features[0, 4:])


@pytest.mark.parametrize("cls", [True, False])
def test_random_pairing_excludes_fold_and_replays(monkeypatch, cls):
    monkeypatch.setitem(pair.SETTINGS, "epochs", 3)
    rng = np.random.default_rng(7)
    z = rng.normal(size=(36, 3))
    y = np.arange(len(z)) % 3 if cls else z[:, 1]
    ctx = dict(task_type="classification" if cls else "regression", case_z=z,
               case_targets=np.eye(3)[y] if cls else y[:, None])
    fold = np.arange(36) % 3
    t, v = pair.random_references(fold, [dict(query_z=z), dict(query_z=z[:5])], 50)
    assert np.all(fold[t["indices"]] != fold[:, None])
    assert all(len(np.unique(ix)) == 10 for ix in t["indices"])
    net, log = pair.fit(ctx, t, v, y, y[:5], 50)
    assert 0 < log["best_epoch"] <= 3
    restored = pair.network(cls, 3, 3 if cls else 1, 51)
    restored.load_state_dict(net.state_dict())
    pred = pair.predict(restored, ctx, v)
    np.testing.assert_array_equal(pred, pair.predict(net, ctx, v))
    if cls:
        np.testing.assert_allclose(pred.sum(1), 1., atol=1.e-6)


def test_reference_scale_applies_to_errors_only():
    y = np.array([-1., 1.])
    assert summary.metrics(np.zeros((2, 1)), y, False, 2.) == dict(rmse=2., mae=2., r2=0.)
    assert summary.metrics(np.eye(2), np.array([0, 0]), True, 1.) == dict(accuracy=50.)
