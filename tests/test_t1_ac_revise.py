"""Synthetic feedback experiments. No real release, datasets or run root needed."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from model.t1 import ac_audit, ac_revise as rev
from model.t1.ac_audit_reuse import Reuse
from tools import t1_ac_revise as sim, t1_ac_revise_summary as summary


def test_stream_disjoint_replay_and_collision_guard():
    a, b = rev.partition(30, 50)
    assert len(a) == 10
    np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.arange(30))
    np.testing.assert_array_equal(a, rev.partition(30, 50)[0])
    assert not np.array_equal(a, rev.partition(30, 52)[0])
    with pytest.raises(ValueError):
        rev.partition(2, 50)
    data = SimpleNamespace(meta=dict(split_indices=dict(train=[0], test=[0, 1, 2])), X_test=[1, 2, 3])
    with pytest.raises(ValueError, match="Repeated"):
        sim.checked_partition(data, 50)


def test_request_budget_ties_and_seed():
    risk = np.array([.1, .3, .4, .4, .4])
    q = rev.request_sets(risk, 42)
    np.testing.assert_array_equal(q["active"], [2, 3])
    np.testing.assert_array_equal(q["random"], rev.request_sets(risk, 42)["random"])
    assert len(set(q["random"])) == len(q["active"])


def test_weighted_residual_and_zero_overlap():
    q = dict(indices=np.array([[0], [2]]), weights=np.ones((2, 1)))
    f = dict(indices=np.array([[0, 1]]), weights=np.array([[.75, .25]]), p=np.array([[.3]]))
    p = np.array([[2.], [4.]])
    result = rev.posterior(p, q, f, np.array([2.3]), 3, False)
    k = .75 / np.hypot(.75, .25)
    np.testing.assert_allclose(result, [[2. + 2 * k / (4 + k)], [4.]])


@pytest.mark.parametrize("classification", [True, False])
def test_pseudo_and_frozen_ignore_revealed_labels_and_partial_requests_are_isolated(monkeypatch, classification):
    monkeypatch.setattr(ac_audit, "EPOCHS", 1)
    x = torch.randn(50, 4, generator=torch.Generator().manual_seed(12))
    params = dict(representation="raw", glocal_fw_set_num=2, lr_feature=None, lr_bias=.01,
                  lr_weights=.01, tau=.7, lambda_case_bias=0.)
    if classification:
        y = torch.arange(len(x)) % 2
    else:
        params["lambda_expdist"] = 0.
        y = x[:, 0] * .4
    data = dict(task="classification" if classification else "regression", classes=2 if classification else None,
                X_train=x[:20], y_train=y[:20], X_val=x[20:24], y_val=y[20:24])
    model, _ = ac_audit.fit(params, data, 2)
    reuse = Reuse(model, "base", None)
    proposal = rev.propose(reuse, x[24:34], 50)
    initial = torch.as_tensor(proposal["guessed"]).clone()
    future = x[34:]
    a = rev.predict(reuse, proposal, initial, future)
    np.testing.assert_array_equal(a["verified"], a["pseudo"])
    np.testing.assert_allclose(a["delta"], a["frozen"], atol=1e-6)
    assert set(a) == set(rev.ARMS)
    for name in ("random", "active"):
        y2 = initial.clone()
        missing = np.setdiff1d(np.arange(len(y2)), proposal[name])
        y2[missing] = 1 - y2[missing] if classification else y2[missing] + 10
        b = rev.predict(reuse, proposal, y2, future)
        for fixed in ("pseudo", "frozen", name):
            np.testing.assert_array_equal(b[fixed], a[fixed])
        assert not np.allclose(b["verified"], a["verified"])
        assert not np.allclose(b["posterior"], a["posterior"])
        if classification:
            for p in b.values():
                np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    np.testing.assert_array_equal(reuse.predict(future), a["frozen"])
    assert reuse.retriever.case_count() == 20


def test_repair_and_harm_counts_and_duplicate_seed_rejection():
    y = np.array([1, 0, 1, 1])
    f = dict(random=np.array([0, 2]), active=np.array([1, 2]), p=np.eye(2)[y])
    pred = {a: np.eye(2)[[1, 1, 1, 1]] for a in rev.ARMS}
    pred["verified"] = np.eye(2)[[1, 0, 0, 1]]
    meta = dict(scale=1., n_prefix=4, budget=2, choice="base", replay_max=0.)
    rows = [sim.scores("classification__mock", s, pred, y, f, y, meta) for s in sim.SEEDS]
    assert rows[0]["verified_vs_frozen_helped"] == rows[0]["verified_vs_frozen_harmed"] == 1
    tasks, table = summary.aggregate(rows)
    assert tasks[0]["verified_wrong"] == 3
    assert all(r["wtl"] == "0/1/0" and r["p_holm"] == 1. for r in table)
    with pytest.raises(ValueError):
        summary.aggregate(rows + [rows[0]])
