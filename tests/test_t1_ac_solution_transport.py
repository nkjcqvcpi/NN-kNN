"""Synthetic OOF tests for transport of retrieved solutions."""

import numpy as np
import pytest
import torch

from model.t1 import ac_solution_transport as transport, records, sota_gap as sg
from tools import t1_ac_cdh_probe as probe


def _toy(kind):
    rng = np.random.default_rng(901)
    x = rng.normal(size=(45, 4))
    cls = kind == "classification"
    target = np.arange(45) % 3 if cls else x[:, 0]
    # The fourth class has no support, even in the full retrieval.
    labels = np.eye(4)[target] if cls else target[:, None]
    fold = sg.folds(target, kind, 50, 3)

    def part(query, y, training=False):
        ids = np.stack([rng.choice(np.flatnonzero(fold != fold[i]) if training else len(x),
                                   size=12, replace=False) for i in range(len(query))])
        w = np.sort(rng.uniform(.1, 1., size=ids.shape), axis=1)[:, ::-1]
        w = w / w.sum(1, keepdims=True)
        full = (w[..., None] * labels[ids]).sum(1)
        mass = w[:, :10].sum(1)
        top = w[:, :10] / mass[:, None]
        return dict(indices=ids[:, :10], weights=top, mass=mass, query_z=query, target=y,
                    p0=(top[..., None] * labels[ids[:, :10]]).sum(1), p0_all=full)

    ctx = dict(task_type=kind, case_z=x, case_targets=labels, train=part(x, target, True))
    q = rng.normal(size=(12, 4))
    return ctx, part(q, np.arange(len(q)) % 3 if cls else q[:, 0])


@pytest.mark.parametrize("kind", ["regression", "classification"])
def test_checkpoint_replay_and_no_global_rng_changes(kind, monkeypatch):
    monkeypatch.setitem(transport.SETTINGS, "epochs", 4)
    ctx, val = _toy(kind)
    before = torch.random.get_rng_state()
    state = transport.fit(ctx, val, 50)
    saved = records.storable(state)
    pred = transport.predict(saved, ctx, dict(val, target=object()))
    assert torch.equal(before, torch.random.get_rng_state())
    assert set(pred) == set(transport.HEADS)
    y = np.eye(4)[val["target"]] if kind == "classification" else val["target"][:, None]
    for name, anchor in zip(transport.HEADS, ("p0_all", "p0")):
        h = saved["heads"][name]
        loss = lambda scores: np.square(scores - y).sum(1).mean()
        assert h["history"][0] == pytest.approx(loss(val[anchor]))
        assert loss(pred[name]) == pytest.approx(h["history"][h["best_epoch"]])
        assert loss(pred[name]) <= min(h["history"]) + 1.e-9


@pytest.mark.parametrize("kind", ["regression", "classification"])
def test_equivariance_with_nonzero_learned_coefficients(kind, monkeypatch):
    monkeypatch.setitem(transport.SETTINGS, "epochs", 0)
    ctx, val = _toy(kind)
    state = transport.fit(ctx, val, 50)
    # Exercise the case-dependent path even if validation would pick identity.
    for h in state["heads"].values():
        h["weights"]["head.2.weight"].fill_(.15)
    ctx.pop("train")
    pred = transport.predict(state, ctx, val)
    shift = np.array([2., 4., -1., .5])

    def change(a):
        return a[:, [3, 0, 2, 1]] if kind == "classification" else a + 17.

    moved = dict(ctx, case_z=ctx["case_z"] + shift, case_targets=change(ctx["case_targets"]))
    queries = dict(val, query_z=val["query_z"] + shift, p0=change(val["p0"]),
                   p0_all=change(val["p0_all"]), weights=val["weights"][:, ::-1],
                   indices=val["indices"][:, ::-1], target=object())
    out = transport.predict(state, moved, queries)
    for name, anchor in zip(transport.HEADS, ("p0_all", "p0")):
        assert not np.allclose(pred[name], val[anchor])
        np.testing.assert_allclose(out[name], change(pred[name]), atol=2.e-6)
        if kind == "classification":
            assert (out[name] >= 0.).all()
            np.testing.assert_allclose(out[name].sum(1), 1.)
            np.testing.assert_array_equal(out[name][:, 0], 0.)


def test_signed_edit_formula_and_mismatched_retrieval(monkeypatch):
    monkeypatch.setitem(transport.SETTINGS, "epochs", 0)
    ctx, val = _toy("regression")
    state = transport.fit(ctx, val, 50)
    bias = [.5, -.7]
    for h in state["heads"].values():
        h["weights"]["head.2.bias"].copy_(torch.tensor(bias))
    rows = np.roll(np.arange(len(val["query_z"])), 1)
    wrong = probe.replace(val, val, rows)
    np.testing.assert_array_equal(wrong["query_z"], val["query_z"])
    out = transport.predict(state, ctx, wrong)
    rho = np.sqrt(val["weights"])
    rho /= rho.sum(1, keepdims=True)
    for name, key, b in zip(transport.HEADS, ("p0_all", "p0"), bias):
        a = val[key]
        diff = ctx["case_targets"][val["indices"]] - a[:, None]
        expected = a + transport.SETTINGS["bound"] * np.tanh(b) * (rho[..., None] * diff).sum(1)
        np.testing.assert_allclose(out[name], expected[rows], atol=2.e-7)


def test_constant_solutions_and_zero_weight_cases_cannot_generate_edits(monkeypatch):
    monkeypatch.setitem(transport.SETTINGS, "epochs", 5)
    monkeypatch.setitem(transport.SETTINGS, "patience", 2)
    ctx, val = _toy("regression")
    for part in (val, ctx["train"]):
        part["target"] = np.full(len(part["query_z"]), 2.)
        part["p0"][:] = part["p0_all"][:] = 2.
    ctx["case_targets"] = np.full_like(ctx["case_targets"], 2.)
    state = transport.fit(ctx, val, 50)
    for h in state["heads"].values():
        assert h["best_epoch"] == 0
        assert len(h["history"]) == 3
        h["weights"]["head.2.bias"].fill_(20.)
    val["weights"][:, -1] = 0.
    val["weights"] /= val["weights"].sum(1, keepdims=True)
    val["indices"][:, -1] = len(ctx["case_z"])
    ctx["case_z"] = np.vstack((ctx["case_z"], np.ones((1, 4))))
    ctx["case_targets"] = np.vstack((ctx["case_targets"], [[1000.]]))
    val["query_z"] *= 100.
    for pred in transport.predict(state, ctx, val).values():
        np.testing.assert_array_equal(pred, val["p0_all"])


def test_reject_in_fold_rows_leaked_splits_and_wrong_votes():
    ctx, val = _toy("classification")
    with pytest.raises(ValueError, match="withhold test"):
        transport.fit(dict(ctx, test=val), val, 50)
    ctx["train"]["indices"][0, 0] = 0
    with pytest.raises(ValueError, match="out-of-fold"):
        transport.fit(ctx, val, 50)
    with pytest.raises(ValueError, match="top vote"):
        transport._features(ctx, dict(val, p0=val["p0"] + .5))
