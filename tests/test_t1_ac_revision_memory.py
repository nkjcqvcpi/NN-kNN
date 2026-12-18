"""Controls for transferring verified changes from out-of-fold retrievals."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.t1 import ac_revision_memory as memory, records
from tools.t1_sota_gap import numpy_state


def _example(kind):
    rng = np.random.default_rng(71)
    x = rng.normal(size=(45, 5))
    y = np.eye(3)[np.arange(len(x)) % 3] if kind == "classification" else x[:, :1]
    fold = np.arange(len(x)) // 15

    def part(q, train=False):
        ids = np.stack([rng.choice(np.flatnonzero(fold != fold[i]) if train else len(x),
                                   size=12, replace=False) for i in range(len(q))])
        w = rng.uniform(.05, 1., size=ids.shape)
        w /= w.sum(1, keepdims=True)
        mass = w[:, :10].sum(1)
        top = w[:, :10] / mass[:, None]
        return dict(query_z=q, indices=ids[:, :10], weights=top, mass=mass,
                    p0=np.einsum("nk,nkc->nc", top, y[ids[:, :10]]),
                    p0_all=np.einsum("nk,nkc->nc", w, y[ids]))

    target = y.argmax(1) if kind == "classification" else y[:, 0]
    train = dict(part(x, True), target=target)
    ctx = dict(task_type=kind, case_z=x, case_targets=y, train=train)
    return ctx, part(rng.normal(size=(11, x.shape[1])))


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_actual_differences_no_holdout_targets_and_replay(kind):
    ctx, query = _example(kind)
    state = memory.fit(ctx, object(), 50)
    train = ctx["train"]
    np.testing.assert_array_equal(state["delta"], ctx["case_targets"] - train["p0_all"])
    result = memory.predict(state, ctx, dict(query, target=object()))
    replay = memory.predict(numpy_state(records.storable(state)), ctx, query)
    assert tuple(result) == memory.ARMS
    for name, pred in result.items():
        np.testing.assert_array_equal(pred, replay[name])
        assert pred.shape == query["p0_all"].shape and np.isfinite(pred).all()
        if kind == "classification":
            np.testing.assert_allclose(pred.sum(1), 1.)
            assert np.all(pred >= 0)
    # A duplicate episode has the original vote and known correction.
    duplicate = {key: val[:3] for key, val in train.items() if key != "target"}
    near = memory.predict(state, ctx, duplicate)["revision_near"]
    np.testing.assert_allclose(near, ctx["case_targets"][:3], atol=1.e-9)
    # Removing just the historical edits must disable every branch.
    zero = dict(state, delta=np.zeros_like(state["delta"]))
    for pred in memory.predict(zero, ctx, query).values():
        np.testing.assert_allclose(pred, query["p0_all"], atol=1.e-12)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_shift_features_and_permute_or_shift_solutions(kind):
    ctx, q = _example(kind)
    before = memory.predict(memory.fit(ctx, None, 1), ctx, q)
    cls = kind == "classification"

    def transform(y):
        return y[:, [2, 0, 1]] if cls else y + 2.5

    def shift(part):
        return dict(part, query_z=part["query_z"] + 10., p0=transform(part["p0"]),
                    p0_all=transform(part["p0_all"]))

    labels = transform(ctx["case_targets"])
    train = dict(shift(ctx["train"]), target=labels.argmax(1) if cls else labels[:, 0])
    moved = dict(ctx, case_z=ctx["case_z"] + 10., case_targets=labels, train=train)
    after = memory.predict(memory.fit(moved, None, 1), moved, shift(q))
    for name in before:
        np.testing.assert_allclose(after[name], transform(before[name]), atol=1.e-9)


@pytest.mark.parametrize("k,d", [(12, 3), (4, 11)])
def test_local_weights_reproduce_weighted_affine_ridge(k, d):
    rng = np.random.default_rng(11)
    # A small displacement of the neighborhood mean keeps the L1 bound inactive.
    diff = rng.normal(size=(2, k, d))
    w = rng.uniform(.1, 1., size=(2, k))
    w /= w.sum(1, keepdims=True)
    diff -= np.einsum("nk,nkd->nd", w, diff)[:, None, :] - .001
    coef = memory._local_weights(diff, w)
    np.testing.assert_allclose(coef.sum(1), 1.)
    for dx, weights, actual in zip(diff, w, coef):
        design = np.column_stack((np.ones(k), dx))
        reg = np.diag([0.] + [memory.SETTINGS["ridge"]]*d)
        rhs = design.T * weights
        expected = np.linalg.solve(rhs @ design + reg, rhs)[0]
        np.testing.assert_allclose(actual, expected, atol=1.e-10)


def test_outside_support_and_corrupt_memory():
    edits = memory._transfer(np.full((2, 3), 5.), np.zeros((10, 3)), np.ones((10, 1)))
    for edit in edits:
        np.testing.assert_array_equal(edit, np.zeros((2, 1)))
    ctx, _ = _example("classification")
    ctx["train"]["indices"][0, 0] = 0
    with pytest.raises(ValueError, match="out-of-fold"):
        memory.fit(ctx, None, 1)
