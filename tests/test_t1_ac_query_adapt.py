"""Synthetic query-level adaptation checks, including persisted replay."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.common import tracking
from model.t1 import records
from tools import t1_ac_query_adapt as qa


def context(kind):
    x = np.linspace(-1., 1., 24, dtype=np.float32)[:, None]
    cls = kind == "classification"

    def target(z):
        return np.digitize(z[:, 0], [-.3, .3]) if cls else 2*z - .1

    y = np.eye(3)[target(x)] if cls else target(x)

    def part(query, train=False):
        d = np.abs(query - x.T).astype(np.float64)
        if train:
            np.fill_diagonal(d, np.inf)
        ids = np.argsort(d, axis=1)[:, :4]
        p = np.exp(-d)
        p /= p.sum(axis=1, keepdims=True)
        w = np.take_along_axis(p, ids, axis=1)
        mass = w.sum(1)
        w /= mass[:, None]
        return dict(indices=ids, query_z=query, weights=w, mass=mass, p0_all=p @ y,
                    p0=(w[:, :, None]*y[ids]).sum(1), target=target(query))

    return dict(task_type=kind, case_z=x, case_targets=y, train=part(x, True),
                val=part(x[::3]+.02), test=part(x[1::3]+.01))


def test_identity_first_and_interpolation():
    val = dict(target=np.ones((4, 1)), p0_all=np.zeros((4, 1)))
    predictions = {v: val["p0_all"] for v in qa.VARIANTS}
    assert qa.decision(val, "regression", predictions)["winners"]["adapt"]["family"] == "base"
    predictions["residual"] = np.full((4, 1), 2.)
    winner = qa.decision(val, "regression", predictions)["winners"]["adapt"]
    assert (winner["family"], winner["alpha"], winner["err"]) == ("residual", .5, 0.)


def test_positive_self_pair_refused():
    ctx = context("classification")
    ctx["train"]["indices"][0, 0] = 0
    with pytest.raises(ValueError, match="leave-one-out"):
        qa.check_train(ctx)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_no_query_target_is_needed(kind):
    ctx = context(kind)
    qa.check_train(ctx)
    test = ctx.pop("test")
    test.pop("target")
    ctx.pop("val")
    for v in qa.VARIANTS:
        pred = qa.predict(ctx, test, v, qa.fit(ctx, v, 50))
        assert np.isfinite(pred).all() and pred.shape == test["p0_all"].shape
        if kind == "classification":
            assert (pred >= 0).all()
            np.testing.assert_allclose(pred.sum(axis=1), 1., atol=1e-7)
        elif v == "residual":
            err = ctx["case_targets"] - ctx["train"]["p0_all"]
            expected = test["p0_all"] + (test["weights"][..., None]*err[test["indices"]]).sum(1)
            np.testing.assert_allclose(pred, expected)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_roundtrip(tmp_path, monkeypatch, kind):
    ctx, seed, task = context(kind), 51, kind+"__toy"
    src = f"t1/mock/{task}/s{seed}"
    with tracking.open_run(src, config={}, root=tmp_path) as run:
        for name, prefix in (("val", "validation"), ("test", "test")):
            run.log_array(prefix+"_prediction", ctx[name]["p0_all"])
            run.log_array(prefix+"_target", ctx[name]["target"])
        digest = run.complete()
    entry = dict(task=task, seed=seed, source=src, result_digest=digest, arm="test")
    manifest = tmp_path / "selection.json"
    manifest.write_text(json.dumps([entry]), encoding="utf-8")
    monkeypatch.setattr(qa.release, "MANIFEST", manifest)
    key = qa.pair.key(qa.SOURCE, task, seed, "ctx")
    cfg = dict(role="ctx", protocol=qa.pair.PROTOCOL, entry=entry)
    scale = 1. if kind == "classification" else 2.
    with tracking.open_run(key, config=cfg, root=tmp_path) as run:
        run.save_state("context", records.storable(ctx))
        run.log_record("row", dict(split_sha256="toy", n_train=24, scale=scale))
        run.log_final({"n": 24})
    old = torch.get_num_threads()
    try:
        args = ("querytoy", task, seed, tmp_path)
        qa.run_seed(*args)
        monkeypatch.setattr(qa, "fit", lambda *a: pytest.fail("completed study was retrained"))
        qa.run_seed(*args)
        row = qa.read_seed(*args)
    finally:
        torch.set_num_threads(old)
    assert row["adapt"] == row[row["winner"]]
    assert row["split_sha256"] == "toy"
    test = ctx["test"]
    expected = qa.sg.score_rows(test["p0_all"], test["target"], kind)
    assert row["base"]["test_error"] == pytest.approx(scale*expected["err"])
    assert all(row[arm]["n"] == len(test["target"]) for arm in qa.ARMS)
