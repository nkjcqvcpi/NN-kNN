"""Synthetic NN-CDH tests including recorded training, replay and reuse."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from model.common import tracking
from model.t1 import ac_neural_cdh as cdh, records, sota_gap as sg
from tools import t1_ac_neural_cdh as runner


def _toy(kind):
    rng = np.random.default_rng(8)
    x = rng.normal(size=(45, 4)).astype(np.float32)
    y = np.arange(45) % 3 if kind == "classification" else x[:, 0].copy()
    cases = np.eye(3)[y] if kind == "classification" else y[:, None]
    fold = sg.folds(y, kind, 50, 3)

    def part(query, target, training):
        ids = np.stack([rng.choice(np.flatnonzero(fold != fold[i]) if training else len(y),
                                   size=12, replace=False) for i in range(len(query))])
        w = rng.uniform(.1, 1., size=ids.shape)
        w = w/w.sum(1, keepdims=True)
        full = (w[..., None]*cases[ids]).sum(1)
        mass = w[:, :10].sum(1)
        neighbors = ids[:, :10]
        weights = w[:, :10]/mass[:, None]
        top = (weights[..., None]*cases[neighbors]).sum(1)
        return dict(query_z=query, target=target, indices=neighbors, p0=top, p0_all=full,
                    weights=weights, mass=mass)

    ctx = dict(task_type=kind, case_z=x, case_targets=cases, train=part(x, y, True))
    for name, n in (("val", 12), ("test", 14)):
        q = rng.normal(size=(n, 4)).astype(np.float32)
        target = np.arange(n) % 3 if kind == "classification" else q[:, 0]
        ctx[name] = part(q, target, False)
    return ctx, fold


@pytest.mark.parametrize("kind", ("classification", "regression"))
def test_shift_invariant_aggregate_without_query_labels(kind):
    ctx, _ = _toy(kind)
    part = dict(ctx["test"], target=object())
    features = cdh.features(ctx, part)
    mean = (part["weights"][..., None]*ctx["case_z"][part["indices"]]).sum(1)
    diff, vote = features["aggregate"]
    np.testing.assert_allclose(diff, part["query_z"]-mean, atol=1e-6)
    np.testing.assert_allclose(vote, part["p0"])
    np.testing.assert_allclose(features["interaction"][1], part["p0_all"])
    shifted = cdh.features(dict(ctx, case_z=ctx["case_z"]+4.),
                           dict(part, query_z=part["query_z"]+4.))
    for name in features:
        np.testing.assert_allclose(features[name][0], shifted[name][0], atol=1e-6)


def test_same_fold_or_corrupt_local_vote_rejected():
    ctx, fold = _toy("classification")
    ctx["train"]["indices"][0, 0] = np.flatnonzero(fold == fold[0])[1]
    with pytest.raises(ValueError, match="out-of-fold"):
        cdh.check_training(ctx, fold)
    ctx["test"]["p0"][:] = 0.
    with pytest.raises(AssertionError):
        cdh.features(ctx, ctx["test"])


def test_validation_shrinkage_and_identity_on_ties():
    y = np.array([1., 2.])
    preds = dict(base=np.zeros((2, 1)), aggregate=4*y[:, None], interaction=-y[:, None])
    chosen = cdh.select(preds, y, "regression")["winner"]
    assert chosen["arm"] == "aggregate" and chosen["alpha"] == .25
    np.testing.assert_array_equal(cdh.blend(preds, chosen), y[:, None])
    preds["base"] = y[:, None]
    preds["interaction"] = y[:, None]
    assert cdh.select(preds, y, "regression")["winner"]["arm"] == "base"


@pytest.mark.parametrize("kind", ("classification", "regression"))
def test_recorded_train_replay_no_test_target_and_no_repeat(tmp_path, monkeypatch, kind):
    monkeypatch.setitem(cdh.SETTINGS, "epochs", 3)
    ctx, fold = _toy(kind)
    task, seed, study = "toy", 50, "neural"
    key = records.key(runner.SOURCE, task, "ctx", "s50")
    cfg = dict(protocol=dict(columns="common_standardized_input", k=10),
               neighbours="crossfit", folds=[0, 1, 2])
    with tracking.open_run(key, config=cfg, root=tmp_path) as run:
        run.load_resume()
        run.log_array("fold_ids", fold)
        run.save_state("context", records.storable(ctx))
        run.log_record("row", dict(n_train=45, scale=1., split_sha256="toy"))
        for name, part in (("validation", ctx["val"]), ("test", ctx["test"])):
            run.log_array(name + "_target", part["target"])
            run.log_array(name + "_prediction", part["p0_all"])
        run.log_final(dict(n_train=45))
    unit = runner.source(task, seed, tmp_path)
    monkeypatch.setattr(runner.release, "_entry", lambda *_: {})
    monkeypatch.setattr(runner.rf, "source_unit", lambda *_: unit)
    original_fit = cdh.fit

    def training(inputs, folds, val, seed):
        assert "test" not in inputs and "val" not in inputs
        return original_fit(inputs, folds, val, seed)

    monkeypatch.setattr(cdh, "fit", training)
    row = runner.run_seed(study, task, seed, tmp_path)
    monkeypatch.setattr(cdh, "fit", lambda *_: pytest.fail("trained twice"))
    assert runner.run_seed(study, task, seed, tmp_path) == row
    assert runner.read_seed(study, task, seed, tmp_path) == row
    details = runner.diagnostics(study, row, tmp_path)
    power = 1 if kind == "classification" else 2
    assert (details["harm"]-details["benefit"])/row["n_test"] == pytest.approx(
        row["neural"]**power-row["base"]**power)
    result = tracking.load_unit(records.key(study, task, "eval", "s50"), config=None, root=tmp_path)
    fitted = result.load_state("model")
    test, val = ctx.pop("test"), ctx.pop("val")
    _, outputs = runner.predicted(fitted, ctx, val, dict(test, target=object()))
    for name, pred in outputs["test"].items():
        np.testing.assert_array_equal(pred, result.array("test_" + name))
        if kind == "classification":
            np.testing.assert_allclose(pred.sum(1), 1., atol=1e-6)
            assert np.all(pred >= 0)
