"""Small synthetic tests of fold preprocessing and reconstruction of OOF votes."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import t1_ac_folds as folds, t1_ac_oof as oof


def _raw(monkeypatch, kind="regression"):
    # Raw-file indices, full training IDs and fold-local IDs are all different.
    order = np.random.default_rng(4).permutation(27)
    tr, va = order[:18], order[18:24]
    ids = np.arange(18)
    fold = (ids + 1) % 3
    x = np.zeros((27, 2))
    x[order, 0] = np.arange(27)
    x[order, 1] = 3.
    y = np.zeros(27)
    if kind == "regression":
        y[order] = (np.arange(27) - 4.)**2
        y[tr[fold == 0]] += 250.
        scale = (float(y[tr].mean()), float(y[tr].std() + 1e-8))
        target = torch.tensor((y[tr] - scale[0]) / scale[1], dtype=torch.float32)
    else:
        y = y.astype(np.int64)
        y[order] = np.arange(27) // 3 % 3
        target = torch.from_numpy(y[tr])
        scale = None
    split = dict(train=tr.tolist(), validation=va.tolist(), test=order[24:].tolist(), maintenance=[])
    data = SimpleNamespace(name="toy", task_type=kind, num_classes=3 if scale is None else None,
                           meta=dict(split_indices=split), y_train=target, y_scale=scale)
    monkeypatch.setattr(folds.data_module, "_load_raw", lambda *args: (x, y, {}))
    monkeypatch.setattr(folds.gap, "row_sets", lambda *args: {"A": np.array([4, 0, 2])})
    return data, x, y, fold, tr, va


def test_prepare_complement_only_scale_imputation_and_vocabulary(monkeypatch):
    data, x, y, fold, tr, va = _raw(monkeypatch)
    keep, held = np.flatnonzero(fold != 0), np.flatnonzero(fold == 0)
    a, b, q = tr[keep], va[[4, 0, 2]], tr[held]
    frame = pd.DataFrame({"value": x[:, 0], "color": pd.Series(["other"]*len(x), dtype=object)})
    frame.loc[a, "color"] = np.where(keep % 2 == 0, "blue", "red")
    frame.loc[a[0], "value"] = np.nan
    frame.loc[q, "value"] = 1e5
    frame.loc[b, "value"] = -1e4
    monkeypatch.setattr(folds.data_module, "_load_raw", lambda *args: (frame, y, {}))

    fit, queries, scale = folds.prepare(data, 50, keep, held)
    mu, sd = y[a].mean(), y[a].std() + 1e-8
    assert scale == pytest.approx((mu, sd))
    assert scale != pytest.approx(data.y_scale)
    np.testing.assert_allclose(fit["y_train"], (y[a]-mu)/sd, rtol=1e-6)
    np.testing.assert_allclose(fit["y_val"], (y[b]-mu)/sd, rtol=1e-6)
    # Neither the one-hot vocabulary nor imputation and scaling use held rows.
    col = frame.value.fillna(frame.value.iloc[a].mean()).to_numpy()
    standardized = (col - col[a].mean()) / col[a].std()
    assert fit["X_train"].shape == (12, 3)
    for values, raw_ids in ((fit["X_train"], a), (fit["X_val"], b), (queries, q)):
        np.testing.assert_allclose(values[:, 0], standardized[raw_ids], rtol=1e-6, atol=1e-6)
    assert not queries[:, 1:].any()
    assert not fit["X_val"][:, 1:].any()
    y[q] *= -500.
    repeat, same_queries, same_scale = folds.prepare(data, 50, keep, held)
    torch.testing.assert_close(queries, same_queries)
    assert same_scale == scale
    frame.loc[q, "value"] = -123.
    changed, changed_queries, _ = folds.prepare(data, 50, keep, held)
    assert not torch.equal(changed_queries, queries)
    for key in ("X_train", "y_train", "X_val", "y_val"):
        torch.testing.assert_close(repeat[key], fit[key])
        torch.testing.assert_close(changed[key], fit[key])


def test_prepare_class_coverage_and_disjoint_validation(monkeypatch):
    data, _, y, fold, tr, va = _raw(monkeypatch, "classification")
    keep, held = np.flatnonzero(fold != 1), np.flatnonzero(fold == 1)
    fit, _, scale = folds.prepare(data, 51, keep, held)
    assert scale is None and fit["y_train"].dtype == torch.long
    np.testing.assert_array_equal(fit["y_train"], y[tr[keep]])
    np.testing.assert_array_equal(fit["y_val"], y[va[[4, 0, 2]]])
    with pytest.raises(ValueError, match="overlap"):
        folds.prepare(data, 51, np.append(keep, held[0]), held)
    split = data.meta["split_indices"]
    split["validation"][4] = int(tr[held[0]])
    with pytest.raises(ValueError, match="overlap"):
        folds.prepare(data, 51, keep, held)
    split["validation"][4] = int(va[4])
    y[tr[keep]] = 0
    with pytest.raises(ValueError, match="lacks a class"):
        folds.prepare(data, 51, keep, held)


class _FixedVote(torch.nn.Module):
    """Deterministic, positive, distinct weights with mass outside top 10."""

    def __init__(self, fit):
        super().__init__()
        self.spec = dict(task=fit["task"], fast_distance=False)
        y = fit["y_train"]
        labels = torch.nn.functional.one_hot(y, fit["classes"]) if fit["classes"] else y[:, None]
        self.base = SimpleNamespace(case_count=lambda: len(y), feature_dim=fit["X_train"].shape[1], labels=labels)

    def retrieve(self, x):
        assert not self.training and not torch.is_grad_enabled()
        weights = torch.arange(1, self.base.case_count()+1, dtype=torch.float32)
        # Distinct preferences on the two sides of the fold training mean
        # make a chunk or row reordering observable in each fold.
        vote = torch.where(x[:, :1] < 0., weights.flip(0), weights)
        return {"weights": vote / weights.sum()}


def _stale_context(data):
    y = data.y_train.numpy()
    labels = np.eye(data.num_classes)[y] if data.num_classes else y[:, None]
    # Reusing either original prediction field must make these tests fail.
    old = np.full(labels.shape, -999., dtype=np.float64)
    train = dict(p0_all=old.copy(), p0=old.copy(), target=y, query_z=np.arange(len(y))[:, None])
    return dict(task_type=data.task_type, train=train, case_targets=labels)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_fold_retrieval_and_both_votes_in_full_training_units(monkeypatch, tmp_path, kind):
    data, _, y, fold, tr, _ = _raw(monkeypatch, kind)
    ctx = _stale_context(data)
    task, study, seed = kind + "__toy", "toyfold", 50
    monkeypatch.setattr(folds, "config", lambda t, s, j: dict(params={}, task=t, seed=s, fold=j))
    monkeypatch.setattr(folds.audit_final_data, "load", lambda *args: data)
    monkeypatch.setattr(folds.sg, "folds", lambda *args: fold)
    monkeypatch.setattr(folds.acf, "eval_rows", lambda *args, **kwargs: 2)
    monkeypatch.setattr(folds.ac, "fit", lambda params, fit, seed, **kw: (
        _FixedVote(fit), dict(best_epoch=1, epochs_run=1, history=[])))
    parts = {}
    for j in (2, 0, 1):
        run_id = folds.run_fold(study, task, seed, j, root=tmp_path)
        unit = folds.tracking.load_unit(run_id, config=folds.config(task, seed, j), root=tmp_path)
        parts[j] = oof.rf.itc.numpy_state(unit.load_state("part"))
    got = oof.crossfit_part(ctx, fold, parts)
    np.testing.assert_array_equal(got["query_z"], ctx["train"]["query_z"])
    assert np.all(ctx["train"]["p0_all"] == -999.) and np.all(ctx["train"]["p0"] == -999.)
    assert np.all(fold[got["indices"]] != fold[:, None])
    # Compute reference estimates independently in raw target units, then
    # transform both votes once to the full training reference system.
    labels = np.eye(3)[y[tr]] if kind == "classification" else y[tr, None]
    for row, j in enumerate(fold):
        keep = np.flatnonzero(fold != j)
        weights = np.arange(1, len(keep)+1, dtype=np.float64)
        if row < keep.mean():
            weights = weights[::-1]
        rank = np.argsort(-weights)[:folds.K]
        top, heavy = keep[rank], weights[rank]
        np.testing.assert_array_equal(got["indices"][row], top)
        np.testing.assert_allclose(got["weights"][row], heavy/heavy.sum(), rtol=1e-6)
        assert got["mass"][row] == pytest.approx(heavy.sum()/weights.sum())
        for key, subset, w in (("p0_all", keep, weights), ("p0", top, heavy)):
            expected = np.average(labels[subset], axis=0, weights=w)
            if kind == "regression":
                mu, sd = data.y_scale
                expected = (expected - mu) / sd
            np.testing.assert_allclose(got[key][row], expected, atol=2e-6, rtol=1e-6)
    assert not np.allclose(got["p0_all"], got["p0"])

    # Conditional on the fixed split and reference scale, changing an entire
    # held fold's labels cannot change its own predicted values or neighbors.
    held = fold == 0
    ctx["train"]["target"][held] = 0
    ctx["case_targets"][held] = 0
    changed = oof.crossfit_part(ctx, fold, parts)
    for field in ("indices", "weights", "mass", "p0", "p0_all"):
        np.testing.assert_array_equal(changed[field][held], got[field][held])


@pytest.mark.parametrize("bad", ["missing", "nan", "negative", "too_large", "width",
                                 "permuted_queries", "wrong_complement", "zero_weights",
                                 "broadcast_prediction", "broadcast_weights", "broadcast_total",
                                 "negative_weight", "infinite_total", "zero_total", "too_much_mass"])
def test_crossfit_rejects_invalid_parts(monkeypatch, bad):
    data, _, _, fold, _, _ = _raw(monkeypatch)
    ctx = _stale_context(data)
    parts = {}
    for j in range(3):
        rows, keep = np.flatnonzero(fold == j), np.flatnonzero(fold != j)
        shape = (len(rows), folds.K)
        parts[j] = dict(rows=rows, subset=keep, indices=np.tile(np.arange(folds.K), (len(rows), 1)),
                        w_raw=np.full(shape, 1./len(keep)), total=np.ones(len(rows)), p0_all=np.zeros((len(rows), 1)))
    f = parts[0]
    if bad == "missing":
        del parts[0]
    elif bad == "nan":
        f["p0_all"][0, 0] = np.nan
    elif bad in ("negative", "too_large"):
        f["indices"][0, 0] = -1 if bad == "negative" else len(f["subset"])
    elif bad == "width":
        f["indices"] = f["indices"][:, :-1]
    elif bad == "permuted_queries":
        f["rows"] = f["rows"][::-1]
    elif bad == "wrong_complement":
        f["subset"][0] = f["rows"][0]
    elif bad == "zero_weights":
        f["w_raw"][1] = 0.
    elif bad == "broadcast_prediction":
        f["p0_all"] = f["p0_all"][:1]
    elif bad == "broadcast_weights":
        f["w_raw"] = f["w_raw"][:1]
    elif bad == "broadcast_total":
        f["total"] = f["total"][:1]
    elif bad == "negative_weight":
        f["w_raw"][0, 3] = -.01
    elif bad == "infinite_total":
        f["total"][0] = np.inf
    elif bad == "zero_total":
        f["total"][0] = 0.
    elif bad == "too_much_mass":
        f["w_raw"][1, 2] = .8
    with pytest.raises((ValueError, AssertionError)):
        oof.crossfit_part(ctx, fold, parts)


@pytest.mark.parametrize("representation,expected", [("raw", oof.SOURCE), ("mlp", oof.RAW_STUDY)])
def test_raw_source_follows_the_selected_arm(monkeypatch, representation, expected):
    monkeypatch.setattr(oof.release, "_entry", lambda *args: {"arm": "joint"})
    monkeypatch.setattr(oof.final, "plan", lambda *args: {
        "anchor": {"representation": "mlp" if representation == "raw" else "raw"},
        "joint": {"representation": representation}})
    assert oof.raw_source("classification__toy", 52) == expected
