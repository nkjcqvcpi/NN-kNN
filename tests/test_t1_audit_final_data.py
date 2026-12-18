"""Full training data and reference units, without network access or model fitting."""
import dataclasses
import functools
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.t1 import audit_final_data as final, data as streams  # noqa: E402
from tools import t1_insert_clean as itc, t1_sota_gap as api, t1_sota_stage2 as stage  # noqa: E402

CLS = "classification__tabarena_363681"
REG = "regression__tabarena_363631"


@pytest.fixture
def synthetic(monkeypatch):
    """Use actual task configs and splitter, keeping fake rows out of the shared cache."""
    def raw(name, task_type, seed):
        rows = np.arange(6000)
        x = np.column_stack((rows, rows % 13)).astype(float)
        y = rows % 3 if task_type == "classification" else (rows / 10.0) ** 2
        outer = {}
        if name.startswith("tabarena_"):
            # 4400 outer training rows yield 3300 training and 1100 validation.
            outer = dict(outer_train_indices=rows[:4400].tolist(), outer_test_indices=rows[4400:].tolist())
        return x, y, outer

    monkeypatch.setattr(streams, "_load_raw", raw)
    monkeypatch.setattr(itc, "load_data", functools.cache(itc.load_data.__wrapped__))


def test_all_task_configs_and_holdout_order(synthetic):
    # This seed has no predeclared real-data size.
    assert len(api.stems()) == 29
    for task in api.stems():
        reference = api.load_data(task, 91)
        full = final.load(task, 91)
        assert isinstance(full, streams.T1Data)
        rows, old = full.meta["split_indices"], reference.meta["split_indices"]
        assert all(rows[p] == old[p] for p in ("validation", "test", "maintenance"))
        assert set(old["train"]) <= set(rows["train"])
        assert sorted(sum(rows.values(), [])) == list(range(6000))
        if stage.cap_of(task) is None:
            assert full is reference
        else:
            assert len(full.y_train) == 3300 and len(reference.y_train) == 3000
            assert itc.task_config(task)["splits"]["max_train"] == 3000
        if full.task_type == "classification":
            assert final.scale(full, reference) == 1
            torch.testing.assert_close(full.y_test, reference.y_test)


def test_refit_and_error_conversion(synthetic):
    full, reference = final.load(REG, 91), api.load_data(REG, 91)
    idx = np.asarray(full.meta["split_indices"]["train"])
    raw_y = (idx / 10.0) ** 2
    assert full.y_scale == pytest.approx((raw_y.mean(), raw_y.std() + 1e-8))
    assert full.X_train[:, 0].numpy() == pytest.approx((idx - idx.mean()) / idx.std(), abs=1e-6)
    # Predict the full training mean. On the reference scale the prediction
    # needs an offset, while the residual and its RMSE need only a multiplier.
    pred_ref = (full.y_scale[0] - reference.y_scale[0]) / reference.y_scale[1]
    error_ref = (reference.y_test - pred_ref).square().mean().sqrt()
    error_full = full.y_test.square().mean().sqrt()
    assert float(error_full) * final.scale(full, reference) == pytest.approx(float(error_ref), rel=1e-6)
    with pytest.raises(ValueError, match="seed"):
        final.scale(full, api.load_data(REG, 92))
    with pytest.raises(ValueError, match="positive"):
        final.scale(full, dataclasses.replace(reference, y_scale=(0.0, 0.0)))


@pytest.mark.parametrize("part", ["validation", "test"])
def test_reordered_holdouts_rejected(synthetic, part):
    reference = api.load_data(CLS, 91)
    reference.meta["split_indices"][part].reverse()
    with pytest.raises(ValueError, match=part):
        final.load(CLS, 91)


def test_expected_evaluation_sizes_checked(synthetic):
    with pytest.raises(ValueError, match="declared 6342"):
        final.load(CLS, 50)


@pytest.mark.parametrize("task", ["classification__iris", "regression__diabets"])
def test_builtin_uncapped_data_unchanged(task):
    reference = api.load_data(task, 50)
    assert final.load(task, 50) is reference
    assert final.scale(reference, reference) == 1.0
