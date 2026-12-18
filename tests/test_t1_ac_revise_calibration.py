"""Forward-only tuning and region scoring on tiny artificial feedback streams."""
import numpy as np
import pytest

from model.t1 import ac_revise_calibration as cal
from tools import t1_ac_revise_calibration as study
from tools import t1_ac_revise_calibration_summary as report


def _part(ids):
    x = np.asarray(ids).reshape(-1, 1)
    return dict(indices=x, weights=np.ones_like(x, dtype=float), query_z=x.astype(float),
                target=np.full(len(ids), np.nan))


def test_forward_blocks_cannot_use_labels_from_same_or_future_blocks():
    memory = _part([0, 1, 2, 1, 2, 0, 0, 2])
    residual = np.arange(16.).reshape(8, 2)
    original, h, block = cal.forward(memory, residual, 3)
    np.testing.assert_array_equal(block, [0, 0, 1, 1, 2, 2, 3, 3])
    for j in (1, 2, 3):
        other = residual.copy()
        other[block >= j] *= -2.
        out, hit, _ = cal.forward(memory, other, 3)
        np.testing.assert_array_equal(hit, h)
        for k in cal.KERNELS:
            np.testing.assert_array_equal(out[k][block <= j], original[k][block <= j])
    assert "target" not in cal.take(memory, np.array([2]))


def test_duplicate_features_kernel_finite_and_support_defined_by_neighbours():
    memory, query = _part([0, 0, 0]), _part([0, 2])
    query["query_z"][:] = 0.
    out, hit = cal.updates(memory, query, np.ones((3, 2)), 3)
    np.testing.assert_array_equal(hit, [True, False])
    np.testing.assert_allclose(out["nearby"][:, 0], [.75, 0.])
    np.testing.assert_allclose(out["support"][:, 0], [3./7, 0.])
    np.testing.assert_allclose(out["ridge"][:, 1], [.75, .75])
    np.testing.assert_allclose(out["knn"][:, 1], [1., 1.])


@pytest.mark.parametrize("width", [1, 2])
def test_zero_residual_no_updates_or_outside_changes(width):
    memory = _part([0, 1, 0, 1, 0, 1, 0, 1])
    query = _part([0, 2])
    y = np.arange(8) % 2
    p = cal.target(y, width)
    choice, r = cal.fit(memory, dict(correct=p, fixed=p), y, 3)
    assert all(not c["alpha"] for q in choice.values() for c in q.values())
    assert np.all(r == 0)
    base = {a: p[:2].copy() for a in cal.SOURCES}
    choice["correct"]["local"].update(kernel="knn", alpha=1.)
    r[:] = 1.
    preds, hit = cal.predict(memory, query, r, 3, base, choice)
    np.testing.assert_array_equal(hit, [True, False])
    np.testing.assert_array_equal(preds["correct_local"][1], p[1])
    assert not np.array_equal(preds["correct_local"][0], p[0])
    np.testing.assert_array_equal(preds["fixed_local"], p[:2])


def test_forward_selection_prefers_off_on_tie_and_detects_stable_residual():
    p = np.zeros((8, 1))
    coeffs, _ = cal.fit(_part([0] * 8), dict(correct=p, fixed=p+1.), np.ones(8), 1)
    assert coeffs["correct"]["cv"]["kernel"] == "knn"
    assert coeffs["correct"]["safe"]["alpha"] == 1.
    assert coeffs["fixed"]["cv"]["kernel"] == "off"
    assert coeffs["fixed"]["local"]["kernel"] == "off"


def test_metrics_local_support_and_missing_task():
    p = {a: np.array([[1., 0.], [0., 1.]]) for a in study.ARMS}
    y = np.ones(2)
    p["fixed_local"][0] = np.array([0., 1.])
    score = study.metrics(p, y, "classification", 1., np.array([True, False]))
    assert score["hit"]["fixed_local"]["helped"] == 1
    assert score["rest"]["fixed_local"]["changed"] == 0
    with pytest.raises(ValueError, match="outside"):
        study.metrics(p, y, "classification", 1., np.array([False, True]))
    rows = [dict(task="classification__test", seed=seed, region="hit", n=0, task_type="classification",
                 **{a+"_"+k: None for a in study.ARMS for k in ("helped", "harmed", "changed")})
            for seed in (50, 51, 52)]
    tasks, table = report.summarize_region(rows, "hit")
    assert not tasks[0]["complete"]
    assert all(r["n_tasks"] == 0 and r["n_records"] == 0 for r in table)
