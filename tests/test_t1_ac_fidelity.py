"""Check fidelity to the full decision separately from accuracy on labels."""

import numpy as np
import pytest

from tools import t1_ac_fidelity as report


def test_em_is_agreement_even_if_both_decisions_are_wrong():
    full = np.eye(3)[[0, 0, 2, 1]]
    top = np.eye(3)[[0, 2, 1, 1]]
    result = report.fidelity(full, top, np.array([1, 2, 1, 0]), True, 1.)
    assert result == dict(em_at_10_pct=50., full_accuracy_pct=0., top10_accuracy_pct=50.)


def test_projection_uses_selected_cases_and_frozen_head_order():
    # Stored estimates outside the shortlist have no effect.
    labels = np.array([[100.], [-5.], [120.]])
    values = np.array([[[95.], [100.]], [[-10.], [70.]], [[115.], [120.]]])
    out = report.truncate(np.array([[0, 2]]), np.array([[.6, .4]]), labels, values,
                          np.array([[[110.], [105.]]]), ["a", "b"], dict(b=.25, base=.25, a=.5), False)
    assert out["base"].item() == pytest.approx(108.)
    assert out["fixed"].item() == pytest.approx(.25 * 108 + .5 * 115 + .25 * 105)
    result = report.fidelity(out["base"], out["fixed"], np.array([[105.]]), False, 2.)
    assert result["mean_abs_change"] == pytest.approx(5.5)
    assert result["full_rmse"] == pytest.approx(6.)


def test_probability_projection_after_aggregation_and_invalid_ids():
    args = (np.array([[.5, .5]]), np.eye(2), np.array([[[1., 0.]], [[1., 0.]]]),
            np.array([[[0., 1.]]]), ["a"], dict(base=.25, a=.75), True)
    out = report.truncate(np.array([[0, 1]]), *args)
    np.testing.assert_allclose(out["fixed"], [[.125, .875]])
    with pytest.raises(ValueError, match="case ID"):
        report.truncate(np.array([[0, 0]]), *args)
