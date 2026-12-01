"""R0 mislabel detectors (tools/t1_revise_detect.py): orientation of every score on hand-built examples.

Exploratory, our choice, not a PI decision (night 2026-11-30)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from model.t1.baselines import ActivationEngine  # noqa: E402
import t1_revise_detect as rd  # noqa: E402

TAU = 0.1


def engines(x, y, xv, yv, tau=TAU):
    Z = -np.abs(x[:, None] - x[None]) / tau
    np.fill_diagonal(Z, -np.inf)  # train-LOO: the own case is excluded
    tr = ActivationEngine.from_arrays(Z, y, y, num_classes=2)
    va = ActivationEngine.from_arrays(-np.abs(xv[:, None] - x[None]) / tau, y, yv, num_classes=2)
    # as an all-case core: softmax over every case (no pre-top-k mask), KNN-Shapley K = the model's top_k (here 3)
    tr.top_k = va.top_k = 3
    return tr, va


def test_single_mislabel_is_most_suspicious_for_every_detector():
    # 8 cases of class 0 near 0 and 8 of class 1 near 2 (enough for raw K = 5); slot 4 sits among class 0 but
    # carries label 1
    x = np.concatenate([[0.0, 0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7], 2.0 + 0.1 * np.arange(8)])
    y = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0] + [1] * 8)
    xv, yv = np.array([0.05, 0.25, 0.45, 0.65, 2.05, 2.35, 2.65]), np.array([0, 0, 0, 0, 1, 1, 1])
    tr, va = engines(x, y, xv, yv)
    s = rd.valuation_scores(tr, va, x.reshape(-1, 1), y)
    assert set(s) == {"self_confidence", "knn_shapley", "knn_shapley_val", "loo_value", "loo_value_val",
                      "knn_shapley_raw"}
    for name, v in s.items():
        assert int(np.argmax(v)) == 4, name
        assert rd.order_of(v, np.arange(len(x)))[0] == 4, name
    # self-confidence by hand: the mislabeled case's train-LOO neighbours all carry label 0
    assert -s["self_confidence"][4] == pytest.approx(0.0, abs=1e-3)


def test_loo_value_is_inverted_by_a_noisy_reference_not_by_its_sign():
    # two mislabeled cases (slots 3, 4) inside class 0 support each other's noisy labels
    x = np.array([0.0, 0.1, 0.2, 0.05, 0.15, 1.0, 1.1, 1.2])
    y = np.array([0, 0, 0, 1, 1, 1, 1, 1])
    bad = np.array([0, 0, 0, 1, 1, 0, 0, 0], dtype=bool)
    xv, yv = np.array([0.02, 0.12, 0.18, 1.05, 1.15]), np.array([0, 0, 0, 1, 1])
    tr, va = engines(x, y, xv, yv)
    full = np.ones(len(x), dtype=bool)
    loo_train = tr.removal_values(full, "nll")[0]
    loo_val = va.removal_values(full, "nll")[0]
    # value = L(S without c) - L(S): a harmful case has a negative value under a clean reference
    assert (loo_val[bad] < -0.1).all() and loo_val[~bad].min() > -1e-4
    o_val = rd.order_of(-loo_val, np.arange(len(x)))
    assert set(o_val[:2].tolist()) == {3, 4}
    # under the noisy train-LOO reference, removing one mislabeled case raises the loss of the other mislabeled query
    assert (loo_train[bad] > 0).all() and loo_train[bad].min() > loo_train[~bad].max()
    m_train = rd.detection_metrics(bad, -loo_train, rd.order_of(-loo_train, np.arange(len(x))), budgets=(2,))
    m_val = rd.detection_metrics(bad, -loo_val, o_val, budgets=(2,))
    assert m_train["auroc"] == pytest.approx(0.0) and m_val["auroc"] == pytest.approx(1.0)


def test_order_ties_by_case_id_and_metrics():
    truth = np.array([0, 1, 1, 0, 0], dtype=bool)
    susp = np.array([0.0, 2.0, 1.0, 2.0, -1.0])
    o = rd.order_of(susp, np.array([10, 11, 12, 13, 14]))
    assert o.tolist() == [1, 3, 2, 0, 4]  # 2.0 ties: case id 11 before 13
    m = rd.detection_metrics(truth, susp, o, budgets=(1, 2))
    assert m["p_at_1"] == 1.0 and m["p_at_2"] == 0.5 and m["p_at_nbad"] == 0.5
    assert m["recall_at_30"] == 1.0
    perfect = rd.detection_metrics(truth, truth.astype(float), rd.order_of(truth.astype(float), np.arange(5)))
    assert perfect["auroc"] == 1.0 and perfect["ap"] == 1.0


def test_order_of_matches_flag_ranking_convention():
    from model.t1.revise import flag_ranking

    class S:  # the fields flag_ranking reads
        case_ids = np.array([0, 1, 2, 3])
        B = np.array([0.5, 0.1, 0.5, 0.9])
        Q = np.array([0.2, 0.9, 0.2, 0.1])
        evidenced = np.array([True, True, True, False])
    rng = np.random.default_rng(0)
    assert flag_ranking("bias_only", S, rng).tolist() == rd.order_of(-S.B, S.case_ids).tolist()
    q = np.where(S.evidenced, S.Q, 0.5)
    assert flag_ranking("provenance_only", S, rng).tolist() == rd.order_of(-q, S.case_ids).tolist()


def test_duplicate_sets_leaves_out_byte_identical_cores():
    import pandas as pd
    rows = []
    for st, sha in (("synthetic_reference", "a"), ("synthetic_noise", "b"), ("synthetic_shift", "a")):
        for seed in (30, 31):
            rows.append({"set": st, "seed": seed, "core_sha256": f"{sha}{seed}", "detector": "random"})
    df = pd.DataFrame(rows)
    assert rd.duplicate_sets(df) == {"synthetic_shift": "synthetic_reference"}
    df.loc[(df.set == "synthetic_shift") & (df.seed == 31), "core_sha256"] = "z"  # one seed differs: distinct
    assert rd.duplicate_sets(df) == {}
