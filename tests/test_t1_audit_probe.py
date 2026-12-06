"""Tests of tools/t1_audit_probe.py on tiny hand-built models (no recorded unit is read)."""
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import t1_audit_probe as ap  # noqa: E402
from model.common.core import CoreConfig, build_model  # noqa: E402

L0 = -math.log(1e-8 / (1 + 2e-8))  # floored NLL of a P_true = 0 query, two classes (about 18.42)


def make(X, y, *, task="classification", top_k=1, masked=True, tau=1.0, C=2, biases=None, G=None):
    cc = CoreConfig(task_type=task, representation="raw", glocal_fw_set_num=1, tau=tau, top_k=top_k,
                    pre_topk_mask=masked, bias_init="manual", bias_manual_value=0.0, seed=0)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y) if task == "classification" else torch.tensor(y, dtype=torch.float32)
    m = build_model(X, y, cc, C if task == "classification" else None)
    with torch.no_grad():
        if biases is not None:
            m.biases[:len(biases)] = torch.tensor(biases, dtype=torch.float32)
        if G is not None:
            for i, g in G.items():
                m.glocal_weights[i, 0] = g
    return m.eval()


def T(a, dtype=torch.float32):
    return torch.tensor(a, dtype=dtype)


def streams(m, Xv, yv, Xt, yt, cls=True):
    n = m.case_count()
    lab = m.labels[:n].argmax(1) if cls else m.labels[:n].view(-1)
    yd = torch.long if cls else torch.float32
    return {"train": (m.cases[:n], lab, m.active_case_ids()), "val": (T(Xv), T(yv, yd), None),
            "test": (T(Xt), T(yt, yd), None)}


def test_m1_zero_support_and_dense_rescore():
    # cases 0 (A), 1 (B), 2 (A); K = 1; tau 2. Query 1.2/A: top-1 is case 1 (B) -> P_true = 0; dense softmax of
    # -d/2 = (-0.6, -0.1, -0.4) gives A mass (e^-.6 + e^-.4) / (e^-.6 + e^-.1 + e^-.4) > 0.5 -> correct.
    # Query 0.1/A: top-1 case 0 (A) -> P_true = 1.
    m = make([[0.0], [1.0], [2.0]], [0, 1, 0], top_k=1, tau=2.0)
    res = ap.probe_model(m, streams(m, [[0.1]], [0], [[1.2], [0.1]], [0, 0]), bias_init=0.0)
    assert res["test_nq"] == 2 and res["test_n_zero"] == 1 and res["test_zero_share"] == 0.5
    assert res["test_zero_correct"] == 0 and res["test_zero_acc"] == 0.0
    assert res["test_acc"] == 0.5
    pa = (math.exp(-.6) + math.exp(-.4)) / (math.exp(-.6) + math.exp(-.1) + math.exp(-.4))
    assert pa > 0.5
    assert res["test_dense_zero_correct"] == 1 and res["test_dense_acc"] == 1.0
    assert res["test_dense_zero_Pt_mean"] == pytest.approx(pa, rel=1e-6)
    l_ok = -math.log((1 + 1e-8) / (1 + 2e-8))
    assert res["test_nll"] == pytest.approx((L0 + l_ok) / 2, rel=1e-5)
    assert res["test_zero_nll_sum"] == pytest.approx(L0, rel=1e-5)
    # train LOO: case 0 -> top-1 is case 1 (B): zero; case 1 (B) -> only A cases remain: zero; case 2 -> case 1: zero
    assert res["train_n_zero"] == 3
    # all P_true = 0 rows are below every floor level
    assert res["test_n_lt_1e-8"] == 1 and res["test_lt_1e-2_share"] == 0.5


def test_m1_shares_against_recorded_nll():
    m = make([[0.0], [1.0], [2.0]], [0, 1, 0], top_k=1, tau=2.0)
    data = SimpleNamespace(X_train=m.cases[:3].clone(), y_train=T([0, 1, 0], torch.long), X_val=T([[0.1]]),
                           y_val=T([0], torch.long), X_test=T([[1.2], [0.1]]), y_test=T([0, 0], torch.long))
    rec = {"metric": 0.5, "test_nll": 10.0, "val_nll": None}
    line = ap.measure_unit(m, data, None, 0.0, rec, 1 << 20)
    assert line["status"] == "ok"
    assert line["test_nll_ref_source"] == "recorded" and line["val_nll_ref_source"] == "rebuilt"
    assert line["test_zero_nll_share"] == pytest.approx(L0 / 2 / 10.0, rel=1e-5)  # count x 18.42 / n / NLL
    assert line["test_probe_acc_minus_evaluate"] == 0.0


def test_reproduction_failure_skips_the_unit():
    m = make([[0.0], [1.0], [2.0]], [0, 1, 0], top_k=1, tau=2.0)
    data = SimpleNamespace(X_train=m.cases[:3].clone(), y_train=T([0, 1, 0], torch.long), X_val=T([[0.1]]),
                           y_val=T([0], torch.long), X_test=T([[1.2], [0.1]]), y_test=T([0, 0], torch.long))
    line = ap.measure_unit(m, data, None, 0.0, {"metric": 0.5 + 2e-6, "test_nll": None, "val_nll": None}, 1 << 20)
    assert line["status"] == "skipped" and "does not reproduce" in line["reason"]
    assert "test_zero_share" not in line
    assert ap.check_reproduction(0.5, 0.5 + 5e-7, True)[0]
    assert not ap.check_reproduction(1.0, 1.0 + 2e-5, False)[0]
    bad = SimpleNamespace(**{**vars(data), "X_train": data.X_train + 1})
    with pytest.raises(ValueError):
        ap.measure_unit(m, bad, None, 0.0, {"metric": 0.5}, 1 << 20)


def test_m2_floor_and_flipped_split():
    # all-case, tau 1: cases at 0 (A) and 30 (B). Query 0 labelled B: P_B = e^-30 / (1 + e^-30) ~ 9.4e-14 < 1e-8.
    m = make([[0.0], [30.0], [0.5]], [0, 1, 0], masked=False, top_k=5)
    res = ap.probe_model(m, streams(m, [[0.0]], [0], [[0.0], [0.0]], [1, 0]), bias_init=0.0,
                         flipped=np.array([False, True, False]))
    pb = math.exp(-30) / (1 + math.exp(-0.5) + math.exp(-30))
    assert pb < 1e-8
    assert res["test_n_lt_1e-8"] == 1 and res["test_lt_1e-8_share"] == 0.5
    pa = (1 + math.exp(-0.5)) / (1 + math.exp(-0.5) + math.exp(-30))
    assert res["test_Pt_q01"] == pytest.approx(pb + 0.01 * (pa - pb), rel=1e-5)  # linear quantile of 2 values
    # training LOO: case 1 (B, at 30) sees only A cases -> P_true = 0; it is the "flipped" row here
    assert res["train_n_lt_1e-8"] == 1
    assert res["train_flip_nq"] == 1 and res["train_flip_lt_1e-8_share"] == 1.0
    assert res["train_clean_nq"] == 2 and res["train_clean_lt_1e-8_share"] == 0.0
    assert res["train_floor_flipped_share"] == 1.0
    assert res["train_floor_nll_share"] == pytest.approx(L0 / res["train_nll_sum"], rel=1e-6)
    assert res["train_flip_floor_nll_share"] == 1.0


def test_m3_negative_weight_collapse_and_m4_exposure():
    # S = 1, D = 1, K = 1. Case 1 has G = -0.05 -> W_1 = leaky(-0.05) = -5e-5 < 0: every pair with case 1 has u < 0
    # and distance 0 (collapsed). Case 2 duplicates case 0's input (not counted as collapsed).
    X = [[0.0], [1.0], [0.0], [4.0]]
    m = make(X, [0, 1, 0, 1], top_k=1, biases=[-0.2, 0.0, -0.1, 0.0], G={1: -0.05})
    res = ap.probe_model(m, streams(m, [[0.5]], [0], [[0.5]], [0]), bias_init=0.5)
    W = [1.0, -5e-5, 1.0, 1.0]
    assert res["m3_w_neg_entry_share"] == 0.25 and res["m3_cases_any_neg_share"] == 0.25
    assert res["m3_w_min_over_mean"] == pytest.approx(-5e-5 / np.mean(W), rel=1e-4)
    assert res["m3_G_neg_share"] == 0.25
    # train LOO: 12 eligible pairs; 2 duplicate (0<->2); case 1 as target from q0, q2, q3 -> 3 negative / collapsed
    assert res["train_pairs_eligible"] == 12 and res["train_pairs_dup"] == 2 and res["train_pairs_nondup"] == 10
    assert res["train_pairs_neg_u"] == 3 and res["train_pairs_collapsed"] == 3
    assert res["train_m3_collapsed_share"] == pytest.approx(0.3)
    # top-1 by score b - d: q0 -> case 1 (0 > -0.1), q1 -> case 2 (-1.1 > -1.2), q2 -> case 1, q3 -> case 1
    assert res["train_pairs_top1_collapsed"] == 3 and res["train_m3_top1_collapsed_share"] == 0.75
    assert res["test_pairs_collapsed"] == 1 and res["test_m3_top1_collapsed_share"] == 1.0
    assert res["test_pairs_collapsed_emb_equal"] == 0  # raw inputs differ: the collapse is the weight's
    # M4: exposure counts c0 0, c1 3, c2 1, c3 0 (K = 1) -> unexposed cases 0 and 3
    assert res["m4_rule"] == "count==0" and res["m4_n_unexposed"] == 2 and res["m4_unexposed_share"] == 0.5
    assert res["m4_unexp_bias_mean"] == pytest.approx(-0.1)
    assert res["m4_unexp_drift_mean"] == pytest.approx(-0.6) and res["m4_exp_drift_mean"] == pytest.approx(-0.55)
    assert res["m4_unexp_G_absdev_mean"] == 0.0 and res["m4_exp_G_absdev_mean"] == pytest.approx(0.525)


def test_m4_allcase_rule_and_regression_neff():
    # all-case: case 1 far away gets total training weight below 1e-6
    m = make([[0.0], [40.0], [0.3]], [0, 1, 0], masked=False, top_k=5)
    res = ap.probe_model(m, streams(m, [[0.0]], [0], [[0.0]], [0]), bias_init=0.0)
    assert res["m4_rule"].startswith("total<") and res["m4_n_unexposed"] == 1 and res["m4_n_zero_count"] == 0
    # regression, masked K = 2: query 0.5 -> cases 0 and 1 at equal distance: weights .5/.5 -> neff 2
    r = make([[0.0], [1.0], [5.0]], [0.0, 1.0, 2.0], task="regression", top_k=2)
    out = ap.probe_model(r, streams(r, [[0.5]], [0.5], [[0.5]], [0.5], cls=False), bias_init=0.0)
    assert out["test_neff_median"] == pytest.approx(2.0) and out["test_single_share"] == 0.0
    assert out["test_rmse"] == pytest.approx(0.0, abs=1e-6)
    r1 = make([[0.0], [1.0], [5.0]], [0.0, 1.0, 2.0], task="regression", top_k=1)
    out1 = ap.probe_model(r1, streams(r1, [[0.5]], [0.5], [[0.2]], [0.0], cls=False), bias_init=0.0)
    assert out1["test_single_share"] == 1.0 and out1["test_neff_median"] == pytest.approx(1.0)


def test_batching_does_not_change_numbers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3)).round(1)
    y = rng.integers(0, 3, 40)
    m = make(X.tolist(), y.tolist(), top_k=3, C=3)
    st = streams(m, X[:5].tolist(), y[:5].tolist(), X[5:15].tolist(), y[5:15].tolist())
    a = ap.probe_model(m, st, bias_init=0.0, mem_bytes=1 << 30)
    b = ap.probe_model(m, st, bias_init=0.0, mem_bytes=3 * 4 * 40 * 3 * 2)  # 2 queries per batch
    assert ap.batch_rows(40, 3, 3 * 4 * 40 * 3 * 2) == 2
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], (str, bool)) or a[k] is None:
            assert a[k] == b[k], k
        elif isinstance(a[k], float) and math.isnan(a[k]):
            assert math.isnan(b[k])
        else:
            assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-12), k


def test_row_groups_exact_duplicates():
    a = np.array([[0.0, 1.0], [-0.0, 1.0], [0.0, 1.000001]])
    b = np.array([[0.0, 1.0]])
    ga, gb = ap.row_groups(a, b)
    assert ga[0] == ga[1] == gb[0] and ga[2] != ga[0]


def test_report_aggregation(tmp_path):
    m = make([[0.0], [1.0], [2.0]], [0, 1, 0], top_k=1, tau=2.0)
    units = tmp_path / "units"
    units.mkdir()
    lines = []
    for seed, (Xt, yt) in ((50, ([[1.2], [0.1]], [0, 0])), (51, ([[1.2], [1.4], [0.1], [0.2]], [0, 0, 0, 0]))):
        data = SimpleNamespace(X_train=m.cases[:3].clone(), y_train=T([0, 1, 0], torch.long), X_val=T([[0.1]]),
                               y_val=T([0], torch.long), X_test=T(Xt), y_test=T(yt, torch.long))
        acc = float(ap.eval_metric(m, data.X_test, data.y_test, 1 << 20)[0])
        line = {"study": "handoff_allcaseF_r760", "kind": "p1", "arm": "maskedF", "model": "core", "task": "toy",
                "task_type": "classification", "dataset": "toy", "seed": seed, "split_check": "equal",
                "F_equals_core": None, "probe_version": ap.PROBE_VERSION, "row_unit": "tuned__retrieval_only",
                **ap.measure_unit(m, data, None, 0.0, {"metric": acc, "test_nll": None, "val_nll": None}, 1 << 20)}
        lines.append(line)
    lines.append({**lines[0], "seed": 52, "status": "error", "error": "boom"})
    (units / "handoff_allcaseF_r760__toy__s50.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    ap.cmd_report(SimpleNamespace(out=tmp_path))
    import pandas as pd
    pool = pd.read_csv(tmp_path / "pooled.csv")
    per = pd.read_csv(tmp_path / "per_task.csv")
    # seed 50: 1 of 2 test queries at zero support; seed 51: 1.2 and 1.4 -> case 1 (B) top-1: 2 of 4
    assert lines[1]["test_n_zero"] == 2
    assert pool.loc[0, "test_n_zero/test_nq"] == pytest.approx(3 / 6)  # count-weighted
    assert per.loc[0, "test_zero_share"] == pytest.approx((0.5 + 0.5) / 2)
    assert per.loc[0, "n_seeds"] == 2 and pool.loc[0, "units"] == 2
    md = (tmp_path / "report.md").read_text()
    assert "## Completeness" in md and "boom" in md and "## Reading (numbers only)" in md
    assert "50.00% of test queries" in md
