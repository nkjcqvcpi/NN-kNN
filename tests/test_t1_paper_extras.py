"""Tests of tools/t1_paper_extras.py on tiny hand-built models (no recorded unit is read)."""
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

import t1_paper_extras as pe  # noqa: E402
from model.common.core import CoreConfig, build_model  # noqa: E402

MEM = 1 << 20


def make(X, y, *, task="classification", S=1, masked=False, top_k=10, tau=1.0, C=2, biases=None):
    cc = CoreConfig(task_type=task, representation="raw", glocal_fw_set_num=S, tau=tau, top_k=top_k,
                    pre_topk_mask=masked, bias_init="manual", bias_manual_value=0.0, seed=0)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y) if task == "classification" else torch.tensor(y, dtype=torch.float32)
    m = build_model(X, y, cc, C if task == "classification" else None)
    with torch.no_grad():
        m.glocal_weightor.feature_weights.fill_(1.0 / S)  # W = leaky(G) @ leaky(F) = 1 with G = softmax(ones) = 1/S
        if biases is not None:
            m.biases[:] = torch.tensor(biases, dtype=torch.float32)
    return m.eval().requires_grad_(False)


def T(a, dtype=torch.float32):
    return torch.tensor(a, dtype=dtype)


def softmax_pa(zs_a, zs_b):
    ea, eb = sum(math.exp(z) for z in zs_a), sum(math.exp(z) for z in zs_b)
    return ea / (ea + eb)


# cases 0.0 (A, b 0), 2.0 (B, b 0.5), 4.0 (A, b 0.5); test query 1.5 of class A; all-case softmax, tau 1, d = |x - c|
def toy():
    return make([[0.0], [2.0], [4.0]], [0, 1, 0], biases=[0.0, 0.5, 0.5])


def test_resolve_task_forms_and_loud_failure(tmp_path):
    assert pe.resolve_task("iris") == {"stem": "classification__iris", "task_type": "classification", "name": "iris",
                                       "folder": "iris"}
    assert pe.resolve_task("classification__iris")["folder"] == "iris"
    assert pe.resolve_task("tabarena_363614")["stem"] == "classification__tabarena_363614"
    assert pe.resolve_task("yacht")["folder"] == "yacht" and pe.resolve_task("regression__yacht")["folder"] == "yacht"
    assert pe.resolve_task("wine")["task_type"] == "classification"
    rw = pe.resolve_task("regression__wine")
    assert rw["task_type"] == "regression" and rw["folder"] == "regression__wine"
    with pytest.raises(SystemExit, match="unknown task 'nosuch'"):
        pe.resolve_task("nosuch")
    with pytest.raises(SystemExit, match="unknown task"):
        pe.main(["insert", "--tasks", "iris", "nosuch", "--root", str(tmp_path), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()  # nothing ran: the whole task list is resolved first


def test_recorded_prediction_is_hand_computed():
    m = toy()
    s = pe.score(m, T([[1.5]]), T([0], torch.long), MEM)
    pa = softmax_pa([0.0 - 1.5, 0.5 - 2.5], [0.5 - 0.5])
    assert float(s["out"][0, 0]) == pytest.approx(pa, rel=1e-6)
    assert pa < 0.5 and s["wrong"] == 1 and s["err"] == 1.0


def test_insert_mean_rule_changes_the_vote():
    m = toy()
    bias, g, info = pe.new_case_params(m, T([[1.4]]), T([0], torch.long), "mean", MEM)
    assert float(bias[0]) == pytest.approx(0.25) and info["fallback_cases"] == 0  # mean of the A biases
    assert torch.allclose(g, torch.ones(1, 1))
    mb = pe.with_inserted_cases(m, T([[1.4]]), T([0], torch.long), bias, g)
    assert mb.case_count() == 4 and mb.active_case_ids().tolist() == [0, 1, 2, 3] and int(mb.next_case_id) == 4
    s = pe.score(mb, T([[1.5]]), T([0], torch.long), MEM)
    pa = softmax_pa([-1.5, -2.0, 0.25 - 0.1], [0.0])
    assert pa > 0.5
    assert float(s["out"][0, 0]) == pytest.approx(pa, rel=1e-5) and s["wrong"] == 0
    # the recorded model is untouched, and the enlarged one without its new case equals it
    assert m.case_count() == 3
    keep = torch.tensor([True, True, True, False])
    assert torch.allclose(pe.score(mb, T([[1.5]]), T([0], torch.long), MEM, case_mask=keep)["out"],
                          pe.score(m, T([[1.5]]), T([0], torch.long), MEM)["out"], atol=1e-7)


def test_insert_nearest_rule_copies_bias_and_glocal_row():
    m = make([[0.0], [2.0], [4.0]], [0, 1, 0], S=2, biases=[0.0, 0.5, 0.5])
    with torch.no_grad():
        m.glocal_weights[:] = T([[0.2, 0.8], [0.7, 0.3], [0.5, 0.5]])
    # W_i = G_i @ F = 0.5 (G rows sum to 1, F = 0.5): d = sqrt(0.5) |x - c|; the nearest of 1.4 is case 1 (2.0)
    bias, g, info = pe.new_case_params(m, T([[1.4]]), T([0], torch.long), "nearest", MEM)
    assert float(bias[0]) == pytest.approx(0.5) and torch.allclose(g, T([[0.7, 0.3]]))
    assert info["dist_median"] == pytest.approx(math.sqrt(0.5) * 0.6, rel=1e-5)
    assert info["same_label_share"] == 0.0
    mb = pe.with_inserted_cases(m, T([[1.4]]), T([0], torch.long), bias, g)
    s = pe.score(mb, T([[1.5]]), T([0], torch.long), MEM)
    r = math.sqrt(0.5)
    pa = softmax_pa([0.0 - r * 1.5, 0.5 - r * 2.5, 0.5 - r * 0.1], [0.5 - r * 0.5])
    assert float(s["out"][0, 0]) == pytest.approx(pa, rel=1e-5)


def test_mean_rule_class_without_cases_falls_back_to_all():
    m = make([[0.0], [2.0]], [0, 0], C=3, biases=[0.2, 0.4])
    bias, _, info = pe.new_case_params(m, T([[1.0]]), T([2], torch.long), "mean", MEM)
    assert float(bias[0]) == pytest.approx(0.3) and info["fallback_cases"] == 1


def test_regression_insert_mean_rule():
    m = make([[0.0], [2.0]], [1.0, 3.0], task="regression", biases=[0.0, 1.0])
    bias, g, _ = pe.new_case_params(m, T([[1.0]]), T([5.0]), "mean", MEM)
    assert float(bias[0]) == pytest.approx(0.5)
    mb = pe.with_inserted_cases(m, T([[1.0]]), T([5.0]), bias, g)
    out = pe.score(mb, T([[1.0]]), T([0.0]), MEM)["out"]
    z = np.array([0.0 - 1.0, 1.0 - 1.0, 0.5 - 0.0])
    w = np.exp(z) / np.exp(z).sum()
    assert float(out[0]) == pytest.approx(float(w @ np.array([1.0, 3.0, 5.0])), rel=1e-5)


def test_removal_control_and_masked_prediction():
    masks = pe.removal_masks(10, 3, seed=50)
    assert len(masks) == pe.REMOVE_REPEATS and all((~mk).sum() == 3 for mk in masks)
    again = pe.removal_masks(10, 3, seed=50)
    assert all(np.array_equal(a, b) for a, b in zip(masks, again))
    assert not all(np.array_equal(masks[0], mk) for mk in masks[1:])
    m = toy()
    s = pe.score(m, T([[1.5]]), T([0], torch.long), MEM, case_mask=torch.tensor([True, False, True]))
    assert float(s["out"][0, 0]) == pytest.approx(1.0) and s["wrong"] == 0  # only A cases remain


def test_insert_measure_is_deterministic_and_complete():
    m = make([[0.0], [1.0], [2.0], [3.0], [4.0]], [0, 1, 0, 1, 0], biases=[0.1, 0.2, 0.3, 0.2, 0.1])
    data = SimpleNamespace(X_val=T([[0.5], [2.5]]), y_val=T([0, 1], torch.long), X_test=T([[1.4], [3.6]]),
                           y_test=T([1, 1], torch.long))
    a, b = pe.insert_measure(m, data, 50, MEM), pe.insert_measure(m, data, 50, MEM)
    assert a == b
    assert a["n_inserted"] == 2 and a["n_removed"] == 2 and len(a["c_err_reps"]) == pe.REMOVE_REPEATS
    for rule in pe.RULES:
        assert a[f"b_{rule}_identity_diff"] <= pe.IDENTITY_TOL
        assert {f"b_{rule}_err", f"b_{rule}_nll", f"b_{rule}_wrong"} <= set(a)
    assert m.case_count() == 5  # untouched


def test_masked_model_inserted_case_competes_for_top_k():
    m = make([[0.0], [2.0], [4.0]], [0, 1, 0], masked=True, top_k=1, biases=[0.0, 0.5, 0.5])
    assert pe.score(m, T([[1.5]]), T([0], torch.long), MEM)["wrong"] == 1  # top-1 is case 1 (B)
    bias, g, _ = pe.new_case_params(m, T([[1.5]]), T([0], torch.long), "nearest", MEM)
    mb = pe.with_inserted_cases(m, T([[1.5]]), T([0], torch.long), bias, g)
    assert pe.score(mb, T([[1.5]]), T([0], torch.long), MEM)["wrong"] == 0  # new A case at distance 0 wins top-1


def test_explanation_size_counts():
    m = toy()
    es = pe.explanation_size(m, T([[2.0]]), MEM)
    z = np.array([0.0 - 2.0, 0.5, 0.5 - 2.0])
    w = np.sort(np.exp(z) / np.exp(z).sum())[::-1]
    want90 = int(np.searchsorted(np.cumsum(w), 0.9) + 1)
    assert es["mass50_median"] == 1 and es["mass90_median"] == want90


def test_timing_harness_rows_structure():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3)).tolist()
    m = make(X, rng.integers(0, 2, 40).tolist())
    Xq = T(rng.normal(size=(20, 3)).tolist())
    sizes = []
    for f in pe.FRACTIONS:
        sub = pe.subsample(m, f, 50)
        sizes.append(sub.case_count())
        row = pe.timing_row(sub, Xq, 50, repeats=2, warmup=1, mem=MEM)
        for k in ("n_cases", "feat_dim", "single_ms_median", "batch256_ms_median", "batch256_per_query_us",
                  "single_peak_mb", "batch256_peak_mb", "batch_tensor_mb_estimate", "mass50_median",
                  "mass90_median"):
            assert k in row
        assert row["single_ms_median"] > 0 and row["mass50_median"] <= row["mass90_median"] <= sub.case_count()
        assert row["n_single_queries"] == 20
    assert sizes == [4, 10, 20, 40] and m.case_count() == 40
    a, b = pe.subsample(m, 0.25, 50), pe.subsample(m, 0.25, 50)
    assert torch.equal(a.cases[:a.case_count()], b.cases[:b.case_count()])


class ZeroForest:
    def predict(self, x):
        return np.zeros(len(x))


def test_pair_rf_adapter_step_on_a_built_context():
    from model.t1 import allcase_pair_adapter as adapter
    rng = np.random.default_rng(1)
    Xtr = rng.normal(size=(12, 2)).astype(np.float32)
    ytr = rng.normal(size=12).astype(np.float32)
    m = make(Xtr.tolist(), ytr.tolist(), task="regression")
    data = SimpleNamespace(task_type="regression", X_train=T(Xtr.tolist()), y_train=T(ytr.tolist()),
                           X_val=T(rng.normal(size=(4, 2)).tolist()), y_val=T(rng.normal(size=4).tolist()),
                           X_test=T(rng.normal(size=(5, 2)).tolist()), y_test=T(rng.normal(size=5).tolist()))
    ctx = adapter.build_context(m, data, 3)
    r = m.retrieve(data.X_test, exclude_identical=False)
    part = pe.adapter_part(r, m.labels.float(), ctx)
    assert np.array_equal(part["indices"], ctx["test"]["indices"])
    assert np.allclose(part["query_z"], ctx["test"]["query_z"]) and np.allclose(part["p0_all"], ctx["test"]["p0_all"])
    res = pe.adapter_step(ZeroForest(), ctx, "res", r, m.labels.float())
    assert np.allclose(res[:, 0], pe.score(m, data.X_test, data.y_test, MEM)["out"].numpy(), atol=1e-6)
    src = (ZeroForest(), ctx, "res", {"final": res}, {"pairrf_arm": "F"})
    row = pe.pairrf_row(m, data, src, 50, repeats=2, warmup=1, mem=MEM)
    assert row["pairrf_test_pred_max_abs_diff"] < 1e-9 and row["K"] == 3 and row["single_ms_median"] > 0


def test_core_best_epoch_rule():
    h = [{"epoch": 1, "val_loss": 0.5}, {"epoch": 2, "val_loss": 0.5 - 1e-10}, {"epoch": 3, "val_loss": 0.4},
         {"epoch": 4, "val_loss": 0.45}]
    assert pe.core_best_epoch(h) == (3, 0.4)
    h2 = h + [{"epoch": 5, "val_loss": 0.6, "checkpoint_state_changed": True, "val_loss_after_checkpoint": 0.7},
              {"epoch": 6, "val_loss": 0.65}]
    assert pe.core_best_epoch(h2) == (6, 0.65)


def fake_core_history(n, best):
    return [{"epoch": e, "train_loss": 1.0 / e, "val_loss": abs(e - best) + 0.1, "val_metric": 0.5 if e == 1 else
             (0.5 if e < best else 0.8)} for e in range(1, n + 1)]


def test_zebra_report_on_fake_histories(tmp_path):
    m = make([[0.0], [1.0], [2.0], [3.0]], [0, 1, 0, 1])
    data = SimpleNamespace(y_train=T([0, 1, 0, 1], torch.long), X_val=T([[0.2], [2.9]]), y_val=T([0, 1], torch.long),
                           X_test=T([[0.1], [1.1], [2.2]]), y_test=T([0, 1, 0], torch.long))
    lines = []
    for seed, best, err in ((50, 1, 0.6), (51, 30, 0.0)):
        for arm in pe.ARMS:
            for model in pe.MODELS:
                sync = [{"epoch": e, "phase": "joint", "L_pre": .5, "val_L_pre": .5, "val_L_post": .6,
                         "val_err_pre": .4, "val_err_post": .4} for e in range(1, 11)] if model == "F" else None
                row = {"sync_best_epoch": 1 if best == 1 else 8, "best_val_L_post": .6} if model == "F" else None
                ln = {"part": "zebra", "arm": arm, "model": model, "task": "zebra", "task_type": "classification",
                      "seed": seed, "tool_version": pe.TOOL_VERSION, "status": "ok", "recorded_test_err": err,
                      "failing": err > pe.FAIL_ERR}
                ln.update(pe.history_summary(fake_core_history(40, best), sync, row, best))
                ln.update(pe.zebra_measure(m, data, 0.0, MEM))
                lines.append(ln)
    assert lines[0]["core_best_early"] and lines[0]["core_best_no_val_gain"] is None  # best epoch 1
    assert not lines[-1]["core_best_early"] and lines[-1]["core_val_metric_best"] == 0.8
    assert lines[0]["test_pred_dist"] and sum(lines[0]["test_pred_dist"]) == 3
    assert sum(lines[0]["train_pred_dist"]) == 4 and lines[0]["n_classes"] == 2
    pe.write_lines(tmp_path / "zebra" / "units" / "zebra__s50.jsonl", lines)
    pe.report_zebra(tmp_path)
    rep = (tmp_path / "zebra" / "report.md").read_text()
    assert "## zebra seed 50" in rep and "## zebra seed 51" in rep
    assert "zebra s50 allcaseF core fails (pre-adaptation test error 0.600)" in rep and "core best epoch 1 of 40 (early)" in rep
    assert "zebra s51" not in rep.split("## Reading")[1]
    assert "equals the recorded TrainResult.best_epoch in 8 of 8" in rep
    assert (tmp_path / "zebra" / "curves.csv").is_file()


def test_job_done_and_insert_report(tmp_path):
    base = {"part": "insert", "study": pe.STUDY, "model": "core", "task_type": "classification",
            "tool_version": pe.TOOL_VERSION, "status": "ok", "repro_diff": 0.0, "b_mean_identity_diff": 0.0,
            "b_nearest_identity_diff": 0.0, "a_nll": .3, "b_mean_nll": .2, "b_nearest_nll": .2, "c_nll": .4}
    lines = []
    for task, (wa, wb) in {"t1": (3, 1), "t2": (2, 2), "t3": (1, 2)}.items():
        for seed in pe.SEEDS:
            for arm in pe.ARMS:
                lines.append({**base, "arm": arm, "task": task, "seed": seed, "a_err": wa / 10, "a_wrong": wa,
                              "b_mean_err": wb / 10, "b_mean_wrong": wb, "b_nearest_err": wb / 10,
                              "b_nearest_wrong": wb, "c_err": (wa + 1) / 10, "c_wrong": wa + 1.0})
    dest = tmp_path / "insert" / "units" / "x__s50.jsonl"
    pe.write_lines(dest, lines)
    assert pe.job_done(dest)
    pe.write_lines(dest, lines + [{**lines[0], "status": "error"}])
    assert not pe.job_done(dest)
    pe.write_lines(dest, lines)
    pe.report_insert(tmp_path)
    import pandas as pd
    pool = pd.read_csv(tmp_path / "insert" / "pooled.csv")
    r = pool[(pool.arm == "allcaseF") & (pool.b == "b_mean_err")].iloc[0]
    assert (r.task_W, r.task_T, r.task_L) == (1, 1, 1) and (r.unit_W, r.unit_T, r.unit_L) == (3, 3, 3)
    assert r.gmr == pytest.approx(math.exp((math.log(1 / 3) + 0 + math.log(2)) / 3))
    c = pool[(pool.arm == "allcaseF") & (pool.b == "c_err")].iloc[0]
    assert (c.task_W, c.task_T, c.task_L) == (0, 0, 3)
    assert "Secondary: masked arm" in (tmp_path / "insert" / "report.md").read_text()


# ---------------------------------------------------------------- fixes after review (TOOL_VERSION 2)


def test_nearest_rule_averages_over_tied_cases_and_is_order_free():
    # cases 0.0 (A, b 0.1), 2.0 (B, b 0.5), 2.0 (A, b 0.9): the row 1.9 is tied between the two cases at 2.0
    m = make([[0.0], [2.0], [2.0]], [0, 1, 0], S=2, biases=[0.1, 0.5, 0.9])
    with torch.no_grad():
        m.glocal_weights[:] = T([[0.2, 0.8], [0.7, 0.3], [0.3, 0.7]])
    sets, dist = pe.nearest_stored(m, T([[1.9], [0.1]]), MEM)
    assert sorted(sets[0].tolist()) == [1, 2] and sets[1].tolist() == [0]
    bias, g, info = pe.new_case_params(m, T([[1.9], [0.1]]), T([0, 0], torch.long), "nearest", MEM)
    assert float(bias[0]) == pytest.approx(0.7) and torch.allclose(g[0], T([0.5, 0.5]))
    assert float(bias[1]) == pytest.approx(0.1) and torch.allclose(g[1], T([0.2, 0.8]))
    assert info["tied_row_share"] == 0.5 and info["max_ties"] == 2
    assert info["zero_dist_row_share"] == 0.0 and info["distinct_sources"] == 3
    assert info["distinct_source_sets"] == 2
    assert info["same_label_share"] == pytest.approx((0.5 + 1.0) / 2)
    # the same case base in another order gives the same new-case parameters
    p = make([[2.0], [2.0], [0.0]], [0, 1, 0], S=2, biases=[0.9, 0.5, 0.1])
    with torch.no_grad():
        p.glocal_weights[:] = T([[0.3, 0.7], [0.7, 0.3], [0.2, 0.8]])
    bias2, g2, _ = pe.new_case_params(p, T([[1.9], [0.1]]), T([0, 0], torch.long), "nearest", MEM)
    assert torch.allclose(bias, bias2) and torch.allclose(g, g2)


def test_nearest_rule_with_distances_clamped_to_zero():
    # negative feature weights: sum W (x - c)^2 < 0 for every pair, relu clamps it, every distance is exactly 0
    m = make([[0.0], [1.0], [3.0]], [0, 1, 1], biases=[0.0, 0.3, 0.6])
    with torch.no_grad():
        m.glocal_weightor.feature_weights.fill_(-1.0)
    bias, g, info = pe.new_case_params(m, T([[0.4], [2.0]]), T([0, 1], torch.long), "nearest", MEM)
    assert info["zero_dist_row_share"] == 1.0 and info["tied_row_share"] == 1.0
    assert info["max_ties"] == 3 and info["distinct_source_sets"] == 1
    assert torch.allclose(bias, T([0.3, 0.3]))  # mean over all three tied cases, not the first index (bias 0.0)
    line = pe.insert_measure(m, SimpleNamespace(X_val=T([[0.4], [2.0]]), y_val=T([0, 1], torch.long),
                                                X_test=T([[0.5]]), y_test=T([0], torch.long)), 50, MEM)
    assert line["b_nearest_zero_dist_row_share"] == 1.0 and line["b_nearest_max_ties"] == 3


def test_job_identity_by_arm_and_model(tmp_path):
    dest = tmp_path / "insert" / "units" / "x__s50.jsonl"
    ln = {"tool_version": pe.TOOL_VERSION, "status": "ok", "arm": "allcaseF"}
    pe.write_lines(dest, [{**ln, "model": "core"}, {**ln, "model": "F"}])
    both = [(arm, m) for arm in pe.ARMS for m in pe.MODELS]
    assert pe.job_done(dest, [("allcaseF", "core"), ("allcaseF", "F")]) and not pe.job_done(dest, both)
    merged = pe.merge_lines(dest, [{**ln, "arm": "maskedF", "model": "core"}, {**ln, "arm": "maskedF", "model": "F"}])
    pe.write_lines(dest, merged)
    assert pe.job_done(dest, both) and len(merged) == 4
    # a rerun of one pair replaces only that pair's line
    merged = pe.merge_lines(dest, [{**ln, "model": "F", "x": 1}])
    assert len(merged) == 4 and sum(x.get("x") == 1 for x in merged) == 1
    # old-version lines are not carried over
    pe.write_lines(dest, [{**ln, "model": "core", "tool_version": 1}])
    assert pe.merge_lines(dest, [{**ln, "model": "F"}]) == [{**ln, "model": "F"}]


def test_timing_job_keeps_retrieval_rows_when_pair_rf_fails(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    m = make(rng.normal(size=(20, 2)).tolist(), rng.integers(0, 2, 20).tolist())
    data = SimpleNamespace(X_test=T(rng.normal(size=(6, 2)).tolist()))

    def fake_unit_lines(root, task, seed, arms, mem, measure, part, models=pe.MODELS):
        return [{"arm": arms[0], "model": mo, "status": "ok", "tool_version": pe.TOOL_VERSION,
                 **measure(m, data, {"model": mo}, 0.0, {})} for mo in models]

    monkeypatch.setattr(pe, "unit_lines", fake_unit_lines)
    monkeypatch.setattr(pe, "pairrf_sources", lambda *a: ("bad", None, None, None, {}))
    task = pe.resolve_task("iris")
    lines = pe.timing_job(tmp_path, task, 50, tmp_path, MEM, 1, 0, ("F",), "x")
    rows = lines[0]["rows"]
    assert [r["kind"] for r in rows] == ["retrieval"] * 4 + ["pair_rf"]
    assert rows[-1]["pairrf_status"] == "error" and "pairrf_error" in rows[-1]
    assert rows[0]["n_single_queries"] == 6  # min(32, n_test)
    dest = tmp_path / "timing" / "units" / "iris__s50.jsonl"
    pe.write_lines(dest, lines)
    assert pe.job_done(dest, [("allcaseF", "F")]) and not pe.job_done(dest, [("allcaseF", "F")], redo_pairrf=True)


def test_no_val_gain_undefined_at_best_epoch_one():
    o = pe.history_summary(fake_core_history(40, 1), None, None, 1)
    assert o["core_best_epoch"] == 1 and o["core_best_no_val_gain"] is None
    assert o["core_run_val_gain"] == pytest.approx(0.3)  # max 0.8 over the run vs 0.5 at epoch 1
    h = fake_core_history(40, 20)
    for r in h:
        r["val_metric"] = 0.5
    o = pe.history_summary(h, None, None, 20)
    assert o["core_best_no_val_gain"] is True and o["core_run_val_gain"] == 0.0


def test_zebra_report_carries_post_adaptation_error(tmp_path):
    m = make([[0.0], [1.0], [2.0], [3.0]], [0, 1, 0, 1])
    data = SimpleNamespace(y_train=T([0, 1, 0, 1], torch.long), X_val=T([[0.2], [2.9]]), y_val=T([0, 1], torch.long),
                           X_test=T([[0.1], [1.1], [2.2]]), y_test=T([0, 1, 0], torch.long))
    lines = []
    for model in pe.MODELS:
        ln = {"part": "zebra", "arm": "allcaseF", "model": model, "task": "zebra", "task_type": "classification",
              "seed": 50, "tool_version": pe.TOOL_VERSION, "status": "ok", "recorded_test_err": 0.455,
              "failing": True}
        if model == "F":
            ln["recorded_test_err_post"] = 0.5
        ln.update(pe.history_summary(fake_core_history(42, 1), None, None, 1))
        ln.update(pe.zebra_measure(m, data, 0.0, MEM))
        lines.append(ln)
    pe.write_lines(tmp_path / "zebra" / "units" / "zebra__s50.jsonl", lines)
    pe.report_zebra(tmp_path)
    rep = (tmp_path / "zebra" / "report.md").read_text()
    assert "| allcaseF | F | 0.455 | 0.500 |" in rep and "| allcaseF | core | 0.455 | - |" in rep
    assert "pre-adaptation test error 0.455" in rep
    assert "with no validation gain over epoch 1" not in rep
    assert "max validation accuracy over the run minus epoch 1: 0.300" in rep
    assert "among the 0 with a core best epoch above 1" in rep
