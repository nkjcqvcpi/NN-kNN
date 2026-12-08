"""Interpretability evidence on recorded units (tools/t1_explain_eval.py), on small synthetic data and recorded units made
in a temporary run root (no dataset is read; exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests"))

from model.t1 import allcase_pair_adapter as adapter  # noqa: E402
from model.t1 import data as data_module  # noqa: E402
from model.t1 import insert_clean as ic  # noqa: E402
from tools import t1_explain_eval as ee  # noqa: E402
from tools import t1_fix_pairrf as fx  # noqa: E402
from tools import t1_insert_clean as itc  # noqa: E402
import test_t1_fix_pairrf as tfx  # noqa: E402
import test_t1_insert_clean as tic  # noqa: E402

SEEDS = (50, 51)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


# --------------------------------------------------------------------------- recorded units in a temporary run root


def _setup(monkeypatch, tmp_path, task, stem, seeds=SEEDS, recorded=None):
    """Recorded ac and acft cores (grid trial path), the ac adapter (insert_clean arm full) and the acft adapter
    (tools/t1_fix_pairrf) for each seed, with seeded splits of one fake dataset."""
    from model.common.artifacts import config_id
    root = tmp_path / "runs"
    root.mkdir(exist_ok=True)
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    X, y = tic._fake_xy(task, n=100)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    fulls = {s: data_module.make_splits("fake", task, s, test_frac=.2, val_frac=.2) for s in seeds}
    cfg = tic._patch_task(monkeypatch, stem, fulls[seeds[0]])
    monkeypatch.setattr(itc, "load_data", lambda st, seed: fulls[int(seed)])
    p_fx, p_other = dict(cfg["params"], tau=1.0), dict(cfg["params"], tau=2.0)
    monkeypatch.setattr(fx, "acft_config", lambda s: dict(candidates={config_id(p_fx): p_fx,
                                                                      config_id(p_other): p_other}, tau_grid=[1., 2.]))
    for s in (seeds if recorded is None else recorded):
        tic._record_full_core(stem, fulls[s], cfg, s)
        tfx._record(stem, fulls[s], fx.FIX, p_fx, s, fx.SOURCE_STUDY)
        with _quiet():
            itc.run_split(fx.INS_STUDY, stem, s, arms=("full",))
            fx.run_split(fx.DEFAULT_STUDY, stem, s)
    return root, fulls


@pytest.mark.parametrize("task,stem", [("classification", "classification__iris"), ("regression", "regression__yacht")])
def test_end_to_end_checks_idempotence_and_report(monkeypatch, tmp_path, task, stem):
    root, fulls = _setup(monkeypatch, tmp_path, task, stem)
    out = tmp_path / "res"
    args = ["run", "--tasks", stem, "--seeds", *map(str, SEEDS), "--out", str(out), "--runs", str(root)]
    with _quiet():
        assert ee.main(args) == 0
    u = json.loads(ee.unit_path(out, stem).read_text())
    assert u["status"] == ee.STATUS and set(u["seeds"]) == {"50", "51"}
    for s in SEEDS:
        y = fulls[s].y_test.numpy()
        for core in ee.CORES:
            c = u["seeds"][str(s)]["cores"][core]
            tr = c["trunc"]
            # k = all is the recorded metric; the float64 path agrees with the model and the recorded predictions
            assert c["path_ret_max_diff"] < 1e-5 and c["path_rf_max_diff"] < 1e-4 and c["adapter_repro_diff"] < 1e-5
            assert tr["ret"]["all"]["err"] == pytest.approx(c["recorded_err"], rel=1e-5, abs=1e-9)
            assert tr["n_queries"] == len(y) and set(tr["ret"]) == {*map(str, tr["ks"]), "all"}
            assert all(k < tr["n_cases"] for k in tr["ks"]) and c["adapter_K"] == 10
            dl = c["deletion"]
            assert set(dl) == {f"{p}_m{m}" for p in ("ret", "rf") for m in ee.MS}
            assert dl["ret_m1"]["d_random"]["n"] == len(y) and not c["deletion_subset"]
            assert {"d_random", "d_bottom", "d_nearest"} <= set(dl["rf_m5"])
            assert 0 <= c["bias"]["not_nearest_share"] <= c["bias"]["bias_decides_incl_ties_share"] <= 1
            g = c["geometry"]
            if core == "acft":
                assert g["w_neg_entry_share"] == 0.0 and g["clipped_share"] == 0.0  # glocal_fix weights are positive
        w = u["seeds"][str(s)]["within"]
        assert 0 <= w["jaccard1"] <= 1 and -1 <= w["spearman"]["mean"] <= 1
    for core in ee.CORES:
        (x,) = u["cross_seed"][core]
        common = np.intersect1d(fulls[50].meta["split_indices"]["test"], fulls[51].meta["split_indices"]["test"])
        assert x["n_common_queries"] == len(common) and x["test_identical"] is False
        if len(common):
            assert x["computable"] and 0 <= x["raw_jaccard10"] <= 1
    # a rerun recomputes nothing
    outbuf = io.StringIO()
    with contextlib.redirect_stdout(outbuf):
        assert ee.main(args) == 0
    assert "[recorded]" in outbuf.getvalue()
    # another settings set is refused without --force
    monkeypatch.setattr(ee, "N_RANDOM", 3)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()) as err:
        assert ee.main(args) == 2
    assert "other settings" in err.getvalue()
    monkeypatch.setattr(ee, "N_RANDOM", 10)
    # report (one task; the other protocol task is missing -> non-zero, files still written)
    other = "regression__yacht" if stem.startswith("classification") else "classification__iris"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        rc = ee.main(["report", "--tasks", stem, other, "--seeds", *map(str, SEEDS), "--out", str(out)])
    assert rc == 2
    md = (out / "report.md").read_text()
    assert "not a PI decision" in md and f"missing: 1 ({other})" in md
    rows = list(csv.DictReader(open(out / "trunc_cmp.csv")))
    assert {(r["core"], r["pipeline"]) for r in rows} == {(c, p) for c in ee.CORES for p in ("ret", "rf")}
    faith = list(csv.DictReader(open(out / "faith_cmp.csv")))
    fam = [r for r in faith if r["core"] == "ac" and r["pipeline"] == "ret" and r["scope"] == "all"]
    assert len(fam) == 9 and all(r["tasks"] == "1" for r in fam)
    assert {r["comparator"] for r in fam} == set(ee.COMPS) and all(r["pooled_stat"] == "d_z" for r in fam)
    one = "classification" if stem.startswith("classification") else "regression"
    assert all(r["pooled_stat"] == "d_mean" for r in faith if r["scope"] == one)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert ee.main(["report", "--tasks", stem, "--seeds", *map(str, SEEDS), "--out", str(out)]) == 0


def test_tool_path_mismatch_is_fatal(monkeypatch, tmp_path):
    stem = "regression__yacht"
    root, fulls = _setup(monkeypatch, tmp_path, "regression", stem)
    real = ee.truncation

    def off(*a, **k):  # a wrong float64 path: every retrieval prediction shifted
        tr = real(*a, **k)
        tr["full_ret"] = tr["full_ret"] + 0.01
        return tr
    monkeypatch.setattr(ee, "truncation", off)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()) as err:
        rc = ee.main(["run", "--tasks", stem, "--seeds", *map(str, SEEDS), "--out", str(tmp_path / "r"),
                      "--runs", str(root)])
    assert rc == 2 and "this tool's path differs" in err.getvalue()
    assert not ee.unit_path(tmp_path / "r", stem).exists()


def test_path_check_bounds():
    ref = np.array([[100.0], [-3.0]])
    assert ee.path_check("x", ref + 5e-4, ref, "regression", 1e-5) == pytest.approx(5e-4)  # relative: 1e-5 x 100
    with pytest.raises(AssertionError):
        ee.path_check("x", ref + 2e-3, ref, "regression", 1e-5)
    p = np.array([[0.3, 0.7]])
    with pytest.raises(AssertionError):
        ee.path_check("x", p + 2e-5, p, "classification", 1e-5)


def test_missing_recorded_adapter_fails_loudly(monkeypatch, tmp_path):
    stem = "classification__iris"
    root, fulls = _setup(monkeypatch, tmp_path, "classification", stem, recorded=(50,))
    with _quiet(), contextlib.redirect_stderr(io.StringIO()) as err:
        rc = ee.main(["run", "--tasks", stem, "--seeds", "50", "51", "--out", str(tmp_path / "r"),
                      "--runs", str(root)])
    assert rc == 2 and "FAILED" in err.getvalue() and not ee.unit_path(tmp_path / "r", stem).exists()


def test_unknown_task_fails_loudly(tmp_path):
    with pytest.raises(SystemExit, match="unknown task 'nosuch'"):
        ee.main(["run", "--tasks", "nosuch", "--out", str(tmp_path)])


# --------------------------------------------------------------------------- pure parts against the reference paths


def _trained(monkeypatch, tmp_path, task):
    full = tic._split(monkeypatch, task, n=100)
    m, cc = tic._built(full)
    with _quiet():
        ic.train(m, full.X_train, full.y_train, full.X_val, full.y_val, cc)
    ctx = adapter.build_context(ic.Retriever(m), full, 10)
    from model.t1.alternative_adaptation import retrieved_pairs
    from model.t1.pairwise_training import fit_forest
    from model.common import tracking
    from model.t1 import records
    with tracking.open_run(records.key("explain_test", "forest", "s50"), config={"t": task}, root=tmp_path) as run:
        forest, _ = fit_forest(ctx, retrieved_pairs(ctx), itc.heuzi_pair()["l0"], seed=50, run=run)
        run.log_record("row", {"ok": 1})
    return full, m.eval(), ctx, forest


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("mode", ["res", "ren"])
def test_reduced_case_base_equals_without_cases_and_extend_context(monkeypatch, tmp_path, task, mode):
    full, m, ctx, forest = _trained(monkeypatch, tmp_path, task)
    A = ee.core_arrays(m)
    X = full.X_test
    s = ee.scores_of(m, X)
    n = A["n"]
    # (a) nothing removed: rf_from_values reproduces predict_modes on the context
    part = ctx["test"]
    vals = ee.pair_values(forest, task, part["query_z"], ctx["case_z"], part["indices"])
    want = adapter.predict_modes(forest, ctx, part)[mode]
    got = ee.rf_from_values(task, mode, vals, A["Y"][part["indices"]], part["w_raw"] / part["total"][:, None],
                            part["p0_all"], ctx.get("prior"))
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)  # share = w_raw / total (float32 total ~ 1)
    # (b) the same cases removed for every query = a compacted case base through extend_context
    keep = np.ones(n, dtype=bool)
    keep[[0, 3, 7, 11]] = False
    small = ic.without_cases(m, keep)
    ext = ic.extend_context(ctx, small, X, full.y_test)
    ref_ret = ext["test"]["p0_all"]
    ref_rf = adapter.predict_modes(forest, ext, ext["test"])[mode]
    order = ee.order_of(s)
    L = 20
    vals_l = ee.pair_values(forest, task, part["query_z"], ctx["case_z"], order[:, :L])
    removed = np.broadcast_to(~keep, s.shape).copy()
    p0, rf = ee.removed_prediction(s, A["Y"], task, removed, order[:, :L], vals_l, 10, mode, ctx.get("prior"))
    np.testing.assert_allclose(p0, ref_ret, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(rf, ref_rf, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_truncation_on_a_hand_model(monkeypatch, task):
    labels = [0, 1, 0, 1, 1] if task == "classification" else [0.0, 1.0, 2.0, 3.0, 4.0]
    m = tic._hand_model([[0.0], [1.0], [2.0], [3.0], [4.0]], labels, [0.0, 0.0, 0.0, 0.0, 0.0], task=task)
    X = torch.tensor([[0.1], [3.2]])
    y = np.array([0, 1]) if task == "classification" else np.array([0.0, 3.0], dtype=np.float32)
    tr = ee.truncation(m, X, y, None, ks=(1, 2, 3, 10))
    assert tr["ks"] == [1, 2, 3]  # k >= the case count is the all-case prediction
    if task == "classification":
        assert tr["ret"]["1"]["wrong"] == 0  # top-1 = the nearest case (equal biases)
    else:
        assert tr["ret"]["1"]["err"] == pytest.approx(math.sqrt(((0 - 0) ** 2 + (3 - 3) ** 2) / 2))
    np.testing.assert_allclose(tr["full_ret"].reshape(2, -1), ic.predict(m, X).reshape(2, -1), rtol=1e-5, atol=1e-6)
    # mass: 5 cases, tau 1, |x - c|: the 90% set is several cases
    assert 1 <= tr["mass50_median"] <= tr["mass90_median"] <= 5


def test_bias_decides_and_geometry_on_hand_models():
    # case 2 has a large bias: it wins the query 0.1 although case 0 is nearer
    m = tic._hand_model([[0.0], [1.0], [5.0]], [0, 1, 0], [0.0, 0.0, 10.0])
    b = ee.bias_decides(m, torch.tensor([[0.1], [4.9]]))
    assert b["not_nearest"] == 1 and b["bias_margin_mean"] == pytest.approx(10.0)
    assert b["distance_margin_mean"] == pytest.approx(4.8, rel=1e-5) and b["top1_distance_rank_median"] == 2.0
    # equal weight rows: D symmetric, metric on a line
    g = ee.case_geometry(m, 50, n_triples=1000)
    assert g["asym_max"] == pytest.approx(0.0, abs=1e-6) and g["w_neg_entry_share"] == 0.0
    assert g["triangle_violation_share"] == 0.0 and g["clipped_share"] == 0.0
    # per-case weights differ (G rows): asymmetric; a negative row clips to zero
    m2 = tic._hand_model([[0.0], [1.0], [5.0]], [0, 1, 0], [0.0, 0.0, 0.0], G=[[1.0], [4.0], [-1.0]])
    g2 = ee.case_geometry(m2, 50, n_triples=1000)
    assert g2["asym_max"] > 0.5 and g2["w_cases_any_neg_share"] == pytest.approx(1 / 3)
    assert g2["clipped_share"] == pytest.approx(2 / 6) and g2["zero_share"] == pytest.approx(2 / 6)


def test_deletion_orders_and_random_draws():
    from model.t1.faithfulness import random_orders
    rng = np.random.default_rng(0)
    s = rng.normal(size=(7, 30)) * 3
    Y = np.eye(3)[rng.integers(0, 3, 30)]
    res, full = ee.deletion(s, Y, "classification", 50, None, None, ms=(1, 5), n_random=4)
    assert set(res) == {"ret_m1", "ret_m5"}
    # top-1 removal by hand
    w = np.exp(s - s.max(1, keepdims=True))
    p_full = (w @ Y) / w.sum(1, keepdims=True)
    top = s.argmax(1)
    w2 = w.copy()
    w2[np.arange(7), top] = 0
    p2 = (w2 @ Y) / w2.sum(1, keepdims=True)
    c0 = p_full.argmax(1)
    drop = p_full[np.arange(7), c0] - p2[np.arange(7), c0]
    assert res["ret_m1"]["top_mean"] == pytest.approx(drop.mean())
    # random: the mean over the same draws as random_orders(seed)
    acc = np.zeros(7)
    for o in random_orders(7, 30, 4, 50, 5):
        w3 = w.copy()
        w3[np.arange(7), o[:, 0]] = 0
        p3 = (w3 @ Y) / w3.sum(1, keepdims=True)
        acc += p_full[np.arange(7), c0] - p3[np.arange(7), c0]
    assert res["ret_m1"]["random_mean"] == pytest.approx((acc / 4).mean())
    d = res["ret_m1"]["d_random"]
    assert d["mean"] == pytest.approx(drop.mean() - (acc / 4).mean()) and d["n"] == 7
    assert "nearest_mean" not in res["ret_m1"]
    # nearest by learned distance: remove the case of smallest distance (ties by index)
    dist = rng.uniform(size=(7, 30))
    res2, _ = ee.deletion(s, Y, "classification", 50, None, None, ms=(1,), n_random=0, dist=dist)
    w4 = w.copy()
    w4[np.arange(7), dist.argmin(1)] = 0
    p4 = (w4 @ Y) / w4.sum(1, keepdims=True)
    near = p_full[np.arange(7), c0] - p4[np.arange(7), c0]
    assert res2["ret_m1"]["nearest_mean"] == pytest.approx(near.mean())
    assert res2["ret_m1"]["d_nearest"]["mean"] == pytest.approx(drop.mean() - near.mean())


def test_overlap_and_spearman():
    a = np.array([[3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 3.0]])
    o = ee.overlap(a, a.copy(), ks=(1, 2))
    assert o == {"jaccard1": 1.0, "jaccard2": 1.0}
    o = ee.overlap(a, -a, ks=(2,))
    assert o["jaccard2"] == 0.0
    assert ee.spearman_rows(a, -a)["mean"] == pytest.approx(-1.0)
    # ids: the same dataset rows in another column order
    assert ee.overlap(a[:, ::-1], a, ids_a=[3, 2, 1, 0], ids_b=[0, 1, 2, 3], ks=(1,))["jaccard1"] == 1.0


def test_query_subset_is_the_f1_rule():
    rows = ee.query_subset(5000, 50)
    assert len(rows) == ee.MAX_QUERIES and np.all(np.diff(rows) > 0)
    want = np.sort(np.random.default_rng([50, 20261130]).choice(5000, 2000, replace=False))
    assert np.array_equal(rows, want) and np.array_equal(ee.query_subset(30, 50), np.arange(30))


def test_explanation_size_rule():
    def unit(kind, errs):
        tr = {"ret": {k: dict(err=e, wrong=(int(e * 10) if kind == "classification" else None), n=10)
                      for k, e in errs.items()}}
        return {"task_type": kind, "seeds": {"50": {"cores": {"ac": {"trunc": tr}}}}}
    errs = {"1": 0.5, "2": 0.2, "3": 0.3, "5": 0.2, "10": 0.2, "20": 0.2, "50": 0.2, "100": 0.2, "all": 0.2}
    sz = ee.explanation_size({"t": unit("classification", errs)}, "ac", "ret", [50], 0.01)
    assert sz["t"] == ("2", "5")
    sz = ee.explanation_size({"t": unit("regression", dict(errs, **{"2": 0.2019}))}, "ac", "ret", [50], 0.01)
    assert sz["t"] == ("2", "5")


def test_jobs_cover_every_task_once(tmp_path):
    with contextlib.redirect_stderr(io.StringIO()):
        assert ee.main(["jobs", "--groups", "6", "--out-dir", str(tmp_path)]) == 0
    j1 = [json.loads(x) for x in (tmp_path / "jobs_1.jsonl").read_text().splitlines()]
    j2 = [json.loads(x) for x in (tmp_path / "jobs_2.jsonl").read_text().splitlines()]
    tasks = [t for j in j1 for t in j["argv"][j["argv"].index("--tasks") + 1:]]
    assert sorted(tasks) == sorted(itc.TASKS) and len(j1) == 6 and len(j2) == 1
    for j in j1 + j2:
        assert set(j) == {"name", "cwd", "argv", "log", "est_seconds", "mem_gb"}
        assert j["cwd"] == "/mnt/largedata/NN-KNN/neural-cbr" and j["log"].startswith("/mnt/largedata/NN-KNN/logs/")
