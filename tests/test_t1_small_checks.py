"""tools/t1_small_checks.py on small synthetic inputs (no run root and no dataset is read; exploratory, our choice,
not a PI decision)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import allcase_pair_adapter as adapter  # noqa: E402
from model.t1.pairwise_adaptation import pair_features  # noqa: E402
from tools import t1_small_checks as sc  # noqa: E402


# --------------------------------------------------------------------------- tasks


def test_registry_has_29_tasks_and_names_resolve():
    reg = sc.task_registry()
    assert len(reg) == 29
    assert sum(t.startswith("classification__") for t in reg) == 14
    assert sc.resolve_task("digits", reg) == "classification__digits"
    assert sc.resolve_task("regression__body_fat", reg) == "regression__body_fat"


@pytest.mark.parametrize("name", ["nope", "classification__nope", "sel_fresh_x"])
def test_unknown_task_fails_loudly(name):
    with pytest.raises(SystemExit):
        sc.resolve_task(name)


def test_ambiguous_bare_name_fails():
    with pytest.raises(SystemExit, match="ambiguous"):
        sc.resolve_task("wine")  # classification__wine and regression__wine


def test_cli_unknown_task_exits_before_reading(tmp_path):
    with pytest.raises(SystemExit):
        sc.main(["dedup", "--tasks", "no_such_task", "--out", str(tmp_path)])
    assert not any(tmp_path.iterdir())


def test_dataset_dir_follows_the_qualified_flag():
    assert sc.dataset_dir("regression__wine") == "regression__wine"
    assert sc.dataset_dir("classification__digits") == "digits"
    assert sc.cbcdh_arm("regression__diabets") == "core"
    assert sc.cbcdh_arm("regression__wine") == "F"


# --------------------------------------------------------------------------- B3


def test_dup_stats_counts_and_mask():
    X_tr = np.array([[0.0, 1.0], [-0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [4.0, 5.0]], dtype=np.float32)
    y_tr = np.array([0, 0, 1, 1, 0])
    X_te = np.array([[0.0, 1.0], [4.0, 5.0], [9.0, 9.0], [9.0, 9.0]], dtype=np.float32)
    y_te = np.array([1, 1, 0, 0])
    st, mask = sc.dup_stats(X_tr, y_tr, X_te, y_te, X_val=np.array([[2.0, 3.0]], dtype=np.float32))
    assert mask.tolist() == [True, True, False, False]
    assert st["train_dup_groups"] == 2  # -0.0 counts as 0.0
    assert st["train_rows_in_dup_groups"] == 4 and st["train_extra_copies"] == 2
    assert st["train_dup_groups_label_conflict"] == 1  # rows 3 and 4
    assert st["test_rows_dup_in_train"] == 2
    assert st["test_rows_dup_in_train_label_conflict"] == 2  # test 0 (label 1 vs 0, 0) and test 1 (vs 1, 0)
    assert st["test_rows_dup_within_test"] == 2
    assert st["val_rows_dup_in_train"] == 1


def test_per_query_summary_and_reproduction():
    pred = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.3, 0.7]])
    y = np.array([0, 0, 1, 1])
    loss = sc.per_query(pred, y, "classification")
    assert loss.tolist() == [0, 1, 1, 0]
    s = sc.summarise_losses(loss, np.array([True, False, True, True]), "classification")
    assert (s["wrong"], s["wrong_nodup"], s["n_nodup"]) == (2, 1, 3)
    assert sc.reproduces(loss, 0.5, "classification")[0]
    assert not sc.reproduces(loss, 0.25, "classification")[0]
    r = sc.per_query(np.array([1.0, 2.0, 4.0]), np.array([1.0, 1.0, 1.0]), "regression")
    assert r.tolist() == [0.0, 1.0, 9.0]
    s = sc.summarise_losses(r, np.array([True, True, False]), "regression")
    assert math.isclose(s["err"], math.sqrt(10 / 3)) and math.isclose(s["err_nodup"], math.sqrt(0.5))
    assert sc.reproduces(r, math.sqrt(10 / 3), "regression")[0]
    assert sc._targets_equal(np.eye(2)[y], y, "classification")


def _line(task, kind, seed, methods):
    return {"task": task, "task_type": kind, "seed": seed, "methods": methods}


def test_dedup_compare_changes_with_the_subset():
    """A loses on the full test set only through queries that have a training duplicate: on the no-dup subset it ties."""
    lines = []
    for t in ("classification__a", "classification__b"):
        for s in sc.SEEDS:
            ok = lambda w, wn: {"status": "ok", "wrong": w, "n": 10, "err": w / 10, "n_nodup": 6,  # noqa: E731
                                "wrong_nodup": wn, "err_nodup": wn / 6}
            lines.append(_line(t, "classification", s, {"pairrf_F": ok(3, 1), "F_retrieval": ok(2, 1),
                                                         "knn": ok(2, 1), "rf": ok(2, 1), "catboost": ok(2, 1)}))
    all_, nodup, tasks = sc.dedup_cells(lines)
    rows = sc.dedup_compare(all_, nodup, tasks, sc.SEEDS)
    pick = {(r["subset"], r["scope"], r["A"], r["B"]): r for r in rows}
    assert pick["all_test", "all", "pairrf_F", "F_retrieval"]["wtl"] == "0/0/2"
    assert pick["no_dup_test", "all", "pairrf_F", "F_retrieval"]["wtl"] == "0/2/0"
    assert pick["all_test", "regression", "pairrf_F", "knn"]["tasks_paired"] == 0
    assert "p_holm" in pick["all_test", "all", "pairrf_F", "knn"]


# --------------------------------------------------------------------------- D1


def _fake_xy(kind, n=60, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if kind == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 3.0 * y
    else:
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_feature_terms_add_up_to_the_model_distance(kind):
    from model.common.core import CoreConfig
    from tools.t1_grid_search import nnknn_core_settings
    X, y = _fake_xy(kind)
    classes = 3 if kind == "classification" else 1
    cc = CoreConfig(task_type=kind, seed=7, epochs=1, patience=1, **nnknn_core_settings(
        dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=2, tau=0.5)))
    spec = dict(family="nnknn_ac", task=kind, classes=classes, seed=7, **af.SWITCHES["nnknn_ac"])
    Xt = torch.tensor(X[:50])
    yt = torch.tensor(y[:50])
    with contextlib.redirect_stdout(io.StringIO()):
        model = af.build(Xt, yt, cc, classes, spec)
    with torch.no_grad():  # make some effective weights negative, as trained cores have
        model.base.glocal_weightor.feature_weights[:, 0] = -500.0  # leaky slope keeps them negative
    W = af.effective_weights(model.base, model.weighting).detach().numpy()
    assert (W < 0).any()
    r = af.retrieval(model, torch.tensor(X[50:52]))
    for qi in range(2):
        qf = r["query_features"][qi].numpy()
        for c in range(0, 50, 7):
            got = sc.feature_contributions(W[c], qf, r["case_features"][c].numpy())
            assert got["distance"] == pytest.approx(float(r["distances"][qi, c]), rel=1e-4, abs=1e-5)
            assert got["negative_weights"] == int((W[c] < 0).sum())


def _context(kind, n=40, K=5, nq=6, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3)).astype(np.float32)
    if kind == "classification":
        lab = np.arange(n) % 3
        targets = np.eye(3)[lab]
        prior = targets.mean(0)
    else:
        targets = rng.normal(size=(n, 1))
        prior = None
    w_full = rng.random(size=(nq, n))
    w_full /= w_full.sum(1, keepdims=True)
    idx = np.argsort(-w_full, 1)[:, :K]
    w_raw = np.take_along_axis(w_full, idx, 1)
    total = w_full.sum(1)
    p0_all = w_full @ targets
    weights = w_raw / w_raw.sum(1, keepdims=True)
    part = dict(query_z=rng.normal(size=(nq, 3)).astype(np.float32), indices=idx, w_raw=w_raw, total=total,
                weights=weights, p0_all=p0_all, p0=(weights[..., None] * targets[idx]).sum(1))
    ctx = dict(task_type=kind, case_z=z, case_targets=targets, prior=prior, test=part)
    # a small pair forest on random pairs
    a, b = z[rng.integers(0, n, 300)], z[rng.integers(0, n, 300)]
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    if kind == "classification":
        f = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0)
        f.fit(pair_features(a, b), (a[:, 0] > b[:, 0]).astype(int))
    else:
        f = RandomForestRegressor(n_estimators=5, max_depth=3, random_state=0)
        f.fit(pair_features(a, b), a[:, 0] - b[:, 0])
    return f, ctx, part


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_anchor_corrections_add_up_to_predict_modes(kind):
    forest, ctx, part = _context(kind)
    ref = adapter.predict_modes(forest, ctx, part)
    for q in range(len(part["query_z"])):
        got = sc.anchor_corrections(forest, ctx, part, q)
        for mode in ("res", "ren"):
            np.testing.assert_allclose(got[mode].reshape(-1), ref[mode][q].reshape(-1), rtol=1e-10, atol=1e-12)


def test_failure_query_rule():
    final = np.array([[0.9, 0.1], [0.4, 0.6], [0.3, 0.7]])
    assert sc.failure_query(final, np.array([0, 0, 0]), "classification")[0] == 1
    assert sc.failure_query(final, np.array([0, 1, 1]), "classification")[0] == 1  # lowest true-class probability
    assert sc.failure_query(np.array([1.0, 3.0, -1.0]), np.array([0.0, 0.0, 1.0]), "regression")[0] == 1


# --------------------------------------------------------------------------- G6(a), G5


def _retain_frame():
    rows = []
    for t, base in (("classification__a", 0.80), ("classification__b", 0.90)):
        for s in (30, 31, 32):
            common = dict(task=t, seed=s, task_type="classification", K="0.2", ok=True, n_before=100,
                          fullmem_metric_pre=0.9, fullmem_loss_pre=0.3)
            # 100 test rows: the policy is one wrong answer worse on seed 30 of task a, the same elsewhere
            pm = base - (0.01 if (t, s) == ("classification__a", 30) else 0.0)
            rows.append({**common, "policy": "kcenter", "m": pm, "m_nofinetune": pm})
            rows.append({**common, "policy": "random", "m": base, "m_nofinetune": base})
    return pd.DataFrame(rows)


def test_tie_rules_differ_on_a_small_exact_difference():
    assert sc.verdict_tol(0.004, 0.005) == "tie" and sc.verdict_tol(-0.006, 0.005) == "loss"
    n_test = {(t, s): 100 for t in ("classification__a", "classification__b") for s in (30, 31, 32)}
    summary, changed = sc.tie_table({"allcase": _retain_frame()}, n_test, policies=("kcenter",))
    row = next(r for r in summary if r["metric"] == "m" and r["task_type"] == "classification")
    assert row["wtl_tol"] == "0/2/0" and row["wtl_exact"] == "0/1/1" and row["changed"] == 1
    assert {(c["task"], c["tol_rule"], c["exact_rule"]) for c in changed if c["metric"] == "m"} == {
        ("classification__a", "tie", "loss")}


def test_kcenter_metrics_and_jaccard():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(30, 2))
    D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1))
    kept = [0]  # farthest-point selection on D
    while len(kept) < 6:
        kept.append(int(np.argmax(D[:, kept].min(1))))
    m = sc.kcenter_metrics(D, kept)
    assert m["K"] == 6 and m["n"] == 30
    assert m["mean_pair_kept"] > m["mean_pair_deleted"]  # the centres are spread out
    cover = D[np.ix_([i for i in range(30) if i not in kept], kept)].min(1)
    assert m["radius"] == pytest.approx(cover.max()) and m["mean_cover"] == pytest.approx(cover.mean())
    assert sc.jaccard([1, 2, 3], [2, 3, 4]) == 0.5 and sc.jaccard([], []) == 1.0


# --------------------------------------------------------------------------- B2, C1 helpers, jobs


def test_restricted_endpoint_reproduces_the_recorded_pooling():
    if not sc.OCT_REPORT.is_file():
        pytest.skip("October report not present")
    rep = json.loads(sc.OCT_REPORT.read_text())
    tasks = {t["key"] for t in rep["tasks"]}
    for e in rep["primary"]["endpoints"].values():
        full = sc.restricted_endpoint(e, tasks, recompute_floor=False)
        assert full["gmr"] == pytest.approx(e["gmr"], abs=1e-9)
        assert full["p_one_sided"] == pytest.approx(e["p_one_sided"], abs=1e-9)


def test_b2_subcommand_end_to_end(tmp_path):
    if not sc.OCT_REPORT.is_file():
        pytest.skip("October report not present")
    with contextlib.redirect_stderr(io.StringIO()):
        code = sc.main(["b2", "--out", str(tmp_path)])
    assert code == 0
    comp = pd.read_csv(tmp_path / "b2" / "completeness.csv")
    assert (comp.status == "ok").all()
    b2 = pd.read_csv(tmp_path / "b2" / "b2.csv")
    assert set(b2.scope) == {"openml14", "openml14_legacy", "openml14_transfer"}
    assert (b2[b2.scope == "openml14"].k == 14).all()


def test_verify_dump_flags_missing_and_stale(tmp_path):
    from tools import t1_paper_main_table as tpm
    unit = tmp_path / "t1" / "s" / "u"
    unit.mkdir(parents=True)
    (unit / "events.out.tfevents.1.host").write_bytes(b"x")
    key = tpm.cache_key(unit, "s/u")
    lines = [{"rel": "s/u", "cache_key": key}, {"rel": "s/gone", "cache_key": "k"}, {"kind": "meta"}]
    assert sc.verify_dump(lines, tmp_path / "t1") == [{"rel": "s/gone", "status": "missing_in_runs"}]
    (unit / "events.out.tfevents.1.host").write_bytes(b"xy")
    assert {b["status"] for b in sc.verify_dump(lines, tmp_path / "t1")} == {"missing_in_runs", "stale_dump_line"}


def test_pairrf_f_lines_uses_the_core_arm_on_diabets():
    lines = [{"kind": "pairrf", "status": "complete", "method": "pairrf_F", "task": "regression__wine", "seed": 50},
             {"kind": "pairrf", "status": "complete", "method": "pairrf_core", "task": "regression__wine", "seed": 50},
             {"kind": "pairrf", "status": "complete", "method": "pairrf_core", "task": "regression__diabets", "seed": 51},
             {"kind": "pairrf", "status": "running", "method": "pairrf_F", "task": "regression__yacht", "seed": 50}]
    out = sc.pairrf_f_lines(lines, (50, 51, 52))
    assert set(out) == {("regression__wine", 50), ("regression__diabets", 51)}
    assert out["regression__wine", 50]["method"] == "pairrf_F"


def test_completeness_exit_code(tmp_path):
    with contextlib.redirect_stderr(io.StringIO()):
        assert sc.completeness(tmp_path, [{"part": "p", "item": "i", "status": "ok", "detail": ""}]) == 0
        bad = [{"part": "p", "item": "i", "status": "missing", "detail": ""}]
        assert sc.completeness(tmp_path, bad) == 2
        assert sc.completeness(tmp_path, bad, allow_missing=True) == 0
    assert (tmp_path / "completeness.csv").is_file()


def test_jobs_file(tmp_path):
    out = tmp_path / "jobs.jsonl"
    with contextlib.redirect_stderr(io.StringIO()):
        assert sc.main(["jobs", "--out", str(out)]) == 0
    jobs = [json.loads(x) for x in out.read_text().splitlines()]
    assert [j["name"] for j in jobs] == ["smallchk_maintable", "smallchk_dedup", "smallchk_explain",
                                         "smallchk_retain_ties", "smallchk_kcenter", "smallchk_b2", "smallchk_report"]
    for j in jobs:
        assert {"name", "cwd", "argv", "log", "est_seconds", "mem_gb"} <= set(j)
        assert j["cwd"] == "/mnt/largedata/NN-KNN/neural-cbr" and j["argv"][0] == "/mnt/largedata/NN-KNN/.venv/bin/python"
        assert j["log"].startswith("/mnt/largedata/NN-KNN/logs/small_checks_20261207/")
        assert j["est_seconds"] > 0 and j["mem_gb"] > 0
