"""tools/t1_per_task_analysis.py on small synthetic inputs (no run root and no dataset is read; exploratory, our choice,
not a PI decision)."""
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from scipy import stats

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from model.t1 import allcase_fix as af  # noqa: E402
from tools import t1_per_task_analysis as pta  # noqa: E402


# --------------------------------------------------------------------------- profile


def test_raw_profile_dataframe_counts_cardinality_missing_and_shape():
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.lognormal(sigma=2.0, size=n),
                       "c": rng.integers(0, 3, n).astype(float),
                       "colour": rng.choice(["r", "g", "b"], n), "city": rng.choice([f"c{i}" for i in range(12)], n)})
    df.loc[:9, "a"] = np.nan  # 10 missing of 5 * 200 cells
    p = pta.raw_profile(df)
    assert (p["d_raw"], p["n_numeric"], p["n_categorical"]) == (5, 3, 2)
    assert p["cat_card_max"] == 12 and p["cat_card_mean"] == pytest.approx(7.5)
    assert p["missing_share"] == pytest.approx(10 / 1000)
    assert p["num_lowcard_share"] == pytest.approx(1 / 3)  # column c
    assert p["num_heavy_share"] == pytest.approx(1 / 3)  # the log-normal column
    skews = [abs(stats.skew(df["a"].dropna())), abs(stats.skew(df["b"])), abs(stats.skew(df["c"]))]
    assert p["num_abs_skew_mean"] == pytest.approx(np.mean(skews))


def test_raw_profile_array_and_constant_column():
    X = np.column_stack([np.arange(20.0), np.ones(20)])
    p = pta.raw_profile(X)
    # an array loader has already encoded its categoricals: the counts are unknown, not 0
    assert p["d_raw"] == 2 and p["cat_known"] == 0
    assert all(math.isnan(p[k]) for k in ("n_numeric", "n_categorical", "cat_card_max", "cat_card_mean"))
    assert p["num_skew_excluded"] == 1 and p["num_heavy_share"] == 0.0
    assert p["num_lowcard_share"] == pytest.approx(0.5)


def test_preprocessed_profile_binary_share_and_pca():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(100, 2))
    X = np.column_stack([z[:, 0], z[:, 1], z[:, 0] + z[:, 1], (z[:, 0] > 0).astype(float)])
    p = pta.preprocessed_profile(X)
    assert p["d_pre"] == 4 and p["binary_share"] == pytest.approx(0.25)
    assert p["pca90"] <= 3 and p["pca90_frac"] == pytest.approx(p["pca90"] / 4)
    assert pta.pca_components(np.column_stack([z[:, 0], 2 * z[:, 0]])) == 1


def test_loo_1nn_disagreement_exact_and_duplicates():
    X = np.array([[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]])
    y = np.array([0, 0, 0, 1, 1, 1])
    assert pta.loo_1nn_disagreement(X, y) == 0.0
    y2 = y.copy()
    y2[1] = 1  # row 1's neighbours (0, 2) disagree and rows 0 and 2 have row 1 as nearest
    assert pta.loo_1nn_disagreement(X, y2) == pytest.approx(3 / 6)
    # an exact duplicate is the nearest other row, never the row itself; ties go to the lowest index (row 2 -> row 0)
    Xd = np.array([[0.0], [0.0], [5.0]])
    assert pta.loo_1nn_disagreement(Xd, np.array([0, 1, 0])) == pytest.approx(2 / 3)
    assert pta.loo_1nn_disagreement(Xd, np.array([0, 1, 1])) == pytest.approx(1.0)
    assert pta.loo_1nn_disagreement(X, y2, chunk=2) == pytest.approx(3 / 6)  # chunking does not change it


def test_target_profile():
    c = pta.target_profile(np.array([0, 0, 0, 1]), "classification")
    assert c == {"n_classes_train": 2, "majority_share": 0.75}
    r = pta.target_profile(np.array([1.0, 1.0, 2.0, 3.0]), "regression")
    assert r["y_repeat_share"] == pytest.approx(0.25)
    assert r["y_skew"] == pytest.approx(stats.skew([1.0, 1.0, 2.0, 3.0]))


def test_concentration():
    c = pta.concentration([8, 1, 1, 0, 0, 0, 0, 0, 0, 0])
    assert c["top_share"] == pytest.approx(0.8) and c["n_mass"] == 2 and c["n_mass_frac"] == pytest.approx(0.2)
    assert math.isnan(pta.concentration([0, 0])["top_share"])


def test_rf_importance_finds_the_informative_feature():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 10))
    y = (X[:, 3] > 0).astype(int)
    imp = pta.rf_importance(X, y, "classification", seed=0, threads=1, trees=50)
    assert int(np.argmax(imp)) == 3 and pta.concentration(imp)["top_share"] > 0.4
    np.testing.assert_allclose(imp, pta.rf_importance(X, y, "classification", seed=0, threads=1, trees=50))


def _fake_data(kind="classification", n=60, seed=0, val=20, test=20, max_rows=None):
    rng = np.random.default_rng(seed)
    N = n + val + test
    df = pd.DataFrame({"x1": rng.normal(size=N), "x2": rng.normal(size=N), "cat": rng.choice(["a", "b"], N)})
    Xp = np.column_stack([df.x1, df.x2, (df.cat == "a").astype(float), (df.cat == "b").astype(float)]).astype(np.float32)
    Xp[1] = Xp[0]  # one duplicated training row
    Xp[n] = Xp[0]  # a validation duplicate
    Xp[n + val] = Xp[0]  # a test duplicate
    y = (df.x1 > 0).astype(np.int64).to_numpy() if kind == "classification" else df.x1.to_numpy().astype(np.float32)
    idx = {"train": list(range(n)), "validation": list(range(n, n + val)), "test": list(range(n + val, N)),
           "maintenance": []}
    data = SimpleNamespace(task_type=kind, X_train=torch.tensor(Xp[:n]), y_train=torch.tensor(y[:n]),
                           X_val=torch.tensor(Xp[n:n + val]), y_val=torch.tensor(y[n:n + val]),
                           X_test=torch.tensor(Xp[n + val:]), y_test=torch.tensor(y[n + val:]),
                           num_classes=2 if kind == "classification" else None, meta={"split_indices": idx})
    return data, df


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_profile_split_numbers(kind):
    data, df = _fake_data(kind)
    prof, imp = pta.profile_split(data, df, ["cat"], seed=3, threads=1, max_train=None)
    assert (prof["n_train"], prof["n_val"], prof["n_test"], prof["n_rows"]) == (60, 20, 20, 100)
    assert prof["n_train_precap"] == 60 and prof["capped"] == 0 and prof["cap_fraction"] == 1.0
    assert (prof["d_raw"], prof["n_categorical"], prof["cat_card_max"], prof["d_pre"]) == (3, 1, 2, 4)
    assert prof["binary_share"] == pytest.approx(0.5) and prof["n_over_d"] == pytest.approx(15.0)
    assert prof["test_dup_share"] == pytest.approx(1 / 20) and prof["train_dup_share"] == pytest.approx(1 / 60)
    assert len(imp) == 4 and prof["rf_n90"] <= 4
    if kind == "classification":
        assert prof["n_classes"] == 2 and 0.0 <= prof["loo1nn_disagree"] <= 1.0
    else:
        assert "y_skew" in prof and "loo1nn_disagree" not in prof


def test_profile_split_flags_a_capped_case_base():
    data, df = _fake_data(n=60)
    # pretend the training side was 160 rows and the cap kept 60: the raw table has 100 more rows
    big = pd.concat([df, df], ignore_index=True)
    prof, _ = pta.profile_split(data, big, ["cat"], seed=0, threads=1, max_train=60)
    assert prof["n_train_precap"] == 160 and prof["capped"] == 1 and prof["cap_fraction"] == pytest.approx(60 / 160)


# --------------------------------------------------------------------------- core diagnostics


def test_mass_counts():
    w = torch.tensor([[0.6, 0.3, 0.1, 0.0], [0.25, 0.25, 0.25, 0.25]])
    c50, c90 = pta.mass_counts(w)
    assert c50.tolist() == [1, 2] and c90.tolist() == [2, 4]


def _model(kind, n=50, d=3, rep="raw", seed=7):
    from model.common.core import CoreConfig
    from tools.t1_grid_search import nnknn_core_settings
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n + 10, d)).astype(np.float32)
    if kind == "classification":
        y = (np.arange(n + 10) % 3).astype(np.int64)
        X[:, 0] += 3.0 * y
    else:
        y = (X[:, 0] - 0.5 * X[:, 1]).astype(np.float32)
    classes = 3 if kind == "classification" else 1
    cc = CoreConfig(task_type=kind, seed=seed, epochs=1, patience=1, **nnknn_core_settings(
        dict(pre_topk_mask=False, representation=rep, top_k=10, lr_case=0.01, glocal_fw_set_num=2, tau=0.5)))
    spec = dict(family="nnknn_ac", task=kind, classes=classes, seed=seed, **af.SWITCHES["nnknn_ac"])
    with contextlib.redirect_stdout(io.StringIO()):
        model = af.build(torch.tensor(X[:n]), torch.tensor(y[:n]), cc, classes, spec)
    return model, torch.tensor(X[:n]), torch.tensor(y[:n]), torch.tensor(X[n:])


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_stream_stats_reproduces_predict_and_leaves_one_out(kind):
    model, Xtr, ytr, Xq = _model(kind)
    s = pta.stream_stats(model, Xq)
    np.testing.assert_allclose(s["pred"], af.predict(model, Xq), rtol=1e-5, atol=1e-6)
    assert (s["c50"] <= s["c90"]).all() and (s["c90"] <= model.case_count()).all()
    loo = pta.stream_stats(model, Xtr, query_case_ids=np.arange(len(Xtr)))
    r = af.retrieval(model, Xtr, query_case_ids=np.arange(len(Xtr)))
    np.testing.assert_allclose(loo["pred"], model.aggregate(r["weights"]).numpy(), rtol=1e-5, atol=1e-6)
    assert float(r["weights"].diagonal().abs().max()) == 0.0  # the query's own case has no weight
    assert np.all(np.isfinite(loo["neff"])) and (loo["neff"] >= 1 - 1e-6).all()


def test_weight_profile_rho_only_on_input_features():
    W = np.array([[3.0, 1.0, 0.1], [3.0, 1.0, 0.1]])
    wp = pta.weight_profile(W, np.array([0.7, 0.2, 0.1]), mlp=False)
    assert wp["rho_w_rf"] == pytest.approx(1.0) and wp["w_dims"] == 3 and wp["w_n90"] == 2
    assert wp["w_n90_frac"] == pytest.approx(2 / 3) and math.isnan(wp["w_emb_n90_frac"])
    mlp = pta.weight_profile(W, np.array([0.7, 0.2, 0.1]), mlp=True)
    # embedding units are not input features: no input-feature concentration and no rho on MLP tasks
    assert math.isnan(mlp["rho_w_rf"]) and math.isnan(mlp["w_n90_frac"]) and math.isnan(mlp["w_top10_share"])
    assert mlp["w_emb_n90_frac"] == pytest.approx(2 / 3) and mlp["w_n90"] == 2
    assert math.isnan(pta.weight_profile(W, np.array([0.5, 0.5]), mlp=False)["rho_w_rf"])  # dims differ


# --------------------------------------------------------------------------- statistics


def test_spearman_matches_scipy_and_handles_constants():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=20), rng.normal(size=20)
    b[:5] = b[0]  # ties
    assert pta.spearman(a, b) == pytest.approx(stats.spearmanr(a, b).statistic)
    assert math.isnan(pta.spearman([1, 1, 1, 1], [1, 2, 3, 4]))
    assert math.isnan(pta.spearman([1, 2], [1, 2]))
    assert pta.spearman([1, 2, np.nan, 4], [1, 2, 3, 4]) == pytest.approx(1.0)


def test_bootstrap_interval_is_deterministic_and_covers_rho():
    rng = np.random.default_rng(4)
    x = rng.normal(size=15)
    y = x + rng.normal(scale=0.5, size=15)
    b1, b2 = pta.bootstrap_spearman(x, y, n_boot=500), pta.bootstrap_spearman(x, y, n_boot=500)
    assert b1 == b2 and b1["n"] == 15 and b1["boot_used"] > 400
    assert b1["lo"] <= b1["rho"] <= b1["hi"] and b1["rho"] > 0.5
    # the vectorised resamples equal spearman() on each resample (same generator draws)
    rng2 = np.random.default_rng(pta.BOOT_SEED)
    idx = rng2.integers(0, 15, size=(500, 15))
    loop = [r for r in (pta.spearman(x[i], y[i]) for i in idx) if math.isfinite(r)]
    assert b1["boot_used"] == len(loop)
    assert b1["lo"] == pytest.approx(np.quantile(loop, 0.025)) and b1["hi"] == pytest.approx(np.quantile(loop, 0.975))
    small = pta.bootstrap_spearman([1, 2, 3], [1, 2, 3])
    assert math.isnan(small["lo"]) and small["n"] == 3


def test_stumps_and_tree():
    x = np.array([1, 2, 3, 4, 10, 11, 12, 13], dtype=float)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    s = pta.best_stump(x, y)
    assert s["acc"] == 1.0 and s["direction"] == ">" and 4 < s["threshold"] < 10
    assert pta.loo_stump_accuracy(x, y) == 1.0
    assert pta.best_stump(-x, y)["direction"] == "<="
    assert pta.loo_majority_accuracy(np.array([1, 1, 1, 0])) == pytest.approx(0.75)
    noise = np.array([5, 1, 7, 3, 2, 8, 4, 6], dtype=float)
    tr = pta.tree_rules(np.column_stack([x, noise]), y, ["signal", "noise"])
    assert tr["loo_acc"] >= 0.75 and "signal" in tr["rules"]
    assert math.isnan(pta.tree_rules(np.zeros((3, 1)), np.array([0, 1, 0]), ["a"])["loo_acc"])


def _rows():
    rows = []
    for i in range(10):
        cap = i >= 5
        rows.append({"task": f"classification__t{i}" if i % 2 else f"regression__t{i}",
                     "task_type": "classification" if i % 2 else "regression", "capped": 1 if cap else 0,
                     "gap_catboost": (0.3 + 0.01 * i) if cap else (-0.1 + 0.01 * i),
                     "res_catboost": "loss" if cap else "win", "n_train": 500 + 300 * i})
    return rows


def test_hypothesis_rows_direction_and_membership():
    hyp = {"H": ("capped loses", "all", lambda r: r.get("capped", 0) >= 0.5, "gap_catboost", +1),
           "Hwrong": ("capped wins", "all", lambda r: r.get("capped", 0) >= 0.5, "gap_catboost", -1),
           "Hnone": ("nothing", "all", lambda r: r.get("zzz", 0) > 1, "gap_catboost", +1)}
    out = {h["hypothesis"]: h for h in pta.hypothesis_rows(_rows(), hyp)}
    assert out["H"]["n_in"] == 5 and out["H"]["wtl_in"] == "0/0/5" and out["H"]["verdict"] == "consistent"
    assert out["Hwrong"]["verdict"] == "not supported"
    assert out["Hnone"]["verdict"] == "untestable"
    # the declared hypotheses run on rows that lack most variables without raising
    assert len(pta.hypothesis_rows(_rows())) == len(pta.HYPOTHESES)


def test_card_facts_pick_the_extreme_variable_in_the_losing_direction():
    peers = [{"task": f"t{i}", "n_train": 100.0 * (i + 1), "capped": float(i >= 3), "d_pre": 5.0,
              "res_catboost": "loss" if i >= 3 else "win"} for i in range(5)]
    rho = {"n_train": 0.9, "capped": 0.8, "d_pre": float("nan")}
    facts = pta.card_facts(peers[4], peers, rho)
    assert facts[0]["var"] == "n_train" and facts[0]["pushes"] == "toward losing"
    assert len({f["family"] for f in facts}) == len(facts) or len(facts) == 2
    win = pta.card_facts(peers[0], peers, rho)
    assert win[0]["pushes"] == "toward winning"


# --------------------------------------------------------------------------- outcomes and report rendering


def _cells(seeds=(50, 51, 52)):
    """Synthetic cells of every method on 2 classification + 3 regression tasks."""
    rng = np.random.default_rng(5)
    tasks = {"classification__a": "classification", "classification__b": "classification",
             "regression__c": "regression", "regression__d": "regression", "regression__e": "regression"}
    tdict = {t: {"task_type": k, "group": "legacy"} for t, k in tasks.items()}
    cells = {}
    for t, k in tasks.items():
        for j, m in enumerate(pta.METHODS):
            per = {}
            for s in seeds:
                if k == "classification":
                    n = 100
                    w = int(rng.integers(5, 20)) if m != "catboost" else 10
                    per[s] = {"err": w / n, "raw": w / n, "wrong": w, "n": n}
                else:
                    e = float(0.3 + 0.05 * j + rng.normal(scale=0.01))
                    per[s] = {"err": e, "raw": e, "wrong": None, "n": 80}
            cells[m, t] = per
    return cells, tdict


def test_outcome_rows_ranks_gaps_and_ties():
    cells, tdict = _cells()
    seeds = (50, 51, 52)
    cells["ac_rf", "classification__a"] = {s: dict(cells["catboost", "classification__a"][s]) for s in seeds}
    rows = {r["task"]: r for r in pta.outcome_rows(cells, tdict, sorted(tdict), seeds)}
    a = rows["classification__a"]
    assert a["res_catboost"] == "tie" and a["gap_catboost"] == pytest.approx(0.0)
    means = {m: pta.seed_mean(cells, m, "regression__c", seeds) for m in pta.RANK_SET}
    want = stats.rankdata([round(means[m], 12) for m in pta.RANK_SET])[0]
    assert rows["regression__c"]["rank_ac_rf"] == pytest.approx(want)
    c = rows["regression__c"]
    lr = np.mean([math.log(cells["ac_rf", "regression__c"][s]["err"] / cells["knn", "regression__c"][s]["err"])
                  for s in seeds])
    assert c["gap_knn"] == pytest.approx(lr)
    assert c["gain_adapter"] == pytest.approx(np.mean([math.log(cells["ac_rf", "regression__c"][s]["err"]
                                                                / cells["ac_ret", "regression__c"][s]["err"])
                                                       for s in seeds]))
    assert c["best_other"] in pta.RANK_SET and c["best_other"] != "ac_rf"


def test_report_pieces_render_without_runs(tmp_path):
    cells, tdict = _cells()
    seeds = (50, 51, 52)
    tasks = sorted(tdict)
    rows = pta.outcome_rows(cells, tdict, tasks, seeds)
    rng = np.random.default_rng(6)
    task_rows = []
    for r in rows:
        prof = {v: float(rng.normal()) for v in pta.VARS}
        prof.update(n_train=float(rng.integers(100, 3000)), n_train_precap=3000.0, capped=0.0, n_val=50.0,
                    n_test=50.0, n_categorical=1.0, mlp_embedding=0.0)
        task_rows.append({**prof, **r, "rf_linear_ratio": math.exp(r["rf_linear"]), "adapter_modes": "res/5",
                          "rf_importance_seed_rho": 0.9})
    corr = pta.correlation_rows(task_rows)
    assert {c["scope"] for c in corr} == {"classification", "regression", "all"}
    stumps, trees = pta.separation_rows(task_rows)
    hyp = pta.hypothesis_rows(task_rows)
    cds = pta.cards(task_rows, corr)
    assert {c["task"] for c in cds} == set(tasks)
    pooled = pta.pooled_rows(cells, tdict, tasks, seeds)
    mr = pta.mean_ranks(cells, tdict, tasks, seeds)
    a = SimpleNamespace(runs=str(tmp_path), units="units.jsonl")
    comp = [{"part": "units", "item": "x", "status": "ok", "detail": ""}]
    md = "\n".join(pta.render(a, task_rows, pooled, mr, corr, stumps, trees, hyp, cds, comp, seeds))
    for t in tasks:
        assert f"### {t}" in md
    assert "Exploratory, our choice, not a PI decision" in md and "## 9." in md
    assert "Measured" in md and "Interpretation" in md


# --------------------------------------------------------------------------- CLI


def test_cli_unknown_task_exits_before_reading(tmp_path):
    with pytest.raises(SystemExit) as e:
        pta.main(["unit", "--tasks", "no_such_task", "--out", str(tmp_path), "--runs", str(tmp_path)])
    assert "unknown task" in str(e.value)
    assert not any(tmp_path.iterdir())


def test_report_fails_loudly_without_units(tmp_path):
    runs = tmp_path / "runs"
    (runs / "t1").mkdir(parents=True)
    units = tmp_path / "units.jsonl"
    units.write_text(json.dumps({"kind": "meta", "run_root": str(runs)}) + "\n")
    with contextlib.redirect_stderr(io.StringIO()):
        rc = pta.main(["report", "--tasks", "iris", "--out", str(tmp_path / "out"), "--runs", str(runs),
                       "--units", str(units)])
    assert rc == 2
    comp = (tmp_path / "out" / "completeness.csv").read_text()
    assert "no_unit_line" in comp and not (tmp_path / "out" / "per_task_analysis.md").exists()


def test_jobs_file(tmp_path):
    out = tmp_path / "jobs.jsonl"
    with contextlib.redirect_stderr(io.StringIO()):
        assert pta.main(["jobs", "--out", str(out), "--parts", "3"]) == 0
    jobs = [json.loads(x) for x in out.read_text().splitlines()]
    rep = [json.loads(x) for x in (tmp_path / "jobs_report.jsonl").read_text().splitlines()]
    assert len(jobs) == 3 and all(j["name"].startswith("pertask_unit") for j in jobs)
    assert len(rep) == 1 and rep[0]["name"] == "pertask_report" and rep[0]["argv"][-1] == "report"
    tasks = [t for j in jobs for t in j["argv"][j["argv"].index("--tasks") + 1:]]
    assert sorted(tasks) == sorted(pta._sc().task_registry())
    for j in jobs + rep:
        assert set(j) == {"name", "cwd", "argv", "log", "est_seconds", "mem_gb"}  # the supervisor's schema only
        assert j["log"].startswith("/mnt/largedata/NN-KNN/logs/per_task_analysis_20261208/")


@pytest.mark.parametrize("kind,rep", [("classification", "raw"), ("regression", "raw"), ("regression", "mlp")])
def test_diagnose_split_on_a_fitted_core(monkeypatch, kind, rep):
    """diagnose_split end to end on a tiny fitted core standing in for a recorded unit (state rebuilt with
    allcase_fix.from_state, as on r760)."""
    from model.t1 import insert_clean as ic
    from tools import t1_insert_clean as itc
    from tools.t1_grid_search import nnknn_core_settings
    rng = np.random.default_rng(8)
    n, d = 60, 4
    X = rng.normal(size=(n + 40, d)).astype(np.float32)
    if kind == "classification":
        y = (X[:, 0] > 0).astype(np.int64)
        classes = 2
    else:
        y = (X[:, 0] - X[:, 1]).astype(np.float32)
        classes = 1
    params = dict(pre_topk_mask=False, representation=rep, top_k=10, lr_case=0.01, glocal_fw_set_num=2, tau=0.5)
    T = torch.tensor
    data = SimpleNamespace(task_type=kind, X_train=T(X[:n]), y_train=T(y[:n]), X_val=T(X[n:n + 20]),
                           y_val=T(y[n:n + 20]), X_test=T(X[n + 20:]), y_test=T(y[n + 20:]), num_classes=classes)
    dd = dict(X_train=data.X_train, y_train=data.y_train, X_val=data.X_val, y_val=data.y_val, task=kind,
              classes=classes)
    with contextlib.redirect_stdout(io.StringIO()):
        model, info = af.fit("nnknn_ac", params, dd, 3, 3, 2, nnknn_core_settings)
    state = {"model_state": model.state_dict(), "info": info}
    rec = ic.score(ic.predict(model, data.X_test), data.y_test, kind)
    trial = {"parameters": params, "allcase_fix_diagnostics": af.diagnostics(model, data.X_test, data.y_test),
             "training_seconds": 1.0}
    unit = SimpleNamespace(load_state=lambda name: state, path="fake/unit")
    monkeypatch.setattr(itc, "full_source", lambda task, seed, root=None: (unit, trial))
    monkeypatch.setattr(itc, "check_full_trial", lambda tr, dat, task, seed: rec)
    imp = np.linspace(1.0, 0.1, d)
    out, wbar = pta.diagnose_split(f"{kind}__fake", 50, data, imp)
    assert out["test_err"] == pytest.approx(out["test_err_rebuilt"], abs=1e-6)
    assert out["mlp_embedding"] == int(rep == "mlp") and out["tau"] == pytest.approx(0.5)
    assert out["epochs_budget"] == 3 and out["hit_budget"] in (0, 1) and out["n_cases"] == n
    assert out["neff"] == pytest.approx(out["neff_rebuilt"], rel=1e-4)
    assert 1 <= out["mass50"] <= out["mass90"] <= n and out["gen_gap"] == pytest.approx(out["val_err"] - out["train_loo_err"])
    assert len(wbar) == out["w_dims"] and (math.isnan(out["rho_w_rf"]) == (rep == "mlp"))
    # a rebuilt core that does not reproduce the recorded error stops the unit
    monkeypatch.setattr(itc, "check_full_trial", lambda tr, dat, task, seed: {**rec, "err": rec["err"] + 0.5})
    with pytest.raises(AssertionError):
        pta.diagnose_split(f"{kind}__fake", 50, data, imp)


def test_report_end_to_end_with_recorded_lines_replaced(monkeypatch, tmp_path):
    """report() glue: unit lines on disk + outcome cells (monkeypatched: no run root here) -> every output file."""
    tasks = ["classification__iris", "classification__wine", "classification__digits", "regression__yacht",
             "regression__body_fat", "regression__diabets"]
    seeds = (50, 51, 52)
    rng = np.random.default_rng(9)
    out = tmp_path / "out"
    for t in tasks:
        for s in seeds:
            prof = {v: float(rng.normal()) for v in pta.VARS if VARS_KIND(v) == "profile"}
            prof.update(n_train=100, n_train_precap=100, capped=0, n_val=30, n_test=30, d_raw=4, n_categorical=0,
                        d_pre=4, cat_card_max=0)
            diag = {v: float(rng.normal()) for v in pta.VARS if VARS_KIND(v) == "diagnostic"}
            diag.update(representation="raw", unit="u", epochs_run=50, mlp_embedding=0)
            line = {"tool_version": pta.TOOL_VERSION, "task": t, "task_type": t.split("__")[0], "seed": s,
                    "status": "ok", "profile": prof, "diag": diag, "rf_importance": rng.random(4).tolist(),
                    "w_mean_abs": rng.random(4).tolist()}
            p = pta.unit_path(out, t, s)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(line))
    cells, tdict = {}, {}
    for t in tasks:
        k = t.split("__")[0]
        tdict[t] = {"task_type": k, "group": "legacy"}
        for j, m in enumerate(pta.METHODS):
            cells[m, t] = {s: ({"err": (5 + j % 4) / 100, "raw": (5 + j % 4) / 100, "wrong": 5 + j % 4, "n": 100}
                               if k == "classification" else
                               {"err": 0.3 + 0.01 * j + 0.001 * s, "raw": 0.3 + 0.01 * j + 0.001 * s, "wrong": None,
                                "n": 30}) for s in seeds}
    pr_rows = [{"task": t, "core": "ac", "seed": s, "mode": "res", "leaf": 5,
                "wrong_direction_rate": 0.4 if t.startswith("regression") else None} for t in tasks for s in seeds]
    monkeypatch.setattr(pta, "outcome_cells", lambda a, tl, sd, comp: (cells, tdict, pr_rows))
    monkeypatch.setattr(pta, "verify_unit_lines", lambda lines, root, comp: lines)  # no run root here
    with contextlib.redirect_stderr(io.StringIO()):
        rc = pta.main(["report", "--tasks", *tasks, "--out", str(out), "--runs", str(tmp_path)])
    assert rc == 0
    for f in ("per_task_analysis.md", "task_table.csv", "outcomes.csv", "outcomes_per_seed.csv", "correlations.csv",
              "stumps.csv", "trees.csv", "hypotheses.csv", "cards.csv", "pooled.csv", "mean_ranks.csv",
              "profile_per_seed.csv", "summary.json", "completeness.csv"):
        assert (out / f).is_file(), f
    tt = pd.read_csv(out / "task_table.csv")
    assert sorted(tt.task) == sorted(tasks) and (tt.adapter_modes == "res/5;res/5;res/5").all()
    s = json.loads((out / "summary.json").read_text())
    assert set(s["causes"]) == set(tasks)


def VARS_KIND(v):
    return pta.VARS[v][1]


def test_regression_categories_match_the_adaptation_diagnostics_rule():
    rng = np.random.default_rng(10)
    y = rng.normal(size=400)
    pre = y + rng.normal(scale=0.5, size=400)
    post = pre + rng.normal(scale=0.5, size=400)
    post[:20] = pre[:20]  # unchanged
    pre[20:30] = y[20:30]  # moved from exact
    post[30:40] = y[30:40]  # target reached
    post[40:50] = pre[40:50] + 2 * (y[40:50] - pre[40:50])  # overshoot, equal error
    cat = pta.regression_categories(pre, post, y)
    assert (cat[:20] == "unchanged").all() and (cat[20:30] == "moved_from_exact").all()
    assert (cat[30:40] == "target_reached").all() and (cat[40:50] == "overshoot_equal_error").all()
    resid, corr = y - pre, post - pre
    wrong = (np.abs(corr) > 1e-8) & (np.abs(resid) > 1e-8) & (corr / np.where(resid == 0, 1, resid) < 0)
    assert int((cat == "wrong_direction").sum()) == int(wrong.sum())
    try:  # parity with the original (imports tools/t1_run.py, so only where that module imports cleanly)
        from tools.t1_adaptation_diagnostics import regression_diagnostics
    except Exception:  # noqa: BLE001
        return
    _, cases, _ = regression_diagnostics(pre, post, y)
    assert [c["category"] for c in cases] == cat.tolist()


def test_adapter_rows_check_and_wrong_direction(monkeypatch):
    from tools import t1_fix_pairrf as fp
    from tools import t1_insert_clean as itc
    rng = np.random.default_rng(11)
    y = rng.normal(size=30)
    p0 = (y + rng.normal(scale=0.3, size=30)).reshape(-1, 1)
    final = p0 + rng.normal(scale=0.2, size=(30, 1))
    rmse = lambda a: float(np.sqrt(np.mean((a.reshape(-1) - y) ** 2)))  # noqa: E731
    row = dict(selected_mode="res", selected_leaf=5, retrieval_error=rmse(p0), test_error=rmse(final),
               retrieval_wrong=None, wrong=None)
    monkeypatch.setattr(fp, "side", lambda st, stem, seed, arm, root: (row, final, p0, y.copy(), {"unit": "u"}))
    monkeypatch.setattr(itc, "try_unit", lambda key, root=None: None)
    rows, missing = pta.adapter_rows("study", ["regression__yacht"], (50,))
    assert not missing and {r["core"] for r in rows} == {"ac", "acft"}
    cat = pta.regression_categories(p0, final, y)
    r = rows[0]
    assert r["wrong_direction"] == int((cat == "wrong_direction").sum())
    assert r["wrong_direction_rate"] == pytest.approx(r["wrong_direction"] / int((cat != "unchanged").sum()))
    bad = dict(row, test_error=row["test_error"] + 0.1)
    monkeypatch.setattr(fp, "side", lambda st, stem, seed, arm, root: (bad, final, p0, y.copy(), {"unit": "u"}))
    with pytest.raises(AssertionError):
        pta.adapter_rows("study", ["regression__yacht"], (50,))


# --------------------------------------------------------------------------- review fixes


def _task_rows_with(var_values, kind="regression"):
    rows = []
    for i, (x, gap) in enumerate(var_values):
        r = {"task": f"{kind}__t{i}", "task_type": kind, "rf_linear_ratio": x, "n_train": 100.0 + i}
        for tgt in pta.TARGETS:
            r[f"gap_{tgt}"] = gap
            r[f"ret_gap_{tgt}"] = gap
            r[f"res_{tgt}"] = "loss" if gap > 0 else "win"
        rows.append(r)
    return rows


def test_outcome_derived_variable_is_not_analysed_against_rf():
    """rf_linear_ratio shares e_RF with gap_rf: it must not appear in any RF correlation, stump or tree, and never as
    a card fact; it stays (marked) against CatBoost / TabM."""
    rng = np.random.default_rng(12)
    rows = _task_rows_with([(float(x), float(-np.log(x) + rng.normal(scale=0.01))) for x in rng.uniform(0.3, 1.2, 10)])
    corr = pta.correlation_rows(rows)
    assert not [c for c in corr if c["variable"] == "rf_linear_ratio" and c["target"] == "gap_rf"]
    cb = [c for c in corr if c["variable"] == "rf_linear_ratio" and c["target"] == "gap_catboost"]
    assert cb and all(c["outcome_derived"] == 1 for c in cb)
    stumps, trees = pta.separation_rows(rows)
    assert not [s for s in stumps if s["variable"] == "rf_linear_ratio" and s["target"] == "rf"]
    assert all("rf_linear_ratio" not in t["rules"] for t in trees if t["target"] == "rf")
    rho = {"rf_linear_ratio": -0.99, "n_train": 0.1}
    facts = pta.card_facts(rows[0], rows, rho)
    assert all(f["var"] != "rf_linear_ratio" for f in facts)
    assert pta.coupled("rf_linear_ratio", "rf") and not pta.coupled("rf_linear_ratio", "catboost")


def test_no_hypothesis_reads_a_variable_coupled_with_its_outcome():
    base = {v: 1.0 for v in pta.VARS}
    base.update(task_type="regression", mlp_embedding=0.0)
    for name, (_, _, pred, col, _) in pta.HYPOTHESES.items():
        tgt = col[len("gap_"):] if col.startswith("gap_") else None
        for v in pta.OUTCOME_DERIVED:
            if tgt is None or not pta.coupled(v, tgt):
                continue
            outs = {pred({**base, v: x}) for x in (0.01, 0.5, 0.95, 5.0)}
            assert len(outs) == 1, f"{name} reads {v} against {col}"


def test_hypotheses_holm_and_unknown_predicate():
    rows = []
    for i in range(12):
        rows.append({"task": f"regression__t{i}", "task_type": "regression", "x": float(i),
                     "cat": float(i) if i % 3 else float("nan"), "gap_catboost": float(i) / 10,
                     "res_catboost": "loss" if i >= 6 else "win"})
    hyp = {"A": ("x high", "all", lambda r: r["x"] >= 6, "gap_catboost", +1),
           "B": ("cat known only", "all", lambda r: (r["cat"] >= 6) if math.isfinite(r["cat"]) else None,
                 "gap_catboost", +1)}
    out = {h["hypothesis"]: h for h in pta.hypothesis_rows(rows, hyp)}
    assert out["B"]["n_unknown"] == 4 and out["B"]["n_in"] + out["B"]["n_out"] == 8
    assert out["A"]["holm_family_size"] == 2
    pa, pb = out["A"]["p_mannwhitney"], out["B"]["p_mannwhitney"]
    lo, hi = sorted([pa, pb])
    want = {lo: min(1.0, 2 * lo), hi: max(min(1.0, 2 * lo), hi)}
    assert out["A"]["p_holm"] == pytest.approx(want[pa]) and out["B"]["p_holm"] == pytest.approx(want[pb])
    assert out["A"]["p_holm"] >= pa
    assert out["A"]["verdict"] == ("consistent" if out["A"]["p_holm"] < 0.05 else "direction only")


def test_tree_rules_imputes_from_training_tasks_only(monkeypatch):
    """Inside the leave-one-out loop the NaN of a training task is filled with the median of the training tasks only,
    never with a median that includes the held-out task."""
    from sklearn import tree as sktree
    fits = []
    real = sktree.DecisionTreeClassifier.fit

    def spy(self, X, y, *a, **k):
        fits.append(np.asarray(X).copy())
        return real(self, X, y, *a, **k)

    monkeypatch.setattr(sktree.DecisionTreeClassifier, "fit", spy)
    x = np.array([0.0, 1.0, 2.0, 3.0, 100.0, np.nan])
    y = np.array([0, 0, 0, 1, 1, 1])
    pta.tree_rules(x.reshape(-1, 1), y, ["a"])
    # iteration i = 4 holds out 100: the NaN task gets median(0, 1, 2, 3) = 1.5 (all-task median would be 2.0)
    assert fits[4][-1, 0] == pytest.approx(1.5)
    assert fits[-1][-1, 0] == pytest.approx(2.0)  # the final tree on every task uses every task's median


def test_unit_line_records_a_non_reproducing_core(monkeypatch):
    from tools import t1_insert_clean as itc
    data = SimpleNamespace(task_type="regression")
    monkeypatch.setattr(itc, "load_data", lambda task, seed: data)
    monkeypatch.setattr(itc, "task_config", lambda task: {"splits": {"max_train": None}})
    monkeypatch.setattr(pta, "load_raw", lambda task, seed: (None, []))
    monkeypatch.setattr(pta, "profile_split", lambda *a, **k: ({"n_train": 1, "d_pre": 1}, np.ones(1)))

    def boom(*a, **k):
        raise AssertionError("the rebuilt core scores 0.5, its unit recorded 0.4")

    monkeypatch.setattr(pta, "diagnose_split", boom)
    line = pta.unit_line("regression__yacht", 50, 1)
    assert line["status"] == "repro_mismatch" and "rebuilt core" in line["detail"]


def test_verify_unit_lines_marks_stale_lines(monkeypatch):
    from tools import t1_insert_clean as itc
    tm = {"rmse": 0.25}
    unit = SimpleNamespace(info=SimpleNamespace(run_id="run-a"))
    monkeypatch.setattr(itc, "full_source", lambda task, seed, root=None: (unit, {"test_metrics": tm}))
    good = {"task": "regression__yacht", "seed": 50,
            "diag": {"unit_run_id": "run-a", "recorded_test_metrics": json.dumps(tm, sort_keys=True)}}
    stale = {"task": "regression__yacht", "seed": 51,
             "diag": {"unit_run_id": "run-old", "recorded_test_metrics": json.dumps(tm, sort_keys=True)}}
    comp = []
    kept = pta.verify_unit_lines([good, stale], None, comp)
    assert kept == [good]
    assert [c["status"] for c in comp] == ["ok", "stale_unit_line"]
