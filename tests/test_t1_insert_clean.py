"""Clean case insertion (tools/t1_insert_clean.py, model/t1/insert_clean.py) and the insert2 fixes of
tools/t1_paper_extras.py, on small synthetic data (no dataset is read; exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from model.common import tracking  # noqa: E402
from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import allcase_pair_adapter as adapter  # noqa: E402
from model.t1 import data as data_module  # noqa: E402
from model.t1 import insert_clean as ic  # noqa: E402
from model.t1 import records  # noqa: E402
from tools import t1_insert_clean as itc  # noqa: E402

BASE = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=2, tau=0.5)


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _fake_xy(task, n=80, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 3.0 * y
    else:
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _split(monkeypatch, task, seed=50, n=80):
    X, y = _fake_xy(task, n=n)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


def _cc(task, seed=7, epochs=3, patience=1, **kw):
    from model.common.core import CoreConfig
    from tools.t1_grid_search import nnknn_core_settings
    return CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience,
                      **nnknn_core_settings({**BASE, **kw}))


def _built(full, seed=7, **kw):
    cc = _cc(full.task_type, seed=seed, **kw)
    spec = dict(family="nnknn_ac", task=full.task_type, classes=full.num_classes, seed=seed,
                **af.SWITCHES["nnknn_ac"])
    with _quiet():
        return af.build(full.X_train, full.y_train, cc, full.num_classes, spec), cc


# --------------------------------------------------------------------------- split and training


def test_split_core_is_deterministic_stratified_and_disjoint():
    y = torch.tensor(np.arange(60) % 3)
    core, ins, strat = ic.split_core(y, "classification", 50)
    again = ic.split_core(y, "classification", 50)
    assert strat and np.array_equal(core, again[0]) and np.array_equal(ins, again[1])
    assert len(core) == 42 and len(ins) == 18 and not set(core) & set(ins) and set(core) | set(ins) == set(range(60))
    assert np.all(np.diff(core) > 0) and np.all(np.diff(ins) > 0)
    assert np.bincount(y.numpy()[core]).tolist() == [14, 14, 14]
    assert not np.array_equal(core, ic.split_core(y, "classification", 51)[0])
    # a class with one row: unstratified, recorded
    y1 = torch.tensor([0] * 20 + [1])
    assert ic.split_core(y1, "classification", 50)[2] is False
    core_r, _, strat_r = ic.split_core(torch.randn(30), "regression", 50)
    assert not strat_r and len(core_r) == 21


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_resumable_train_equals_allcase_fix_train(monkeypatch, task):
    full = _split(monkeypatch, task)
    m1, cc = _built(full)
    m2, _ = _built(full)
    o1, r1 = af.train(m1, full.X_train, full.y_train, full.X_val, full.y_val, cc)
    o2, r2 = ic.train(m2, full.X_train, full.y_train, full.X_val, full.y_val, cc)
    assert r1 == r2
    s1, s2 = m1.state_dict(), m2.state_dict()
    assert all(torch.equal(s1[k], s2[k]) for k in s1)


def test_interrupted_training_resumes_to_the_same_state(monkeypatch, tmp_path):
    full = _split(monkeypatch, "classification")
    root = tmp_path / "runs"
    root.mkdir()
    ref, cc = _built(full, epochs=6, patience=10)
    _, rec_ref = ic.train(ref, full.X_train, full.y_train, full.X_val, full.y_val, cc)
    key = records.key("insclean_test", "x", "core70", "s50")
    calls = {"n": 0}
    real = af.validation_loss

    def crashing(*a, **k):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("simulated crash")
        return real(*a, **k)

    monkeypatch.setattr(af, "validation_loss", crashing)
    m, _ = _built(full, epochs=6, patience=10)
    with pytest.raises(RuntimeError, match="simulated crash"):
        with tracking.open_run(key, config={"a": 1}, root=root, checkpoint_every_steps=1) as run:
            ic.train(m, full.X_train, full.y_train, full.X_val, full.y_val, cc, run=run)
    monkeypatch.setattr(af, "validation_loss", real)
    m, _ = _built(full, epochs=6, patience=10)
    with tracking.open_run(key, config={"a": 1}, root=root, checkpoint_every_steps=1) as run:
        assert run.resumed_from is not None
        _, rec = ic.train(m, full.X_train, full.y_train, full.X_val, full.y_val, cc, run=run)
        run.log_record("row", {"ok": 1})
    assert rec == rec_ref
    assert all(torch.equal(v, ref.state_dict()[k]) for k, v in m.state_dict().items())
    assert tracking.load_unit(key, config={"a": 1}, root=root) is not None


# --------------------------------------------------------------------------- insertion and removal


def _hand_model(cases, labels, biases, task="classification", G=None):
    """An AllCaseFix with raw 1-D features, W = 1 (S = 1, F = 1, G = 1), tau 1: d = |x - c|."""
    full = SimpleNamespace(task_type=task, X_train=torch.tensor(cases, dtype=torch.float32),
                           y_train=torch.tensor(labels) if task == "classification" else
                           torch.tensor(labels, dtype=torch.float32),
                           num_classes=int(max(labels)) + 1 if task == "classification" else None)
    m, _ = _built(full, glocal_fw_set_num=1 if G is None else len(G[0]), tau=1.0)
    with torch.no_grad():
        m.base.glocal_weightor.feature_weights.fill_(1.0)
        m.base.glocal_weights.copy_(torch.ones(len(cases), 1) if G is None else torch.tensor(G))
        m.base.biases.copy_(torch.tensor(biases, dtype=torch.float32))
    m.base._invalidate_case_cache()
    return m.eval()


def test_insert_mean_and_nearest_rules_on_a_hand_model():
    m = _hand_model([[0.0], [2.0], [2.0], [5.0]], [0, 1, 0, 1], [0.1, 0.5, 0.9, 0.3])
    X_new, y_new = torch.tensor([[1.9], [4.0]]), torch.tensor([1, 0])
    bias, g, info = ic.new_case_params(m, X_new, y_new, "mean")
    assert bias.tolist() == pytest.approx([0.4, 0.5]) and info["fallback_cases"] == 0  # class means of b
    bias, g, info = ic.new_case_params(m, X_new, y_new, "nearest")
    # 1.9 is tied between the two cases at 2.0 (mean of 0.5 and 0.9); 4.0 is nearest to 5.0 (0.3)
    assert bias.tolist() == pytest.approx([0.7, 0.3]) and info["max_ties"] == 2 and info["tied_row_share"] == 0.5
    big = ic.with_inserted(m, X_new, y_new, bias, g)
    assert big.case_count() == 6 and m.case_count() == 4
    assert ic.stored_scores_diff(m, big, torch.tensor([[1.0], [3.0]])) == 0.0
    q = torch.tensor([[3.5]])
    z = np.array([0.1 - 3.5, 0.5 - 1.5, 0.9 - 1.5, 0.3 - 1.5, 0.7 - 1.6, 0.3 - 0.5])
    w = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    p1 = w[[1, 3, 4]].sum()
    assert float(ic.predict(big, q)[0, 1]) == pytest.approx(p1, rel=1e-5)
    # removal: softmax over the kept cases only
    small = ic.without_cases(m, np.array([True, False, True, True]))
    z = np.array([0.1 - 3.5, 0.9 - 1.5, 0.3 - 1.5])
    w = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    assert float(ic.predict(small, q)[0, 1]) == pytest.approx(w[2], rel=1e-5)
    assert m.case_count() == 4  # untouched


def test_removal_count_and_masks():
    assert [ic.removal_count(n) for n in (1, 2, 3, 10, 2100, 3000)] == [0, 0, 1, 3, 700, 1000]
    assert ic.removal_count(10, 0.9) == 3  # capped at n // 3
    with pytest.raises(ValueError):
        ic.removal_count(10, 1.5)
    masks = ic.removal_masks(12, 4, 50)
    assert len(masks) == ic.REMOVE_REPEATS and all((~x).sum() == 4 for x in masks)
    assert all(np.array_equal(a, b) for a, b in zip(masks, ic.removal_masks(12, 4, 50)))


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_extend_context_on_the_core_equals_build_context(monkeypatch, task):
    full = _split(monkeypatch, task)
    m, cc = _built(full)
    with _quiet():
        ic.train(m, full.X_train, full.y_train, full.X_val, full.y_val, cc)
    ctx = adapter.build_context(ic.Retriever(m), full, 10)
    ext = ic.extend_context(ctx, m, full.X_test, full.y_test)
    for k in ("indices", "w_raw", "p0_all", "p0", "query_z", "mass"):
        np.testing.assert_allclose(ext["test"][k], ctx["test"][k], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ext["case_z"], ctx["case_z"], rtol=1e-6, atol=1e-6)
    # p0_all is the grid's prediction
    np.testing.assert_allclose(ext["test"]["p0_all"].reshape(len(full.y_test), -1),
                               ic.predict(m, full.X_test).reshape(len(full.y_test), -1), rtol=1e-5, atol=1e-6)
    # an enlarged case base: case_z keeps the core's scaling and has one row per case
    X_new, y_new = full.X_val[:5], full.y_val[:5]
    bias, g, _ = ic.new_case_params(m, X_new, y_new, "mean")
    big = ic.with_inserted(m, X_new, y_new, bias, g)
    e2 = ic.extend_context(ctx, big, full.X_test, full.y_test)
    assert e2["case_z"].shape[0] == m.case_count() + 5
    np.testing.assert_allclose(e2["case_z"][:m.case_count()], ctx["case_z"], rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- the driver end to end


def _patch_task(monkeypatch, stem, full, epochs=4, patience=2):
    from model.common.artifacts import config_id
    params = dict(BASE)
    ds = {"name": "fake", "task_type": full.task_type}
    cfg = dict(dataset=ds, splits={"test_frac": .2, "val_frac": .2}, params=params, candidate_id=config_id(params),
               epochs=epochs, patience=patience, torch_threads=1)
    monkeypatch.setattr(itc, "task_config", lambda s: cfg)
    monkeypatch.setattr(itc, "load_data", lambda s, seed: full)
    return cfg


def _record_full_core(stem, full, cfg, seed):
    """The recorded full-data core of the source study, made through the real grid trial path."""
    import tools.t1_grid_search as gs

    def loader(s):
        return full
    loader.definition = {"dataset": cfg["dataset"], "splits": cfg["splits"]}
    job = Path("/nonexistent") / stem / "nnknn_ac"
    with _quiet():
        row = gs.run_trial(job, "nnknn_ac", cfg["candidate_id"], cfg["params"], "evaluation", loader, seed,
                           cfg["epochs"], cfg["patience"], test=True, study=itc.SOURCE_STUDY)
    assert row["status"] == "completed"
    return row


@pytest.mark.parametrize("task,stem", [("classification", "classification__iris"), ("regression", "regression__yacht")])
def test_run_split_end_to_end_idempotent_and_summary(monkeypatch, tmp_path, task, stem):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    full = _split(monkeypatch, task, n=90)
    cfg = _patch_task(monkeypatch, stem, full)
    seed = 50
    trial = _record_full_core(stem, full, cfg, seed)
    study = "insclean_test"
    with _quiet():
        itc.run_split(study, stem, seed)
    units = {u: tracking.load_unit(itc.ukey(study, stem, u, seed), config=None, arrays=False)
             for u in itc.planned_units(itc.ARMS)}
    assert all(v is not None for v in units.values()), [k for k, v in units.items() if v is None]
    ins = records.record(units["ins"], "row")
    n_core = records.record(units["core70"], "row")["n_core"]
    assert ins["n_cases"] == n_core and ins["n_removed"] == n_core // 3
    assert ins["n_inserted"] == len(full.y_train) - n_core
    for rule in ic.RULES:
        assert ins[f"ins_{rule}_identity_diff"] <= ic.IDENTITY_TOL
    ev = records.record(units["c70_eval"], "rows")
    assert {r["case_base"] for r in ev} == {"core70", "ins_mean", "ins_nearest", *(f"remove_r{i}" for i in range(5))}
    assert next(r for r in ev if r["case_base"] == "core70")["retrieval_error"] == pytest.approx(ins["core70_err"])
    fe = records.record(units["full_eval"], "rows")
    tm = trial["test_metrics"]
    want = (1 - tm["accuracy"]) if task == "classification" else tm["rmse_standardized"]
    assert fe[0]["retrieval_error"] == pytest.approx(want, rel=1e-5, abs=1e-6)
    # a rerun is a no-op: nothing is opened again
    opened = []
    real_open = tracking.open_run
    monkeypatch.setattr(tracking, "open_run", lambda *a, **k: opened.append(a) or real_open(*a, **k))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        itc.run_split(study, stem, seed)
    assert opened == [] and out.getvalue().count("[recorded]") == len(units)
    # summary (one seed) reads the units and the recorded trial only
    res = tmp_path / "res"
    with _quiet():
        itc.summarize(study, [stem], [seed], res)
    rows = list(__import__("csv").DictReader(open(res / "rows.csv")))
    got = {(r["pipeline"], r["method"]) for r in rows}
    assert got == {(p, m) for p in itc.PIPELINES for m in itc.METHODS}
    full_row = next(r for r in rows if r["pipeline"] == "retrieval" and r["method"] == "full")
    assert float(full_row["test_error"]) == pytest.approx(want, abs=1e-9)
    md = (res / "summary.md").read_text()
    assert "Recovery of the gap" in md and "not a PI decision" in md


def test_missing_source_core_fails_loudly_after_the_core_units(monkeypatch, tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    full = _split(monkeypatch, "classification")
    _patch_task(monkeypatch, "classification__iris", full)
    with _quiet(), pytest.raises(SystemExit, match="recorded full-data core"):
        itc.run_split("insclean_test", "classification__iris", 50, arms=("full",))
    assert tracking.load_unit(itc.ukey("insclean_test", "classification__iris", "ins", 50), config=None) is not None


def test_recovery_definition():
    seeds = [50]
    mk = lambda e, w=None: {50: dict(test_error=e, n=10, wrong=w)}  # noqa: E731
    cells = {("core70", "regression__a"): mk(0.5), ("ins_mean", "regression__a"): mk(0.4),
             ("full", "regression__a"): mk(0.3), ("core70", "classification__b"): mk(0.2, 2),
             ("ins_mean", "classification__b"): mk(0.1, 1), ("full", "classification__b"): mk(0.2, 2)}
    rec = {r["task"]: r for r in itc.recovery(cells, ["regression__a", "classification__b"], seeds, "mean")}
    assert rec["regression__a"]["R"] == pytest.approx(0.5)
    assert not rec["classification__b"]["gap_positive"] and math.isnan(rec["classification__b"]["R"])
    pooled = itc.pooled_recovery(list(rec.values()))
    assert pooled["tasks_gap_positive"] == 1 and pooled["aggregate_R"] == pytest.approx(0.5)


def test_unknown_task_fails_loudly(tmp_path):
    with pytest.raises(SystemExit, match="unknown task 'nosuch'"):
        itc.main(["--study", "insclean_test", "--tasks", "classification__iris", "nosuch", "--root", str(tmp_path)])
    with pytest.raises(SystemExit, match="ambiguous"):
        itc.resolve_task("wine")
    assert itc.resolve_task("iris") == "classification__iris" and len(itc.TASKS) == 29
    assert sum(t.startswith("classification__") for t in itc.TASKS) == 14


def test_task_config_reads_the_allcase_fix_winner():
    c = itc.task_config("regression__tabarena_363631")
    assert c["params"]["pre_topk_mask"] is False and c["splits"]["max_train"] == 3000
    assert (c["epochs"], c["patience"]) == (300, 40) and len(c["candidate_id"]) == 16


def test_event_paths_stay_short():
    import socket
    root = "/mnt/largedata/NN-KNN/runs"
    name = f"events.out.tfevents.0000000000.{socket.gethostname()}.0000000.99999.s001"
    longest = max(len(f"{root}/t1/{itc.DEFAULT_STUDY}/{itc.EXPERIMENT}/{t}/{u}/s50/{name}")
                  for t in itc.TASKS for u in itc.planned_units(itc.ARMS))
    assert longest < 240


# --------------------------------------------------------------------------- part 1: insert2 in t1_paper_extras


def test_paper_extras_removal_count_and_sizes():
    import t1_paper_extras as pe
    assert [pe.removal_count(n) for n in (2, 3, 90, 3000)] == [0, 1, 30, 1000]
    assert pe.removal_count(3000, 0.5) == 1000
    s = pe.size_fields(3000, 8990, 1000)
    assert s["insert_ratio"] == pytest.approx(8990 / 3000) and s["remove_ratio"] == pytest.approx(1 / 3)
    assert s["val_not_smaller"] is True and pe.size_fields(90, 30, 30)["val_not_smaller"] is False


def test_paper_extras_insert2_measure_uses_the_fraction():
    import t1_paper_extras as pe
    from model.common.core import CoreConfig, build_model
    cc = CoreConfig(task_type="classification", representation="raw", glocal_fw_set_num=1, tau=1.0, top_k=10,
                    pre_topk_mask=False, bias_init="manual", bias_manual_value=0.0, seed=0)
    X = torch.tensor([[float(i)] for i in range(6)])
    m = build_model(X, torch.tensor([0, 1, 0, 1, 0, 1]), cc, 2).eval().requires_grad_(False)
    with torch.no_grad():
        m.glocal_weightor.feature_weights.fill_(1.0)
    data = SimpleNamespace(X_val=torch.tensor([[0.5], [2.5], [4.5], [1.5], [3.5], [5.5], [6.0]]),
                           y_val=torch.tensor([0, 1, 0, 1, 0, 1, 0]), X_test=torch.tensor([[1.4], [3.6]]),
                           y_test=torch.tensor([1, 1]))
    old = pe.insert_measure(m, data, 50, 1 << 20)
    new = pe.insert_measure(m, data, 50, 1 << 20, remove_fraction=1 / 3)
    assert old["n_removed"] == 5 and old["removal_rule"] == "min(n_val, n - 1)"  # recorded rule: 1 case left
    assert new["n_removed"] == 2 and new["removal_rule"] == "fraction" and new["remove_ratio"] == pytest.approx(1 / 3)
    assert new["val_not_smaller"] and new["insert_ratio"] == pytest.approx(7 / 6)
    assert {k: v for k, v in new.items() if k.startswith("b_")} == {k: v for k, v in old.items() if k.startswith("b_")}


def test_paper_extras_report_flags_and_two_pooled_scopes(tmp_path):
    import pandas as pd
    import t1_paper_extras as pe
    base = {"part": "insert2", "study": pe.STUDY, "model": "core", "tool_version": pe.TOOL_VERSION, "status": "ok",
            "repro_diff": 0.0, "b_mean_identity_diff": 0.0, "b_nearest_identity_diff": 0.0, "remove_fraction": 1 / 3}
    lines = []
    tasks = {"t1": ("classification", 90, 30, 3, 1), "t2": ("classification", 90, 30, 2, 2),
             "big": ("classification", 300, 900, 4, 1)}
    for task, (tt, n, k, wa, wb) in tasks.items():
        for seed in pe.SEEDS:
            for arm in pe.ARMS:
                lines.append({**base, "arm": arm, "task": task, "task_type": tt, "seed": seed, "n_cases": n,
                              "n_inserted": k, "n_removed": n // 3, "a_err": wa / 10, "a_wrong": wa,
                              "b_mean_err": wb / 10, "b_mean_wrong": wb, "b_nearest_err": wb / 10,
                              "b_nearest_wrong": wb, "c_err": (wa + 1) / 10, "c_wrong": wa + 1.0})
    dest = tmp_path / "insert2" / "units" / "x__s50.jsonl"
    pe.write_lines(dest, lines)
    assert pe.job_done(dest, match={"remove_fraction": 1 / 3}) and not pe.job_done(dest, match={"remove_fraction": .5})
    pe.report_insert(tmp_path, part="insert2")
    pool = pd.read_csv(tmp_path / "insert2" / "pooled.csv")
    main = pool[(pool.scope == "val<cases") & (pool.arm == "allcaseF") & (pool.b == "b_mean_err")].iloc[0]
    every = pool[(pool.scope == "all") & (pool.arm == "allcaseF") & (pool.b == "b_mean_err")].iloc[0]
    assert (main.tasks, every.tasks) == (2, 3) and "p_holm" in pool
    sizes = pd.read_csv(tmp_path / "insert2" / "sizes.csv")
    assert sizes.set_index("task").loc["big", "large_val"] and sizes.set_index("task").loc["big", "insert_ratio"] == 3
    md = (tmp_path / "insert2" / "report.md").read_text()
    assert "Flagged (validation set not smaller than the case base): big." in md and "floor(f n)" in md
