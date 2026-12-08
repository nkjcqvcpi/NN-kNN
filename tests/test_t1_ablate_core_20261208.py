"""Per-case design ablation 2026-12-08 (configs/t1/ablate_20261208/): model/t1/ablate_core.py, the opt-in grid families
``nnknn_abl_*`` of tools/t1_grid_search.py and the driver tools/t1_ablate_core.py (exploratory, our choice, not a PI
decision). The control spec equals nnknn_ac bit for bit; frozen parameters never move; shared weights are one vector;
plain soft kNN is the Euclidean softmax; the real grid path with a state round trip; the pair-RF driver end to end and
the summary; configs, declaration and r760 unit paths.
"""
from __future__ import annotations

import contextlib
import csv
import io
import json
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
from model.common import tracking  # noqa: E402
from model.t1 import ablate_core as abl  # noqa: E402
from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import data as data_module  # noqa: E402
from model.t1 import records  # noqa: E402
from tools import t1_ablate_core as tac  # noqa: E402
from tools import t1_insert_clean as itc  # noqa: E402

CHOICE = "exploratory, our choice, not a PI decision"
BASE = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.05, glocal_fw_set_num=1, tau=0.5)
STUDY = "ablate_test"


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _split(monkeypatch, task, seed=50, n=100):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    y = ((X[:, 0] > 0).astype(np.int64) + (X[:, 1] > 0.5)) if task == "classification" else \
        (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), np.asarray(y).copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


def _data(full):
    return dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
                classes=full.num_classes)


def _fit(full, family, params, spec=None, epochs=4):
    import tools.t1_grid_search as gs
    torch.manual_seed(7)
    np.random.seed(7)
    with _quiet():
        return abl.fit(family, params, _data(full), 7, epochs, 2, gs.nnknn_core_settings, spec=spec)


# --------------------------------------------------------------------------- the model


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation,S", [("raw", 1), ("mlp", 4)])
def test_control_spec_equals_nnknn_ac_bit_for_bit(monkeypatch, task, representation, S):
    import tools.t1_grid_search as gs
    full = _split(monkeypatch, task)
    params = dict(BASE, representation=representation, glocal_fw_set_num=S)
    torch.manual_seed(7)
    np.random.seed(7)
    with _quiet():
        ref, _ = af.fit("nnknn_ac", params, _data(full), 7, 4, 2, gs.nnknn_core_settings)
    got, info = _fit(full, "control", params, spec=abl.CONTROL_SPEC)
    a, b = ref.state_dict(), got.state_dict()
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert np.array_equal(af.predict(ref, full.X_test), abl.predict(got, full.X_test))
    c = info["ablation"]["counts"]
    n = len(full.y_train)
    assert c["bias"] == n and c["mixing"] == n * S and c["per_case"] == n + n * S


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation,S", [("raw", 1), ("mlp", 3)])
def test_frozen_parameters_never_move(monkeypatch, task, representation, S):
    full = _split(monkeypatch, task)
    params = dict(BASE, representation=representation, glocal_fw_set_num=S)
    init, _ = _fit(full, "control", params, spec=abl.CONTROL_SPEC, epochs=0)
    for fam, spec in abl.SPECS.items():
        if spec["patterns"] == "identity":
            continue
        model, info = _fit(full, fam, params)
        base, n = model.base, model.case_count()
        assert info["ablation"]["spec"] == spec and info["epochs_run"] >= 1
        if spec["bias"] == "zero":
            assert torch.count_nonzero(base.biases[:n]) == 0 and info["bias_init"]["rule"] == "fixed_zero"
        else:
            assert not torch.equal(base.biases[:n], torch.full_like(base.biases[:n], float(base.biases[0].detach())))
        G = base.glocal_weights[:n]
        if spec["mixing"] == "frozen":
            assert torch.equal(G, torch.full_like(G, 1.0 / S))  # NN_KNN_Model's init, never moved
            W = model.weights()
            assert torch.equal(W, W[:1].expand_as(W))  # one weight vector for all cases
        else:
            assert not torch.equal(G, init.base.glocal_weights[:n])
        assert not torch.equal(base.glocal_weightor.feature_weights, init.base.glocal_weightor.feature_weights)
        # learned-parameter counts = what the optimizer could move
        moved = sum(p.numel() for k, p in base.named_parameters() if p.requires_grad and k != "negative_weights")
        assert info["ablation"]["counts"]["total"] == moved
        assert set(info["ablation"]["trainable"]) == {k for k, p in base.named_parameters()
                                                      if p.requires_grad and k != "negative_weights"}


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_plain_soft_knn_is_the_euclidean_softmax(monkeypatch, task):
    full = _split(monkeypatch, task)
    params = dict(BASE, glocal_fw_set_num=3, tau=0.7)
    model, info = _fit(full, "nnknn_abl_knn", params)
    assert info["epochs_run"] == 0 and info["optimizer_state"] is None and info["ablation"]["counts"]["total"] == 0
    assert torch.equal(model.weights(), torch.ones_like(model.weights()))
    X, C = full.X_test.double(), full.X_train.double()
    d = torch.cdist(X, C)
    w = torch.softmax(-d / 0.7, dim=1)
    if task == "classification":
        want = w @ torch.nn.functional.one_hot(full.y_train, full.num_classes).double()
    else:
        want = (w @ full.y_train.double()).view(-1, 1)
    assert np.allclose(abl.predict(model, full.X_test), want.numpy(), atol=1e-5)
    with pytest.raises(ValueError):
        _fit(full, "nnknn_abl_knn", dict(params, representation="mlp"))
    with pytest.raises(ValueError):
        abl.check_spec(dict(bias="learned", mixing="frozen", patterns="identity"))


# --------------------------------------------------------------------------- the real grid path


def _search(monkeypatch, tmp_path, request):
    import concurrent.futures
    import tools.t1_grid_search as gs
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    (tmp_path / "runs").mkdir(exist_ok=True)
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    monkeypatch.setattr(gs, "ProcessPoolExecutor", concurrent.futures.ThreadPoolExecutor)
    return gs


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_grid_path_records_and_reloads_every_family(tmp_path, monkeypatch, request, task):
    import yaml
    gs = _search(monkeypatch, tmp_path, request)
    full = _split(monkeypatch, task)
    splits = dict(test_frac=.2, val_frac=.2, maint_frac=0.0, reg_cohort_bins=5)
    fams = list(abl.FAMILIES)
    params = dict(BASE, representation="mlp", glocal_fw_set_num=2)
    grids = {f: {k: [v] for k, v in (dict(params, representation="raw") if "knn" in f and "wknn" not in f
                                      else params).items()} for f in fams}
    cfg = dict(status="test", selection="fixed", development_seeds=[], evaluation_seeds=[50], refit_epochs=3,
               refit_patience=1, torch_threads=1, splits=splits, families=fams,
               datasets=[dict(name="fake", task_type=task)], grids=grids)
    path = tmp_path / "abl.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with _quiet():
        gs.main([str(path), "--out", str(tmp_path / "out"), "--workers", "1", "--study", "A"])
    from model.common.tracking import iter_runs, load_run, load_state
    for fam in fams:
        units = list(iter_runs(tmp_path / "runs/t1/A" / f"{task}__fake" / fam / "evaluation"))
        assert len(units) == 1, fam
        run = load_run(units[0].path)
        row = records.unordered(run.record("trial"))
        assert row["status"] == "completed" and row["active_case_count"] == len(full.y_train)
        diag = row["allcase_fix_diagnostics"]
        assert diag["ablation"]["spec"] == abl.SPECS[fam]
        data_state = load_state(units[0].path, "data")
        model = abl.from_state(gs.trial_model(units[0].path))
        assert model.spec["ablation"] == abl.SPECS[fam]
        assert np.array_equal(np.asarray(gs.prediction(model, fam, data_state["X_test"], task)), run.array("test_prediction"))
        assert abl.diagnostics(model, data_state["X_test"], data_state["y_test"]) == diag


# --------------------------------------------------------------------------- pair-RF driver end to end


@pytest.mark.parametrize("task,stem", [("classification", "classification__iris"), ("regression", "regression__yacht")])
def test_pairrf_driver_end_to_end_and_summary(monkeypatch, tmp_path, task, stem):
    import test_t1_insert_clean as tic
    import tools.t1_grid_search as gs
    from model.common.artifacts import config_id
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    full = _split(monkeypatch, task, n=110)
    cfg = tic._patch_task(monkeypatch, stem, full)
    seed = 50
    tic._record_full_core(stem, full, cfg, seed)
    with _quiet():
        itc.run_split(tac.INS_STUDY, stem, seed, arms=("full",))

    def loader(s):
        return full
    loader.definition = {"dataset": cfg["dataset"], "splits": cfg["splits"]}
    cands = {}
    for arm in tac.ARMS:
        p = tac.arm_params(arm, cfg["params"])
        cands[arm] = {config_id(p): p}
        with _quiet():
            row = gs.run_trial(Path("/nonexistent") / stem / tac.FAMILY[arm], tac.FAMILY[arm], config_id(p), p,
                               "evaluation", loader, seed, 4, 2, test=True, study=STUDY)
        assert row["status"] == "completed"
    monkeypatch.setattr(tac, "arm_config", lambda s, a: dict(candidates=cands[a]))
    with _quiet():
        tac.run_pairrf(STUDY, stem, seed, ("nob", "knn"))
    for arm in ("nob", "knn"):
        ev = tracking.load_unit(itc.ukey(STUDY, stem, f"{arm}_eval", seed), config=None, arrays=False)
        r = records.record(ev, "rows")[0]
        assert r["retrieval_error"] == pytest.approx(tac.trial_error(tac.arm_source(stem, seed, arm, STUDY)[1])["err"],
                                                     rel=1e-5, abs=1e-6)
    opened = []
    real = tracking.open_run
    monkeypatch.setattr(tracking, "open_run", lambda *a, **k: opened.append(a) or real(*a, **k))
    with _quiet():
        tac.run_pairrf(STUDY, stem, seed, ("nob", "knn"))
    assert opened == []  # complete units are never recomputed
    monkeypatch.setattr(tracking, "open_run", real)
    res = tmp_path / "res"
    with _quiet():
        rc = tac.summarize(STUDY, [stem], [seed], res)
    assert rc == 2  # shw / wknn adapters missing: an incomplete study exits non-zero
    # declared rule: an adapter context recorded as unavailable is listed, not missing; the task drops from that pipeline
    real_ctx = tac.context_unavailable
    monkeypatch.setattr(tac, "context_unavailable", lambda st, t, a, s, r: "a class missing from the case base")
    with _quiet():
        rc = tac.summarize(STUDY, [stem], [seed], res)
    assert rc == 0
    comp = list(csv.DictReader(open(res / "completeness.csv")))
    assert len(comp) == 2 and all(c["status"].startswith("unavailable") for c in comp)
    shw_rf = [c for c in csv.DictReader(open(res / "comparisons.csv"))
              if c["kind"] == "primary" and c["scope"] == "all" and c["A"] == "shw_rf"]
    assert shw_rf and shw_rf[0]["tasks"] == "0"
    monkeypatch.setattr(tac, "context_unavailable", real_ctx)
    with _quiet():
        tac.run_pairrf(STUDY, stem, seed, ("shw", "wknn"))
        rc = tac.summarize(STUDY, [stem], [seed], res)
    assert rc == 0
    pt = list(csv.DictReader(open(res / "per_task.csv")))
    assert all(pt[0][f"{m}_{p}"] != "" for m in ("ac",) + tac.ARMS for p in tac.PIPES)
    assert pt[0]["knn_params"] == "0" and int(pt[0]["ac_params"]) > int(pt[0]["wknn_params"])
    comps = list(csv.DictReader(open(res / "comparisons.csv")))
    prim = [c for c in comps if c["kind"] == "primary" and c["scope"] == "all"]
    assert {c["A"] for c in prim} == {f"{a}_{p}" for a in tac.ARMS for p in tac.PIPES}
    assert all(c["holm_family_size"] in ("0", "1", "2", "3", "4") for c in prim)
    md = (res / "summary.md").read_text()
    assert "not a PI decision" in md and "INCOMPLETE" not in md and "Reading" in md
    assert "no rank table (opt-in" in md  # default summary reads runs/ only
    with pytest.raises(FileNotFoundError):  # an explicitly requested dump must exist
        tac.summarize(STUDY, [stem], [seed], res, units=tmp_path / "no_dump.jsonl")


def test_missing_arm_unit_fails_loudly(monkeypatch, tmp_path):
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        tac.arm_source("regression__yacht", 50, "nob", STUDY)
    with pytest.raises(SystemExit):
        tac.resolve_task("no_such_task")
    with pytest.raises(SystemExit):
        tac.main(["pairrf", "--study", STUDY, "--tasks", "regression__yacht", "--arms", "bogus"])


def test_reading_rule():
    assert "earns its place" in tac.reading(dict(p_holm=0.01, gmr=1.2))
    assert tac.reading(dict(p_holm=0.01, gmr=0.8)).startswith("better")
    assert tac.reading(dict(p_holm=0.2, gmr=1.2)).startswith("no detectable")
    assert tac.reading(dict(p_holm=float("nan"), gmr=1.0)) == "not computable"


# --------------------------------------------------------------------------- configs, declaration, paths


def test_configs_are_generated_and_match_the_control_configs():
    assert tac.main(["configs", "--check"]) == 0
    assert len(tac.stems()) == 29
    for s in tac.stems():
        for a in tac.ARMS:
            cands = tac.arm_config(s, a)["candidates"]
            assert len(cands) == 1
            if a != "knn":
                assert list(cands) == [itc.task_config(s)["candidate_id"]]
            else:
                assert next(iter(cands.values()))["representation"] == "raw"


def test_declaration_and_r760_unit_paths(tmp_path):
    text = (tac.PACK / "DECLARATION.md").read_text(encoding="utf-8")
    assert CHOICE in text and tac.DEFAULT_STUDY in text
    for word in ("requires_grad", "1/S", "Holm", "weighted kNN", "nnknn_ac", "never retrained", "jobs_1", "jobs_3"):
        assert word in text, word
    from model.common.tracking import MAX_PATH
    root = tmp_path.resolve()
    units = [(s, tac.FAMILY[a], "evaluation", "0" * 16, "s52") for s in tac.stems() for a in tac.ARMS]
    units += [(itc.EXPERIMENT, s, u, "s52") for s in tac.stems() for u in tac.planned_units(tac.ARMS)]
    longest = max(records.event_path_length(tac.DEFAULT_STUDY, *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20
