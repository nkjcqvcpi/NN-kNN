"""Stage 1 arms of the SOTA-gap plan (model/t1/nnknn_wide.py, model/t1/allcase_hyg.py, tools/t1_sota_stage1.py through
tools/t1_sota_gap.py) on small synthetic data; no dataset or recorded run is read (exploratory, our choice, not a PI
decision)."""
from __future__ import annotations

import contextlib
import csv
import functools
import io
import json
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

from model.common import tracking  # noqa: E402
from model.common.artifacts import config_id  # noqa: E402
from model.t1 import allcase_fix as acf  # noqa: E402
from model.t1 import allcase_hyg as hyg  # noqa: E402
from model.t1 import allcase_pair_adapter as adapter  # noqa: E402
from model.t1 import data as data_module  # noqa: E402
from model.t1 import nnknn_wide as nw  # noqa: E402
from model.t1 import records  # noqa: E402
from model.t1 import sota_gap as sg  # noqa: E402
from tools import t1_grid_search as gs  # noqa: E402
from tools import t1_sota_gap as tsg  # noqa: E402
from tools import t1_sota_stage1 as s1  # noqa: E402

BASE = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=2, tau=0.5)
WIDE = dict(plr=True, n_frequencies=8, frequency_scale=0.5, d_embedding=4, dim=16, n_blocks=1, dropout=0.1, lr=3e-3,
            weight_decay=1e-4, tau=0.5, learn_tau=True, case_bias=True, lr_bias=1e-2, sample_rate=1.0, batch_size=16,
            stop_metric="loss")
REG, CLS = "regression__airfoil", "classification__tabarena_363681"   # stems of the declared sets; data are fake


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _fake_xy(task, n=90, d=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 3.0 * y
        X[:6] = X[6:12]
    else:
        X[:6] = X[6:12]
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return X, y


def _split(monkeypatch, task, seed=20, n=90):
    X, y = _fake_xy(task, n=n)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


def _gd(full, numeric=True):
    d = dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
             classes=full.num_classes)
    if numeric:
        d["numeric_columns"] = int(full.X_train.shape[1])
    return d


def _wide(monkeypatch, task, epochs=4, patience=10, n=90, **change):
    full = _split(monkeypatch, task, n=n)
    model, info = nw.fit(dict(WIDE, **change), _gd(full), 3, epochs, patience, device="cpu")
    return full, model, info


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """Two tasks with fake data, tiny budgets and a temporary run root (as the Stage 0 tests)."""
    xy = {t: _fake_xy(t) for t in ("classification", "regression")}
    monkeypatch.setattr(data_module, "_load_raw", lambda name, task, seed: (xy[task][0].copy(), xy[task][1].copy(), {}))
    from tools import t1_insert_clean as itc
    cfg = {}
    for stem in (REG, CLS):
        ds = {"name": "fake", "task_type": sg.task_type_of(stem)}
        cfg[stem] = dict(dataset=ds, splits={"test_frac": .2, "val_frac": .2}, params=dict(BASE),
                         candidate_id=config_id(dict(BASE)), epochs=4, patience=2, torch_threads=1)
    monkeypatch.setattr(itc, "task_config", lambda s: cfg[s])

    @functools.cache
    def load(stem, seed):
        return data_module.make_splits("fake", sg.task_type_of(stem), int(seed), test_frac=.2, val_frac=.2)
    monkeypatch.setattr(tsg, "load_data", load)
    monkeypatch.setattr(tsg, "stems", lambda: (CLS, REG))
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    return SimpleNamespace(load=load, root=root, tmp=tmp_path)


# --------------------------------------------------------------------------- nnknn_wide: the prediction rule


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_wide_output_is_a_convex_combination_of_stored_labels(monkeypatch, task):
    full, model, _ = _wide(monkeypatch, task, epochs=2)
    pred = nw.predict(model, full.X_test)
    r = model.retrieve(full.X_test)
    w = r["weights"].detach()
    assert torch.all(w >= 0) and torch.allclose(w.sum(1), torch.ones(len(w)), atol=1e-6)
    # the prediction is exactly the attention-weighted labels, and softmax(scores / tau) is the attention
    assert np.allclose(pred, (w @ model.labels).numpy(), atol=1e-6)
    assert torch.allclose(torch.softmax(r["scores"] / model.tau, 1), w, atol=1e-6)
    if task == "classification":
        assert pred.shape == (len(full.y_test), full.num_classes)
        assert np.all(pred >= 0) and np.allclose(pred.sum(1), 1.0, atol=1e-6)
    else:
        y = full.y_train.numpy()
        assert pred.shape == (len(full.y_test), 1)
        assert pred.min() >= y.min() - 1e-6 and pred.max() <= y.max() + 1e-6


def test_wide_distance_is_euclidean_without_a_bnd_tensor(monkeypatch):
    q, c = torch.randn(7, 5, dtype=torch.float64), torch.randn(11, 5, dtype=torch.float64)
    assert torch.allclose(nw.pairwise_distances(q, c), torch.cdist(q, c), atol=1e-6)
    full, model, _ = _wide(monkeypatch, "regression", epochs=1)
    r = model.retrieve(full.X_val)
    ref = torch.cdist(r["query_features"].double(), r["case_features"].double())
    # float32 expansion: the square root amplifies the cancellation error only near distance 0
    assert torch.allclose(r["distances"].double(), ref, atol=5e-3)
    assert torch.allclose(r["distances"].double()[ref > 0.5], ref[ref > 0.5], rtol=1e-3)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_wide_query_own_case_gets_zero_weight_in_training(monkeypatch, task):
    full, model, _ = _wide(monkeypatch, task, epochs=1)
    model.train()
    b = torch.tensor([0, 5, 9, 17])
    n = model.case_count()
    r = nw.training_retrieval(model, full.X_train, b, torch.arange(n))
    assert torch.all(r["weights"][torch.arange(4), b] == 0)
    assert torch.allclose(r["weights"].sum(1), torch.ones(4), atol=1e-6)
    loss, _ = nw.task_loss(model, r, full.y_train[b])
    assert torch.isfinite(loss)
    model.eval()
    with torch.no_grad():
        rr = model.retrieve(full.X_train[b], query_case_ids=b)
    assert torch.all(rr["weights"][torch.arange(4), b] == 0)


def test_wide_sampled_candidates_never_include_the_query(monkeypatch):
    full, model, _ = _wide(monkeypatch, "classification", epochs=1)
    model.train()
    n = model.case_count()
    g = torch.Generator().manual_seed(0)
    for _ in range(30):
        cand = nw.sample_candidates(n, 0.3, g)
        assert len(cand) == round(0.3 * n) and torch.equal(cand, cand.sort().values) and len(set(cand.tolist())) == len(cand)
        b = torch.randperm(n, generator=g)[:8]
        r = nw.training_retrieval(model, full.X_train, b, cand)
        eligible = ~r["excluded"]
        # the eligible candidates of a query never include its own case, and every query keeps some
        assert not torch.any(eligible & (cand[None, :] == b[:, None]))
        assert torch.all(eligible.any(1))
        own = cand[None, :] == b[:, None]
        assert torch.all(r["weights"][own] == 0)
    assert torch.equal(nw.sample_candidates(n, 1.0, g), torch.arange(n))
    assert len(nw.sample_candidates(n, 1e-6, g)) == nw.MIN_CANDIDATES


@pytest.mark.parametrize("metric", ["loss", "error"])
def test_wide_restores_the_best_epoch(monkeypatch, metric):
    full, model, info = _wide(monkeypatch, "classification", epochs=8, patience=100, stop_metric=metric, lr=3e-2)
    hist = info["history"]
    assert info["epochs_run"] == 8 and len(hist) == 8
    keys = [nw.criterion_key(dict(loss=h["val_loss"], error=h["val_error"]), metric) for h in hist]
    best = min(range(len(keys)), key=lambda i: (keys[i], i))
    assert info["best_epoch"] == best + 1
    now = nw.val_scores(nw.predict_tensor(model, full.X_val), full.y_val, "classification")
    assert now["loss"] == pytest.approx(hist[best]["val_loss"], rel=1e-5)
    assert now["error"] == pytest.approx(hist[best]["val_error"])


def test_wide_state_round_trip_and_frozen_options(monkeypatch):
    full, model, info = _wide(monkeypatch, "regression", epochs=3, learn_tau=False, case_bias=False, lr_bias=None,
                              plr=False, n_frequencies=None, frequency_scale=None, d_embedding=None, sample_rate=0.4)
    assert model.tau == pytest.approx(WIDE["tau"]) and torch.all(model.biases == 0)
    assert not isinstance(model.biases, torch.nn.Parameter) and model.encoder.plr is None
    back = nw.from_state(dict(model_state=model.state_dict(), info=info))
    assert np.allclose(nw.predict(back, full.X_test), nw.predict(model, full.X_test), atol=1e-6)
    with pytest.raises(ValueError):
        nw.check_parameters(dict(WIDE, plr=False))       # plr keys must be null without plr
    with pytest.raises(ValueError):
        nw.check_parameters(dict(WIDE, case_bias=False))  # lr_bias must be null without the bias
    with pytest.raises(ValueError):
        nw.check_parameters({k: v for k, v in WIDE.items() if k != "tau"})


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_wide_runs_pair_rf_context_and_the_deletion_tools_unchanged(monkeypatch, task):
    from tools import t1_explain_eval as ee
    full, model, _ = _wide(monkeypatch, task, epochs=2, n=120)
    ctx = adapter.build_context(model, full, 10)
    assert np.allclose(ctx["val"]["p0_all"], nw.predict(model, full.X_val), atol=1e-5)
    assert ctx["train"]["indices"].shape == (len(full.y_train), 10)
    assert not np.any(ctx["train"]["indices"] == np.arange(len(full.y_train))[:, None])
    A = ee.core_arrays(model)
    s = np.concatenate([z for _, z, _ in ee.retrieval_blocks(model, full.X_test)]) * A["inv_tau"]
    out, full_pred = ee.deletion(s, A["Y"], task, 0, n_random=2)
    assert np.allclose(full_pred["ret"].reshape(len(s), -1), nw.predict(model, full.X_test), atol=1e-5)
    assert "ret_m1" in out


# --------------------------------------------------------------------------- nnknn_ac_hyg / nnknn_acd


def _hyg_fit(full, family, extra, epochs=4, patience=10, seed=5):
    with _quiet():
        return hyg.fit(family, dict(BASE, **extra), _gd(full, numeric=False), seed, epochs, patience,
                       gs.nnknn_core_settings)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_hyg_with_the_ac_settings_is_the_ac_training_loop(monkeypatch, task):
    full = _split(monkeypatch, task)
    model, info = _hyg_fit(full, hyg.FAMILY, hyg.AC_HYGIENE)
    torch.manual_seed(5)
    np.random.seed(5)
    with _quiet():
        ref, rinfo = acf.fit(acf.CONTROL, dict(BASE), _gd(full, numeric=False), 5, 4, 10, gs.nnknn_core_settings)
    assert [h["val_loss"] for h in info["history"]] == pytest.approx([h["val_loss"] for h in rinfo["history"]],
                                                                       rel=1e-6, abs=1e-9)
    assert info["best_epoch"] == rinfo["best_epoch"]
    for k, v in ref.state_dict().items():
        assert torch.allclose(model.state_dict()[k].float(), v.float(), atol=1e-6), k


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_hyg_query_own_case_gets_zero_weight_with_a_learned_temperature(monkeypatch, task):
    full = _split(monkeypatch, task)
    model, info = _hyg_fit(full, hyg.FAMILY, dict(learn_tau=True, case_bias=False, clip="group_1.0",
                                                  stop_metric="error"), epochs=3)
    b = torch.tensor([1, 4, 7])
    with torch.no_grad():
        r = model.retrieve(full.X_train[b], query_case_ids=b)
    assert torch.all(r["weights"][torch.arange(3), b] == 0)
    assert torch.allclose(r["weights"].sum(1), torch.ones(3), atol=1e-6)
    # the learned temperature moved, base.tau follows it, the frozen biases stayed at the warm start
    assert model.base.tau == pytest.approx(float(model.log_tau.detach().exp()))
    assert not model.base.biases.requires_grad
    assert torch.allclose(model.base.biases, torch.full_like(model.base.biases, model.base.case_default_bias))
    pred = hyg.predict(model, full.X_test)
    if task == "classification":
        assert np.allclose(pred.sum(1), 1.0, atol=1e-6)
    else:
        y = full.y_train.numpy()
        assert pred.min() >= y.min() - 1e-5 and pred.max() <= y.max() + 1e-5
    back = hyg.from_state(dict(model_state=model.state_dict(), info=info))
    assert back.base.tau == pytest.approx(model.base.tau)
    assert np.allclose(hyg.predict(back, full.X_test), pred, atol=1e-6)


def test_hyg_restores_the_best_epoch_under_either_metric(monkeypatch):
    full = _split(monkeypatch, "classification")
    for metric in ("loss", "error"):
        model, info = _hyg_fit(full, hyg.FAMILY, dict(learn_tau=False, case_bias=True, clip="none",
                                                      stop_metric=metric), epochs=6, patience=100)
        hist = info["history"]
        keys = [hyg.criterion_key(dict(loss=h["val_loss"], error=h["val_error"]), metric) for h in hist]
        best = min(range(len(keys)), key=lambda i: (keys[i], i))
        assert info["best_epoch"] == best + 1
        now = hyg.validation(model, full.X_val, full.y_val)
        assert now["loss"] == pytest.approx(hist[best]["val_loss"], rel=1e-6)


def test_acd_is_ac_with_duplicate_excluding_loo(monkeypatch):
    full = _split(monkeypatch, "regression")
    model, info = _hyg_fit(full, hyg.ACD, {})
    assert info["spec"]["loo"] == "id_or_distance" and info["spec"]["family"] == hyg.ACD
    assert {k: v for k, v in info["spec"].items() if k in acf.SWITCHES[acf.CONTROL] and k != "loo"} == \
        {k: v for k, v in acf.SWITCHES[acf.CONTROL].items() if k != "loo"}
    # the same as allcase_fix.build + allcase_fix.train with those switches
    cc = acf.CoreConfig(task_type="regression", seed=5, epochs=4, patience=10, **gs.nnknn_core_settings(dict(BASE)))
    torch.manual_seed(5)
    np.random.seed(5)
    ref = acf.build(full.X_train, full.y_train, cc, None, info["spec"])
    with _quiet():
        _, rrec = acf.train(ref, full.X_train, full.y_train, full.X_val, full.y_val, cc)
    assert [h["val_loss"] for h in rrec["history"]] == [h["val_loss"] for h in info["history"]]
    assert any(h["train_distance_excluded_pairs"] > 0 for h in info["history"])   # the fake data hold duplicates
    back = hyg.from_state(dict(model_state=model.state_dict(), info=info))
    assert isinstance(back, acf.AllCaseFix) and not isinstance(back, hyg.HygFix)
    with pytest.raises(ValueError):
        hyg.check_parameters(hyg.ACD, dict(BASE, clip="none"))


# --------------------------------------------------------------------------- configurations and registration


def test_config_generation_counts_and_pairing():
    assert len(s1.ac_configs()) == 32 == s1.N_EQUAL
    assert [e["cid"] for e in s1.arm_entries("ac")] == [e["cid"] for e in s1.arm_entries("acd")]
    h = s1.arm_entries("ac_hyg")
    assert len(h) == 100 and len({e["cid"] for e in h}) == 100
    assert [e["cid"] for e in h] == [config_id(p) for p in s1.hyg_configs()]   # seeded: the same list every time
    for e in h:
        hyg.check_parameters(hyg.FAMILY, e["params"])
    w = s1.arm_entries("wide")
    assert len(w) == 32 and all(nw.check_parameters(e["params"]) for e in w)
    f = s1.arm_entries("wide_fact")
    assert len(f) == 64 and len(s1.fact_cells()) == 8
    for e in f:
        nw.check_parameters(e["params"])
        assert e["params"]["dim"] == e["cell"]["width"] and e["params"]["plr"] == (e["cell"]["plr"] == "on")
        assert e["params"]["n_blocks"] in (1, 2)
        if e["cell"]["reg"] == "off":
            assert e["params"]["dropout"] == 0 and e["params"]["weight_decay"] == 0
    cells = s1.entry_cells("wide_fact")
    for factor, levels in s1.FACT_FACTORS.items():
        assert [len(s1.fact_options(cells, factor, lv)) for lv in levels] == [32, 32]
    # paired cells: index j shares every value the cell does not fix
    fixed = {"dim", "plr", "n_frequencies", "frequency_scale", "d_embedding", "dropout", "weight_decay"}
    by_j = {}
    for e in f:
        by_j.setdefault(e["index"], []).append({k: v for k, v in e["params"].items() if k not in fixed})
    assert all(all(x == v[0] for x in v) for v in by_j.values())


def test_stage1_config_files_are_current():
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0
        assert tsg.main(["configs", "--check", "--arm", "ac_hyg"]) == 0


def test_registration_leaves_existing_families_unchanged(monkeypatch, tmp_path):
    # the existing family sets are exactly as before; the new ones are disjoint from them
    assert gs.ALLCASE_FIX == {"nnknn_ac", "nnknn_acg", "nnknn_acl", "nnknn_acr", "nnknn_acf", "nnknn_acft"}
    assert gs.NNKNN_VARIANTS == {"nnknn_emb", "nnknn_ens", "nnknn_samp", "nnknn_ts", "nnknn_plus"}
    assert gs.ABLATE_CORE == {"nnknn_abl_nob", "nnknn_abl_shw", "nnknn_abl_wknn", "nnknn_abl_knn"}
    old = gs.ALLCASE_FIX | gs.NNKNN_VARIANTS | gs.PREP_VARIANTS | gs.ABLATE_CORE | gs.AUDIT_ABLATE | gs.SKLEARN_COMPARATORS
    assert not (old & (gs.NNKNN_WIDE | gs.ALLCASE_HYG))
    # generated configurations of existing families are byte-identical to the committed ones (Stage 0 plan, the
    # audit ablation's phase 3a / 3c configs, the all-case grid used as the Stage 1 parent)
    from tools import t1_audit_ablate as taa
    with contextlib.redirect_stderr(io.StringIO()), _quiet():
        assert tsg.main(["configs", "--check"]) == 0
        assert taa.main(["configs", "--phase", "3a", "--check"]) == 0
        assert taa.main(["configs", "--phase", "3c", "--check"]) == 0
    assert all(set(p) == acf.BASE_PARAMETERS for p in s1.ac_configs())
    # the grid's nnknn_ac dispatch gives the same model as allcase_fix.fit
    full = _split(monkeypatch, "classification")
    with _quiet():
        a, _ = gs.fit_candidate("nnknn_ac", dict(BASE), _gd(full, numeric=False), 4, 2, 5)
        torch.manual_seed(4)
        np.random.seed(4)
        b, _ = acf.fit("nnknn_ac", dict(BASE), _gd(full, numeric=False), 4, 2, 5, gs.nnknn_core_settings)
    assert np.allclose(gs.prediction(a, "nnknn_ac", full.X_test, "classification"), acf.predict(b, full.X_test))
    # and the new families go through the grid's dispatch too
    d = _gd(full)
    with _quiet():
        m, _ = gs.fit_candidate("nnknn_wide", dict(WIDE), d, 4, 2, 5)
        h, _ = gs.fit_candidate("nnknn_ac_hyg", dict(BASE, **hyg.AC_HYGIENE), d, 4, 2, 5)
    assert gs.prediction(m, "nnknn_wide", full.X_val, "classification").shape == (len(full.y_val), full.num_classes)
    assert gs.prediction(h, "nnknn_ac_hyg", full.X_val, "classification").shape == (len(full.y_val), full.num_classes)


# --------------------------------------------------------------------------- the Stage 1 driver


def _small(monkeypatch, n=3):
    """Every arm limited to its first n configurations, 3 epochs, 1 finalist per seed."""
    real = s1.declared.__wrapped__
    monkeypatch.setattr(s1, "declared", functools.cache(lambda arm: real(arm)[:n] if arm != "wide_fact" else
                                                        tuple(e for i, e in enumerate(real(arm)) if i % 8 < 1)))
    monkeypatch.setattr(s1, "N_EQUAL", n)
    monkeypatch.setattr(s1, "EPOCHS", 3)
    monkeypatch.setattr(s1, "PATIENCE", 1)
    monkeypatch.setattr(s1, "FINALISTS", 1)


def test_stage1_end_to_end_idempotent_and_summary(fake, monkeypatch):
    _small(monkeypatch)
    study = "s1_test"
    tasks = [CLS, REG]
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("ac", "acd", "ac_hyg", "wide", "wide_fact"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
        for arm in ("ac_rf", "wide_rf"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks]) == 0
    u = tracking.load_unit(s1.screen_key(study, "wide", REG, s1.declared("wide")[0][0], 20), config=None,
                           arrays=True)
    assert u is not None and set(records.unordered(u.record("scores"))) == {"all", "A", "B"}
    assert len(u.series("val_loss")) == 3 and u.array("validation_prediction").shape[0] == len(fake.load(REG, 20).y_val)
    assert "model" in u.states()
    # a rerun opens nothing
    opened = []
    real = tracking.open_run
    monkeypatch.setattr(tracking, "open_run", lambda *a, **k: opened.append(a) or real(*a, **k))
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "ac_hyg", "--study", study, "--tasks", REG]) == 0
        assert tsg.main(["run", "--arm", "wide_rf", "--study", study, "--tasks", CLS]) == 0
    assert opened == []
    monkeypatch.setattr(tracking, "open_run", real)
    out = fake.tmp / "res"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        code = s1.summarize(study, out, tasks=tasks)
    comps = {(c["A"], c["B"]): c for c in csv.DictReader(open(out / "comparisons.csv"))}
    for pair in (("wide_rf", "ac_rf"), ("wide", "ac"), ("ac_hyg", "ac"), ("ac_hyg100", "ac_hyg"), ("acd", "ac"),
                 ("fact_plr_on", "fact_plr_off"), ("fact_width_256", "fact_width_32"), ("fact_reg_on", "fact_reg_off")):
        assert int(comps[pair]["tasks"]) == 2, pair
        assert comps[pair]["verdict"] != "incomplete" or comps[pair]["threshold"] == "", pair
    assert comps[("wide_rf", "mnca_q")]["verdict"] == "incomplete"   # S0-2 not run here
    assert code == 2   # the S0-2 ModernNCA-q units are missing
    choices = list(csv.DictReader(open(out / "choices.csv")))
    assert all(r["selected_on"] != r["scoring_seed"] for r in choices)
    assert {r["arm"] for r in choices} >= {"ac", "acd", "ac_hyg", "wide", "ac_rf", "wide_rf"}
    md = (out / "summary.md").read_text()
    assert "not a PI decision" in md and "S1-4 budget" in md


def test_stage1_refuses_eval_seeds_and_writes_job_lines(fake, tmp_path):
    with pytest.raises(SystemExit, match="development seeds"):
        tsg.main(["run", "--arm", "ac", "--study", "s1_test", "--tasks", REG, "--seeds", "50"])
    with pytest.raises(SystemExit):
        tsg.main(["run", "--arm", "ac", "--probe", "base", "--study", "s1_test"])
    for arm in s1.ARMS:
        out = tmp_path / f"{arm}.jsonl"
        with contextlib.redirect_stderr(io.StringIO()):
            assert tsg.main(["jobs", "--arm", arm, "--out", str(out)]) == 0
        lines = [json.loads(x) for x in out.read_text().splitlines()]
        assert lines and len({j["name"] for j in lines}) == len(lines)
        for j in lines:
            argv = j["argv"]
            assert argv[2] == "run" and argv[argv.index("--arm") + 1] == arm
            assert argv[argv.index("--study") + 1] == sg.STUDY and j["est_seconds"] > 0 and j["mem_gb"] >= 1
            seeds = argv[argv.index("--seeds") + 1:]
            assert all(int(s) in sg.DEV_SEEDS for s in seeds if s.isdigit() and len(s) == 2)
        if arm in s1.GPU_ARMS:
            assert len(lines) == 1 and lines[0]["argv"][-2:] == ["--device", "cuda"]
        has_363705 = any("regression__tabarena_363705" in j["argv"] for j in lines)
        assert has_363705 == (arm in ("ac", "acd")), arm   # S1-7's duplicate task is trained for ac and acd
        if arm in ("ac", "acd", "ac_hyg"):   # every configuration of every (task, seed) is covered exactly once
            n = len(s1.declared(arm))
            for stem in s1.arm_tasks(arm):
                for s in sg.DEV_SEEDS:
                    got = []
                    for j in lines:
                        a = j["argv"]
                        if a[a.index("--tasks") + 1] == stem and a[a.index("--seeds") + 1] == str(s):
                            lo, hi = map(int, a[a.index("--configs") + 1].split(":"))
                            got += list(range(lo, hi))
                    assert sorted(got) == list(range(n))
        tl = tmp_path / f"{arm}_t.jsonl"
        if arm in s1.SCREEN_ARMS:
            with contextlib.redirect_stderr(io.StringIO()):
                assert tsg.main(["jobs", "--arm", arm, "--timing", "--out", str(tl)]) == 0
            t = [json.loads(x) for x in tl.read_text().splitlines()]
            assert {j["argv"][2] for j in t} == {"timing"}
            assert len(t) == (2 if arm in s1.GPU_ARMS else 1)


def test_timing_records_seconds_and_memory(fake, monkeypatch):
    monkeypatch.setattr(s1, "TIMING_TASK", REG)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["timing", "--arm", "wide", "--study", "s1_test", "--device", "cpu", "--epochs", "2"]) == 0
        rows = s1.run_timing("s1_test", "ac", "cpu", 2)
    assert len(rows) == s1.TIMING_CONFIGS
    assert all(r["seconds_per_epoch"] > 0 and r["peak_rss_gb"] > 0 and r["epochs_run"] == 2 for r in rows)
    wide = s1.timing_rows("s1_test", epochs=2)
    assert sorted({r["arm"] for r in wide}) == ["ac", "wide"]
    assert s1.timing_rows("s1_test") == []   # the epoch count is part of the unit path
    widths = [p["dim"] for _, p in s1.timing_entries("wide")]
    assert widths == [128, 256, 512]


def test_gpu_job_names_differ_for_task_lists_of_equal_size():
    a = s1.job_lines("wide", tasks=[CLS, REG])[0]["name"]
    b = s1.job_lines("wide", tasks=[CLS, "regression__wine"])[0]["name"]
    assert a != b


def _scores(err):
    return {r: dict(err=err, loss=err, n=10, wrong=None) for r in ("all", "A", "B")}


def test_rf_options_of_a_scoring_seed_are_the_other_seeds_finalists(monkeypatch):
    """Seed 20's and seed 21's best configurations differ: scoring seed s only sees the other seed's finalists."""
    cids = [f"c{i}" for i in range(6)]
    monkeypatch.setattr(s1, "declared", lambda arm: tuple((c, {}) for c in cids))
    monkeypatch.setattr(s1, "FINALISTS", 2)
    errs = {20: [0.1, 0.2, 0.9, 0.9, 0.9, 0.9], 21: [0.9, 0.9, 0.9, 0.1, 0.2, 0.3]}
    monkeypatch.setattr(s1, "screen_scores", lambda study, arm, stem, root=None, cids=None: (
        {s: {c: _scores(e) for c, e in zip(cids_all, errs[s])} for s in (20, 21)}, []))
    cids_all = cids
    monkeypatch.setattr(s1, "context_available", lambda *a, **k: True)
    fin = s1.finalists_by_seed("st", "ac", REG)
    assert fin == {20: ["c0", "c1"], 21: ["c3", "c4"]}
    assert s1.finalists("st", "ac", REG) == ["c0", "c1", "c3", "c4"]   # the forests run on the union
    opts = s1.rf_options("st", "ac_rf", REG)
    for s in sg.DEV_SEEDS:
        own = {o.split("|")[0] for o in opts[s]}
        assert own == set(fin[s1.other_seed(s)])
        assert not (set(fin[s]) - set(fin[s1.other_seed(s)])) & own
    # the choice for scoring seed 21 is made among seed 20's finalists, on seed 20's half B
    by_seed = {s: {f"{c}|{o}": _scores(e + 0.01 * k) for c, e in zip(cids, errs[s])
                   for k, o in enumerate(tsg.RF_OPTIONS)} for s in sg.DEV_SEEDS}
    ch = s1.chosen(by_seed, opts)
    assert ch[21]["option"].split("|")[0] == "c0" and ch[20]["option"].split("|")[0] == "c3"
    # an unavailable context drops the finalist on both scoring seeds alike
    monkeypatch.setattr(s1, "context_available", lambda study, arm, stem, cid, root=None: cid != "c0")
    opts = s1.rf_options("st", "ac_rf", REG)
    assert all(not o.startswith("c0|") for s in sg.DEV_SEEDS for o in opts[s]) and opts[21]


def test_screen_units_stop_on_half_a_and_select_on_half_b(fake, monkeypatch):
    _small(monkeypatch, n=2)
    seen = []
    real = s1.fit_family

    def spy(family, params, d, seed, *a, **k):
        seen.append(len(d["y_val"]))
        return real(family, params, d, seed, *a, **k)
    monkeypatch.setattr(s1, "fit_family", spy)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "ac", "--study", "s1_rows", "--tasks", REG, "--seeds", "20"]) == 0
    data = fake.load(REG, 20)
    half_a = len(tsg.row_sets(data, 20)["A"])
    assert seen and all(n == half_a for n in seen) and half_a < len(data.y_val)
    u = tracking.load_unit(s1.screen_key("s1_rows", "ac", REG, s1.declared("ac")[0][0], 20), config=None,
                           arrays=True)
    assert records.unordered(u.record("row"))["early_stop_rows"] == "A"
    assert s1.screen_config("ac", REG, "x", {}, 20, data)["early_stop_rows"] == "A"
    assert u.array("validation_prediction").shape[0] == len(data.y_val)   # the prediction covers every row
    by_seed = {20: {"x": _scores(0.5), "y": dict(_scores(0.1), B=dict(err=0.9, loss=0.9, n=5))},
               21: {"x": _scores(0.5), "y": dict(_scores(0.1), B=dict(err=0.9, loss=0.9, n=5))}}
    assert s1.chosen(by_seed, ["x", "y"])[20]["option"] == "x"   # selection reads half B, not rows all


def test_a_diverged_configuration_is_recorded_as_the_worst_option(fake, monkeypatch):
    _small(monkeypatch, n=2)

    def boom(*a, **k):
        raise nw.NonFiniteLoss("non-finite nnknn_wide training loss")
    monkeypatch.setattr(s1, "fit_family", boom)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "wide", "--study", "s1_div", "--tasks", REG, "--device", "cpu"]) == 0
    sc, missing = s1.screen_scores("s1_div", "wide", REG)
    assert not missing
    assert all(v[r]["err"] == float("inf") for s in sc for v in sc[s].values() for r in ("all", "A", "B"))
    assert s1.chosen(sc, [c for c, _ in s1.declared("wide")]) is not None
    assert s1.finalists_by_seed("s1_div", "wide", REG) == {20: [], 21: []}
    nan = {"all": dict(err=float("nan"), loss=1.0, n=3), "B": dict(err=0.2, loss=0.3, n=2)}
    fixed = s1.finite_scores(nan)
    assert fixed["all"]["err"] == float("inf") and fixed["B"]["err"] == 0.2
