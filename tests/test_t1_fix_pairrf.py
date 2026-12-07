"""Pair random-forest adapter on the audit-fixed all-case core (tools/t1_fix_pairrf.py, model/t1/fix_pairrf.py), on
small synthetic data (no dataset is read; exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import csv
import io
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

from model.common import tracking  # noqa: E402
from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import fix_pairrf as fp  # noqa: E402
from model.t1 import records  # noqa: E402
from tools import t1_fix_pairrf as fx  # noqa: E402
from tools import t1_insert_clean as itc  # noqa: E402
import test_t1_insert_clean as tic  # noqa: E402  (synthetic splits, hand models, recorded-trial helper)

STUDY = "fixpairrf_test"


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


# --------------------------------------------------------------------------- query flags


def test_query_flags_match_the_recorded_diagnostics_on_a_collapsing_hand_model():
    # case 1 has a negative glocal mixing row: W < 0, distance clamped to 0 from every query -> collapsed top-1
    m = tic._hand_model([[0.0], [2.0], [5.0]], [0, 1, 0], [0.1, 0.9, 0.3], G=[[1.0], [-1.0], [1.0]])
    X = torch.tensor([[0.5], [2.0], [4.0], [0.0]])
    flags = fp.query_flags(m, X)
    diag = af.diagnostics(m, X, torch.tensor([0, 1, 0, 0]))
    assert flags["neg_cases"] == 1 and diag["w_cases_any_neg_share"] == pytest.approx(1 / 3)
    assert int(flags["top1_collapsed"].sum()) == diag["test_top1_collapsed"]
    assert flags["top1_neg_case"].all() and int(flags["top1_collapsed"].sum()) == 3
    # the query equal to case 1 is a duplicate, not collapsed; query 0.0 duplicates case 0
    assert not flags["top1_collapsed"][1] and flags["top1_duplicate"][1]
    w = m.retrieve(X)["weights"]
    np.testing.assert_allclose(flags["neg_case_mass"], w[:, 1].detach().numpy(), rtol=1e-6)
    # fixed weights: nothing negative, nothing collapsed
    ok = tic._hand_model([[0.0], [2.0], [5.0]], [0, 1, 0], [0.1, 0.9, 0.3])
    f2 = fp.query_flags(ok, X)
    assert f2["neg_cases"] == 0 and not f2["top1_collapsed"].any() and not f2["neg_case_mass"].any()


# --------------------------------------------------------------------------- driver end to end


def _record(stem, full, family, params, seed, study):
    import tools.t1_grid_search as gs
    from model.common.artifacts import config_id

    def loader(s):
        return full
    loader.definition = {"dataset": {"name": "fake", "task_type": full.task_type},
                         "splits": {"test_frac": .2, "val_frac": .2}}
    cid = config_id(params)
    with _quiet():
        row = gs.run_trial(Path("/nonexistent") / stem / family, family, cid, params, "evaluation", loader, seed, 4, 2,
                           test=True, study=study)
    assert row["status"] == "completed"
    return cid, row


def _setup(monkeypatch, tmp_path, task, stem, seed=50):
    from model.common.artifacts import config_id
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    full = tic._split(monkeypatch, task, n=90)
    cfg = tic._patch_task(monkeypatch, stem, full)
    tic._record_full_core(stem, full, cfg, seed)
    p_fx = dict(cfg["params"], tau=1.0)
    p_other = dict(cfg["params"], tau=2.0)
    cid_fx, trial_fx = _record(stem, full, fx.FIX, p_fx, seed, fx.SOURCE_STUDY)
    cands = {cid_fx: p_fx, config_id(p_other): p_other}
    monkeypatch.setattr(fx, "acft_config", lambda s: dict(candidates=cands, tau_grid=[1.0, 2.0]))
    with _quiet():  # the recorded ac + pair RF: insert_clean's arm 'full'
        itc.run_split(fx.INS_STUDY, stem, seed, arms=("full",))
    return root, full, trial_fx


@pytest.mark.parametrize("task,stem", [("classification", "classification__iris"), ("regression", "regression__yacht")])
def test_run_split_end_to_end_idempotent_and_summary(monkeypatch, tmp_path, task, stem):
    seed = 50
    root, full, trial_fx = _setup(monkeypatch, tmp_path, task, stem, seed)
    with _quiet():
        fx.run_split(STUDY, stem, seed)
    units = {u: tracking.load_unit(itc.ukey(STUDY, stem, u, seed), config=None, arrays=False)
             for u in fx.planned_units()}
    assert all(v is not None for v in units.values()), [k for k, v in units.items() if v is None]
    # the acft adapter: identical recipe to insert_clean's arm 'full' (same candidates, K, selection rule)
    ev = records.record(units["acft_eval"], "rows")[0]
    ac_ev = tracking.load_unit(itc.ukey(fx.INS_STUDY, stem, "full_eval", seed), config=None, arrays=False)
    for u, arm in ((units["acft_l0"], "acft"), (units["acft_l1"], "acft")):
        cid = records.record(u, "row")["candidate"]
        ac_c = tracking.load_unit(itc.ukey(fx.INS_STUDY, stem, f"full_{cid}", seed), config=None, arrays=False)
        assert u.config["settings"] == ac_c.config["settings"]
    assert ac_ev.config["test_sets"] == ["full"] and units["acft_eval"].config["test_sets"] == ["acft"]
    tm = trial_fx["test_metrics"]
    want = (1 - tm["accuracy"]) if task == "classification" else tm["rmse_standardized"]
    assert ev["retrieval_error"] == pytest.approx(want, rel=1e-5, abs=1e-6)
    fl = records.record(units["qd_acft"], "row")
    assert fl["neg_cases"] == 0 and fl["matches_recorded_collapsed"]  # acft: glocal_fix weights are non-negative
    assert records.record(units["qd_ac"], "row")["matches_recorded_collapsed"]
    # a rerun opens nothing
    opened = []
    real_open = tracking.open_run
    monkeypatch.setattr(tracking, "open_run", lambda *a, **k: opened.append(a) or real_open(*a, **k))
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        fx.run_split(STUDY, stem, seed)
    assert opened == [] and out.getvalue().count("[recorded]") == len(units)
    monkeypatch.setattr(tracking, "open_run", real_open)
    # summary (one seed)
    res = tmp_path / "res"
    with _quiet():
        fx.summarize(STUDY, [stem], [seed], res)
    rows = list(csv.DictReader(open(res / "rows.csv")))
    assert {r["core"] for r in rows} == {"ac", "acft"}
    acft = next(r for r in rows if r["core"] == "acft")
    assert float(acft["rf_error"]) == pytest.approx(ev["test_error"]) and float(acft["ret_error"]) == pytest.approx(want)
    if task == "regression":
        # the wrong-direction rate is regression_diagnostics' count over the applied corrections
        from tools.t1_adaptation_diagnostics import regression_diagnostics
        ctx = itc.numpy_state(units["ctx_acft"].load_state("context"))["test"]
        final = itc.numpy_state(units["acft_eval"].load_state("test_predictions"))["acft"]
        s, _, _ = regression_diagnostics(ctx["p0_all"].reshape(-1), final.reshape(-1), ctx["target"].reshape(-1))
        active = s["n"] - s["count_unchanged"]
        want_rate = s["count_wrong_direction"] / active if active else None
        got = acft["wrong_direction_rate"]
        assert (got == "" and want_rate is None) or float(got) == pytest.approx(want_rate)
    comps = list(csv.DictReader(open(res / "comparisons.csv")))
    assert {(c["A"], c["B"]) for c in comps if c["scope"] == "all"} == {*fx.PRIMARY, *fx.REFERENCE,
                                                                        ("gain(acft)", "gain(ac)")}
    groups = list(csv.DictReader(open(res / "query_groups.csv")))
    n_test = len(full.y_test)
    for g in fx.GROUPS:
        for core in fx.CORES:
            sub = [r for r in groups if r["group"] == g and r["core"] == core and r["task_type"] == task]
            assert sum(int(r["n"]) for r in sub) == n_test
    md = (res / "summary.md").read_text()
    assert "not a PI decision" in md and "wrong way" in md and "missing: 0" in md


def test_missing_and_ambiguous_acft_source_fail_loudly(monkeypatch, tmp_path):
    from model.common.artifacts import config_id
    stem = "classification__iris"
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    full = tic._split(monkeypatch, "classification", n=90)
    cfg = tic._patch_task(monkeypatch, stem, full)
    p1, p2 = dict(cfg["params"], tau=1.0), dict(cfg["params"], tau=2.0)
    monkeypatch.setattr(fx, "acft_config", lambda s: dict(candidates={config_id(p1): p1, config_id(p2): p2},
                                                          tau_grid=[1.0, 2.0]))
    with _quiet(), pytest.raises(FileNotFoundError, match="never trained here"):
        fx.run_split(STUDY, stem, 50)
    _record(stem, full, fx.FIX, p1, 50, fx.SOURCE_STUDY)
    _record(stem, full, fx.FIX, p2, 50, fx.SOURCE_STUDY)
    with _quiet(), pytest.raises(AssertionError, match="several"):
        fx.run_split(STUDY, stem, 50)


def test_gain_compare_definition():
    seeds = [50]
    mk = lambda e, w=None, n=10: {50: dict(test_error=e, n=n, wrong=w)}  # noqa: E731
    cells = {("ac_ret", "regression__a"): mk(0.5), ("ac_rf", "regression__a"): mk(0.4),
             ("acft_ret", "regression__a"): mk(0.5), ("acft_rf", "regression__a"): mk(0.25),
             ("ac_ret", "classification__b"): mk(0.2, 2), ("ac_rf", "classification__b"): mk(0.1, 1),
             ("acft_ret", "classification__b"): mk(0.3, 3), ("acft_rf", "classification__b"): mk(0.2, 2)}
    g = fx.gain_compare(cells, ["regression__a", "classification__b"], seeds)
    per = {r["task"]: r for r in g["per_task"]}
    assert per["regression__a"]["result"] == "win"
    assert per["regression__a"]["log_gain_ratio"] == pytest.approx(math.log(0.5) - math.log(0.8))
    # one fix each (2 -> 1 vs 3 -> 2): equal absolute change, but ac's relative gain is larger -> loss on D's scale
    assert per["classification__b"]["result"] == "loss" and per["classification__b"]["log_gain_ratio"] > 0
    assert per["classification__b"]["abs_change_diff"] == pytest.approx(0.0)
    assert g["wtl"] == "1/0/1" and g["undefined"] == 0
    assert g["gmr"] == pytest.approx(math.exp(sum(r["log_gain_ratio"] for r in g["per_task"]) / 2))


def test_gain_compare_one_scale_when_absolute_and_relative_disagree():
    # n = 100: acft 3 -> 2 wrong, ac 20 -> 18 wrong. Absolute: (2 - 3) - (18 - 20) = +1 (acft gains less);
    # relative: D = log(2.5 / 3.5) - log(18.5 / 20.5) ~ -0.234 (acft gains more). W/T/L, GMR and Wilcoxon all follow D.
    mk = lambda w: {50: dict(test_error=w / 100, n=100, wrong=w)}  # noqa: E731
    cells = {("ac_ret", "classification__b"): mk(20), ("ac_rf", "classification__b"): mk(18),
             ("acft_ret", "classification__b"): mk(3), ("acft_rf", "classification__b"): mk(2)}
    g = fx.gain_compare(cells, ["classification__b"], [50])
    r = g["per_task"][0]
    D = math.log(2.5 / 3.5) - math.log(18.5 / 20.5)
    assert r["log_gain_ratio"] == pytest.approx(D) and D < -0.2
    assert r["result"] == "win" and g["wtl"] == "1/0/0" and g["gmr"] < 1
    assert r["abs_change_diff"] == pytest.approx(0.01) and r["scale_disagreement"] and g["scale_disagreements"] == 1
    # an exact tie on the integer rule (equal ratios 1 -> 0 on both cores, 3 seeds) gives D == 0 exactly
    mk3 = lambda w: {s: dict(test_error=w / 10, n=10, wrong=w) for s in (50, 51, 52)}  # noqa: E731
    cells = {("ac_ret", "classification__c"): mk3(1), ("ac_rf", "classification__c"): mk3(0),
             ("acft_ret", "classification__c"): mk3(1), ("acft_rf", "classification__c"): mk3(0)}
    g = fx.gain_compare(cells, ["classification__c"], [50, 51, 52])
    assert g["wtl"] == "0/1/0" and g["per_task"][0]["log_gain_ratio"] == 0.0
    # regression: a zero error makes D undefined, left out of everything
    cells = {("ac_ret", "regression__z"): {50: dict(test_error=0.0, n=5, wrong=None)},
             ("ac_rf", "regression__z"): {50: dict(test_error=0.1, n=5, wrong=None)},
             ("acft_ret", "regression__z"): {50: dict(test_error=0.2, n=5, wrong=None)},
             ("acft_rf", "regression__z"): {50: dict(test_error=0.1, n=5, wrong=None)}}
    g = fx.gain_compare(cells, ["regression__z"], [50])
    assert g["undefined"] == 1 and g["wtl"] == "0/0/0" and math.isnan(g["gmr"])


def test_pairing_checks_catch_a_redone_source():
    t = np.arange(5.0)
    src = {"unit": "u1", "identity": "x"}

    class U:
        def __init__(self, source):
            self.config = {"source": source}
    sides = {"ac": (None, None, None, t, src), "acft": (None, None, None, t.copy(), {"unit": "u2", "identity": "y"})}
    fx.check_pairing("regression__a", 50, sides, {"ac": U(src), "acft": U({"unit": "u2", "identity": "y"})})
    with pytest.raises(AssertionError, match="targets differ"):
        fx.check_pairing("regression__a", 50, dict(sides, acft=(None, None, None, t[::-1], None)), {"ac": None, "acft": None})
    with pytest.raises(AssertionError, match="different recorded core"):
        fx.check_pairing("regression__a", 50, sides, {"ac": U({"unit": "other", "identity": "x"}), "acft": None})


def test_summary_without_sources_exits_non_zero(tmp_path, monkeypatch):
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    with _quiet(), contextlib.redirect_stderr(io.StringIO()) as err:
        rc = fx.main(["--study", STUDY, "--mode", "summarize", "--tasks", "classification__iris", "--seeds", "50",
                      "--root", str(tmp_path / "runs"), "--out", str(tmp_path / "res")])
    assert rc == 2 and "no recorded adapter unit" in err.getvalue()
    assert "missing: 4" in (tmp_path / "res" / "summary.md").read_text()


def test_scopes_include_no_zebra():
    s = fx.scopes_of(list(itc.TASKS))
    assert len(s["all"]) == 29 and len(s["no_zebra"]) == 27 and not set(fx.ZEBRA) & set(s["no_zebra"])
    assert len(s["classification"]) == 14 and len(s["regression"]) == 15
    assert len(s["legacy"]) == 20 and len(s["transfer"]) == 9


def test_acft_config_reads_the_grid_and_checks_the_winner():
    c = fx.acft_config("regression__abalone")
    assert c["tau_grid"] == [0.25, 0.5, 1.0, 2.0] and len(c["candidates"]) == 4
    assert all(len(k) == 16 for k in c["candidates"])


def test_unknown_task_fails_loudly(tmp_path):
    with pytest.raises(SystemExit, match="unknown task 'nosuch'"):
        fx.main(["--study", STUDY, "--tasks", "classification__iris", "nosuch", "--root", str(tmp_path)])


def test_event_paths_stay_short():
    import socket
    root = "/mnt/largedata/NN-KNN/runs"
    name = f"events.out.tfevents.0000000000.{socket.gethostname():<18}.0000000.99999.s001"
    longest = max(len(f"{root}/t1/{fx.DEFAULT_STUDY}/{itc.EXPERIMENT}/{t}/{u}/s50/{name}")
                  for t in itc.TASKS for u in fx.planned_units())
    assert longest < 240
