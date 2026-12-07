"""tools/t1_retain_ac.py: RETAIN on all-case cores (exploratory, our choice, not a PI decision).

Fast: the training tests use iris with a 2-epoch smoke core and a subset of policies; the report tests use synthetic
dump lines (no dataset, no training).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from tools import t1_retain_ac as ra  # noqa: E402


# ----------------------------------------------------------------------------- registry and settings


def test_registry_has_the_29_tasks_and_unknown_names_fail():
    reg = ra.task_registry()
    assert len(reg) == 29
    assert sum(t.startswith("classification__") for t in reg) == 14
    assert sum(t.startswith("regression__") for t in reg) == 15
    assert not any(t.endswith("__acft") for t in reg)
    with pytest.raises(ra.UnknownTask):
        ra.resolve_tasks(["classification__iris", "classification__nosuch"])
    with pytest.raises(ra.UnknownTask):
        ra.load_task("iris")
    assert ra.resolve_tasks(["all"]) == list(reg)


def test_core_is_the_allcase_control_winner():
    from tools.t1_grid_search import nnknn_core_settings
    for task in ra.task_registry():
        td = ra.load_task(task)
        assert td["params"]["pre_topk_mask"] is False
        assert ra.nnknn_core_settings(td["params"]) == nnknn_core_settings(td["params"])
        cc = ra.core_config(td, 30)
        assert (cc.epochs, cc.patience, cc.batch_size, cc.pre_topk_mask) == (300, 40, 64, False)
        assert cc.lr_glocal == cc.lr_case and math.isclose(cc.lr_feature, cc.lr_case / 10)
        assert (cc.bias_init, cc.bias_init_k, cc.case_normalizer) == ("knn_mean", 5, "softmax")
    td = ra.load_task("regression__tabarena_363705")
    assert td["splits"]["max_train"] == 3000 and td["dataset_dir"] == "tabarena_363705"


def test_retention_settings_match_the_masked_study():
    import yaml
    for tt in ra.TASK_TYPES:
        for p in ra.POLICIES:
            rc = ra.retention_config(p, tt, 31)
            assert rc.seed == 31 and rc.min_per_cohort == 2 and rc.tie_break == "case_id"
            if p in ra.EXTERNAL:
                assert rc.fill_policy == "random"
                assert (rc.energy_margin, rc.solve_tolerance) == ((0.2, None) if tt == "classification" else (None, 0.5))
            else:
                assert (rc.fill_policy, rc.energy_margin, rc.solve_tolerance) == (None, None, None)
    with pytest.raises(ValueError):
        ra.retention_config("nosuch", "classification", 30)
    # the recorded masked configs carry the same statistics, retention base and finetune protocol
    src = REPO / "configs/t1/retain_20261130"
    for tt in ra.TASK_TYPES:
        for name in (f"transfer_retention_{tt}.yaml", f"transfer_newpol_{tt}.yaml"):
            cfg = yaml.safe_load((src / name).read_text())
            assert cfg["statistics"] == ra.STATISTICS
            assert {k: v for k, v in cfg["retention"].items() if k in ra.RETENTION} == ra.RETENTION
            assert cfg["protocol"] == ra.FINETUNE and [str(k) for k in cfg["K"]] == list(ra.KS)
            assert cfg["seeds"] == list(ra.SEEDS)
            extra = {k: v for k, v in cfg["retention"].items() if k not in ra.RETENTION and k != "policy"}
            pols = [c["policy"] for c in cfg["conditions"]]
            assert set(pols) <= set(ra.POLICIES)
            if "newpol" in name:
                assert extra == ra.BASELINE_SETTINGS[tt] and pols == list(ra.EXTERNAL)


def test_resolve_K_and_labels():
    assert ra.resolve_K("0.2", 90) == 18 and ra.resolve_K("0.75", 90) == 68 and ra.resolve_K(0.5, 1) == 1
    with pytest.raises(ValueError):
        ra.resolve_K("1.5", 10)
    assert ra.unit_label("rc_cnn", "0.75") == "rc_cnn_K0.75"
    from tools import t1_retain_table as rt
    assert rt.RUN_RE.match(ra.unit_label("coverage_reachability", "0.2"))


def test_revise_study_is_already_on_the_allcase_core():
    rows = ra.revise_check()
    assert len(rows) == 28 and all(r["same_as_nnknn_ac"] for r in rows)
    assert {r["rate"] for r in rows} == {0.1, 0.2} and all(r["seeds"] == [50, 51, 52] for r in rows)


# ----------------------------------------------------------------------------- statistics


def test_statistics_helpers():
    assert ra.gmr([(0.1, 0.2), (0.2, 0.1)])[0] == pytest.approx(1.0)
    assert ra.gmr([(0.0, 0.1), (0.1, 0.05)]) == (pytest.approx(0.5), 1, 1)
    adj = ra.holm([0.01, 0.04, float("nan"), 0.03])
    assert adj[0] == pytest.approx(0.03) and adj[3] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert math.isnan(adj[2])
    assert ra.wrong_count(np.float32(0.9279999732971191), 125) == 9
    with pytest.raises(ValueError):
        ra.wrong_count(0.5, 7)
    r = ra.compare_errors([{"task": "a", "err_a": 0.2, "err_b": 0.1, "tie": False},
                           {"task": "b", "err_a": 0.1, "err_b": 0.1, "tie": True},
                           {"task": "c", "err_a": 0.1, "err_b": 0.2, "tie": False}])
    assert (r["W"], r["T"], r["L"], r["tasks"]) == (1, 1, 1, 3) and r["gmr"] == pytest.approx(1.0)
    assert ra.compare_errors([]) == {"tasks": 0}


# ----------------------------------------------------------------------------- training path (iris, smoke core)


@pytest.fixture
def run_root(tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    return root


POL = ("random", "bias_current", "energy_compress")


def test_job_records_units_and_is_idempotent(run_root):
    from model.common import tracking
    c = ra.run_job("smoke_t", "classification__iris", 30, POL, ("0.5",), epochs=2)
    assert c == {"units": 3, "already_complete": 0, "written": 3}
    td = ra.load_task("classification__iris")
    core = tracking.load_unit(ra.ukey("smoke_t", td, "_core", 30), config=ra.core_identity(td, 30, 2), arrays=False)
    cf = core.final()
    assert cf["epochs_run"] == 2 and cf["n_train"] == 90 and cf["diag_unexposed_share"] == 0.0
    for p in POL:
        u = tracking.load_unit(ra.ukey("smoke_t", td, ra.unit_label(p, "0.5"), 30),
                               config=ra.unit_identity(td, 30, p, "0.5", 2), arrays=True)
        f = u.final()
        assert f["K"] == f["n_cases"] == f["sel_K"] == 45 and f["n_before"] == 90 and f["n_test"] == 30
        for k in ("fullmem_accuracy_pre", "fullmem_loss_pre", "test_nofinetune_accuracy_pre", "test_accuracy_pre"):
            assert k in f
        assert f["fullmem_loss_pre"] == cf["fullmem_loss_pre"]
        assert u.config["protocol"]["finetune_epochs"] == 2 and u.config["core"]["pre_topk_mask"] is False
        assert len(u.array("kept_case_ids")) == 45
    again = ra.run_job("smoke_t", "classification__iris", 30, POL, ("0.5",), epochs=2)
    assert again == {"units": 3, "already_complete": 3, "written": 0}


def test_units_do_not_depend_on_order_or_subset(run_root):
    from model.common import tracking
    td = ra.load_task("classification__iris")
    ra.run_job("smoke_a", "classification__iris", 31, ("random", "bias_normalized"), ("0.2",), epochs=2)
    ra.run_job("smoke_b", "classification__iris", 31, ("bias_normalized",), ("0.2",), epochs=2)
    fa = tracking.load_unit(ra.ukey("smoke_a", td, "bias_normalized_K0.2", 31), arrays=False,
                            config=ra.unit_identity(td, 31, "bias_normalized", "0.2", 2)).final()
    fb = tracking.load_unit(ra.ukey("smoke_b", td, "bias_normalized_K0.2", 31), arrays=False,
                            config=ra.unit_identity(td, 31, "bias_normalized", "0.2", 2)).final()
    for k in ("test_accuracy_pre", "test_loss_pre", "test_nofinetune_loss_pre", "fullmem_loss_pre"):
        assert fa[k] == fb[k]


def test_interrupted_units_restart_without_errors(run_root):
    """A failed/incomplete core and policy unit (e.g. a killed job) are redone in place on the next run."""
    from model.common import tracking
    td = ra.load_task("classification__iris")
    for label, ident in (("_core", ra.core_identity(td, 32, 2)),
                         ("random_K0.5", ra.unit_identity(td, 32, "random", "0.5", 2))):
        with pytest.raises(RuntimeError):
            with tracking.open_run(ra.ukey("smoke_i", td, label, 32), config=ident) as run:
                run.log_step(1, {"core/train/loss": 1.0})
                run.log_final({"K": 1})
                raise RuntimeError("killed")
    c = ra.run_job("smoke_i", "classification__iris", 32, ("random",), ("0.5",), epochs=2)
    assert c["written"] == 1
    assert tracking.resolve_unit(ra.ukey("smoke_i", td, "_core", 32), config=ra.core_identity(td, 32, 2))
    assert ra.run_job("smoke_i", "classification__iris", 32, ("random",), ("0.5",), epochs=2)["written"] == 0


def test_core_equals_the_grid_control_fit(run_root):
    """train_core == tools/t1_grid_search.fit_candidate('nnknn', winner) (the nnknn_ac control), same state."""
    import torch
    from model.common.tracking import NullRun
    from tools.t1_grid_search import fit_candidate
    td = ra.load_task("classification__iris")
    data = ra.load_data(td, 30)
    model, tr, state, _ = ra.train_core(NullRun(), td, data, 30, epochs=3)
    d = {"task": "classification", "X_train": data.X_train, "y_train": data.y_train, "X_val": data.X_val,
         "y_val": data.y_val, "classes": data.num_classes}
    ref, info = fit_candidate("nnknn", td["params"], d, 30, 3, td["patience"])
    a, b = model.state_dict(), ref.state_dict()
    assert set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)
    assert info["epochs_run"] == tr.epochs_run
    rebuilt, opt, _ = ra.rebuild_core(td, data, 30, state, epochs=3)
    assert all(torch.equal(rebuilt.state_dict()[k], a[k]) for k in a)


def test_mismatched_config_fails_loudly(run_root):
    from model.common.tracking import ConfigMismatchError
    ra.run_job("smoke_m", "classification__iris", 30, ("random",), ("0.5",), epochs=2)
    with pytest.raises(ConfigMismatchError):
        ra.run_job("smoke_m", "classification__iris", 30, ("random",), ("0.5",), epochs=3)


# ----------------------------------------------------------------------------- report on synthetic dumps


def _line(study, exp, ds, run, seed, final):
    return {"study": study, "experiment": exp, "dataset": ds, "run": run, "seed": seed, "status": "complete",
            "final": final}


def _synthetic_dumps(tmp_path):
    """Two classification tasks (n_test 50), three seeds; masked: random 0.80, energy_compress 0.84, bias_current
    0.82; all-case: random 0.80 (tie), energy_compress 0.86, bias_current 0.90 (better)."""
    ac, mk = [], []
    acc_mk = {"random": 0.80, "energy_compress": 0.84, "bias_current": 0.82}
    acc_ac = {"random": 0.80, "energy_compress": 0.86, "bias_current": 0.90}
    for ds in ("iris", "wine"):
        for s in ("s30", "s31", "s32"):
            ac.append(_line("study_ac", "retac__classification", ds, "_core", s, {"n_test": 50}))
            for p in acc_mk:
                for K in ra.KS:
                    base = {"K": 10, "n_before": 100, "n_cases": 10, "sel_K": 10}
                    ac.append(_line("study_ac", "retac__classification", ds, f"{p}_K{K}", s,
                                    {**base, "test_accuracy_pre": acc_ac[p], "test_nofinetune_accuracy_pre": acc_ac[p],
                                     "fullmem_accuracy_pre": 0.9, "fullmem_metric_pre": 0.9, "fullmem_loss_pre": 0.3}))
                    exp = "newpol_retention__classification" if p in ra.EXTERNAL else "retention__classification"
                    study = "handoff_newpol_r760" if p in ra.EXTERNAL else "plan_full_r760"
                    mk.append(_line(study, exp, ds, f"{p}_K{K}", s,
                                    {**base, "test_accuracy_pre": acc_mk[p], "test_nofinetune_accuracy_pre": acc_mk[p],
                                     "fullmem_accuracy_pre": 0.88, "fullmem_metric_pre": 0.88, "fullmem_loss_pre": 0.4}))
    pa, pm = tmp_path / "ac.jsonl", tmp_path / "mk.jsonl"
    pa.write_text("".join(json.dumps(r) + "\n" for r in ac))
    pm.write_text("".join(json.dumps(r) + "\n" for r in mk))
    return pa, pm


def test_report_on_synthetic_dumps(tmp_path):
    pa, pm = _synthetic_dumps(tmp_path)
    out = tmp_path / "out"
    path = ra.write_report(out, "study_ac", pa, pm, list(ra.task_registry()))
    text = path.read_text()
    assert "masked" in text and "exploratory" in text
    import pandas as pd
    cross = pd.read_csv(out / "masked_vs_allcase.csv")
    r = cross[(cross.metric == "m") & (cross.policy == "bias_current") & (cross.K.astype(str) == "0.2")].iloc[0]
    assert (r["tasks"], r["W"], r["T"], r["L"]) == (2, 2, 0, 0) and r.gmr == pytest.approx(0.10 / 0.18)
    r = cross[(cross.metric == "m") & (cross.policy == "random") & (cross.K.astype(str) == "0.5")].iloc[0]
    assert (r["W"], r["T"], r["L"]) == (0, 2, 0)
    r = cross[cross.metric == "m_fullmem"].iloc[0]
    assert (r["W"], r["T"], r["L"]) == (2, 0, 0) and r.err_a == pytest.approx(0.12) and r.err_b == pytest.approx(0.10)
    within = pd.read_csv(out / "within_core_vs_refs.csv")
    r = within[(within.metric == "m") & (within.core == "allcase") & (within.ref == "energy_compress")
               & (within.policy == "bias_current") & (within.K == 0.75)].iloc[0]
    assert (r["W"], r["T"], r["L"]) == (2, 0, 0) and r.gmr == pytest.approx(0.10 / 0.14)
    r = within[(within.metric == "m") & (within.core == "masked") & (within.ref == "random")
               & (within.policy == "energy_compress") & (within.K == 0.2)].iloc[0]
    assert (r["W"], r["T"], r["L"]) == (2, 0, 0)
    assert (out / "allcase_tables" / "same_K.md").is_file()
    # the module-level STUDIES of tools/t1_retain_table is restored
    from tools import t1_retain_table as rt
    assert "plan_full_r760" in rt.STUDIES and "study_ac" not in rt.STUDIES


def test_job_estimates_are_monotone_and_jobs_file(tmp_path):
    small = ra.job_estimate(90, 4, "raw")
    big = ra.job_estimate(3000, 120, "raw")
    assert big["est_seconds"] > small["est_seconds"] and big["mem_gb"] >= small["mem_gb"]
    shapes = {"classification__iris": (90, 4), "regression__yacht": (184, 6)}
    jobs = ra.write_jobs(tmp_path / "jobs.jsonl", "retain_ac_20261207_r760", list(shapes), [30, 31, 32], shapes,
                         cwd="/w", python="/py", logs="/logs", calibration=1.0)
    lines = [json.loads(x) for x in (tmp_path / "jobs.jsonl").read_text().splitlines()]
    assert len(lines) == len(jobs) == 6
    assert set(lines[0]) == {"name", "cwd", "argv", "log", "est_seconds", "mem_gb"}
    assert lines[0]["argv"][:4] == ["/py", "tools/t1_retain_ac.py", "run", "--study"]


def test_energy_compress_is_split_on_large_tasks_and_waits_for_the_core(tmp_path):
    small = ra.task_jobs("classification__iris", 30, (90, 4, 3), study="s", cwd="/w", python="/py", logs="/l",
                         calibration=0.3)
    assert len(small) == 1 and "--policies" not in small[0]["argv"]
    big = ra.task_jobs("classification__tabarena_363681", 30, (3000, 120, 2), study="s", cwd="/w", python="/py",
                       logs="/l", calibration=0.3)
    assert len(big) == 4
    assert "energy_compress" not in big[0]["argv"] and big[0]["argv"][big[0]["argv"].index("--policies") + 1] == "random"
    for j, k in zip(big[1:], ra.KS):
        assert j["argv"][-6:] == ["--policies", "energy_compress", "--K", k, "--wait-core", "21600"]
        assert "--wait-core" in j["argv"] and j["argv"][j["argv"].index("--K") + 1] == k
    assert ra.ec_seconds(3000, 1, "0.2") == pytest.approx(2400 * ra.EC_STEP_S)
    shapes = {"classification__tabarena_363681": (3000, 120, 2), "classification__iris": (90, 4, 3)}
    jobs = ra.write_jobs(tmp_path / "j.jsonl", "s", list(shapes), [30], shapes, cwd="/w", python="/py", logs="/l",
                         calibration=0.3)
    waits = ["--wait-core" in j["argv"] for j in jobs]
    assert waits == sorted(waits)  # every core-training job is listed before the jobs that wait for a core


def test_core_wait_loads_the_core_another_job_trained(run_root, monkeypatch):
    """A split job that finds the core busy waits and then loads it instead of training it."""
    from model.common import tracking
    td = ra.load_task("classification__iris")
    ra.run_job("smoke_w", "classification__iris", 30, ("random",), ("0.5",), epochs=2)  # trains the core
    calls = {"n": 0}
    real_open = tracking.open_run
    real_load = tracking.load_unit

    def busy_then_done(key, **kw):  # the first look sees no complete core (another job still training it)
        calls["n"] += 1
        return None if calls["n"] == 1 and key.unit[-2] == "_core" else real_load(key, **kw)

    def busy_open(key, **kw):
        raise tracking.UnitBusyError("training elsewhere")

    monkeypatch.setattr(tracking, "load_unit", busy_then_done)
    monkeypatch.setattr(tracking, "open_run", busy_open)
    data = ra.load_data(td, 30)
    with pytest.raises(tracking.UnitBusyError):
        calls["n"] = 0
        ra.core_stage("smoke_w", td, data, 30, 2, wait_core=0)
    calls["n"] = 0
    model, opt, cc, final = ra.core_stage("smoke_w", td, data, 30, 2, wait_core=5, poll=0.01)
    assert final["epochs_run"] == 2 and calls["n"] == 2
    monkeypatch.setattr(tracking, "open_run", real_open)
