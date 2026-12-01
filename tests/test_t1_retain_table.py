"""tools/t1_retain_table.py: RETAIN same-K tables (2026-11-30, exploratory).

A hand-made 2-task dump checks pairing, signs, ties and the task gates; a recorded fake run root checks that ``dump``
reads only policy units of the listed studies; the p2 dump of r760, when present on this host, must reproduce the
scout's direct same-K numbers (direct.txt, 4 decimals; night_retain.md section 4 rounds some of them a second time,
e.g. bias_current vs enn cla K0.5 is +0.0145, printed there as +0.015).
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from model.common import tracking as tr
from model.t1 import records
from tools import t1_retain_table as rt

REPO = Path(__file__).resolve().parents[1]
P2_DUMP = REPO / "results/t1/handoff_20261126/p2/units_r760.jsonl"


def line(study, exp, ds, run, seed, final=None, status="complete"):
    r = {"study": study, "experiment": exp, "dataset": ds, "run": run, "seed": seed, "status": status}
    if final is not None:
        r["final"] = final
    return r


def cla(acc, nf=None, fm=0.9, n=100, k=20, cases=None):
    return {"test_accuracy_pre": acc, "test_nofinetune_accuracy_pre": acc if nf is None else nf,
            "fullmem_accuracy_pre": fm, "fullmem_metric_pre": fm, "n_before": n, "sel_K": k,
            "n_cases": k if cases is None else cases}


def reg(rmse, fm=0.5, n=100, k=20):
    return {"test_rmse_pre": rmse, "test_nofinetune_rmse_pre": rmse + 0.1, "fullmem_rmse_pre": fm,
            "fullmem_metric_pre": -fm * fm, "n_before": n, "sel_K": k, "n_cases": k}


def fake_dump(path):
    """cla:a (plan_full + newpol), cla:b (bias_current only 2 seeds), reg:c (transfer study), plus noise lines."""
    L = []
    pf, npol, tr_ = "plan_full_r760", "handoff_newpol_r760", "retain_transfer_r760"
    # cla:a, K0.2: bias_current 0.80/0.82/0.84, energy_compress 0.81/0.81/0.81 -> d per seed -0.01/+0.01/+0.03,
    # task mean +0.01 > tie -> win; random 0.80 each -> d 0/0.02/0.04 mean 0.02 -> win
    for s, (b, e) in zip(("s30", "s31", "s32"), ((0.80, 0.81), (0.82, 0.81), (0.84, 0.81))):
        L.append(line(pf, "retention__classification", "a", "bias_current_K0.2", s, cla(b)))
        L.append(line(pf, "retention__classification", "a", "random_K0.2", s, cla(0.80)))
        L.append(line(npol, "newpol_retention__classification", "a", "energy_compress_K0.2", s, cla(e)))
    # cla:b: bias_current s30/s31 only -> dropped from every pair; energy_compress complete
    for s in ("s30", "s31"):
        L.append(line(pf, "retention__classification", "b", "bias_current_K0.2", s, cla(0.7)))
    for s in ("s30", "s31", "s32"):
        L.append(line(npol, "newpol_retention__classification", "b", "energy_compress_K0.2", s, cla(0.7)))
        L.append(line(pf, "retention__classification", "b", "random_K0.2", s, cla(0.7)))
    # reg:c: bias_current rmse 0.40, energy_compress 0.42 -> d = -(0.40-0.42) = +0.02 win (lower RMSE better);
    # random has a different core on s32 (fullmem differs) -> the task drops from bias_current vs random
    for s in ("s30", "s31", "s32"):
        L.append(line(tr_, "retention__regression", "tabarena_1", "bias_current_K0.5", s, reg(0.40)))
        L.append(line(tr_, "newpol_retention__regression", "tabarena_1", "energy_compress_K0.5", s, reg(0.42)))
        L.append(line(tr_, "retention__regression", "tabarena_1", "random_K0.5", s, reg(0.45, fm=0.51 if s == "s32" else 0.5)))
    # noise: out-of-scope study, other seed, non-policy run, incomplete unit, capacity mismatch, missing study
    L.append(line("handoff_latency_r760", "latency_retention__classification", "a", "bias_current_K0.2", "s30", cla(0.1)))
    L.append(line(pf, "retention__classification", "a", "bias_current_K0.2", "s33", cla(0.1)))
    L.append(line(pf, "retention__classification", "a", "_core", "s30", {}))
    L.append(line(pf, "retention__classification", "a", "kcenter_K0.2", "s30", status="interrupted"))
    for s in ("s30", "s31", "s32"):
        L.append(line(pf, "retention__classification", "a", "stratified_K0.2", s, cla(0.9, cases=21)))
    L.append({"study": "retain_kcurve_newpol_r760", "status": "missing_study"})
    path.write_text("\n".join(json.dumps(x) for x in L) + "\n")
    return path


def run_table(dump, out, **kw):
    ns = argparse.Namespace(dump=str(dump), out=str(out), seeds=list(rt.SEEDS), tie=rt.TIE, exclude_tasks=[])
    for k, v in kw.items():
        setattr(ns, k, v)
    rt.table(ns)
    return Path(out)


def test_load_units_scope_and_gates(tmp_path):
    df, missing = rt.load_units(fake_dump(tmp_path / "d.jsonl"))
    assert [m["study"] for m in missing] == ["retain_kcurve_newpol_r760"]
    assert "handoff_latency_r760" not in set(df.study)  # out of scope
    assert set(df.seed) == {"s30", "s31", "s32"}
    assert not df[df.policy == "kcenter"].ok.any()  # incomplete
    assert not df[df.policy == "stratified"].ok.any()  # n_cases != sel_K
    assert df[(df.task == "reg:tabarena_1") & (df.policy == "bias_current")].m.tolist() == [0.40] * 3


def test_direct_pairs_signs_ties_and_gates(tmp_path):
    out = run_table(fake_dump(tmp_path / "d.jsonl"), tmp_path / "out")
    d = pd.read_csv(out / "direct_wtl.csv", keep_default_na=False)
    m = d[d.metric == "m"].set_index(["ours", "ext", "task_type", "K"])
    r = m.loc[("bias_current", "energy_compress", "classification", 0.2)]
    assert r.n_tasks == 1 and math.isclose(r.d_mean, 0.01, abs_tol=1e-12)  # cla:b dropped (2 seeds)
    assert (r.wins, r.ties, r.losses) == (1, 0, 0) and r.dropped_tasks == "cla:b"
    assert math.isclose(r.d_sd_over_seeds, 0.02, abs_tol=1e-12)  # sd of -0.01, 0.01, 0.03
    r = m.loc[("bias_current", "random", "classification", 0.2)]
    assert math.isclose(r.d_mean, 0.02, abs_tol=1e-12) and (r.wins, r.ties, r.losses) == (1, 0, 0)
    r = m.loc[("bias_current", "energy_compress", "regression", 0.5)]
    assert math.isclose(r.d_mean, 0.02, abs_tol=1e-12) and (r.wins, r.losses) == (1, 0)  # lower RMSE wins
    # random's s32 core differs from bias_current's: the regression task cannot be paired
    assert ("bias_current", "random", "regression", 0.5) not in m.index
    assert m.loc[("bias_current", "energy_compress", "classification", 0.2)].n_tasks == 1


def test_tie_threshold(tmp_path):
    out = run_table(fake_dump(tmp_path / "d.jsonl"), tmp_path / "out", tie=0.015)
    d = pd.read_csv(out / "direct_wtl.csv")
    r = d[(d.metric == "m") & (d.ours == "bias_current") & (d.ext == "energy_compress") & (d.task_type == "classification")].iloc[0]
    assert (r.wins, r.ties, r.losses) == (0, 1, 0)  # +0.01 <= 0.015


def test_same_k_completeness_fullmem_and_curve(tmp_path):
    out = run_table(fake_dump(tmp_path / "d.jsonl"), tmp_path / "out")
    sk = pd.read_csv(out / "same_K.csv")
    # classification: policies present at K 0.2/0.5/0.75 -> none has all main K, so no task qualifies
    assert set(sk.task_type) <= {"classification", "regression"}
    comp = pd.read_csv(out / "completeness.csv")
    row = comp[(comp.task == "cla:b") & (comp.policy == "bias_current")].iloc[0]
    assert (row.seeds_found, row.seeds_ok) == (2, 2)
    assert comp[(comp.task == "cla:a") & (comp.policy == "stratified")].seeds_ok.item() == 0
    fm = pd.read_csv(out / "fullmem_check.csv")
    assert fm[(fm.task == "reg:tabarena_1") & (fm.seed == "s32")].distinct_fullmem.item() == 2
    cv = pd.read_csv(out / "curve.csv")
    c = cv[(cv.metric == "m") & (cv.policy == "energy_compress") & (cv.task_type == "classification")
           & (cv.taskset == "own")].iloc[0]
    assert c.n_tasks == 2 and math.isclose(c["mean"], (0.81 + 0.7) / 2)
    assert c.vs_bias_current_wtl == "0/0/1" and c.vs_random_n == 2
    for name in ("same_K.md", "direct_wtl.md", "tables.md"):
        assert (out / name).read_text()


def test_equal_accuracy_but_different_loss_is_a_different_core(tmp_path):
    """Small test sets: two cores can tie on accuracy; the full-memory loss tells them apart."""
    L = []
    for s in rt.SEEDS:
        for p, loss in (("bias_current", 0.4), ("random", 0.4 if s != "s31" else 0.41)):
            f = {**cla(0.8 if p == "bias_current" else 0.7), "fullmem_loss_pre": loss}
            L.append(line("plan_full_r760", "retention__classification", "iris", f"{p}_K0.2", s, f))
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(x) for x in L))
    out = run_table(tmp_path / "d.jsonl", tmp_path / "out")
    assert "random" not in (out / "direct_wtl.csv").read_text()  # s31 cores differ -> no bias_current/random pair
    fm = pd.read_csv(out / "fullmem_check.csv").set_index("seed")
    assert fm.loc["s31"].distinct_fullmem == 1 and fm.loc["s31"].distinct_fullmem_loss == 2
    assert fm.conflict.tolist() == [False, True, False]


def test_common_curve_uses_one_task_set_per_policy(tmp_path):
    """x has every K, y only the main K: the own K0.1 point is on x alone, the common line drops y everywhere."""
    L = []
    for ds, ks in (("x", ("0.05", "0.1") + rt.MAIN_KS), ("y", rt.MAIN_KS)):
        for K in ks:
            for s in rt.SEEDS:
                L.append(line("handoff_kcurve_r760", "kcurve__classification", ds, f"random_K{K}", s,
                              cla(0.9 if ds == "x" else 0.5)))
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(x) for x in L))
    out = run_table(tmp_path / "d.jsonl", tmp_path / "out")
    cv = pd.read_csv(out / "curve.csv")
    cv = cv[cv.metric == "m"].set_index(["taskset", "K"])
    assert cv.loc[("own", 0.5)].n_tasks == 2 and math.isclose(cv.loc[("own", 0.5)]["mean"], 0.7)
    assert cv.loc[("own", 0.1)].n_tasks == 1
    common = cv.loc["common"]
    assert sorted(common.index) == [0.1, 0.2, 0.5, 0.75]  # no K 0.05 in the common line
    assert (common.n_tasks == 1).all() and all(math.isclose(v, 0.9) for v in common["mean"])


def test_same_k_uses_largest_common_task_set(tmp_path):
    L = []
    for ds, pols in (("x", ("bias_current", "rc_cnn")), ("y", ("bias_current",))):
        for p in pols:
            for K in rt.MAIN_KS:
                for s in rt.SEEDS:
                    L.append(line("plan_full_r760", "retention__classification", ds, f"{p}_K{K}", s, cla(0.5 + 0.1 * (p == "rc_cnn"))))
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(x) for x in L))
    out = run_table(tmp_path / "d.jsonl", tmp_path / "out")
    sk = pd.read_csv(out / "same_K.csv")
    assert set(sk.n_tasks) == {1}  # y lacks rc_cnn
    assert sk[(sk.policy == "rc_cnn") & (sk.metric == "m")]["mean"].round(12).tolist() == [0.6] * 3
    assert "cla:x" in (out / "same_K.md").read_text() and "cla:y" not in (out / "same_K.md").read_text()


def test_optional_arm_does_not_shrink_the_task_set(tmp_path):
    L = []
    for ds in ("x", "y"):
        for K in rt.MAIN_KS:
            for s in rt.SEEDS:
                L.append(line("plan_full_r760", "retention__classification", ds, f"bias_current_K{K}", s, cla(0.5)))
                if ds == "x":  # the paper-margin arm only on x
                    L.append(line("retain_ecpaper_r760", "ecpaper_retention__classification", ds,
                                  f"energy_compress_K{K}", s, cla(0.7)))
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(x) for x in L))
    out = run_table(tmp_path / "d.jsonl", tmp_path / "out")
    sk = pd.read_csv(out / "same_K.csv").set_index(["metric", "policy", "K"])
    assert sk.loc[("m", "bias_current", 0.2)].n_tasks == 2
    assert sk.loc[("m", "energy_compress_paper", 0.2)].n_tasks == 1
    assert "(n 1)" in (out / "same_K.md").read_text()


def test_ecpaper_units_are_their_own_policy(tmp_path):
    L = [line("retain_transfer_r760", "ecpaper_retention__classification", "t", "energy_compress_K0.2", s, cla(0.9))
         for s in rt.SEEDS]
    (tmp_path / "d.jsonl").write_text("\n".join(json.dumps(x) for x in L))
    df, _ = rt.load_units(tmp_path / "d.jsonl")
    assert set(df.policy) == {"energy_compress_paper"}


def test_dump_reads_only_policy_units_of_listed_studies(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    runs.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(runs))

    def record(study, *unit, final):
        with tr.open_run(records.key(study, *unit), config={"u": "/".join(unit)}, root=runs) as run:
            run.log_final(final)

    record("plan_full_r760", "retention__classification", "iris", "bias_current_K0.2", "s30", final=cla(0.8))
    record("plan_full_r760", "retention__classification", "iris", "_core", "s30", final={"x": 1.0})
    record("plan_full_r760", "sync__classification", "iris", "random_K0.2", "s30", final=cla(0.8))
    record("handoff_latency_r760", "latency_retention__classification", "iris", "random_K0.2", "s30", final=cla(0.8))
    record("retain_transfer_r760", "newpol_retention__regression", "tabarena_1", "enn_K0.5", "s31", final=reg(0.3))
    record("retain_transfer_r760", "newpol_retention__regression", "tabarena_1", "enn_K0.5", "s50", final=reg(0.3))
    (runs / "t1/retain_transfer_r760/newpol_retention__regression/tabarena_1/bbnr_K0.5/s30").mkdir(parents=True)
    out = tmp_path / "u.jsonl"
    rt.dump(argparse.Namespace(out=str(out), workers=1, seeds=list(rt.SEEDS)))
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    units = {(r["study"], r["experiment"], r["run"], r["seed"]): r for r in rows if "run" in r}
    assert set(units) == {("plan_full_r760", "retention__classification", "bias_current_K0.2", "s30"),
                          ("retain_transfer_r760", "newpol_retention__regression", "enn_K0.5", "s31"),
                          ("retain_transfer_r760", "newpol_retention__regression", "bbnr_K0.5", "s30")}
    assert units["plan_full_r760", "retention__classification", "bias_current_K0.2", "s30"]["final"]["test_accuracy_pre"] == 0.8
    assert units["retain_transfer_r760", "newpol_retention__regression", "bbnr_K0.5", "s30"]["status"] != "complete"
    assert {r["study"] for r in rows if r.get("status") == "missing_study"} == {
        "handoff_newpol_r760", "handoff_kcurve_r760", "retain_ecpaper_r760", "retain_kcurve_newpol_r760"}


@pytest.mark.skipif(not P2_DUMP.is_file(), reason="p2 dump of r760 not on this host")
def test_reproduces_the_scout_direct_numbers(tmp_path):
    """night_retain.md section 4 (from the same r760 units): d rounded to 3 decimals and W/T/L."""
    out = run_table(P2_DUMP, tmp_path / "out")
    d = pd.read_csv(out / "direct_wtl.csv")
    d = d[d.metric == "m"].set_index(["ours", "ext", "task_type", "K"])
    expect = {
        ("bias_current", "energy_compress", "classification", 0.2): (-0.025, 3, 2, 5),
        ("bias_current", "rc_cnn", "classification", 0.2): (-0.020, 5, 1, 4),
        ("bias_current", "random", "classification", 0.5): (0.016, 9, 1, 0),
        ("bias_current", "energy_compress", "regression", 0.5): (0.000, 0, 11, 0),
        ("bias_current", "energy_compress", "regression", 0.75): (-0.000, 0, 10, 1),
        ("bias_current", "knn_shapley", "regression", 0.2): (0.114, 9, 1, 1),
        ("bias_normalized", "energy_compress", "classification", 0.5): (-0.016, 0, 4, 6),
        ("bias_normalized", "crr", "classification", 0.2): (0.046, 8, 1, 1),
        ("bias_normalized", "kcenter", "regression", 0.2): (-0.008, 2, 6, 3),
        ("provenance_only", "energy_compress", "classification", 0.2): (-0.040, 1, 2, 7),
        ("provenance_only", "random", "regression", 0.2): (0.015, 7, 1, 3),
        ("provenance_only", "knn_shapley", "regression", 0.2): (0.086, 9, 1, 1),
    }
    for key, (dm, w, t, l_) in expect.items():
        r = d.loc[key]
        assert round(r.d_mean, 3) == pytest.approx(dm, abs=1e-9), key
        assert (r.wins, r.ties, r.losses) == (w, t, l_), key
        assert r.n_tasks == (10 if key[2] == "classification" else 11), key
    sk = pd.read_csv(out / "same_K.csv")
    sk = sk[sk.metric == "m"].set_index(["task_type", "policy", "K"])["mean"].round(3)
    assert sk[("classification", "energy_compress", 0.2)] == 0.881
    assert sk[("classification", "bias_current", 0.5)] == 0.899
    assert sk[("regression", "rc_cnn", 0.2)] == 0.420
    assert sk[("regression", "provenance_only", 0.75)] == 0.419
    fm = pd.read_csv(out / "fullmem_check.csv")
    assert len(fm) == 63 and (fm.distinct_fullmem == 1).all()
