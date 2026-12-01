"""tools/t1_nnknn_variants_summary.py (exploratory, our choice, not a PI decision): tie rules, pairing, family scoping,
split/parameter checks and the report on synthetic dump lines. No real units.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import t1_nnknn_variants_summary as vs  # noqa: E402

TASKS = vs.tpm.load_tasks()
CLS, REG = "classification__iris", "regression__yacht"
CAT = "classification__tabarena_363626"
PARAMS = {"representation": "raw", "top_k": 5, "lr_case": 0.01, "glocal_fw_set_num": 1, "tau": 1.0}
SW = {"emb_bins": 8, "ens_members": 4, "sample_rate": 0.3, "ts_prior_weight": 1.0}


def line(fam, task, seed, value, *, n=30, split="abc", params=None, epochs=(10, 51)):
    tt, name = task.split("__", 1)
    metrics = {"accuracy": value} if tt == "classification" else {"rmse_standardized": value}
    p = dict(PARAMS, **{k: SW[k] for k in vs.SWITCHES.get(fam, ())}) if params is None else params
    return {"kind": "trial", "source": "variants", "method": fam, "role": "test", "status": "complete",
            "rel": f"{vs.STUDY}/{task}/{fam}/evaluation/c1/s{seed}", "task": task, "task_type": tt,
            "dataset_name": name, "seed": seed, "stage": "evaluation", "trial_status": "completed",
            "test_stream_evaluated": True, "candidate_id": "c1", "n_test": n, "split_sha256": split,
            "test_metrics": metrics, "parameters": p,
            "fit": {"best_epoch": epochs[0], "epochs_run": epochs[1], "history_len": epochs[1], "epochs_budget": 300,
                    "patience": 40, "spec": None},
            "extra": {"training_seconds": 2.0}}


def build(lines):
    return vs.build_variants(lines, TASKS)


def test_classification_tie_is_exact_on_wrong_counts():
    # float32 accuracy and float64 accuracy of the same predictions (29/30) tie; one wrong more loses
    import numpy as np
    f32 = float(np.float32(29 / 30))
    lines = [line("nnknn", CLS, s, 29 / 30) for s in vs.SEEDS] + [line("nnknn_ens", CLS, s, f32) for s in vs.SEEDS]
    lines += [line("nnknn_samp", CLS, s, 28 / 30 if s == 50 else 29 / 30) for s in vs.SEEDS]
    cells, nc, _ = build(lines)
    assert not nc
    r = vs.tpm.compare(cells, TASKS, "nnknn_ens", "nnknn", [CLS], vs.SEEDS)
    assert (r["wins"], r["ties"], r["losses"]) == (0, 1, 0)
    r = vs.tpm.compare(cells, TASKS, "nnknn_samp", "nnknn", [CLS], vs.SEEDS)
    assert (r["wins"], r["ties"], r["losses"]) == (0, 0, 1)
    assert vs.identical_to_plain(cells, "nnknn_ens", CLS) is False  # raw float differs, though the count ties


def test_regression_tie_threshold():
    lines = [line("nnknn", REG, s, 0.5) for s in vs.SEEDS]
    lines += [line("nnknn_emb", REG, s, 0.5 + 5e-10) for s in vs.SEEDS]
    lines += [line("nnknn_ens", REG, s, 0.5 - 1e-6) for s in vs.SEEDS]
    lines += [line("nnknn_samp", REG, s, 0.5) for s in vs.SEEDS]
    cells, _, _ = build(lines)
    assert vs.tpm.compare(cells, TASKS, "nnknn_emb", "nnknn", [REG], vs.SEEDS)["ties"] == 1
    assert vs.tpm.compare(cells, TASKS, "nnknn_ens", "nnknn", [REG], vs.SEEDS)["wins"] == 1
    assert vs.identical_to_plain(cells, "nnknn_samp", REG)
    assert not vs.identical_to_plain(cells, "nnknn_emb", REG)


def test_pairing_only_where_the_variant_ran_and_ts_scoping():
    lines = []
    for t, base in ((CLS, 0.9), (REG, 1.0), (CAT, 0.7)):
        for s in vs.SEEDS:
            v = base if t != REG else base
            lines.append(line("nnknn", t, s, v))
            lines.append(line("nnknn_plus", t, s, v + (0.1 if t == CAT else 0.0) * (1 if t != REG else -1)))
    lines += [line("nnknn_ts", CAT, s, 0.8) for s in vs.SEEDS]
    lines += [line("nnknn_ens", CLS, s, 0.9) for s in (50, 51)]  # incomplete: never paired
    cells, _, _ = build(lines)
    pw = vs.variant_pairwise(cells, TASKS)
    get = {(r["scope"], r["A"]): r for r in pw}
    assert get["all", "nnknn_ts"]["tasks_paired"] == 1 and get["all", "nnknn_ts"]["wins"] == 1
    assert ("no_categorical18", "nnknn_ts") not in get  # nothing paired: no row and not in the Holm family
    assert get["all", "nnknn_plus"]["tasks_paired"] == 3
    assert get["categorical11", "nnknn_plus"]["tasks_paired"] == 1
    assert get["no_categorical18", "nnknn_plus"]["tasks_paired"] == 2
    assert ("all", "nnknn_ens") not in get
    sc = vs.variant_scopes(TASKS)
    assert len(sc["all"]) == 29 and len(sc["categorical11"]) == 11 and len(sc["no_categorical18"]) == 18
    assert len(sc["no_zebra"]) == 27 and not vs.ZEBRA & set(sc["no_zebra"])
    assert vs.expected_tasks("nnknn_ts", TASKS) == sorted(vs.CATEGORICAL)
    assert "classification__tabarena_363702" not in vs.expected_tasks("nnknn_emb", TASKS)


def test_holm_family_is_the_variants_of_a_scope():
    lines = []
    tasks = [t for t in sorted(TASKS) if TASKS[t]["task_type"] == "regression"][:8]
    for i, t in enumerate(tasks):
        for s in vs.SEEDS:
            lines.append(line("nnknn", t, s, 1.0))
            lines.append(line("nnknn_ens", t, s, 0.8 - 0.01 * i))
            lines.append(line("nnknn_samp", t, s, 1.0 + (0.01 * (i + 1)) * (-1) ** i))
    cells, _, _ = build(lines)
    rows = [r for r in vs.variant_pairwise(cells, TASKS) if r["scope"] == "regression"]
    assert {r["A"] for r in rows} == {"nnknn_ens", "nnknn_samp"}
    assert all(r["holm_family_size"] == 2 for r in rows)
    ens = next(r for r in rows if r["A"] == "nnknn_ens")
    assert ens["wtl"] == "8/0/0" and ens["gmr"] < 1 and ens["p_holm"] >= ens["p"]


def test_split_and_parameter_checks_report_and_keep():
    lines = [line("nnknn", REG, s, 1.0) for s in vs.SEEDS]
    lines += [line("nnknn_emb", REG, s, 0.9, split="zzz" if s == 51 else "abc") for s in vs.SEEDS]
    lines += [line("nnknn_ens", REG, s, 0.9, n=31 if s == 52 else 30) for s in vs.SEEDS]
    bad = dict(PARAMS, top_k=7, sample_rate=0.3)
    lines += [line("nnknn_samp", REG, s, 0.9, params=bad) for s in vs.SEEDS]
    cells, _, info = build(lines)
    rows = vs.split_check(cells, "nnknn", vs.VARIANTS)
    assert {(r["method"], r["seed"], r["problem"]) for r in rows} == {
        ("nnknn_emb", 51, "split digest differs"), ("nnknn_ens", 52, "n_test differs")}
    assert vs.tpm.complete(cells["nnknn_emb", REG], vs.SEEDS)  # reported, not dropped
    pc = vs.parameter_check(info, TASKS)
    assert {(r["method"], r["seed"]) for r in pc} == {("nnknn_samp", s) for s in vs.SEEDS}


def test_report_on_synthetic_dump(tmp_path):
    lines = [{"kind": "meta", "study": vs.STUDY, "run_root": "/x", "git_head": "160ce5a", "written": "now"}]
    for t in sorted(TASKS):
        for s in vs.SEEDS:
            v = 0.8 if TASKS[t]["task_type"] == "classification" else 0.5
            for fam in vs.FAMILIES:
                if t not in vs.expected_tasks(fam, TASKS):
                    continue
                lines.append(line(fam, t, s, v + (0.0 if fam in ("nnknn", "nnknn_emb") else
                                                   (-0.1 if TASKS[t]["task_type"] == "classification" else -0.05)),
                                  epochs=(10, 51) if fam != "nnknn_samp" else (300, 300)))
    units = tmp_path / "u.jsonl"
    units.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    out = tmp_path / "out"
    summ = vs.report(units, out)
    md = (out / "variants_summary.md").read_text()
    assert "exploratory, our choice, not a pi decision" in md.lower()
    assert "## 5. Context" in md and "omitted" in md
    comp = {r["family"]: r for r in summ["completeness"]}
    assert comp["nnknn_ts"]["units_expected"] == 33 and comp["nnknn_ts"]["units_complete"] == 33
    assert comp["nnknn_emb"]["units_expected"] == 84
    assert sum(r["units_expected"] for r in summ["completeness"]) == 465
    assert ("nnknn_emb", "classification__iris") in [tuple(x) for x in summ["identical_to_plain"]]
    r5 = {r["method"]: r for r in summ["ranks"] if r["rank_set"] == "R5_all"}
    assert r5["nnknn"]["tasks_used"] == 28
    ep = {r["family"]: r for r in summ["epochs"]}
    assert ep["nnknn_samp"]["units_at_epoch_budget"] == 87 and not summ["epochs_unexpected"]
    assert math.isclose(ep["nnknn"]["total_fit_hours"], 87 * 2 / 3600)
