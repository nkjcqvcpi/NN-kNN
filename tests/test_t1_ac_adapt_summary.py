"""Synthetic checks of the adapter comparison and its split-level joins."""
import csv
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import t1_ac_adapt_summary as report  # noqa: E402

CLS = "classification__iris"
REG = "regression__car"


def sources(task, seed):
    cls = task == CLS
    i = report.SEEDS.index(seed)
    n = (10, 20, 30)[i]
    meta = dict(task=task, seed=seed, n=n, n_train=100, split_sha256=f"split-{task}-{seed}",
                scale=1. if cls else 2.)

    def cell(wrong, rmse):
        return dict(n=n, wrong=wrong if cls else None, test_error=wrong / n if cls else rmse)

    base = cell(i + 1, .8)
    detail = dict(meta, task_type=task.split("__")[0], cap_changed=not cls,
                  leaf=5, mode="res", mass=.25, use_rf=False, helped=0, harmed=1)
    missing = []
    for name in report.pair.METHODS:
        score = base if name in ("base", "guard") else cell(2*(i + 1), .6)
        if name == "mnca_top5" and cls and i == 0:
            missing.append(dict(task=task, seed=seed, arm=name, line="toy", reason="unavailable"))
            score = dict(test_error=None, wrong=None)
        detail[name], detail[name + "_wrong"] = score["test_error"], score["wrong"]
        detail[name + "_accuracy_pct"] = 100 * (1 - score["test_error"]) if score["wrong"] is not None else None
    # Mean error ties base exactly despite having a different total wrong count.
    q = cell((0, 4, 3)[i], .4)
    query = dict(meta, base=base, query=q, ridge=base, residual=base, adapt=q,
                 winner="query", choice="query", alpha=.5, helped=2, harmed=0)
    oof = dict(meta, base=base, raw=base, raw4=base, oof=cell(0, .4), oof4=q, local=q, context=base,
               correct=q, pool=q, mode_raw4="ren", mode_oof4="res", correct_choice="local",
               pool_choice="query", neg_orig=0. if cls else None, neg_oof=.2 if cls else None)
    return detail, missing, query, oof


@pytest.fixture
def studies(monkeypatch, tmp_path):
    calls = []

    def read_pair(study, task, seed, baseline_study, root):
        assert (study, baseline_study, root) == ("ac_pair_20261217", "reference", tmp_path)
        calls.append(("pair", task, seed))
        return sources(task, seed)[:2]

    def read_query(study, task, seed, root):
        assert (study, root) == ("ac_query_20261217", tmp_path)
        calls.append(("query", task, seed))
        return sources(task, seed)[2]

    def read_oof(study, task, seed, root):
        assert (study, root) == ("ac_oad_20261217", tmp_path)
        calls.append(("oof", task, seed))
        return sources(task, seed)[3]

    monkeypatch.setattr(report.pair, "seed_row", read_pair)
    monkeypatch.setattr(report.query, "read_seed", read_query)
    monkeypatch.setattr(report, "_read_oof", read_oof)
    monkeypatch.setattr(report.gap, "stems", lambda: (CLS, REG))
    monkeypatch.setattr(report.records, "RESULTS", tmp_path)
    return calls


def comparison(rows, arm, ref, scope="all"):
    match, = [r for r in rows if (r["scope"], r["arm"], r["reference"]) == (scope, arm, ref)]
    return match


def test_full_paired_summary_preserves_scales_ties_and_partial_coverage(studies, tmp_path):
    seeds, tasks, table, missing = report.summarize(baseline_study="reference", root=tmp_path)
    assert len(studies) == 18 and len(set(studies)) == 18
    assert len(seeds) == 6 and len(missing) == 1
    cls, reg = tasks
    assert cls["query_wrong"] == 7 and cls["base_wrong"] == 6
    assert cls["query_accuracy_pct"] == pytest.approx(90.)
    assert cls["oof_accuracy_pct"] == 100. and cls["neg_oof"] == pytest.approx(.2)
    assert cls["mode_raw4"] == "ren/ren/ren" and cls["correct_choice"] == "local/local/local"
    assert cls["mnca_top5"] is None
    assert reg["query"] == pytest.approx(.4) and reg["base"] == pytest.approx(.8)
    assert reg["query_wrong"] is reg["query_accuracy_pct"] is reg["neg_oof"] is None
    assert comparison(table, "query", "base")["wtl"] == "1/1/0"
    assert comparison(table, "oof4", "raw4", "reg15")["rmse"] == pytest.approx(.4)
    comp = comparison(table, "oof", "raw")
    assert comp["wtl"] == "2/0/0" and comp["n_nonzero"] == 2 and math.isfinite(comp["p"])
    assert all("gmr" not in r for r in table)
    assert (comp["n_cls"], comp["n_reg"]) == (1, 1)
    assert (comp["accuracy_pct"], comp["reference_accuracy_pct"]) == pytest.approx((100., 90.))
    assert (comp["rmse"], comp["reference_rmse"]) == pytest.approx((.4, .8))
    assert comp["accuracy_delta_pp"] == pytest.approx(10.)
    assert comp["rmse_delta"] == pytest.approx(-.4)
    cls_only = comparison(table, "query", "base", "cls14")
    assert cls_only["accuracy_delta_pp"] == pytest.approx(0.)
    assert cls_only["rmse_delta"] is cls_only["reference_rmse"] is None
    partial = comparison(table, "pool", "mnca_top5")
    assert (partial["n_cls"], partial["n_reg"], partial["missing_tasks"]) == (0, 1, CLS)
    assert partial["accuracy_pct"] is None and partial["rmse"] == pytest.approx(.4)
    assert partial["accuracy_delta_pp"] is partial["reference_accuracy_pct"] is None
    assert partial["rmse_delta"] == pytest.approx(-.2)
    for ref in ("base", "pair", "guard", "top10", "adapt", "correct", *report.pair.EXTERNAL):
        assert comparison(table, "pool", ref)["n_requested"] == 2
    out = tmp_path / "t1" / report.STUDY
    with (out / "missing.csv").open(newline="") as f:
        assert list(csv.DictReader(f))[0]["arm"] == "mnca_top5"
    assert all((out / name).is_file() for name in ("seeds.csv", "tasks.csv", "summary.csv"))


def test_query_only_is_independent_and_cannot_overwrite_full_table(studies, tmp_path, monkeypatch):
    monkeypatch.setattr(report, "_read_oof", lambda *a: pytest.fail("OOF runs were accessed"))
    out = tmp_path / "t1" / report.STUDY
    out.mkdir(parents=True)
    old = out / "summary.csv"
    old.write_text("unchanged", encoding="utf-8")
    seeds, tasks, rows, _ = report.summarize(baseline_study="reference", root=tmp_path, query_only=True)
    assert len(studies) == 12
    assert old.read_text(encoding="utf-8") == "unchanged"
    assert (out / "query_only" / "summary.csv").is_file()
    assert all("oof" not in r and "pool" not in r for r in seeds + tasks)
    assert all(r["arm"] not in report.OOF and r["reference"] not in report.OOF for r in rows)
    assert comparison(rows, "adapt", "pair")["wtl"] == "2/0/0"
    assert comparison(rows, "ridge", "tabpfn8")["n_tasks"] == 2
    assert comparison(rows, "base", "tabm_pick1")["n_tasks"] == 2


@pytest.mark.parametrize("field,value", [
    ("task", REG), ("seed", 51), ("n", 99), ("n_train", 101), ("split_sha256", "other"), ("scale", 1.25),
])
def test_inconsistent_oof_split_refused(field, value):
    detail, _, _, source = sources(CLS, 50)
    source[field] = value
    with pytest.raises(ValueError, match=field):
        report._merge(detail, source, report.OOF, "test")


@pytest.mark.parametrize("task,field,change,reason", [
    (CLS, "query", {"wrong": 1}, "wrong count"),
    (CLS, "ridge", {"n": 9}, "score"),
    (REG, "base", {"test_error": 1.6}, "base mismatch"),
    (REG, "residual", {"wrong": 0}, "wrong count"),
    (REG, "query", {"test_error": float("nan")}, "score"),
])
def test_bad_prediction_metrics_refused(task, field, change, reason):
    row, _, q, _ = sources(task, 50)
    q[field] = dict(q[field], **change)
    with pytest.raises(ValueError, match=reason):
        report._merge(row, q, report.QUERY, "test")


def test_missing_or_duplicate_seed_refused(studies, tmp_path):
    rows = [report.seed_row(report.STUDY, CLS, s, "reference", tmp_path)[0] for s in report.SEEDS]
    with pytest.raises(ValueError, match="Missing"):
        report.aggregate(rows[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        report.aggregate(rows + rows[:1])


def test_holm_external_and_fixed_reference_families():
    table = [dict(scope="all", arm=arm, reference=ref, n_tasks=n, p=p) for arm, ref, n, p in (
        ("pool", "tabpfn8", 29, .01), ("pool", "tabm_top5", 29, .03), ("pool", "mnca_top5", 28, .9),
        ("oof", "base", 29, .04), ("adapt", "base", 29, .002), ("ridge", "base", 29, math.nan),
    )]
    report._correct_scope(table)
    assert table[0]["holm_family_size"] == 3 and table[0]["p_holm"] == pytest.approx(.03)
    assert table[0]["holm_29_family_size"] == 2 and table[0]["p_holm_29"] == pytest.approx(.02)
    assert table[1]["p_holm"] == pytest.approx(.06)
    assert table[3]["holm_family_size"] == 2 and table[4]["p_holm"] == pytest.approx(.004)
    assert table[4]["holm_scope_size"] == 5 and table[4]["p_holm_scope"] == pytest.approx(.01)
    assert table[-1]["p_holm"] is None
