"""Stage 2 round 5 of the SOTA-gap plan (DECLARATION section 15: mnca_eval, tabm_eval, catboost_eval, the native
baselines under be_eval's treatment) on small synthetic data; no dataset or recorded run is read (exploratory, our
choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import csv
import functools
import hashlib
import io
import json

import numpy as np
import pytest
import yaml

from test_t1_sota_stage1_20261213 import CLS, REG, _quiet, fake  # noqa: F401
from test_t1_sota_stage1_r3_20261213 import FROZEN_SHA256
from test_t1_sota_stage2_20261214 import BE_PFN, _fake_reader, _small

from model.common import tracking
from model.common.artifacts import config_id
from model.t1 import native_baselines as nb
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_grid_search as gs
from tools import t1_native_baselines as nbt
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1
from tools import t1_sota_stage2 as s2

# stage2/be_eval.json as committed with round 4 (3550311): its be_eval units depend on it
BE_EVAL = "f490200b047baf2d5bf139cb87381a37819d41cfa8a2b6bcf6d61701ab258a13"
R5 = ("mnca_eval", "tabm_eval", "catboost_eval")
FAMILY = {"mnca_eval": "modernnca_q", "tabm_eval": "tabm_native", "catboost_eval": "catboost_native"}


# --------------------------------------------------------------------------- files, configurations


def test_the_three_arms_use_the_native_grids_unchanged():
    assert s2.ROUND5_ARMS == R5
    for arm in R5:
        fam = FAMILY[arm]
        assert s2.ARMS[arm]["family"] == fam and s2.ARMS[arm]["device"] == "cpu" and s2.ARMS[arm]["baseline"] == fam
        # the grid of every native yaml, expanded and named as tools/t1_native_baselines.run_job does
        for path in sorted(nbt.PACK.glob("*.yaml")):
            grid = yaml.safe_load(path.read_text())["grids"][fam]
            want = [(config_id(p), p) for p in gs.expand_grid(grid)]
            assert list(s2.declared(arm)) == want, (arm, path.name)
        assert len(s2.declared(arm)) == 32
        doc = json.loads((tsg.PACK / s2.STAGE2_DIR / f"{arm}.json").read_text())
        assert [(c["cid"], c["params"]) for c in doc["configs"]] == list(s2.declared(arm))
        assert doc["round"] == 5 and doc["declaration"].endswith("#15") and doc["eval_seeds"] == [50, 51, 52]
        assert doc["training"]["epochs"] == 300 and doc["training"]["patience"] == 40
    # ModernNCA-q's ids are mnca_s1's (the same grid)
    assert s2.declared("mnca_eval") == s1.declared("mnca_s1")
    # the native study's evaluation budget and threads
    for path in sorted(nbt.PACK.glob("*.yaml")):
        cfg = yaml.safe_load(path.read_text())
        assert (cfg["refit_epochs"], cfg["refit_patience"], cfg["torch_threads"]) == (
            s2.NATIVE_EPOCHS, s2.NATIVE_PATIENCE, s2.NATIVE_THREADS)


def test_existing_hashes_and_files_unchanged():
    for name, sha in dict(FROZEN_SHA256, **{"be_pfn.json": BE_PFN}).items():
        assert hashlib.sha256((tsg.PACK / s1.STAGE1_DIR / name).read_bytes()).hexdigest() == sha, name
    be_eval = tsg.PACK / s2.STAGE2_DIR / "be_eval.json"
    assert hashlib.sha256(be_eval.read_bytes()).hexdigest() == BE_EVAL
    assert s2.config_files() == {be_eval: be_eval.read_text()}   # round 4 alone, as before
    files = s2.config_files(rounds=(4, 5))
    assert set(files) == {tsg.PACK / s2.STAGE2_DIR / f"{a}.json" for a in ("be_eval",) + R5}
    for path, text in files.items():
        assert path.read_text() == text, path.name
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0
    assert s2.ARMS["be_eval"]["round"] == 4 and s2.LINES == ("be_eval_top5", "be_eval_pick1")
    assert s2.PROTOCOL_STAGE2["declaration"].endswith("#14")


def test_not_applicable_tasks_follow_the_native_study():
    assert {(s2.ARMS[a]["family"], t) for a, ts in s2.NOT_APPLICABLE.items() for t in ts} == nbt.NOT_APPLICABLE
    assert "classification__tabarena_363702" not in s2.arm_tasks("mnca_eval")
    assert len(s2.arm_tasks("mnca_eval")) == 28
    assert len(s2.arm_tasks("tabm_eval")) == len(s2.arm_tasks("catboost_eval")) == 29


def test_jobs_lines_are_cpu_chunks_of_at_most_about_3_hours():
    for arm in R5:
        lines = s2.job_lines(arm)
        names = [j["name"] for j in lines]
        assert len(names) == len(set(names))
        cover = {}
        for j in lines:
            a = j["argv"]
            assert a[2] == "run" and a[a.index("--arm") + 1] == arm and "--device" not in a
            seed = a[a.index("--seeds") + 1]
            assert seed in ("50", "51", "52") and a[a.index("--seeds") + 2] == "--configs"
            lo, hi = map(int, a[a.index("--configs") + 1].split(":"))
            cover.setdefault((a[a.index("--tasks") + 1], seed), []).extend(range(lo, hi))
            assert j["est_seconds"] <= s2.CHUNK_SECONDS_R5 or hi - lo == 1
        assert set(t for t, _ in cover) == set(s2.arm_tasks(arm))
        assert all(sorted(v) == list(range(32)) for v in cover.values())
        t = s2.job_lines(arm, timing=True)
        assert len(t) == 1 and t[0]["argv"][2] == "timing" and t[0]["argv"][-2:] == ["--device", "cpu"]
    with pytest.raises(SystemExit, match="not applicable"):
        s2.job_lines("mnca_eval", tasks=["classification__tabarena_363702"])


# --------------------------------------------------------------------------- the fit: half A, no test row


def _tiny(monkeypatch, n=6):
    real = s2.native_declared.__wrapped__
    monkeypatch.setattr(s2, "native_declared", functools.cache(lambda arm: real(arm)[:n]))
    monkeypatch.setattr(s2, "NATIVE_EPOCHS", 2)
    monkeypatch.setattr(s2, "NATIVE_PATIENCE", 1)


@pytest.mark.parametrize("arm", R5)
def test_the_fit_sees_validation_half_A_of_its_own_seed_and_no_test_row(fake, monkeypatch, arm):
    _tiny(monkeypatch)
    seen = []
    real = nb.fit

    def spy(family, params, data, seed, epochs, patience, metrics):
        seen.append(dict(family=family, data=data, seed=seed, epochs=epochs, patience=patience))
        return real(family, params, data, seed, epochs, patience, metrics)
    monkeypatch.setattr(nb, "fit", spy)
    stem, seed = (REG, 51)
    cid, params = s2.declared(arm)[0]
    with _quiet():
        u = s2.run_native_unit("r5_fit", arm, stem, cid, params, seed)
    assert len(seen) == 1
    got = seen[0]
    data = tsg.load_data(stem, seed)
    a_rows, _ = tsg.halves(data, seed)
    d = got["data"]
    assert got["family"] == FAMILY[arm] and got["seed"] == seed and (got["epochs"], got["patience"]) == (2, 1)
    assert set(d) <= {"X_train", "y_train", "X_val", "y_val", "task", "classes", "raw", "numeric_columns"}
    assert np.array_equal(d["X_val"].numpy(), data.X_val[a_rows].numpy())
    assert np.array_equal(d["y_val"].numpy(), data.y_val[a_rows].numpy())
    assert np.array_equal(d["X_train"].numpy(), data.X_train.numpy())
    if arm == "mnca_eval":
        assert "raw" not in d and d["numeric_columns"] == data.X_train.shape[1]
    else:
        full = nb.raw_view(data, seed)
        assert d["raw"].test is None
        assert d["raw"].val.equals(full.val.iloc[a_rows].reset_index(drop=True))
        assert d["raw"].train.equals(full.train)
    # the unit records what a be_eval unit records
    u = tracking.load_unit(s2.unit_key("r5_fit", arm, stem, cid, seed), config=None, arrays=True)
    assert set(records.unordered(u.record("scores"))) == {"all", "A", "B", "test"}
    assert u.array("test_prediction").shape[0] == len(data.y_test)
    assert u.array("validation_prediction").shape[0] == len(data.y_val)
    row = records.unordered(u.record("row"))
    assert row["early_stop_rows"] == "A" and row["split_sha256"] == tsg.split_sha(data)
    assert u.config["protocol"]["declaration"].endswith("#15") and u.config["torch_threads"] == 1
    assert "s2e" in str(u.path) and FAMILY[arm] in str(u.path)


def test_native_timing_units(fake, monkeypatch):
    _tiny(monkeypatch)
    with _quiet():
        tab = s2.run_native_timing("r5_t", "tabm_eval", 2)
        cat = s2.run_native_timing("r5_t", "catboost_eval", 2)
    assert len(tab) == len(cat) == len(s2.native_timing_entries("tabm_eval")) == 3
    assert all(r["epochs_run"] == 2 and r["unit_seconds"] > 0 for r in tab)
    assert all(r["unit_seconds"] == pytest.approx(r["fit_seconds"]) for r in cat)
    with pytest.raises(ValueError, match="mnca_s1"):
        s2.run_native_timing("r5_t", "mnca_eval", 2)
    with _quiet():
        assert tsg.main(["timing", "--arm", "tabm_eval", "--study", "r5_t", "--epochs", "2"]) == 0   # read back


# --------------------------------------------------------------------------- end to end on fake data


def test_round5_end_to_end_and_summary(fake, monkeypatch, tmp_path):
    _small(monkeypatch)
    _tiny(monkeypatch)
    monkeypatch.setattr(s2, "NOT_APPLICABLE", {"mnca_eval": (CLS,)})   # a task the method cannot run: absent rows
    study = "s2r5_test"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "be_eval", "--study", study, "--tasks", REG, CLS, "--device", "cpu"]) == 0
    readers = dict(s2.READERS, tabpfn8=_fake_reader(), catboost_native=_fake_reader(offset=0.05),
                   tabm_native=_fake_reader(offset=-0.05), modernnca_q=_fake_reader(offset=0.02),
                   ac=lambda *a, **k: None, ac_rf=lambda *a, **k: None, pairrf_F=lambda *a, **k: None)
    monkeypatch.setattr(s2, "READERS", readers)

    def summary(out):
        with contextlib.redirect_stderr(io.StringIO()):
            rc = s2.summarize(study, out, tasks=[REG, CLS])
        rows = list(csv.DictReader((out / "comparisons.csv").open()))
        return rc, rows, {(c["A"], c["B"], c["scope"]): c for c in rows}

    # round 5 not run yet: the round-4 rows, round-5 rows absent (0 tasks), no round-5 missing row
    rc0, rows0, got0 = summary(tmp_path / "before")
    assert rc0 == 0
    assert got0[("be_eval_top5", "tabm_eval_top5", "all")]["tasks"] == "0"
    assert got0[("be_eval_top5", "tabm_eval_top5", "all")]["verdict"] == "incomplete"
    assert not [m for m in csv.DictReader((tmp_path / "before" / "missing.csv").open()) if m["kind"] in R5]
    r4_before = [r for r in rows0 if r["A"].startswith("be_eval") and not r["B"].endswith(("_top5", "_pick1"))
                 or (r["A"], r["B"]) == ("be_eval_top5", "be_eval_pick1")]
    assert len(r4_before) == 2 * 7 * 4 + 4
    md0 = (tmp_path / "before" / "summary.md").read_text()
    assert "## Round 5" in md0 and "no unit yet: absent rows" in md0

    with pytest.raises(SystemExit, match="not applicable"):
        tsg.main(["run", "--arm", "mnca_eval", "--study", study, "--tasks", CLS])
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "mnca_eval", "--study", study, "--tasks", REG]) == 0
        assert tsg.main(["run", "--arm", "tabm_eval", "--study", study, "--tasks", REG, CLS]) == 0
        assert tsg.main(["run", "--arm", "catboost_eval", "--study", study, "--tasks", REG, CLS,
                         "--configs", "0:3"]) == 0
        assert tsg.main(["run", "--arm", "catboost_eval", "--study", study, "--tasks", REG, CLS,
                         "--configs", "3:6"]) == 0
    for arm in R5:
        view, miss = s2.load_eval_seed(study, arm, REG, 50)
        assert miss is None and all(set(v) == {"A", "B"} for v in view["sc"].values())   # nothing else to rank on
        assert view["split"] == s2.load_eval_seed(study, "be_eval", REG, 50)[0]["split"]

    # the ranking is be_eval's own function, called once per (arm, task, seed) view
    calls = []
    real_rank = s2.eval_ranking

    def spy(sc, options):
        calls.append(tuple(options))
        return real_rank(sc, options)
    monkeypatch.setattr(s2, "eval_ranking", spy)
    rc1, rows1, got1 = summary(tmp_path / "after")
    assert rc1 == 0
    views = 3 * (2 + 2 + 2 + 1)   # be_eval, tabm_eval, catboost_eval on 2 tasks, mnca_eval on 1, 3 seeds
    assert len(calls) == views
    assert {opts for opts in calls} == {tuple(c for c, _ in s2.declared(a)) for a in ("be_eval",) + R5}

    # round-4 rows unchanged by the round-5 units
    r4_after = [r for r in rows1 if r["A"].startswith("be_eval") and not r["B"].endswith(("_top5", "_pick1"))
                or (r["A"], r["B"]) == ("be_eval_top5", "be_eval_pick1")]
    assert r4_after == r4_before
    assert rows1[:len(r4_before)] == rows0[:len(r4_before)]

    for arm in ("tabm_eval", "catboost_eval"):
        top, pick = s2.lines_of(arm)
        assert got1[("be_eval_top5", top, "all")]["tasks"] == "2"
        assert got1[("be_eval_top5", top, "all")]["verdict"] in ("ahead", "behind", "level")
        assert got1[("be_eval_pick1", pick, "all")]["tasks"] == "2"
        assert got1[("be_eval_pick1", pick, "all")]["verdict"] == "-"
        assert got1[(top, s2.ARMS[arm]["baseline"], "all")]["tasks"] == "2"
        assert got1[(top, "tabpfn8", "all")]["tasks"] == "2"
        assert got1[(top, "tabpfn8", "tasks not used in development")]["tasks"] == "0"
    # mnca_eval cannot run CLS: its rows hold REG only, CLS is absent (not missing, not a crash)
    assert got1[("be_eval_top5", "mnca_eval_top5", "all")]["tasks"] == "1"
    assert got1[("be_eval_top5", "mnca_eval_top5", "classification")]["tasks"] == "0"
    assert got1[("mnca_eval_top5", "modernnca_q", "regression")]["tasks"] == "1"
    cells = list(csv.DictReader((tmp_path / "after" / "cells.csv").open()))
    assert not [c for c in cells if c["arm"].startswith("mnca_eval") and c["task"] == CLS]
    missing = list(csv.DictReader((tmp_path / "after" / "missing.csv").open()))
    assert not [m for m in missing if m["kind"] in R5]
    choices = list(csv.DictReader((tmp_path / "after" / "choices.csv").open()))
    top = [c for c in choices if c["arm"] == "tabm_eval_top5"]
    assert len(top) == 6 and all(c["n_members"] == "5" for c in top)
    assert all(c["ranked_on"] == f"{c['seed']}:A+{c['seed']}:B" for c in top)
    md1 = (tmp_path / "after" / "summary.md").read_text()
    assert md1.split("## Round 5")[0] == md0.split("## Round 5")[0]
    assert "tabm_eval (CPU arm): read, 0 (task, seed) cells missing" in md1

    # a round-5 split that differs from be_eval's stops the summary
    real_load = s2.load_eval_seed

    def wrong(study_, arm, stem, seed, root=None):
        view, miss = real_load(study_, arm, stem, seed, root)
        if view is not None and arm == "tabm_eval":
            view = dict(view, split=dict(view["split"], grid="0" * 64))
        return view, miss
    monkeypatch.setattr(s2, "load_eval_seed", wrong)
    with pytest.raises(ValueError, match="differs from be_eval"), contextlib.redirect_stderr(io.StringIO()):
        s2.summarize(study, tmp_path / "bad", tasks=[REG, CLS])
