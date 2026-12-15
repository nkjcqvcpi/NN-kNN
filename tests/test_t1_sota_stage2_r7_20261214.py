"""Stage 2 round 7 of the SOTA-gap plan (DECLARATION section 17: the 3000-row training cap off; arms be_eval_full,
mnca_eval_full, tabm_eval_full, catboost_eval_full, tabpfn8_full). The data tests use small synthetic data; no
dataset or recorded run is read (exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import csv
import functools
import hashlib
import io
import json
from types import SimpleNamespace

import numpy as np
import pytest

from test_t1_sota_stage1_20261213 import CLS, REG, _quiet, fake  # noqa: F401
from test_t1_sota_stage2_20261214 import _fake_reader, _small
from test_t1_sota_stage2_r5_20261214 import BE_EVAL, R5, _tiny

from model.common import tracking
from model.t1 import data as data_module
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_insert_clean as itc
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1
from tools import t1_sota_stage2 as s2

R7 = ("be_eval_full", "mnca_eval_full", "tabm_eval_full", "catboost_eval_full", "tabpfn8_full")
BINDING = ("classification__tabarena_363681", "regression__tabarena_363631", "regression__tabarena_363686",
           "regression__tabarena_363693", "regression__tabarena_363705")
NOT_BINDING = ("classification__tabarena_363623", "classification__tabarena_363702",
               "classification__tabarena_363704", "classification__tabarena_363711")
CAP = 30   # fake data: 90 rows, 54 training rows uncapped


# --------------------------------------------------------------------------- declared files (real configurations)


def test_round7_arms_files_and_task_sets():
    assert s2.ROUND7_ARMS == R7
    assert s2.capped_tasks() == tuple(sorted(BINDING + NOT_BINDING))
    assert set(s2.FULL_TRAIN_ROWS) == set(s2.capped_tasks())
    assert s2.binding_tasks() == BINDING
    for t in NOT_BINDING:   # the cap does not bind: the recorded units are the uncapped units
        assert max(s2.FULL_TRAIN_ROWS[t].values()) <= 3000 and s2.cap_of(t) == 3000
    for t in BINDING:
        assert min(s2.FULL_TRAIN_ROWS[t].values()) > 3000
    for t in tsg.stems():   # the cap is removed and nothing else
        splits = tsg.task_info(t)["data"]["splits"]
        assert s2.full_splits(t) == {k: v for k, v in splits.items() if k != "max_train"}
        if t not in s2.capped_tasks():
            assert s2.full_splits(t) == splits
    for arm in R7:
        a = s2.ARMS[arm]
        assert a["round"] == 7 and a["stage"] == "s2f" and s2.is_full(arm)
        assert s2.arm_tasks(arm) == BINDING
        doc = json.loads((tsg.PACK / s2.STAGE2_DIR / f"{arm}.json").read_text())
        assert doc["declaration"].endswith("#17") and doc["tasks"] == list(BINDING)
        assert doc["cap_does_not_bind"] == list(NOT_BINDING) and doc["eval_seeds"] == [50, 51, 52]
        if arm == "tabpfn8_full":
            assert a["device"] == "cuda" and doc["tabpfn"]["max_train"] == 10000 and doc["tabpfn"]["n_estimators"] == 8
            assert s2.declared(arm) == ()
            continue
        parent = a["parent"]
        assert {k: v for k, v in a.items() if k not in ("stage", "round", "parent", "plan", "role")} == \
            {k: v for k, v in s2.ARMS[parent].items() if k not in ("stage", "round", "plan", "role")}
        # same configuration ids and parameters as the parent, in the same order
        assert s2.declared(arm) == s2.declared(parent) and len(s2.declared(arm)) == 32
        assert [(c["cid"], c["params"]) for c in doc["configs"]] == list(s2.declared(parent))
    assert s2.ARMS["be_eval_full"]["device"] == "cuda"
    assert all(s2.ARMS[f"{p}_full"]["device"] == "cpu" for p in R5)


def test_earlier_files_unchanged_and_configs_check():
    be_eval = tsg.PACK / s2.STAGE2_DIR / "be_eval.json"
    assert hashlib.sha256(be_eval.read_bytes()).hexdigest() == BE_EVAL
    assert s2.config_files() == {be_eval: be_eval.read_text()}
    assert set(s2.config_files(rounds=(4, 5))) == {tsg.PACK / s2.STAGE2_DIR / f"{a}.json" for a in ("be_eval",) + R5}
    files = s2.config_files(rounds=(4, 5, 7))
    assert set(files) == set(s2.config_files(rounds=(4, 5))) | {tsg.PACK / s2.STAGE2_DIR / f"{a}.json" for a in R7}
    for path, text in files.items():
        assert path.read_text() == text, path.name
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0


def test_unit_paths_are_distinct_from_the_parents():
    for arm in R7[:-1]:
        parent = s2.ARMS[arm]["parent"]
        cid = s2.declared(arm)[0][0]
        k, kp = s2.unit_key("st", arm, BINDING[0], cid, 50), s2.unit_key("st", parent, BINDING[0], cid, 50)
        assert k.run_id != kp.run_id and "s2f" in k.run_id and "s2e" in kp.run_id
        assert records.unit_tree("st", BINDING[0], s2.ARMS[arm]["family"], "s2f") != \
            records.unit_tree("st", BINDING[0], s2.ARMS[parent]["family"], "s2e")
    assert s2.pfn_full_key("st", BINDING[0], 50).run_id != tsg.ukey("st", "s0_7", BINDING[0], "pfn8", 50).run_id


def test_jobs_lines():
    for arm in ("be_eval_full", "tabpfn8_full"):
        (line,) = s2.job_lines(arm)
        a = line["argv"]
        assert a[a.index("--arm") + 1] == arm and a[-2:] == ["--device", "cuda"]
        assert a[a.index("--tasks") + 1:a.index("--seeds")] == list(BINDING)
        assert a[a.index("--seeds") + 1:a.index("--device")] == ["50", "51", "52"]
        (t,) = s2.job_lines(arm, timing=True)
        assert t["argv"][2] == "timing" and t["argv"][-2:] == ["--device", "cuda"]
    for p in R5:
        arm = f"{p}_full"
        lines = s2.job_lines(arm)
        assert len({j["name"] for j in lines}) == len(lines)
        cover = {}
        for j in lines:
            a = j["argv"]
            assert a[a.index("--arm") + 1] == arm and "--device" not in a
            lo, hi = map(int, a[a.index("--configs") + 1].split(":"))
            cover.setdefault((a[a.index("--tasks") + 1], a[a.index("--seeds") + 1]), []).extend(range(lo, hi))
        assert {t for t, _ in cover} == set(BINDING) and all(sorted(v) == list(range(32)) for v in cover.values())
        # the estimate grows with the training rows (the parent's x (n / 3000) ^ power)
        assert s2.unit_seconds(arm, BINDING[1]) > s2.unit_seconds(p, BINDING[1])
    with pytest.raises(SystemExit, match="does not bind"):
        s2.job_lines("be_eval_full", tasks=[NOT_BINDING[0]])
    with pytest.raises(SystemExit, match="no training cap"):
        s2.job_lines("tabpfn8_full", tasks=["regression__airfoil"])


# --------------------------------------------------------------------------- the TabPFN subsample rule


def test_pfn_subsample_rule():
    y = np.repeat([0, 1, 2], [60, 30, 10])
    keep = s2.pfn_rows(y, "classification", 50, cap=40)
    assert len(keep) == 40 and len(set(keep)) == 40 and np.all(np.diff(keep) > 0) and keep.max() < 100
    assert np.array_equal(keep, s2.pfn_rows(y, "classification", 50, cap=40))   # seeded
    assert not np.array_equal(keep, s2.pfn_rows(y, "classification", 51, cap=40))
    assert np.bincount(y[keep]).tolist() == [24, 12, 4]   # stratified: the class shares of all training rows
    assert np.array_equal(s2.pfn_rows(y, "classification", 50, cap=100), np.arange(100))   # all rows when <= cap
    r = s2.pfn_rows(np.linspace(0, 1, 100), "regression", 52, cap=40)
    assert len(r) == 40 and np.array_equal(r, s2.pfn_rows(np.linspace(0, 1, 100), "regression", 52, cap=40))
    assert s2.PFN_FULL_CAP == sg.PFN_MAX_TRAIN == 10000


# --------------------------------------------------------------------------- fake data with a cap


@pytest.fixture
def capped(fake, monkeypatch):
    """Both fake tasks carry max_train 30 (54 training rows uncapped): the cap binds on both."""
    cfgs = {s: dict(itc.task_config(s)) for s in (REG, CLS)}
    for s in cfgs:
        cfgs[s]["splits"] = dict(cfgs[s]["splits"], max_train=CAP)
    monkeypatch.setattr(itc, "task_config", lambda s: cfgs[s])

    @functools.cache
    def load(stem, seed):
        return data_module.make_splits("fake", sg.task_type_of(stem), int(seed), **cfgs[stem]["splits"])
    monkeypatch.setattr(tsg, "load_data", load)
    rows = {s: {e: len(s2.load_full(s, e).y_train) for e in sg.EVAL_SEEDS} for s in (REG, CLS)}
    monkeypatch.setattr(s2, "FULL_TRAIN_ROWS", rows)
    return SimpleNamespace(load=load, cfgs=cfgs, rows=rows)


def test_cap_off_only_on_the_capped_tasks(capped):
    for stem in (REG, CLS):
        for s in sg.EVAL_SEEDS:
            full, cap = s2.load_full(stem, s), tsg.load_data(stem, s)
            fi, ci = full.meta["split_indices"], cap.meta["split_indices"]
            assert len(fi["train"]) == 54 > len(ci["train"]) == CAP
            assert fi["validation"] == ci["validation"] and fi["test"] == ci["test"]
            assert set(ci["train"]) < set(fi["train"])
            assert s2.arm_data("be_eval", stem, s) is cap   # the parents keep the capped split
            assert len(s2.arm_data("be_eval_full", stem, s).y_train) == 54
            rec = s2.full_record(stem, s, full)
            assert rec["n_train_capped"] == CAP and rec["split_sha256_capped"] == tsg.split_sha(cap)
            assert rec["test_sha256"] == s2.index_sha(ci["test"])
            if stem == CLS:
                assert rec["y_sd_ratio"] == 1.0
            else:
                assert rec["y_sd_ratio"] == pytest.approx(full.y_scale[1] / cap.y_scale[1])
    assert s2.binding_tasks() == (CLS, REG)
    # a cap that does not bind and a task without a cap: no round-7 unit there, and the run says why
    capped.cfgs[REG]["splits"]["max_train"] = 100
    assert s2.binding_tasks() == (CLS,) and s2.arm_tasks("be_eval_full") == (CLS,)
    with pytest.raises(SystemExit, match="does not bind"):
        tsg.main(["run", "--arm", "be_eval_full", "--study", "r7x", "--tasks", REG, "--device", "cpu"])
    del capped.cfgs[REG]["splits"]["max_train"]
    assert s2.capped_tasks() == (CLS,) and s2.full_splits(REG) == capped.cfgs[REG]["splits"]
    with pytest.raises(SystemExit, match="no training cap"):
        tsg.main(["run", "--arm", "catboost_eval_full", "--study", "r7x", "--tasks", REG])


def test_test_rows_must_equal_the_capped_splits(capped, monkeypatch):
    full = s2.load_full(CLS, 50)
    other = data_module.make_splits("fake", "classification", 51, **capped.cfgs[CLS]["splits"])
    monkeypatch.setattr(tsg, "load_data", lambda stem, seed: other)   # a capped split with other test rows
    with pytest.raises(ValueError, match="rows differ from the capped split"):
        s2.full_record(CLS, 50, full)
    monkeypatch.setattr(tsg, "load_data", capped.load)
    monkeypatch.setitem(s2.FULL_TRAIN_ROWS, CLS, {50: 55, 51: 54, 52: 54})
    with pytest.raises(ValueError, match="declared 55"):
        s2.full_record(CLS, 50, full)


def _fake_pfn(data, seed, device, keep, parts=("validation", "test")):
    def pred(y):
        if data.task_type == "classification":
            return np.full((len(y), data.num_classes), 1.0 / data.num_classes)
        return np.zeros((len(y), 1))
    out = {p: pred(y) for p, y in (("validation", data.y_val), ("test", data.y_test)) if p in parts}
    return out, dict(n_features=int(data.X_train.shape[1]), encoding={}, fit_seconds=0.01, predict_seconds=0.01)


def test_round7_end_to_end_and_summary(capped, monkeypatch, tmp_path):
    _small(monkeypatch)
    _tiny(monkeypatch)
    monkeypatch.setattr(s2, "pfn_fit_predict", _fake_pfn)
    study = "s2r7_test"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("be_eval", "catboost_eval"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", REG, CLS, "--device", "cpu"]) == 0
    readers = dict(s2.READERS, tabpfn8=_fake_reader(), catboost_native=_fake_reader(offset=0.05),
                   tabm_native=lambda *a, **k: None, modernnca_q=lambda *a, **k: None, ac=lambda *a, **k: None,
                   ac_rf=lambda *a, **k: None, pairrf_F=lambda *a, **k: None)
    monkeypatch.setattr(s2, "READERS", readers)

    def summary(out):
        with contextlib.redirect_stderr(io.StringIO()):
            rc = s2.summarize(study, out, tasks=[REG, CLS])
        rows = list(csv.DictReader((out / "comparisons.csv").open()))
        return rc, rows, {(c["A"], c["B"], c["scope"]): c for c in rows}

    rc0, rows0, _ = summary(tmp_path / "before")
    assert rc0 == 0 and not [r for r in rows0 if "full" in r["A"] + r["B"]]   # no round-7 unit: no round-7 row
    assert "No round-7 unit yet" in (tmp_path / "before" / "summary.md").read_text()

    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "be_eval_full", "--study", study, "--tasks", REG, CLS,
                         "--device", "cpu"]) == 0
        assert tsg.main(["run", "--arm", "catboost_eval_full", "--study", study, "--tasks", REG, CLS]) == 0
        assert tsg.main(["run", "--arm", "tabpfn8_full", "--study", study, "--tasks", REG, CLS,
                         "--device", "cpu"]) == 0
    for arm in ("be_eval_full", "catboost_eval_full"):
        parent = s2.ARMS[arm]["parent"]
        for stem in (REG, CLS):
            cid = s2.declared(arm)[0][0]
            u = tracking.load_unit(s2.unit_key(study, arm, stem, cid, 51), config=None, arrays=True)
            row = records.unordered(u.record("row"))
            assert row["n_train"] == 54 and row["n_train_capped"] == CAP and row["cap"] == "off"
            assert "max_train" not in u.config["data"]["splits"]
            assert u.config["protocol"]["declaration"].endswith("#17") and "s2f" in str(u.path)
            p = tracking.load_unit(s2.unit_key(study, parent, stem, cid, 51), config=None, arrays=True)
            prow = records.unordered(p.record("row"))
            assert prow["n_train"] == CAP and "cap" not in prow and "uncapped" not in p.config
            assert row["split_sha256_capped"] == prow["split_sha256"] != row["split_sha256"]
            assert np.array_equal(u.array("test_target"), p.array("test_target")) or stem == REG
    pu = tsg.try_unit(s2.pfn_full_key(study, REG, 50))
    prow = records.record(pu, "row")
    assert prow["n_train"] == prow["n_train_available"] == 54 and pu.config["subsample"]["n_used"] == 54

    rc1, rows1, got = summary(tmp_path / "after")
    assert rc1 == 0
    assert rows1[:len(rows0)] == rows0   # the earlier rows are unchanged
    for b in ("tabpfn8_full", "catboost_eval_full_top5"):
        for scope in ("capped tasks, cap off (2)", "cap binds (2)", "all (2)"):
            r = got[("be_eval_full_top5", b, scope)]
            assert r["tasks"] == "2" and r["rule"] == "reference" and r["verdict"] == "-"
        assert got[("be_eval_full_top5", b, "all, regression (1)")]["tasks"] == "1"
        assert got[("be_eval_full_top5", b, "all, classification (1)")]["tasks"] == "1"
    for b in ("tabm_eval_full_top5", "mnca_eval_full_top5"):   # not run: absent rows
        assert got[("be_eval_full_top5", b, "all (2)")]["tasks"] == "0"
    for a7, b7 in (("be_eval_full_top5", "be_eval_top5"), ("catboost_eval_full_top5", "catboost_eval_top5"),
                   ("tabpfn8_full", "tabpfn8")):
        assert got[(a7, b7, "cap effect, cap binds, capped scale")]["tasks"] == "2"
        assert got[(a7, b7, "cap effect, cap binds, regression, capped scale")]["tasks"] == "1"
    assert got[("tabm_eval_full_top5", "tabm_eval_top5", "cap effect, cap binds, capped scale")]["tasks"] == "0"
    per = list(csv.DictReader((tmp_path / "after" / "per_task.csv").open()))
    new = {(r["arm"], r["task"]): r for r in per if r.get("cap") == "off"}
    assert {a for a, _ in new} == {"be_eval_full_top5", "be_eval_full_pick1", "catboost_eval_full_top5",
                                   "catboost_eval_full_pick1", "tabpfn8_full"}
    ratio = s2.full_record(REG, 50, s2.load_full(REG, 50))["y_sd_ratio"]
    r = new[("tabpfn8_full", REG)]   # zero predictions: the capped-scale error is the error x sd ratio (seed 50 part)
    assert float(r["test_error_mean_capped_scale"]) != float(r["test_error_mean"]) or ratio == 1.0
    c = new[("be_eval_full_top5", CLS)]
    assert c["test_error_mean_capped_scale"] == c["test_error_mean"]
    splits = [r for r in csv.DictReader((tmp_path / "after" / "splits.csv").open()) if r["split_kind"] == "uncapped"]
    assert len(splits) == 3 * 2 * 3 and all("equal to the capped units'" in r["check"] for r in splits)
    choices = [r for r in csv.DictReader((tmp_path / "after" / "choices.csv").open()) if r.get("cap") == "off"]
    assert {r["n_train"] for r in choices} == {"54"}
    md = (tmp_path / "after" / "summary.md").read_text()
    assert "## Round 7" in md and "- be_eval_full (CUDA arm): read, 0 (task, seed) cells missing, complete" in md
    assert "- mnca_eval_full (CPU arm): no unit yet" in md

    # an uncapped unit whose recorded capped split is not the capped units' split stops the summary
    real = s2.load_eval_seed

    def wrong(study_, arm, stem, seed, root=None):
        view, miss = real(study_, arm, stem, seed, root)
        if view is not None and arm == "be_eval_full":
            view = dict(view, full=dict(view["full"], capped="0" * 64))
        return view, miss
    monkeypatch.setattr(s2, "load_eval_seed", wrong)
    with pytest.raises(ValueError, match="is not the capped units'"), contextlib.redirect_stderr(io.StringIO()):
        s2.summarize(study, tmp_path / "bad", tasks=[REG, CLS])


def test_full_timing_units(capped, monkeypatch):
    _small(monkeypatch)
    _tiny(monkeypatch)
    with _quiet():
        rows = s2.run_full_timing("r7_t", "be_eval_full", "cpu", 2)
        cat = s2.run_full_timing("r7_t", "catboost_eval_full", "cpu", 2)
    assert len(rows) == len(s1.timing_entries("be")) and all(r["n_train"] > CAP and r["epochs_run"] == 2 for r in rows)
    assert all(r["unit_seconds"] == pytest.approx(r["fit_seconds"]) for r in cat)
    task = rows[0]["task"]
    assert s2.full_timing_key("r7_t", "be_eval_full", task, rows[0]["candidate_id"], "cpu", 2).run_id != \
        s1.timing_key("r7_t", "be", rows[0]["candidate_id"], "cpu", 2).run_id
    monkeypatch.setattr(s2, "pfn_fit_predict", _fake_pfn)
    with _quiet():
        assert tsg.main(["timing", "--arm", "tabpfn8_full", "--study", "r7_t", "--device", "cpu"]) == 0
        assert tsg.main(["timing", "--arm", "be_eval_full", "--study", "r7_t", "--epochs", "2"]) == 0   # read back
