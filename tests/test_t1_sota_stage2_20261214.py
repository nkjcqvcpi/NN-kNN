"""Stage 2 of the SOTA-gap plan (DECLARATION section 14: be_eval, the be configurations on the evaluation seeds, and
``summarize --stage 2``) on small synthetic data; no dataset or recorded run is read (exploratory, our choice, not a
PI decision)."""
from __future__ import annotations

import contextlib
import csv
import functools
import hashlib
import io
import json
import math

import numpy as np
import pytest

from test_t1_sota_stage1_20261213 import CLS, REG, _quiet, fake  # noqa: F401
from test_t1_sota_stage1_r3_20261213 import FROZEN_SHA256

from model.common import tracking
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1
from tools import t1_sota_stage2 as s2

# stage1/be_pfn.json as committed with round 3 (58ff068): its be_pfn units depend on it
BE_PFN = "777cc90d6ca00e0976ed8164c719b5cf2933aadda79c0c325403b56eafec7c63"


def _sc(a, b):
    """{cid: {"A": score, "B": score}} from two lists of errors (loss = error)."""
    return {f"c{i}": {"A": dict(err=x, loss=x, n=10), "B": dict(err=y, loss=y, n=10)}
            for i, (x, y) in enumerate(zip(a, b))}


# --------------------------------------------------------------------------- selection


def test_ranking_uses_only_the_seeds_own_halves():
    sc = _sc([0.1, 0.2, 0.3, 0.4], [0.4, 0.1, 0.2, 0.3])
    opts = list(sc)
    # ranks A: c0 0, c1 1, c2 2, c3 3; B: c1 0, c2 1, c3 2, c0 3 -> means c0 1.5, c1 0.5, c2 1.5, c3 2.5;
    # the tie c0 / c2 is broken by the half-B error (c2 0.2 < c0 0.4)
    assert s2.eval_ranking(sc, opts) == [1, 2, 0, 3]
    # anything else in a configuration's record (a test score, another seed) cannot change the order: only A and B
    # are read
    noisy = {c: dict(v, test=dict(err=-i, loss=-i, n=1), **{"21": dict(err=9.0)}) for i, (c, v) in enumerate(sc.items())}
    assert s2.eval_ranking(noisy, opts) == [1, 2, 0, 3]
    view = dict(options=opts, sc=sc, y=np.zeros(4), split={},
                preds={c: np.full((4, 1), float(i)) for i, c in enumerate(opts)})
    first = s2.select_cells(view, "regression")
    shuffled = dict(view, preds={c: np.full((4, 1), 10.0 - i) for i, c in enumerate(opts)})
    second = s2.select_cells(shuffled, "regression")
    assert first["be_eval_top5"]["members"] == second["be_eval_top5"]["members"] == ["c1", "c2", "c0", "c3"]
    assert first["be_eval_pick1"]["members"] == ["c1"]


def test_ranking_skips_configurations_not_finite_on_both_halves():
    sc = _sc([0.1, math.inf, 0.3], [0.2, 0.1, math.inf])
    assert s2.eval_ranking(sc, list(sc)) == [0]


def test_top5_is_the_mean_prediction_then_argmax():
    y = np.array([0, 1])
    # 5 members: three put row 0 slightly on class 1, two put it strongly on class 0; the mean picks class 0 (a
    # majority vote would pick class 1)
    weak = np.array([[0.45, 0.55], [0.4, 0.6]])
    strong = np.array([[0.95, 0.05], [0.4, 0.6]])
    preds = {f"c{i}": (weak if i < 3 else strong) for i in range(6)}
    preds["c5"] = np.array([[0.0, 1.0], [1.0, 0.0]])   # not a member
    score = s2.ensemble_score(preds, [f"c{i}" for i in range(5)], y, "classification")
    assert score["wrong"] == 0 and score["err"] == 0.0 and score["n"] == 2
    yr = np.array([1.0, 2.0])
    pr = {"a": np.array([[0.0], [2.0]]), "b": np.array([[2.0], [4.0]])}
    r = s2.ensemble_score(pr, ["a", "b"], yr, "regression")
    assert r["err"] == pytest.approx(math.sqrt((0 + 1) / 2))


def test_a_kept_member_without_a_finite_test_prediction_makes_the_cell_inf():
    y = np.array([0.0, 1.0])
    preds = {"a": np.array([[0.0], [1.0]]), "b": None}
    assert math.isinf(s2.ensemble_score(preds, ["a", "b"], y, "regression")["err"])
    assert math.isinf(s2.ensemble_score(preds, [], y, "regression")["err"])
    assert s2.ensemble_score(preds, ["a"], y, "regression")["err"] == 0.0
    c = s2.test_cell(s2.inf_score(7), "classification")
    assert math.isinf(c["test_error"]) and c["wrong"] == 7 and c["n"] == 7   # every row wrong for W/T/L
    sc = _sc([0.1, 0.2], [0.1, 0.2])
    view = dict(options=list(sc), sc=sc, y=y, split={}, preds={"c0": preds["a"], "c1": None})
    cells = s2.select_cells(view, "regression")
    assert cells["be_eval_pick1"]["err"] == 0.0 and math.isinf(cells["be_eval_top5"]["err"])
    assert cells["be_eval_top5"]["members"] == ["c0", "c1"]


def test_split_mismatch_raises():
    ours = dict(grid="g" * 64, trvt="t" * 64, n=10)
    s2.check_split("x", REG, 50, dict(split="g" * 64, split_kind="grid", n=10), ours)
    s2.check_split("x", REG, 50, dict(split="t" * 64, split_kind="trvt", n=10), ours)
    for bad in (dict(split="h" * 64, split_kind="grid", n=10), dict(split="g" * 64, split_kind="trvt", n=10),
                dict(split="g" * 64, split_kind="grid", n=11), dict(split=None, split_kind="grid", n=10)):
        with pytest.raises(ValueError, match="differs from be_eval"):
            s2.check_split("x", REG, 50, bad, ours)


def test_pair_rf_split_encoding_matches_its_tool():
    idx = dict(train=[3, 1], validation=[2], test=[0, 4], maintenance=[])
    payload = {k: list(map(int, idx[k])) for k in ("train", "validation", "test")}
    assert s2.split_sha_trvt(idx) == hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- files, configurations


def test_existing_configuration_files_unchanged_and_the_stage2_file():
    for name, sha in dict(FROZEN_SHA256, **{"be_pfn.json": BE_PFN}).items():
        path = tsg.PACK / s1.STAGE1_DIR / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
    files = s2.config_files()
    path = tsg.PACK / s2.STAGE2_DIR / "be_eval.json"
    assert set(files) == {path} and files[path] == path.read_text()
    assert set(s1.config_files()) == {tsg.PACK / s1.STAGE1_DIR / n for n in FROZEN_SHA256} | {
        tsg.PACK / s1.STAGE1_DIR / "be_pfn.json"}
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0
    assert "be_eval" not in s1.ARMS


def test_be_eval_uses_the_be_configuration_ids():
    doc = json.loads((tsg.PACK / s2.STAGE2_DIR / "be_eval.json").read_text())
    be = json.loads((tsg.PACK / s1.STAGE1_DIR / "be.json").read_text())
    assert doc["configs"] == be["configs"] and len(doc["configs"]) == 32
    assert s2.declared("be_eval") == s1.declared("be")
    assert doc["eval_seeds"] == [50, 51, 52] and doc["selection"]["top"] == 5
    assert len(doc["tasks"]) == 29 and doc["development_tasks"] == list(sg.FOCUS_GUARD)
    assert len(doc["tasks_not_used_in_development"]) == 13
    assert not set(doc["tasks_not_used_in_development"]) & set(sg.FOCUS_GUARD)


def test_jobs_line_runs_all_tasks_on_the_evaluation_seeds(tmp_path):
    lines = s2.job_lines("be_eval")
    assert len(lines) == 1
    argv = lines[0]["argv"]
    assert argv[argv.index("--arm") + 1] == "be_eval" and argv[-2:] == ["--device", "cuda"]
    assert argv[argv.index("--seeds") + 1:-2] == ["50", "51", "52"]
    assert len(argv[argv.index("--tasks") + 1:argv.index("--seeds")]) == 29
    assert lines[0]["est_seconds"] > 0
    t = s2.job_lines("be_eval", timing=True)
    assert len(t) == 1 and t[0]["argv"][2] == "timing" and t[0]["argv"][t[0]["argv"].index("--arm") + 1] == "be_eval"


# --------------------------------------------------------------------------- end to end on fake data


def _small(monkeypatch, n=6):
    real = s1.declared.__wrapped__
    monkeypatch.setattr(s1, "declared", functools.cache(lambda arm: real(arm)[:n]))
    monkeypatch.setattr(s1, "EPOCHS", 2)
    monkeypatch.setattr(s1, "PATIENCE", 1)


def _ours(stem, seed):
    data = tsg.load_data(stem, seed)
    return dict(split=tsg.split_sha(data), trvt=s2.split_sha_trvt(data.meta["split_indices"]), n=len(data.y_test))


def _fake_reader(kind="grid", offset=0.0):
    def read(study, stem, seed, root=None):
        o = _ours(stem, seed)
        err = 0.5 + offset
        wrong = int(round(err * o["n"])) if sg.task_type_of(stem) == "classification" else None
        if wrong is not None:
            err = wrong / o["n"]
        return dict(err=err, wrong=wrong, n=o["n"], split=o["split"] if kind == "grid" else o["trvt"],
                    split_kind=kind)
    return read


def test_be_eval_end_to_end_and_summary(fake, monkeypatch, tmp_path):
    _small(monkeypatch)
    study = "s2_test"
    with pytest.raises(SystemExit, match="evaluation seeds"):
        tsg.main(["run", "--arm", "be_eval", "--study", study, "--tasks", REG, "--seeds", "20", "--device", "cpu"])
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "be_eval", "--study", study, "--tasks", REG, CLS, "--device", "cpu"]) == 0
    cids = [c for c, _ in s1.declared("be")]
    for stem in (REG, CLS):
        for s in sg.EVAL_SEEDS:
            for cid in cids:
                u = tracking.load_unit(s2.unit_key(study, "be_eval", stem, cid, s), config=None, arrays=True)
                assert u is not None and u.config["candidate_id"] == cid and u.config["seed"] == s
                data = tsg.load_data(stem, s)
                assert u.array("test_prediction").shape[0] == len(data.y_test)
                assert set(records.unordered(u.record("scores"))) == {"all", "A", "B", "test"}
                assert u.config["split_sha256"] == tsg.split_sha(data)
            # no Stage 1 be unit was created (new arm, new units)
            assert tsg.try_unit(s1.screen_key(study, "be", stem, cids[0], s)) is None
    view, miss = s2.load_eval_seed(study, "be_eval", REG, 50)
    assert miss is None and all(set(v) == {"A", "B"} for v in view["sc"].values())

    readers = dict(s2.READERS, tabpfn8=_fake_reader(), catboost_native=lambda *a, **k: None,
                   pairrf_F=_fake_reader("trvt", 0.1))
    monkeypatch.setattr(s2, "READERS", readers)
    out = tmp_path / "out"
    with contextlib.redirect_stderr(io.StringIO()):
        rc = s2.summarize(study, out, tasks=[REG, CLS], baselines=["tabpfn8", "catboost_native", "pairrf_F"])
    assert rc == 0   # an unreadable baseline is an absent row, not a failure
    comps = list(csv.DictReader((out / "comparisons.csv").open()))
    got = {(c["A"], c["B"], c["scope"]): c for c in comps}
    assert got[("be_eval_top5", "tabpfn8", "all")]["tasks"] == "2"
    assert got[("be_eval_top5", "catboost_native", "all")]["tasks"] == "0"
    assert got[("be_eval_top5", "tabpfn8", "all")]["verdict"] in ("ahead", "behind", "level")
    assert got[("be_eval_pick1", "tabpfn8", "all")]["verdict"] == "-"
    assert got[("be_eval_top5", "tabpfn8", "tasks not used in development")]["tasks"] == "0"   # both are dev tasks
    assert {c["scope"] for c in comps} == {"all", "classification", "regression", "tasks not used in development"}
    missing = list(csv.DictReader((out / "missing.csv").open()))
    assert {m["arm"] for m in missing} == {"catboost_native"} and len(missing) == 6
    choices = list(csv.DictReader((out / "choices.csv").open()))
    top = [c for c in choices if c["arm"] == "be_eval_top5"]
    assert len(top) == 6 and all(c["n_members"] == "5" for c in top)
    assert all(c["ranked_on"] == f"{c['seed']}:A+{c['seed']}:B" for c in top)
    md = (out / "summary.md").read_text()
    assert "nothing here is a claim of a win" in md
    assert "single model or ensemble" in md and "tasks not used in development" in md

    # a split mismatch stops the summary
    def wrong(study, stem, seed, root=None):
        return dict(_fake_reader()(study, stem, seed), split="0" * 64)
    monkeypatch.setattr(s2, "READERS", dict(readers, tabpfn8=wrong))
    with pytest.raises(ValueError, match="differs from be_eval"), contextlib.redirect_stderr(io.StringIO()):
        s2.summarize(study, tmp_path / "bad", tasks=[REG, CLS], baselines=["tabpfn8"])


def test_native_trial_reader_and_its_split_check(fake, monkeypatch, tmp_path):
    """A recorded evaluation trial (t1_grid_search layout) is read through records.trial_unit; its split digest is
    checked against be_eval's."""
    stem, seed = CLS, 50
    data = tsg.load_data(stem, seed)
    n = len(data.y_test)
    key = records.key(s2.NATIVE_STUDY, stem, "catboost_native", "evaluation", "c0ffee", f"s{seed}")
    trial = dict(status="completed", stage="evaluation", test_stream_evaluated=True, candidate_id="c0ffee",
                 seed=seed, test_metrics=dict(accuracy=1.0 - 2 / n),
                 dataset=dict(split_indices_sha256=tsg.split_sha(data), n_test=n))
    with tracking.open_run(key, config=dict(kind="fake_trial")) as run:
        run.log_record("trial", records.jsonable(trial))
    got = s2.READERS["catboost_native"]("any", stem, seed)
    assert got == dict(err=2 / n, wrong=2, n=n, split=tsg.split_sha(data), split_kind="grid")
    ours = dict(grid=tsg.split_sha(data), trvt=s2.split_sha_trvt(data.meta["split_indices"]), n=n)
    s2.check_split("catboost_native", stem, seed, got, ours)
    with pytest.raises(ValueError):
        s2.check_split("catboost_native", stem, seed, dict(got, split="1" * 64), ours)
    assert s2.READERS["catboost_native"]("any", stem, 51) is None      # no unit for that seed: absent
    assert s2.READERS["tabm_native"]("any", stem, seed) is None        # no study tree: absent
