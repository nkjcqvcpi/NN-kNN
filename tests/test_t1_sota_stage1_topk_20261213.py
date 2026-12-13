"""Top-k ensembles of the Stage 1 screen (DECLARATION section 11; tools/t1_sota_stage1.topk_scores and the summary
rows) on synthetic scores and small fake runs; no dataset or recorded run is read (exploratory, our choice, not a PI
decision)."""
from __future__ import annotations

import contextlib
import csv
import io
import math

import numpy as np

from test_t1_sota_stage1_20261213 import CLS, REG, _quiet, _small, fake  # noqa: F401

from model.t1 import sota_gap as sg
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1

S0, S1 = sg.DEV_SEEDS


def _synthetic(task, n=40, opts=("c0", "c1", "c2", "c3"), seed=0):
    """Random predictions per seed and option, their recorded-style scores on all / A / B."""
    rng = np.random.default_rng(seed)
    preds, sc = {}, {}
    for s in sg.DEV_SEEDS:
        y = (np.arange(n) % 3) if task == "classification" else rng.normal(size=n)
        p = {}
        for o in opts:
            if task == "classification":
                raw = rng.random((n, 3)) + 1.5 * np.eye(3)[y] * rng.random()
                p[o] = raw / raw.sum(1, keepdims=True)
            else:
                p[o] = y + rng.normal(scale=rng.uniform(0.2, 2.0), size=n)
        a, b = sg.val_halves(y, task, s)
        sc[s] = {o: {"all": sg.score_rows(p[o], y, task), "A": sg.score_rows(p[o], y, task, a),
                     "B": sg.score_rows(p[o], y, task, b)} for o in opts}
        preds[s] = (y, p)
    return list(opts), sc, preds


def test_top1_is_the_cross_seed_pick_and_topk_averages_the_other_seeds_ranking():
    for task in ("classification", "regression"):
        opts, sc, preds = _synthetic(task)
        one = s1.topk_scores(sc, preds, task, opts, 1)
        pick = sg.cross_seed(sc, opts, "B", "B")
        for s in sg.DEV_SEEDS:
            assert one[s]["option"] == f"top1:{pick[s]['option']}" and one[s]["selected_on"] == s1.other_seed(s)
            assert math.isclose(one[s]["err"], pick[s]["err"]) and math.isclose(one[s]["loss"], pick[s]["loss"])
        three = s1.topk_scores(sc, preds, task, opts, 3)
        for s in sg.DEV_SEEDS:
            o = s1.other_seed(s)
            ranked = sorted(range(len(opts)), key=lambda i: sg.selection_key(sc[o][opts[i]]["B"], i))[:3]
            members = [opts[i] for i in ranked]
            assert three[s]["option"] == "top3:" + "+".join(members) and three[s]["members"] == 3
            y, p = preds[s]
            _, b = sg.val_halves(y, task, s)
            want = sg.score_rows(np.mean([p[c] for c in members], axis=0), y, task, b)
            assert math.isclose(three[s]["err"], want["err"]) and three[s]["n"] == len(b)
        assert all(v["members"] == 4 for v in s1.topk_scores(sc, preds, task, opts, 8).values())


def test_diverged_configurations_are_never_ranked_and_a_kept_one_makes_the_cell_inf():
    opts, sc, preds = _synthetic("regression")
    bad = min(opts, key=lambda c: sc[S1][c]["B"]["err"])   # the best on seed 21: chosen for scoring seed 20
    sc[S1][bad] = {k: dict(v, err=math.inf, loss=math.inf) for k, v in sc[S1][bad].items()}
    assert bad not in s1.topk_scores(sc, preds, "regression", opts, 3)[S0]["option"]
    opts, sc, preds = _synthetic("regression")
    top = min(opts, key=lambda c: sg.selection_key(sc[S1][c]["B"], opts.index(c)))
    preds[S0][1][top] = None   # diverged on the scoring seed only
    got = s1.topk_scores(sc, preds, "regression", opts, 2)[S0]
    # charged like the pick-1 choice: no member is dropped or replaced on the scoring seed's information
    assert got["members"] == 2 and top in got["option"] and got["err"] == math.inf and got["loss"] == math.inf
    assert math.isfinite(s1.topk_scores(sc, preds, "regression", opts, 2)[S1]["err"])   # other scoring seed unaffected
    opts2, sc2, preds2 = _synthetic("regression")
    outside = max(opts2, key=lambda c: sg.selection_key(sc2[S1][c]["B"], opts2.index(c)))
    preds2[S0][1][outside] = None   # diverged on the scoring seed, but not among the kept ones
    assert math.isfinite(s1.topk_scores(sc2, preds2, "regression", opts2, 2)[S0]["err"])


class _Unit:
    def __init__(self, arrays):
        self.arrays = arrays

    def array(self, name):
        return self.arrays[name]


def test_screen_predictions_reads_arrays_and_marks_missing_or_nonfinite_predictions(monkeypatch):
    from model.common import tracking
    y = np.arange(6, dtype=np.float64)
    units = {}
    for s in sg.DEV_SEEDS:
        units[("ok", s)] = _Unit({"validation_target": y, "validation_prediction": y + 1.0})
        units[("nopred", s)] = _Unit({"validation_target": y})   # diverged before a model existed
        units[("nan", s)] = _Unit({"validation_target": y, "validation_prediction": np.r_[y[:-1], np.nan]})

    def load_unit(key, config=None, root=None, arrays=False):
        assert arrays
        cid, s = key
        if (cid, s) not in units:
            raise FileNotFoundError(key)
        return units[(cid, s)]

    monkeypatch.setattr(tracking, "load_unit", load_unit)
    monkeypatch.setattr(s1, "screen_key", lambda study, arm, stem, cid, s: (cid, s))
    got = s1.screen_predictions("st", "wide", "t", ["ok", "nopred", "nan"])
    for s in sg.DEV_SEEDS:
        yy, p = got[s]
        assert np.array_equal(yy, y) and np.array_equal(p["ok"], y + 1.0)
        assert p["nopred"] is None and p["nan"] is None
    assert s1.screen_predictions("st", "wide", "t", ["ok", "missing"]) is None


def test_topk_rows_in_the_summary(fake, monkeypatch, tmp_path):
    _small(monkeypatch, n=3)
    study = "s1_topk"
    tasks = [CLS, REG]
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("wide2", "be", "mnca_s1"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
        out = tmp_path / "res"
        s1.summarize(study, out, tasks=tasks)
    comps = {(c["A"], c["B"]): c for c in csv.DictReader(open(out / "comparisons.csv"))}
    for arm in ("wide2", "be", "mnca_s1"):
        for k in s1.TOPK:
            c = comps[(f"{arm}_top{k}", arm)]
            assert int(c["tasks"]) == 2
            if k == 5:
                assert c["threshold"] == "0.98" and c["verdict"] in ("keep k=5", "drop")
            else:
                assert c["verdict"] == "-" and c["rule"] == "reference"
    assert int(comps[("wide_top5", "wide")]["tasks"]) == 0   # wide not run here
    for arm in ("wide2", "be"):
        for k in s1.TOPK:
            assert int(comps[(f"{arm}_top{k}", f"mnca_s1_top{k}")]["tasks"]) == 2
            assert int(comps[(f"{arm}_top{k}", "mnca_s1")]["tasks"]) == 2
            assert comps[(f"{arm}_top{k}", "tabpfn8_B")]["verdict"] == "-"
    choices = list(csv.DictReader(open(out / "choices.csv")))
    for r in (r for r in choices if r["arm"].endswith("_top3")):
        # 3 configurations here: top-3 (and top-5, top-8) average all of them, on both scoring seeds alike
        assert r["option"].startswith("top3:") and len(r["option"][5:].split("+")) <= 3
        assert r["n_options"] == "3" and r["selected_on"] != r["scoring_seed"]
    errs = {(r["arm"], r["task"], r["scoring_seed"]): float(r["err"]) for r in choices}
    for arm in ("wide2", "be", "mnca_s1"):
        for t in tasks:
            for s in sg.DEV_SEEDS:
                assert errs[(f"{arm}_top3", t, str(s))] == errs[(f"{arm}_top8", t, str(s))]
    spread = list(csv.DictReader(open(out / "screen_spread.csv")))
    assert {r["arm"] for r in spread} == {"wide2", "be", "mnca_s1"}   # no top-k row there
    assert "_top3 / _top5 / _top8" in (out / "summary.md").read_text()
