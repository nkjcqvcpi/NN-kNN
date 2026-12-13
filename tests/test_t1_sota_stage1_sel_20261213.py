"""Selection rules of the Stage 1 screen that never read the scoring rows (DECLARATION section 12;
tools/t1_sota_stage1.selection_scores and the summary rows) on synthetic scores and small fake runs; no dataset or
recorded run is read (exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import copy
import csv
import io
import math

import numpy as np

from test_t1_sota_stage1_20261213 import CLS, REG, _quiet, _small, fake  # noqa: F401
from test_t1_sota_stage1_topk_20261213 import _synthetic

from model.t1 import sota_gap as sg
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1

S0, S1 = sg.DEV_SEEDS
OPTS = tuple(f"c{i}" for i in range(8))


def _members(v):
    return v["option"].split(":", 1)[1].split("+")


def test_selA_and_selAB_rank_as_declared():
    for task in ("classification", "regression"):
        opts, sc, preds = _synthetic(task, opts=OPTS, seed=3)
        for s in sg.DEV_SEEDS:
            o = s1.other_seed(s)
            by_a = sorted(range(len(opts)), key=lambda i: sg.selection_key(sc[s][opts[i]]["A"], i))
            by_b = sorted(range(len(opts)), key=lambda i: sg.selection_key(sc[o][opts[i]]["B"], i))
            assert s1.ranked_selection(sc, s, opts, "selA") == by_a
            mean = {i: (by_a.index(i) + by_b.index(i)) / 2 for i in range(len(opts))}
            want = sorted(range(len(opts)), key=lambda i: (mean[i], sc[o][opts[i]]["B"]["err"], i))
            assert s1.ranked_selection(sc, s, opts, "selAB") == want
            y, p = preds[s]
            _, b = sg.val_halves(y, task, s)
            got = s1.selection_scores(sc, preds, task, opts, "selA")[s]
            assert _members(got) == [opts[by_a[0]]] and math.isclose(got["err"], sc[s][opts[by_a[0]]]["B"]["err"])
            top5 = s1.selection_scores(sc, preds, task, opts, "selAB_top5")[s]
            m = [opts[i] for i in want[:5]]
            assert _members(top5) == m and top5["members"] == 5
            ref = sg.score_rows(np.mean([p[c] for c in m], axis=0), y, task, b)
            assert math.isclose(top5["err"], ref["err"]) and math.isclose(top5["loss"], ref["loss"])


def test_greedy_starts_at_the_best_on_half_A_never_worsens_and_caps_the_picks():
    for task in ("classification", "regression"):
        opts, sc, preds = _synthetic(task, opts=OPTS, seed=5)
        for s in sg.DEV_SEEDS:
            y, p = preds[s]
            a, b = sg.val_halves(y, task, s)
            m = s1.greedy_members(sc[s], p, y, task, a, opts)
            start = min(range(len(opts)), key=lambda i: sg.selection_key(sc[s][opts[i]]["A"], i))
            assert m[0] == opts[start] and 1 <= len(m) <= s1.GREEDY_PICKS
            errs = [sg.score_rows(np.mean([p[c] for c in m[:j]], axis=0), y, task, a)["err"]
                    for j in range(1, len(m) + 1)]
            assert all(e2 < e1 for e1, e2 in zip(errs, errs[1:]))   # every pick strictly lowers half-A error
            got = s1.selection_scores(sc, preds, task, opts, "greedy")[s]
            ref = sg.score_rows(np.mean([p[c] for c in m], axis=0), y, task, b)
            assert _members(got) == m and math.isclose(got["err"], ref["err"])


def _perturb_scoring_rows(sc, preds, task, s, rng):
    """Seed s's half B replaced by noise: the recorded half-B scores and the stored predictions on those rows."""
    sc, preds = copy.deepcopy(sc), copy.deepcopy(preds)
    y, p = preds[s]
    _, b = sg.val_halves(y, task, s)
    for c in p:
        q = p[c].copy()
        q[b] = rng.random(q[b].shape) if task == "classification" else rng.normal(scale=5.0, size=q[b].shape)
        p[c] = q
        sc[s][c]["B"] = dict(sc[s][c]["B"], err=float(rng.random()), loss=float(rng.random()))
    return sc, preds


def test_no_rule_reads_the_scoring_rows():
    rng = np.random.default_rng(0)
    for task in ("classification", "regression"):
        opts, sc, preds = _synthetic(task, opts=OPTS, seed=7)
        for rule in s1.SEL_RULES:
            base = s1.selection_scores(sc, preds, task, opts, rule)
            for s in sg.DEV_SEEDS:
                for _ in range(5):
                    sc2, preds2 = _perturb_scoring_rows(sc, preds, task, s, rng)
                    got = s1.selection_scores(sc2, preds2, task, opts, rule)
                    assert got[s]["option"] == base[s]["option"], (rule, s)
    # the cross-seed top-k rule of section 11 passes the same check; the leaky oracle (own half B) does not
    opts, sc, preds = _synthetic("regression", opts=OPTS, seed=7)
    sc2, preds2 = _perturb_scoring_rows(sc, preds, "regression", S0, np.random.default_rng(1))
    assert s1.topk_scores(sc, preds, "regression", opts, 5)[S0]["option"] == \
        s1.topk_scores(sc2, preds2, "regression", opts, 5)[S0]["option"]
    _, oracle = s1.screen_spread("x", "t", sc, list(opts))
    _, oracle2 = s1.screen_spread("x", "t", sc2, list(opts))
    assert any(oracle[x] != oracle2[x] for x in sg.DEV_SEEDS)


def test_divergence_follows_the_section_11_rule():
    opts, sc, preds = _synthetic("regression", opts=OPTS, seed=9)
    bad = min(opts, key=lambda c: sg.selection_key(sc[S0][c]["A"], opts.index(c)))
    sc[S0][bad] = {k: dict(v, err=math.inf, loss=math.inf) for k, v in sc[S0][bad].items()}
    preds[S0][1][bad] = None   # diverged on seed 20: never ranked on its own half A, not in the greedy pool
    for rule in ("selA", "selAB", "greedy"):
        got = s1.selection_scores(sc, preds, "regression", opts, rule)[S0]
        assert bad not in _members(got) and math.isfinite(got["err"])
    opts, sc, preds = _synthetic("regression", opts=OPTS, seed=9)
    top = opts[s1.ranked_selection(sc, S0, opts, "selA")[0]]
    preds[S0][1][top] = None   # finite half-A score, no finite stored prediction: charged inf, not replaced
    for rule in ("selA", "greedy"):
        got = s1.selection_scores(sc, preds, "regression", opts, rule)[S0]
        assert got["err"] == math.inf and got["loss"] == math.inf
    assert math.isfinite(s1.selection_scores(sc, preds, "regression", opts, "selA")[S1]["err"])


def test_selection_rule_verdict():
    tasks = ["t1", "t2"]

    def cells(gmrs, guard):
        out = {}
        for t in tasks:
            for arm in ("wide2", "mnca_s1"):
                out[(arm, t)] = {s: {"test_error": 1.0} for s in sg.DEV_SEEDS}
            for r in s1.SEL_RULE_CANDIDATES:
                out[(f"wide2_{r}", t)] = {s: {"test_error": gmrs[r]} for s in sg.DEV_SEEDS}
                out[(f"mnca_s1_{r}", t)] = {s: {"test_error": guard[r]} for s in sg.DEV_SEEDS}
        return out
    ones = dict.fromkeys(s1.SEL_RULE_CANDIDATES, 1.0)
    assert s1.selection_rule_verdict(cells(ones, ones), tasks)[0] == "top5"
    g = dict(ones, selA=0.9, greedy=0.95)
    assert s1.selection_rule_verdict(cells(g, ones), tasks)[0] == "selA"
    # literal reading: the lowest-GMR candidate (selA) fails the guard, so top5 stays; greedy is never tried
    assert s1.selection_rule_verdict(cells(g, dict(ones, selA=1.05)), tasks)[0] == "top5"
    assert s1.selection_rule_verdict(cells(dict(ones, greedy=0.95), dict(ones, selA=1.05)), tasks)[0] == "greedy"
    assert s1.selection_rule_verdict(cells(dict(ones, selA=0.98), ones), tasks)[0] == "top5"   # above 0.97
    assert s1.selection_rule_verdict(cells(dict(ones, top5=0.8, selA=0.9), ones), tasks)[0] == "top5"
    assert s1.selection_rule_verdict(cells(dict.fromkeys(s1.SEL_RULE_CANDIDATES, 1.1), ones), tasks)[0] == "top5"
    c = cells(g, ones)
    del c[("mnca_s1_selA", "t1")], c[("mnca_s1_selA", "t2")]
    assert s1.selection_rule_verdict(c, tasks)[0] == "incomplete"
    c = cells(g, ones)
    del c[("wide2_selAB", "t1")], c[("wide2_selAB", "t2")]
    assert s1.selection_rule_verdict(c, tasks)[0] == "incomplete"
    # an inf cell drops out of the GMR (as in compare); the note says how many tasks were finite
    c = cells(g, ones)
    c[("wide2_selA", "t2")] = {s: {"test_error": math.inf} for s in sg.DEV_SEEDS}
    v, note = s1.selection_rule_verdict(c, tasks)
    assert v == "selA" and "1/2 finite" in note


def test_selection_rows_in_the_summary(fake, monkeypatch, tmp_path):
    _small(monkeypatch, n=3)
    study = "s1_sel"
    tasks = [CLS, REG]
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("wide2", "be", "mnca_s1"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
        out = tmp_path / "res"
        s1.summarize(study, out, tasks=tasks)
    comps = {(c["A"], c["B"]): c for c in csv.DictReader(open(out / "comparisons.csv"))}
    for arm in ("wide2", "be", "mnca_s1"):
        for rule in s1.SEL_RULES:
            for ref in (arm, f"{arm}_top5"):
                c = comps[(f"{arm}_{rule}", ref)]
                assert int(c["tasks"]) == 2 and c["verdict"] == "-" and c["rule"] == "reference"
    for arm in ("wide2", "be"):
        for rule in s1.SEL_RULES:
            assert int(comps[(f"{arm}_{rule}", f"mnca_s1_{rule}")]["tasks"]) == 2
            assert "leaky" in comps[(f"{arm}_{rule}", "mnca_q")]["scope"]
            assert (f"{arm}_{rule}", "tabpfn8_B") in comps
    for arm in ("wide", "wide2", "be"):
        assert "leaky" in comps[(f"{arm}_top5", "mnca_q")]["scope"]
    assert int(comps[("wide_selA", "wide")]["tasks"]) == 0   # wide not run here
    rule_row = comps[("wide2_<rule>", "wide2")]
    assert rule_row["verdict"] in s1.SEL_RULE_CANDIDATES + ("incomplete",)
    choices = list(csv.DictReader(open(out / "choices.csv")))
    for r in (r for r in choices if any(r["arm"].endswith("_" + x) for x in s1.SEL_RULES)):
        s = r["scoring_seed"]
        assert r["selected_on"].startswith(f"{s}:A") and f"{s}:B" not in r["selected_on"]
        assert r["n_options"] == "3"
    arms = {r["arm"] for r in choices}
    for arm in ("wide2", "be", "mnca_s1"):
        assert {f"{arm}_{rule}" for rule in s1.SEL_RULES} <= arms, arm
    assert {r["arm"] for r in choices if r["arm"].startswith("wide2_sel")} == {"wide2_selA", "wide2_selAB",
                                                                               "wide2_selAB_top5"}
    # section 11 and earlier rows keep their order ahead of the section 12 rows
    order = [(c["A"], c["B"]) for c in csv.DictReader(open(out / "comparisons.csv"))]
    first12 = min(i for i, (a, _) in enumerate(order) if any(a.endswith("_" + x) for x in s1.SEL_RULES))
    assert all(not a.endswith("_" + x) for a, _ in order[first12:] for x in ("top3", "top8"))
    assert ("wide2_top5", "wide2") in order[:first12]
    assert "_selA / _selAB / _selAB_top5 / _greedy" in (out / "summary.md").read_text()
