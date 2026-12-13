"""Stage 1 round 3 of the SOTA-gap plan (DECLARATION section 13: be_pfn, TabPFN v2 on the be core's retrieved cases,
and the summary-only be_pfn_mix) on small synthetic data. TabPFN is replaced by a small in-context stub, as in the
S0-6 resume test; no dataset or recorded run is read (exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import math

import numpy as np
import pytest
import torch

from test_t1_sota_stage1_20261213 import CLS, REG, _gd, _quiet, _small, _split, fake  # noqa: F401

from model.common import tracking
from model.t1 import nnknn_wide2 as w2
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1

S0, S1 = sg.DEV_SEEDS
MNCA = dict(dim=16, d_block=24, n_blocks=1, dropout=0.0, temperature=1.0, sample_rate=1.0, lr=3e-3,
            weight_decay=2e-4, n_frequencies=6, frequency_scale=0.05, d_embedding=4)
BE = dict(w2.parity_params(MNCA), dropout=0.1, sample_rate=0.5, members=4)
# every Stage 1 configuration file committed before round 3 (a512219): recorded units depend on them
FROZEN_SHA256 = {
    "plan.json": "b693d5ee353f53116f80b4696b193f843926f486ed10d8552ca7be4733be7ce6",
    "ac.json": "12755d2cf39f3f5aca832b2004a6b5218c44108791267cb165747dfd29a05517",
    "ac_hyg.json": "9c0024ddae9a15c44b53950c5774633df1300a925ac0449bbee3031ea79283a7",
    "acd.json": "d3b08b506a5f5918973af07926e27653ea080e1e5a8749f6ad54a00f14bb7161",
    "wide.json": "eecb764129e1898d2dea7ff8f8fc76e54a498cf10ee03661178d96415c99cc4d",
    "wide_fact.json": "657afeb5905c1179cddead67d0186fc562e6734efa1a0f3a7018b1f69584e156",
    "plan_r2.json": "73e21a369f737fb19879d3af73e7fb5b5b624c40d1cc0ac09bb53b7fc02111e9",
    "wide2.json": "a5a665858d9a1cb0a5405f3da34b3470e553d1392943049cee7e540ef94a71c4",
    "wide2_par.json": "c6fb75bde339b8a34b940cf4d2a62d3e8318bdc838cb3a05e8349eedf1f60d40",
    "be.json": "475e418349a392b9716c3e875f4c8a0fc7dbcfa25912685dda7b334efb995157",
    "mnca_s1.json": "81d03d3ef4d86a28cab4e2c8d52d0a40b226ea7ba70102562034800256657e80",
}


class Stub:
    """An in-context stand-in for TabPFN v2: the context mean (regression) or the context class frequencies, nudged
    by the context size so that different k give different predictions. Records every context it was fitted on."""
    fitted: list = []

    def fit(self, X, y):
        Stub.fitted.append((np.asarray(X).copy(), np.asarray(y).copy()))
        self.y = np.asarray(y)
        self.classes_ = np.unique(self.y.astype(np.int64))

    def predict(self, X):
        return np.full(len(X), float(np.mean(self.y)) + 0.01 * len(self.y))

    def predict_proba(self, X):
        f = np.array([(self.y.astype(np.int64) == c).mean() for c in self.classes_]) + 1e-3 * len(self.y)
        return np.tile(f / f.sum(), (len(X), 1))


@pytest.fixture
def stub(monkeypatch):
    Stub.fitted = []
    monkeypatch.setattr(sg, "tabpfn_estimator", lambda *a, **k: (Stub(), dict(device="cpu", n_estimators=1)))
    monkeypatch.setattr(tsg, "PFNRET_CAP", 5)          # half B has about 9 rows here: the cap binds
    monkeypatch.setattr(tsg, "PFNRET_KS", (4, 8, 16))
    return Stub


def _run(study, tasks, arms=("be", "mnca_s1")):
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in arms:
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
        for stem in tasks:
            for s in sg.DEV_SEEDS:
                tsg.run_s0_7(study, stem, s, "cpu")


# --------------------------------------------------------------------------- retrieval


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_be_topk_is_the_ensemble_mean_attention_over_the_case_base(monkeypatch, task):
    full = _split(monkeypatch, task)
    model, _ = w2.fit(dict(BE), _gd(full), 3, 2, 10, family=w2.BE, device="cpu")
    monkeypatch.setattr(w2, "EVAL_ELEMENTS", 3 * model.members * model.case_count())   # 3 rows per chunk
    X = full.X_val
    w, idx = s1.be_topk(model, X, 7)
    with torch.no_grad():
        r = model.retrieve(X)
    mean = r["member_weights"].mean(0)
    assert torch.allclose(r["weights"], mean, atol=1e-7)
    got = np.take_along_axis(mean.double().numpy(), idx, 1)
    # chunked and unchunked float32 retrievals agree to rounding only (batch-shape dependent kernels)
    assert np.allclose(got, w, rtol=1e-3, atol=1e-5)                        # the weights belong to the indices
    kth = mean.topk(7, dim=1).values[:, -1].double().numpy()
    assert np.all(got >= kth[:, None] - 1e-5)                               # and they are the top 7 of the mean
    assert np.all(np.diff(w, axis=1) <= 1e-12)
    assert set(np.unique(idx)) <= set(range(model.case_count()))
    # a k above the case count returns every case once, never a row outside the case base
    _, every = s1.be_topk(model, X, model.case_count() + 50)
    assert every.shape == (len(X), model.case_count())
    assert all(sorted(row) == list(range(model.case_count())) for row in every.tolist())


def test_be_topk_ranks_the_member_mean_not_one_member():
    """A model whose two members disagree: the ranking follows the mean of their attention."""
    class Two:
        training = False
        members = 2

        def eval(self):
            pass

        def train(self, mode=True):
            pass

        def case_count(self):
            return 4

        def eval_rows(self):
            return 1

        def retrieve(self, X):
            wk = torch.tensor([[[0.70, 0.00, 0.20, 0.10]], [[0.00, 0.60, 0.30, 0.10]]]).expand(2, len(X), 4)
            return dict(weights=wk.mean(0), member_weights=wk)
    w, idx = s1.be_topk(Two(), torch.zeros(3, 2), 2)
    # mean [0.35, 0.30, 0.25, 0.10]: cases 0 and 1; member 0 alone would give 0 and 2, member 1 alone 1 and 2
    assert idx.tolist() == [[0, 1]] * 3 and np.allclose(w, [[0.35, 0.30]] * 3)


def test_pfn_rows_are_half_b_capped_and_seeded(fake, monkeypatch):
    monkeypatch.setattr(tsg, "PFNRET_CAP", 5)
    for s in sg.DEV_SEEDS:
        data = fake.load(REG, s)
        _, b = tsg.halves(data, s)
        rows = s1.pfn_rows(data, s)
        assert len(rows) == 5 < len(b) and set(rows) <= set(b) and list(rows) == sorted(rows)
        assert np.array_equal(rows, s1.pfn_rows(data, s))
    monkeypatch.setattr(tsg, "PFNRET_CAP", 500)
    data = fake.load(REG, S0)
    assert np.array_equal(s1.pfn_rows(data, S0), tsg.halves(data, S0)[1])   # no cap below 500 rows


# --------------------------------------------------------------------------- the arm


def test_missing_be_units_stop_the_run_at_start(fake, monkeypatch, stub):
    _small(monkeypatch, n=2)
    with pytest.raises(SystemExit, match="be screen units missing"):
        tsg.main(["run", "--arm", "be_pfn", "--study", "s1_r3", "--tasks", REG, "--device", "cpu"])
    assert not stub.fitted
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):   # be done on one task only: still stops at start
        assert tsg.main(["run", "--arm", "be", "--study", "s1_r3", "--tasks", REG, "--device", "cpu"]) == 0
    with pytest.raises(SystemExit, match=f"be_pfn {CLS}: .*be screen units missing"):
        tsg.main(["run", "--arm", "be_pfn", "--study", "s1_r3", "--tasks", REG, CLS, "--device", "cpu"])
    assert not stub.fitted
    with pytest.raises(SystemExit, match="be screen unit"):
        s1.run_pfn_unit("s1_r3", CLS, s1.declared("be")[0][0], S0, "cpu")
    with pytest.raises(SystemExit, match="development seeds"):
        tsg.main(["run", "--arm", "be_pfn", "--study", "s1_r3", "--tasks", REG, "--seeds", "50"])


def test_be_pfn_end_to_end_rows_k_choice_mix_and_summary(fake, monkeypatch, tmp_path, stub):
    _small(monkeypatch, n=3)
    study = "s1_r3"
    tasks = [CLS, REG]
    _run(study, tasks)
    from model.t1 import native_baselines as nb
    # REG unit by unit: every TabPFN context is k rows of that split's training rows (raw columns), never a
    # validation or test row
    for s, cids in s1.pfn_needed(s1.be_picks(study, REG)).items():
        data = fake.load(REG, s)
        Xtr, Xva, Xte, _, _ = sg.raw_matrices(nb.raw_view(data, s))
        train = {tuple(r) for r in Xtr.tolist()}
        other = {tuple(r) for r in np.concatenate([Xva, Xte]).tolist()} - train
        for cid in cids:
            stub.fitted.clear()
            with _quiet():
                s1.run_pfn_unit(study, REG, cid, s, "cpu")
            assert len(stub.fitted) == 5 * len(tsg.PFNRET_KS)   # one fit per query and k (no constant context here)
            assert sorted(len(X) for X, _ in stub.fitted) == sorted([4, 8, 16] * 5)
            for X, y in stub.fitted:
                rowset = {tuple(r) for r in X.tolist()}
                assert rowset <= train and not rowset & other
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "be_pfn", "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
    for stem in tasks:
        picks = s1.be_picks(study, stem)
        need = s1.pfn_needed(picks)
        for s in sg.DEV_SEEDS:
            assert need[s][0] == picks[s] and set(need[s]) == {picks[S0], picks[S1]}
            data = fake.load(stem, s)
            for cid in need[s]:
                u = tracking.load_unit(s1.pfn_key(study, stem, cid, s), config=None, arrays=False)
                st = tsg.numpy_state(u.load_state("predictions"))
                assert np.array_equal(st["rows"], s1.pfn_rows(data, s)) and len(st["rows"]) == 5
                for k in tsg.PFNRET_KS:
                    assert st[f"k{k}"].shape[0] == 5
                row = records.unordered(u.record("row"))
                assert row["k_used_16"] == 16 and row["candidate_id"] == cid and not row["diverged"]
    # a rerun reads every unit back
    n = len(stub.fitted)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "be_pfn", "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
    assert len(stub.fitted) == n

    out = tmp_path / "res"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        s1.summarize(study, out, tasks=tasks)
    comps = {(c["A"], c["B"]): c for c in csv.DictReader(open(out / "comparisons.csv"))}
    R = s1.ROW_SUFFIX
    for pair in (("be_pfn", "tabpfn8_B" + R), ("be_pfn", "be" + R), ("be_pfn_mix", "tabpfn8_B" + R),
                 ("be_pfn_mix", "be" + R), ("be_pfn_mix", "be_pfn"), ("be_pfn", "mnca_s1" + R),
                 ("be_pfn_mix", "mnca_s1" + R)):
        assert int(comps[pair]["tasks"]) == 2, pair
    assert int(comps[("be_pfn", "mnca_q" + R)]["tasks"]) == 0   # S0-2 not run here
    assert comps[("be_pfn", "tabpfn8_B" + R)]["verdict"] in ("keep route", "drop route", "undecided")
    assert comps[("be_pfn", "tabpfn8_B" + R)]["threshold"] == "0.98-1.02"
    assert comps[("be_pfn_mix", "be_pfn")]["verdict"] in ("keep mix", "be_pfn")
    assert comps[("be_pfn", "be" + R)]["verdict"] == "-"
    md = (out / "summary.md").read_text()
    assert "not about NN-kNN alone" in md and "the cap binds on 4 of 4" in md
    assert len(list(csv.DictReader(open(out / "be_pfn_rows.csv")))) == 4

    # the cells themselves: identical rows, the mix is the mean, the references are the recorded predictions on R
    for stem in tasks:
        task = sg.task_type_of(stem)
        cells, choices, missing, info = s1.pfn_cells(study, stem)
        assert not missing and info["rows"] == {S0: 5, S1: 5}
        assert set(cells) == {"be_pfn", "be_pfn_mix", "be" + R, "tabpfn8_B" + R, "mnca_s1" + R}
        for s in sg.DEV_SEEDS:
            assert {c[s]["n"] for c in cells.values()} == {5}
        picks = s1.be_picks(study, stem)
        for ch in choices:
            s = ch["scoring_seed"]
            cid, k = ch["option"].split("|k")
            assert cid == picks[s] and ch["selected_on"] == s1.other_seed(s)
            v = s1.pfn_unit_view(study, stem, cid, s)
            y_full, p_be = s1.unit_prediction(study, "be", stem, cid, s)
            rows = v["rows"]
            pf = v["preds"][int(k)]
            want = sg.score_rows(0.5 * (np.asarray(p_be)[rows] + pf), y_full[rows], task)
            assert math.isclose(cells["be_pfn_mix"][s]["err"], want["err"])
            assert math.isclose(cells["be_pfn_mix"][s]["loss"], want["loss"])
            assert math.isclose(cells["be" + R][s]["err"], sg.score_rows(p_be, y_full, task, rows)["err"])
            assert math.isclose(cells["be_pfn"][s]["err"], sg.score_rows(pf, y_full[rows], task)["err"])
            pu = tracking.load_unit(tsg.ukey(study, "s0_7", stem, "pfn8", s), config=None, arrays=False)
            full = tsg.numpy_state(pu.load_state("predictions"))["val"]
            assert math.isclose(cells["tabpfn8_B" + R][s]["err"], sg.score_rows(full, y_full, task, rows)["err"])
            # the k of scoring seed s is the best on the OTHER seed's rows with the same be configuration
            vo = s1.pfn_unit_view(study, stem, cid, s1.other_seed(s))
            assert int(k) == s1.choose_k(vo["scores"])


def test_k_choice_never_reads_the_scoring_seed(fake, monkeypatch, stub):
    _small(monkeypatch, n=3)
    study = "s1_r3k"
    _run(study, [REG], arms=("be",))
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["run", "--arm", "be_pfn", "--study", study, "--tasks", REG, "--device", "cpu"]) == 0
    _, base, _, _ = s1.pfn_cells(study, REG, with_mnca=False)
    picks = s1.be_picks(study, REG)
    real = s1.pfn_unit_view
    ks = tsg.PFNRET_KS
    for target in ks:   # make each k the best on the scoring seed S0: the choice for S0 must not move
        def fake_view(st, stem, cid, seed, root=None, target=target):
            v = real(st, stem, cid, seed, root)
            if seed == S0:
                v = dict(v, scores={f"k{k}": dict(v["scores"][f"k{k}"], err=0.0 if k == target else 9.0)
                                    for k in ks})
            return v
        monkeypatch.setattr(s1, "pfn_unit_view", fake_view)
        _, ch, _, _ = s1.pfn_cells(study, REG, with_mnca=False)
        got = {c["scoring_seed"]: c["option"] for c in ch}
        assert got[S0] == next(c["option"] for c in base if c["scoring_seed"] == S0)
        # ... while seed S1 (scored there, chosen on S0) follows the change
        assert got[S1] == f"{picks[S1]}|k{target}"
    monkeypatch.setattr(s1, "pfn_unit_view", real)


def test_a_diverged_be_pick_gives_an_inf_cell(fake, monkeypatch, stub):
    _small(monkeypatch, n=2)
    study = "s1_r3d"
    _run(study, [REG], arms=("be",))
    picks = s1.be_picks(study, REG)
    be_u = tracking.load_unit(s1.screen_key(study, "be", REG, picks[S0], S0), config=None, arrays=False)
    real_record = type(be_u).record

    def record(self, name):
        r = real_record(self, name)
        if name == "row" and self.config.get("candidate_id") == picks[S0] and self.config.get("seed") == S0:
            r = dict(records.unordered(r), diverged="non-finite validation prediction")
        return r
    monkeypatch.setattr(type(be_u), "record", record)
    with _quiet():
        u = s1.run_pfn_unit(study, REG, picks[S0], S0, "cpu")
    sc = records.unordered(u.record("scores"))
    assert all(math.isinf(sc[f"k{k}"]["err"]) for k in tsg.PFNRET_KS)


# --------------------------------------------------------------------------- jobs, timing, files


def test_job_lines_timing_and_frozen_configuration_files(fake, monkeypatch, tmp_path, stub):
    lines = s1.job_lines("be_pfn")
    assert len(lines) == 1
    argv = lines[0]["argv"]
    assert argv[-2:] == ["--device", "cuda"] and argv[argv.index("--arm") + 1] == "be_pfn"
    assert argv[argv.index("--tasks") + 1:argv.index("--seeds")] == list(sg.FOCUS_GUARD)
    assert argv[argv.index("--seeds") + 1:-2] == ["20", "21"]
    t = s1.job_lines("be_pfn", timing=True)
    assert len(t) == 1 and t[0]["argv"][2] == "timing" and t[0]["argv"][-1] == "cuda"
    _small(monkeypatch, n=2)
    monkeypatch.setattr(s1, "TIMING_TASK", REG)
    _run("s1_r3t", [REG], arms=("be",))
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["timing", "--arm", "be_pfn", "--study", "s1_r3t", "--device", "cpu"]) == 0
    u = tracking.load_unit(s1.pfn_timing_key("s1_r3t", s1.be_picks("s1_r3t", REG)[S0], "cpu"), config=None,
                           arrays=False)
    row = records.unordered(u.record("row"))
    assert row["n_rows"] == min(s1.PFN_TIMING_ROWS, 5) and row["seconds_per_query"] > 0


def test_frozen_configuration_files_and_the_be_pfn_file():
    """The configuration files of rounds 1 and 2 are byte-identical to the committed ones (recorded units depend on
    them), generation still reproduces them, and stage1/be_pfn.json is the generated round-3 document."""
    files = s1.config_files()
    for name, sha in FROZEN_SHA256.items():
        path = tsg.PACK / s1.STAGE1_DIR / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
        assert files[path] == path.read_text(), name
    pfn = tsg.PACK / s1.STAGE1_DIR / "be_pfn.json"
    assert files[pfn] == pfn.read_text()
    assert set(files) == {tsg.PACK / s1.STAGE1_DIR / n for n in FROZEN_SHA256} | {pfn}
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0
    assert "be_pfn" not in s1.ROUND1_ARMS + s1.ROUND2_ARMS + s1.SCREEN_ARMS + s1.RF_ARMS
