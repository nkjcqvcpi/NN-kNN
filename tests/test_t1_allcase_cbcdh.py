"""Case-based CDH on the recorded all-case retrieval (model/t1/allcase_cbcdh.py, tools/t1_allcase_cbcdh.py).
Exploratory, our choice, not a PI decision.

Run (from the worktree root):
../main/.venv/bin/python -m pytest tests/test_t1_allcase_cbcdh.py --basetemp <scratch dir> -p no:cacheprovider
"""
import csv

import numpy as np
import pytest
import torch

from model.common import tracking
from model.nnknn_model import GlocalFeatureWeight, NN_KNN_Model
from model.t1 import allcase_cbcdh as cb
from model.t1 import allcase_pair_adapter as adapter
from model.t1 import records
from model.t1.case_based_cdh import CaseBasedCDH
from model.t1.data import T1Data


def fake(kind, n=40, d=3, seed=0, n_val=16, n_test=14):
    """A real all-case NN-kNN (softmax over every case, no top-k mask) and its splits."""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n + n_val + n_test, d, generator=g)
    if kind == "classification":
        y = (X[:, 0] > 0).long() + (X[:, 1] > .5).long()
        labels = torch.eye(3)[y[:n]]
    else:
        y = X[:, 0] - .5 * X[:, 1] ** 2 + .1 * torch.randn(len(X), generator=g)
        labels = y[:n, None].clone()
    s = (slice(0, n), slice(n, n + n_val), slice(n + n_val, None))
    data = T1Data("fake", kind, X[s[0]], y[s[0]], X[s[1]], y[s[1]], X[s[2]], y[s[2]],
                  num_classes=3 if kind == "classification" else None)
    data.meta["split_indices"] = dict(train=list(range(n)), validation=list(range(n, n + n_val)),
                                      test=list(range(n + n_val, len(X))))
    model = NN_KNN_Model(X[s[0]], labels, task_type=kind, glocal_weightor=GlocalFeatureWeight(d, 1),
                         glocal_fw_set_num=1, top_k=10, pre_topk_mask=False, bias_manual_set=True,
                         bias_manual_value=0., sampling_cases_flag=False, case_score_mode="neg_distance").cpu().eval()
    return model, data


def setup(kind, seed=0):
    from tools.t1_allcase_pair_rf import split_sha256
    from tools import t1_allcase_cbcdh as driver
    model, data = fake(kind, seed=seed)
    context = adapter.build_context(model, data, 10)
    context["core_hash"] = tracking.state_digest(model.state_dict())
    context["split_indices_sha256"] = split_sha256(data.meta["split_indices"])
    return model, data, context, driver.frozen_first_tier(model, data, context)


def bank_of(model, **kw):
    kw = dict(dict(pair_neighbors=4, random_pair_neighbors=2, seed=7, context_weight=1.,
                   feature_scale=torch.tensor([.5, 2., 1.])), **kw)
    return CaseBasedCDH(model, metric="fixed", tau=.05, **kw)


# ----------------------------------------------------------------------------- identities


def test_grid_is_heuzis_cb3_grid():
    from tools import t1_case_based_cdh_compare as heuzi
    assert (cb.BANKS, cb.FEATURE_SCALES, cb.CONTEXT_WEIGHTS, cb.TEMPERATURES, cb.STRENGTHS) == (
        heuzi.BANKS, heuzi.FEATURE_SCALES, heuzi.CONTEXT_WEIGHTS, heuzi.TEMPERATURES, heuzi.STRENGTHS)
    from tools import t1_case_based_cdh as pilot
    assert cb.PAIR_NEIGHBORS == pilot.SETTINGS["pair_neighbors"]
    rows = [r for i, s in enumerate(cb.bank_grid()) for r in cb.grid_rows(i, s)]
    assert len(cb.bank_grid()) * len(cb.TEMPERATURES) == 36 and len(rows) == 36 * 5 * 2


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_all_anchors_res_is_heuzis_forward(kind):
    """With every training case as anchor, ``res`` reproduces CaseBasedCDH.forward and his lerp."""
    model, data, context, tier = setup(kind)
    bank = bank_of(model)
    for tau in cb.TEMPERATURES:
        bank.adaptation.tau = tau
        his = bank(data.X_val)
        W = model.retrieve(data.X_val, exclude_identical=False)["weights"].numpy()
        part = cb.all_anchor_part(W, his["p0"].numpy())
        got = cb.anchor_deltas(bank, tier["val_features"], tier["case_features"], tier["labels"], part["indices"],
                               (tau,))
        base, full = cb.full_correction(part, got["deltas"][0], tier["labels"].numpy(), kind, "res")
        np.testing.assert_allclose(full, his["final"].numpy(), rtol=1e-5, atol=1e-6)
        for alpha in cb.STRENGTHS:
            np.testing.assert_allclose(cb.mix(base, full, alpha), torch.lerp(his["p0"], his["final"], alpha).numpy(),
                                       rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_alpha_zero_and_mode_reductions(kind):
    model, data, context, tier = setup(kind)
    part = context["val"]
    got = cb.anchor_deltas(bank_of(model), tier["val_features"], tier["case_features"], tier["labels"],
                           part["indices"], cb.TEMPERATURES)
    labels = tier["labels"].numpy()
    for t in range(len(cb.TEMPERATURES)):
        base, full = cb.full_correction(part, got["deltas"][t], labels, kind, "res")
        assert np.array_equal(cb.mix(base, full, 0.), part["p0_all"])  # alpha 0 = retrieval exactly
        np.testing.assert_allclose(cb.mix(base, full, 1.), full, rtol=1e-12, atol=1e-12)  # base + (full - base)
        rbase, rfull = cb.full_correction(part, got["deltas"][t], labels, kind, "ren")
        assert np.array_equal(cb.mix(rbase, rfull, 0.), part["p0"])  # ren alpha 0 = renormalised top-K base
        # ren = sum_topK w~ (y_a + Delta_a); res = p0_all + sum_topK share_a Delta_a
        corrected = labels[part["indices"]] + got["deltas"][t]
        ren = (part["weights"][..., None] * corrected).sum(1)
        share = part["w_raw"] / (part["total"][:, None] if kind == "classification" else 1.)
        res = part["p0_all"] + (share[..., None] * got["deltas"][t]).sum(1)
        if kind == "classification":
            assert np.allclose(full.sum(1), 1) and (full >= 0).all()
            ren, res = ren / ren.sum(1, keepdims=True), res / res.sum(1, keepdims=True)
        np.testing.assert_allclose(rfull, ren, rtol=1e-7, atol=1e-8)
        np.testing.assert_allclose(full, res, rtol=1e-7, atol=1e-8)
    zero = np.zeros_like(got["deltas"][0])
    assert np.array_equal(cb.full_correction(part, zero, labels, kind, "res")[1],
                          part["p0_all"] if kind == "regression" else part["p0_all"] / part["p0_all"].sum(1, keepdims=True))


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_k_anchors_are_a_restriction_and_trace_reconstructs(kind):
    model, data, context, tier = setup(kind)
    bank = bank_of(model)
    part = context["test"]
    every = cb.anchor_deltas(bank, tier["test_features"], tier["case_features"], tier["labels"],
                             np.broadcast_to(np.arange(len(data.X_train)), (len(data.X_test), len(data.X_train))),
                             (.15,))
    got = cb.anchor_deltas(bank, tier["test_features"], tier["case_features"], tier["labels"], part["indices"], (.15,),
                           votes_for=0)
    rows = np.arange(len(part["indices"]))[:, None]
    np.testing.assert_allclose(got["deltas"][0], every["deltas"][0][rows, part["indices"]], rtol=1e-6, atol=1e-7)
    votes = got["votes"][0]
    np.testing.assert_allclose(votes @ bank.adaptation.labels.numpy(), got["deltas"][0, 0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(votes.sum(1), 1, rtol=1e-5)
    trace = cb.first_query_trace(bank, votes, part, got["deltas"][0])
    assert [a["case"] for a in trace] == list(part["indices"][0]) and all(len(a["pairs"]) == 5 for a in trace)
    if kind == "classification":  # only pairs whose source class is the anchor's class vote
        cls = tier["labels"].numpy().argmax(1)
        for a in trace:
            assert all(cls[p["source"]] == cls[a["case"]] for p in a["pairs"])


def test_anchor_without_eligible_pair_keeps_its_solution():
    model, data, context, tier = setup("classification")
    bank = bank_of(model)
    bank.source_classes = torch.where(bank.source_classes == 2, torch.tensor(0), bank.source_classes)
    part = context["val"]
    got = cb.anchor_deltas(bank, tier["val_features"], tier["case_features"], tier["labels"], part["indices"], (.4,))
    anchor_class = tier["labels"].numpy().argmax(1)[part["indices"]]
    assert np.array_equal(got["empty"], anchor_class == 2) and got["empty"].any()
    assert (got["deltas"][0][got["empty"]] == 0).all() and (got["deltas"][0][~got["empty"]] != 0).any()


def test_pair_bank_is_deterministic_and_has_no_self_pairs():
    from tools import t1_allcase_cbcdh as driver
    model, data, context, tier = setup("regression")
    a, b = bank_of(model, seed=3), bank_of(model, seed=3)
    assert torch.equal(a.pair_case_ids, b.pair_case_ids)
    assert not torch.equal(a.pair_case_ids, bank_of(model, seed=4).pair_case_ids)
    parity = driver.bank_parity(bank_of(model, random_pair_neighbors=0), context)
    assert parity["missing"] == parity["extra"] == parity["self_pairs"] == 0
    rows1 = driver.grid_on(a, cb.bank_grid()[0], 0, context["val"], tier, "regression", context["val"]["target"])
    rows2 = driver.grid_on(b, cb.bank_grid()[0], 0, context["val"], tier, "regression", context["val"]["target"])
    assert rows1 == rows2


def test_selection_rule():
    from tools import t1_allcase_cbcdh as driver
    rows = [dict(val_error=.2, val_task_loss=.1, strength=1.), dict(val_error=.1, val_task_loss=.5, strength=.5),
            dict(val_error=.1, val_task_loss=.4, strength=.25), dict(val_error=.1, val_task_loss=.4, strength=1.),
            dict(val_error=.15, val_task_loss=.0, strength=1.)]
    assert driver.choices(rows) == {"cal": 2, "full": 3}  # error first, then loss, then grid order


def test_recomputed_first_tier_float_noise_is_checked():
    from tools import t1_allcase_cbcdh as driver
    model, data, context, tier = setup("regression")
    assert tier["parity"]["val_feature_bit_exact"] and tier["parity"]["val"]["max_abs_diff"] == 0
    bad = dict(context, val=dict(context["val"], query_z=context["val"]["query_z"] + 1e-2))
    with pytest.raises(AssertionError, match="beyond float noise"):
        driver.frozen_first_tier(model, data, bad)
    w = context["test"]["w_raw"].copy()
    w[:, 0] *= 1.01
    with pytest.raises(AssertionError, match="beyond float noise"):
        driver.frozen_first_tier(model, data, dict(context, test=dict(context["test"], w_raw=w)))


# ----------------------------------------------------------------------------- driver end to end


class Watched(dict):
    """A context split that logs every read of its target."""

    def __init__(self, events, *a):
        super().__init__(*a)
        self.events = events

    def __getitem__(self, key):
        if key == "target":
            self.events.append("target")
        return super().__getitem__(key)


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test_driver_end_to_end_with_reuse_and_summary(tmp_path, monkeypatch, kind):
    from tools import t1_allcase_pair_rf as pairrf
    from tools import t1_allcase_cbcdh as driver
    from model.t1.pairwise_adaptation import metrics
    monkeypatch.setenv("NNKNN_RUNS", str(tmp_path / "runs"))
    (tmp_path / "runs").mkdir()
    task = f"{kind}__fake"
    model, data = fake(kind)
    reference = adapter.build_context(model, data, 10)
    stream = "accuracy" if kind == "classification" else "rmse"
    def recorded(split, stage, value=None):
        e = metrics(reference[split]["p0_all"], reference[split]["target"], kind)["error"] if value is None else value
        return {f"{split}_{stream}_{stage}": 1 - e if kind == "classification" else e}
    row = dict(**recorded("val", "pre"), **recorded("test", "pre"))
    f_row = dict(row, **recorded("test", "post", 3 / 14 if kind == "classification" else .5))
    ids = dict(source=dict(unit="t1/src/core", identity="x"), parity=dict(unit="t1/src/ro", identity="y"))
    controls = {"F": dict(label="tuned__F", unit="t1/src/F", row=f_row)}
    monkeypatch.setattr(pairrf, "source_ids", lambda *a: ids)
    monkeypatch.setattr(pairrf, "source_for", lambda *a: dict(ids=ids, parity_unit="t1/src/ro", parity_row=row,
                                                              controls=controls, load=lambda: (model, data)))
    monkeypatch.setattr(pairrf, "dataset_key", lambda task: "fake")
    small = dict(n_estimators=8, tree_step=4, max_depth=4, max_features=.7)
    grids = dict(pairrf.heuzi())
    grids["pair"] = {"l0": dict(small, forest_kind="random_forest", bootstrap=True, min_samples_leaf=2)}
    grids["direct"] = {"d0": dict(small, min_samples_leaf=1), "d1": dict(small, min_samples_leaf=5)}
    monkeypatch.setattr(pairrf, "heuzi", lambda: grids)
    for arm in ("core", "F"):
        pairrf.run_split("cb_src", task, 50, arms=(arm,), K=10)
    monkeypatch.setattr(driver, "source_model", lambda *a: (model, data))
    events = []
    original = driver.context_of

    def watched(*a):
        unit, context = original(*a)
        return unit, dict(context, test=Watched(events, context["test"]))
    monkeypatch.setattr(driver, "context_of", watched)
    log_record = tracking.Run.log_record
    monkeypatch.setattr(tracking.Run, "log_record",
                        lambda self, name, obj: events.append(name) or log_record(self, name, obj))
    driver.run_split("cb_t", task, 50, ("core", "F"), pairrf_study="cb_src")
    # every read of a test target comes after that unit's selection record
    reads = [i for i, e in enumerate(events) if e == "target"]
    selections = [i for i, e in enumerate(events) if e == "selection"]
    assert len(selections) == 4 and reads
    for r in reads:
        assert any(s < r for s in selections)
    assert events.index("target") > events.index("selection")
    for arm in ("core", "F"):
        unit = tracking.load_unit(driver.ukey("cb_t", task, f"{arm}_cb", 50), config=None, arrays=False)
        rows = {r["method"]: r for r in records.record(unit, "rows")}
        assert set(rows) == set(driver.METHODS)
        ev = records.record(tracking.load_unit(pairrf.ukey("cb_src", task, f"{arm}_eval", 50), config=None,
                                               arrays=False), "row")
        assert rows["retrieval"]["test_error"] == pytest.approx(ev["test_retrieval_error"], abs=1e-12)
        assert rows["cbcdh_full"]["strength"] == 1.
        validation = records.rows(unit, "validation_candidates")
        assert len(validation) == 360
        sel = records.record(unit, "selection")
        assert sel["cal"]["index"] == cb.select(validation)
        saved = unit.load_state("test_predictions")
        assert rows["cbcdh_cal"]["test_error"] == pytest.approx(metrics(saved["cal"].numpy(), saved["target"].numpy(),
                                                                         kind)["error"], abs=1e-12)
        trace = records.record(unit, "first_test_trace")
        assert len(trace["anchors"]) == 10 and trace["selected"]["bank"] == sel["cal"]["bank"]
        if kind == "classification":
            assert rows["cbcdh_cal"]["wrong"] == round(rows["cbcdh_cal"]["test_error"] * rows["cbcdh_cal"]["n"])
        every = tracking.load_unit(driver.ukey("cb_t", task, f"{arm}_cball", 50), config=None, arrays=False)
        assert {r["method"] for r in records.record(every, "rows")} == set(driver.ALL_METHODS)
    # a second run reuses every unit (no first-tier reload, no bank)
    monkeypatch.setattr(driver, "source_model", lambda *a: (_ for _ in ()).throw(AssertionError("reloaded")))
    monkeypatch.setattr(driver, "make_banks", lambda *a: (_ for _ in ()).throw(AssertionError("recomputed")))
    driver.run_split("cb_t", task, 50, ("core", "F"), pairrf_study="cb_src")
    out = tmp_path / "summary"
    monkeypatch.setattr("tools.t1_paper_main_table.load_tasks", lambda: {task: dict(task_type=kind, group="legacy")})
    driver.summarize("cb_t", [task], [50], ("core", "F"), out_dir=out, pairrf_study="cb_src")
    got = list(csv.DictReader(open(out / "cbcdh_rows.csv")))
    methods = {(r["arm"], r["method"]) for r in got}
    for arm in ("core", "F"):
        assert {(arm, m) for m in (*driver.METHODS, *driver.ALL_METHODS, "pair_rf", "direct_et", "F_post")} <= methods
    f_post = next(r for r in got if r["method"] == "F_post")
    if kind == "classification":
        assert f_post["wrong"] == "3"
    comps = list(csv.DictReader(open(out / "cbcdh_comparisons.csv")))
    pairs = {(c["arm"], c["scope"], c["A"], c["B"]) for c in comps}
    for b in ("retrieval", "pair_rf", "F_post", "direct_et"):
        assert ("core", "legacy", "cbcdh_cal", b) in pairs
    assert ("core", "all", "pair_rf", "retrieval") in pairs
    text = (out / "cbcdh_summary.md").read_text()
    assert "exploratory, our choice, not a PI decision" in text


def test_summary_tie_rule_on_wrong_counts():
    """W/T/L reuse the pair-gate compare: classification exact on wrong counts, regression |d| <= 1e-9."""
    from tools.t1_pair_gate import compare
    seeds = (50,)
    cells = {("cbcdh_cal", "classification__x"): {50: dict(test_error=.2 + 3e-8, wrong=20, n=100)},
             ("retrieval", "classification__x"): {50: dict(test_error=.2, wrong=20, n=100)},
             ("cbcdh_cal", "regression__y"): {50: dict(test_error=.5 + 5e-10, wrong=None, n=10)},
             ("retrieval", "regression__y"): {50: dict(test_error=.5, wrong=None, n=10)}}
    r = compare(cells, lambda t: t.split("__")[0], "cbcdh_cal", "retrieval", ["classification__x", "regression__y"],
                seeds)
    assert r["wtl"] == "0/2/0"


def test_interrupted_k_anchor_unit_resumes(tmp_path, monkeypatch):
    """Interrupted after bank 1 (checkpointed), the unit resumes after its last finished bank, keeps the
    pre-checkpoint records of the first session once, and completes with all 360 validation candidates."""
    from tools import t1_allcase_cbcdh as driver
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    model, data, context, tier = setup("regression")
    context.update(K=10, task_type="regression")
    get_tier = lambda: (model, tier)
    ids = dict(unit="x", identity="y")
    original = driver.grid_on
    seen = []

    def interrupted(bank, settings, index, *a):
        seen.append(index)
        if index == 2:
            raise KeyboardInterrupt
        return original(bank, settings, index, *a)
    monkeypatch.setattr(driver, "grid_on", interrupted)
    with pytest.raises(KeyboardInterrupt):
        driver.run_unit("rs", "regression__yacht", 50, "core", context, ids, get_tier)
    assert seen == [0, 1, 2]
    seen.clear()

    def counted(bank, settings, index, *a):
        seen.append(index)
        return original(bank, settings, index, *a)
    monkeypatch.setattr(driver, "grid_on", counted)
    unit = driver.run_unit("rs", "regression__yacht", 50, "core", context, ids, get_tier)
    assert seen == list(range(2, 12))
    assert len(records.rows(unit, "validation_candidates")) == 360
    assert records.record(unit, "retrieval_parity") is not None
    assert records.record(unit, "bank_parity") is not None
    sel = records.record(unit, "selection")
    assert sel["cal"]["index"] == cb.select(records.rows(unit, "validation_candidates"))
    # the resumed unit equals an uninterrupted one
    fresh = driver.run_unit("rf", "regression__yacht", 50, "core", context, ids, get_tier)
    a = {r["method"]: r["test_error"] for r in records.record(unit, "rows")}
    b = {r["method"]: r["test_error"] for r in records.record(fresh, "rows")}
    assert a == pytest.approx(b, abs=1e-12)
    assert records.record(unit, "selection")["cal"]["index"] == records.record(fresh, "selection")["cal"]["index"]
