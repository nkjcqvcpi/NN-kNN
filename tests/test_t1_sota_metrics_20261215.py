"""Secondary metrics of the Stage 2 comparison (DECLARATION section 18, tools/t1_sota_metrics.py) on hand-computed
examples and small synthetic units; no dataset or recorded run is read (exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import math

import numpy as np
import pytest
import torch

from test_t1_sota_stage1_20261213 import CLS, REG, _quiet, fake  # noqa: F401
from test_t1_sota_stage2_20261214 import _small
from test_t1_sota_stage2_r5_20261214 import _tiny

from model.common import tracking
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_sota_gap as tsg
from tools import t1_sota_metrics as sm
from tools import t1_sota_stage2 as s2


# --------------------------------------------------------------------------- prediction metrics


def test_binary_auc_with_ties_and_accuracy_equals_em():
    assert sm.auc_binary([0.1, 0.4, 0.35, 0.8], np.array([0, 0, 1, 1]) == 1) == pytest.approx(0.75)
    assert sm.auc_binary([0.5, 0.5], np.array([False, True])) == pytest.approx(0.5)   # a tie counts 1/2
    assert math.isnan(sm.auc_binary([0.1, 0.2], np.array([True, True])))
    p = np.array([[0.9, 0.1], [0.6, 0.4], [0.65, 0.35], [0.2, 0.8]])
    m = sm.prediction_metrics(p, np.array([0, 0, 1, 1]), "classification")
    assert m["accuracy"] == m["em"] == pytest.approx(0.75)
    assert m["auc"] == pytest.approx(0.75) and m["one_minus_auc"] == pytest.approx(0.25) and m["auc_classes"] == 2


def test_multiclass_auc_is_one_vs_rest_macro_over_the_classes_present():
    p = np.array([[.7, .2, .1], [.2, .5, .3], [.1, .3, .6], [.3, .25, .45]])
    y = np.array([0, 1, 2, 1])
    # class 0: 1; class 1: positives .5, .25 vs negatives .2, .3 -> 3 of 4 pairs; class 2: 1
    auc, used = sm.auc_ovr_macro(p, y)
    assert auc == pytest.approx((1 + 0.75 + 1) / 3) and used == 3
    # class 2 absent from the test rows: skipped, 2 classes used
    auc2, used2 = sm.auc_ovr_macro(p, np.array([0, 0, 1, 1]))
    assert used2 == 2
    want0 = sm.auc_binary(p[:, 0], np.array([1, 1, 0, 0]) == 1)
    want1 = sm.auc_binary(p[:, 1], np.array([0, 0, 1, 1]) == 1)
    assert auc2 == pytest.approx((want0 + want1) / 2)


def test_log_loss_clips_at_1e_7_and_renormalises():
    p = np.array([[1.0, 0.0], [0.5, 0.5]])
    got = sm.log_loss(p, np.array([1, 0]))
    first = -math.log(1e-7 / (1.0 + 1e-7))
    assert got == pytest.approx((first + math.log(2)) / 2)
    assert sm.CLIP == 1e-7


def test_regression_metrics_on_the_standardised_scale():
    m = sm.prediction_metrics(np.array([[1.0], [2.0], [3.0]]), np.array([1.0, 3.0, 2.0]), "regression")
    assert m["rmse"] == pytest.approx(math.sqrt(2 / 3)) and m["mae"] == pytest.approx(2 / 3)
    assert m["r2"] == pytest.approx(0.0) and m["one_minus_r2"] == pytest.approx(1.0)
    perfect = sm.prediction_metrics(np.array([1.0, 2.0]), np.array([1.0, 2.0]), "regression")
    assert perfect["r2"] == pytest.approx(1.0) and perfect["mae"] == 0.0


# --------------------------------------------------------------------------- retrieval metrics


def test_rank_metrics_classification_by_hand():
    y_train = np.array([0, 1, 0, 1, 1])
    rel, gain = sm.relevance(np.array([1]), y_train, "classification")
    r = sm.rank_metrics(np.array([[5.0, 4.0, 3.0, 2.0, 1.0]]), rel, gain)
    assert r["precision@1"][0] == 0 and r["precision@5"][0] == pytest.approx(3 / 5)
    assert r["precision@10"][0] == pytest.approx(3 / 10)   # / K, as declared
    assert r["hits@1"][0] == 0 and r["hits@5"][0] == 1
    assert r["mrr"][0] == pytest.approx(0.5)
    # Recall@K: relevant in the top K over ALL relevant training cases (3 here)
    assert r["recall@1"][0] == 0 and r["recall@5"][0] == pytest.approx(1.0)
    dcg = 1 / math.log2(3) + 1 / math.log2(5) + 1 / math.log2(6)
    idcg = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert r["ndcg@5"][0] == pytest.approx(dcg / idcg) and r["ndcg@1"][0] == 0


def test_recall_denominator_counts_every_relevant_case():
    y_train = np.array([1] * 8 + [0] * 2)
    rel, gain = sm.relevance(np.array([1]), y_train, "classification")
    r = sm.rank_metrics(np.arange(10, 0, -1, dtype=float)[None], rel, gain)
    assert r["recall@1"][0] == pytest.approx(1 / 8) and r["recall@5"][0] == pytest.approx(5 / 8)
    assert r["precision@5"][0] == 1.0   # small recall by construction when many cases are relevant


def test_mrr_without_a_relevant_case_is_zero_and_recall_ndcg_undefined():
    rel, gain = sm.relevance(np.array([2]), np.array([0, 1, 0]), "classification")
    r = sm.rank_metrics(np.array([[3.0, 2.0, 1.0]]), rel, gain)
    assert r["mrr"][0] == 0 and r["hits@5"][0] == 0 and r["precision@1"][0] == 0
    assert math.isnan(r["recall@5"][0]) and math.isnan(r["ndcg@5"][0])
    m = sm.mean_metrics({k: np.concatenate([v, [1.0]]) for k, v in r.items()})
    assert m["recall@5"] == 1.0 and m["recall@5__undefined"] == 1 and m["mrr"] == pytest.approx(0.5)


def test_regression_relevance_threshold_graded_gain_and_ideal_over_all_cases():
    y_train = np.array([0.0, 0.25, 0.3, -0.2])
    rel, gain = sm.relevance(np.array([0.0]), y_train, "regression")
    assert rel.tolist() == [[True, True, False, True]]   # |dy| <= 0.25 inclusive
    assert gain[0] == pytest.approx([1.0, 0.75, 0.7, 0.8])
    # ranking 3, 2, 1, 0: the best case (gain 1) is last; the ideal ranking is over all cases
    r = sm.rank_metrics(np.array([[1.0, 2.0, 3.0, 4.0]]), rel, gain)
    assert r["ndcg@1"][0] == pytest.approx(0.8 / 1.0)
    want = (0.8 + 0.7 / math.log2(3) + 0.75 / math.log2(4) + 1.0 / math.log2(5)) / (
        1.0 + 0.8 / math.log2(3) + 0.75 / math.log2(4) + 0.7 / math.log2(5))
    assert r["ndcg@5"][0] == pytest.approx(want)
    assert r["mrr"][0] == pytest.approx(1.0) and r["precision@1"][0] == 1.0
    assert r["recall@1"][0] == pytest.approx(1 / 3)


def test_ties_break_by_the_lower_case_index():
    assert sm.rank_order(np.array([[1.0, 2.0, 2.0, 0.5]])).tolist() == [[1, 2, 0, 3]]


def test_mix_log_is_the_mean_of_the_weights():
    a = torch.log(torch.tensor([[0.7, 0.2, 0.1]], dtype=torch.float64))
    b = torch.log(torch.tensor([[0.1, 0.3, 0.6]], dtype=torch.float64))
    assert torch.allclose(sm.mix_log([a, b]).exp(), torch.tensor([[0.4, 0.25, 0.35]], dtype=torch.float64))


# --------------------------------------------------------------------------- comparisons


def _cells(values):
    return {(a, t): {s: {"logloss": v[i], "auc": v[i]} for i, s in enumerate(sg.EVAL_SEEDS)}
            for (a, t), v in values.items()}


def test_error_like_gmr_and_bounded_mean_difference():
    cells = _cells({("A", "t1"): [1.0, 1.0, 1.0], ("B", "t1"): [2.0, 2.0, 2.0],
                    ("A", "t2"): [2.0, 2.0, 2.0], ("B", "t2"): [1.0, 1.0, 1.0],
                    ("A", "t3"): [1.0, 1.0, 1.0], ("B", "t3"): [4.0, 4.0, 4.0]})
    c = sm.compare_metric(cells, "A", "B", ["t1", "t2", "t3"], "logloss")
    assert c["aggregate"] == "GMR (A/B)" and c["value"] == pytest.approx(math.exp((math.log(.5) + math.log(2)
                                                                                    + math.log(.25)) / 3))
    assert c["wtl"] == "2/0/1"    # lower is better
    b = sm.compare_metric(cells, "A", "B", ["t1", "t2", "t3"], "auc")
    assert b["aggregate"] == "mean difference (A - B)" and b["value"] == pytest.approx((-1 + 1 - 3) / 3)
    assert b["wtl"] == "1/0/2"    # higher is better
    # a zero on one side: not finite in the GMR, still counted in W/T/L
    z = _cells({("A", "t1"): [0.0, 0.0, 0.0], ("B", "t1"): [1.0, 1.0, 1.0]})
    cz = sm.compare_metric(z, "A", "B", ["t1"], "logloss")
    assert cz["finite"] == 0 and cz["wtl"] == "1/0/0"
    assert sm.compare_metric(cells, "A", "C", ["t1"], "logloss") is None


def test_full_names_and_pairs():
    assert sm.full("be_eval_top5") == "be_eval_full_top5" and sm.full("tabpfn8") == "tabpfn8_full"
    assert sm.full("knn") == "knn_full" and sm.full("mnca_eval_pick1") == "mnca_eval_full_pick1"
    assert ("be_eval_full_top5", "tabpfn8_full") in sm.pred_pairs("cap off")
    assert ("be_eval_pick1", "knn") in sm.ret_pairs("capped")
    assert set(sm.metric_scopes("auc", [CLS, REG])) == {"classification"}
    assert set(sm.metric_scopes("mrr", [CLS, REG])) == {"all", "classification", "regression"}


# --------------------------------------------------------------------------- synthetic units end to end


def _fake_pfn_unit(study, stem, seed):
    data = tsg.load_data(stem, seed)
    n = len(data.y_test)
    rng = np.random.default_rng(seed)
    if data.task_type == "classification":
        p = rng.dirichlet(np.ones(data.num_classes), size=n)
    else:
        p = data.y_test.numpy().reshape(-1, 1) + 0.1 * rng.normal(size=(n, 1))
    key = tsg.ukey(study, "s0_7", stem, "pfn8", seed)
    with tracking.open_run(key, config=dict(kind="fake_pfn", task=stem, seed=seed)) as run:
        run.save_state("predictions", records.storable(dict(val=p[:1], test=p, y_val=data.y_val.numpy(),
                                                            y_test=data.y_test.numpy())))
        run.log_record("row", records.jsonable(dict(split_sha256=tsg.split_sha(data), n_test=n)))
    return p


def _files(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_end_to_end_readers_retrieval_and_summary(fake, monkeypatch, tmp_path):
    _small(monkeypatch)
    _tiny(monkeypatch)
    study = "s2m_test"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("be_eval", "mnca_eval", "catboost_eval"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", REG, CLS, "--device", "cpu"]) == 0
    pfn = {(stem, s): _fake_pfn_unit(study, stem, s) for stem in (REG, CLS) for s in sg.EVAL_SEEDS}

    # readers: TabPFN predictions, and a top-5 line = the mean of its members' recorded test predictions
    got, why = sm.read_pfn(study, "tabpfn8", CLS, 50)
    assert why is None and np.allclose(got["pred"], pfn[(CLS, 50)])
    line, why = sm.read_line(study, "be_eval_top5", REG, 51)
    view, _ = s2.load_eval_seed(study, "be_eval", REG, 51)
    members = s2.select_cells(view, "regression", "be_eval")["be_eval_top5"]["members"]
    assert why is None and line["members"] == members and len(members) == 5
    assert np.allclose(line["pred"], np.mean([view["preds"][c] for c in members], axis=0))
    assert sm.read_line(study, "tabm_eval_top5", REG, 50)[0] is None   # no tabm unit: a reason, not a crash

    # the recomputed weights are the recorded models' weights (label average = recorded test prediction)
    data = tsg.load_data(CLS, 50)
    u = tracking.load_unit(s2.unit_key(study, "be_eval", CLS, members[0], 50), config=None, arrays=True)
    model = sm.load_model("be_eval", u)
    lw = sm.be_log_weights(model, data.X_test)
    assert torch.allclose(lw.exp().float(), model.retrieve(data.X_test)["weights"].cpu(), atol=1e-5)
    mv, _ = s2.load_eval_seed(study, "mnca_eval", REG, 50)
    cid = mv["options"][0]
    um = tracking.load_unit(s2.unit_key(study, "mnca_eval", REG, cid, 50), config=None, arrays=True)
    mm = sm.load_model("mnca_eval", um)
    dr = tsg.load_data(REG, 50)
    w = sm.mnca_log_weights(mm, dr.X_test).exp()
    assert np.allclose((w @ mm.net.candidate_y.double()).numpy(), um.array("test_prediction"), atol=1e-4)

    before = _files(fake.root)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("be_eval", "mnca_eval", "knn"):
            assert sm.main(["retrieval", "--arm", arm, "--study", study, "--tasks", REG, CLS]) == 0
        assert sm.main(["retrieval", "--arm", "knn", "--study", study, "--tasks", REG]) == 0   # read back
    after = _files(fake.root)
    assert all(after[k] == v for k, v in before.items())   # no existing unit file changed
    new = set(after) - set(before)
    assert new and all(k.split("/")[2] == sm.STAGE for k in new)   # t1/<study>/s2m/...
    r = tsg.try_unit(sm.ret_key(study, "be_eval", CLS, 52))
    met = records.record(r, "metrics")
    assert set(met) == {"be_eval_top5", "be_eval_pick1"}
    assert 0.0 <= met["be_eval_top5"]["precision@5"] <= 1.0 and met["be_eval_top5"]["queries"] == len(
        tsg.load_data(CLS, 52).y_test)
    full_r = tracking.load_unit(sm.ret_key(study, "be_eval", CLS, 52), config=None, arrays=True)
    assert full_r.array("be_eval_pick1__top_index").shape[1] == sm.TOP_SAVE
    assert max(records.record(r, "row")["max_abs_prediction_difference"].values()) <= sm.MAX_PRED_DIFF
    # knn by hand on one seed: Precision@1 = share of test rows whose nearest training row has the same label
    k = records.record(tsg.try_unit(sm.ret_key(study, "knn", CLS, 50)), "metrics")["knn"]
    d = torch.cdist(data.X_test.double(), data.X_train.double())
    nn1 = d.argmin(1).numpy()
    assert k["precision@1"] == pytest.approx(float((data.y_train.numpy()[nn1] == data.y_test.numpy()).mean()))

    out = tmp_path / "out"
    with contextlib.redirect_stderr(io.StringIO()):
        assert sm.summarize(study, out, tasks=[REG, CLS]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["metrics.md", "metrics_comparisons.csv", "metrics_missing.csv",
                                                     "metrics_per_task.csv"]
    comps = list(csv.DictReader((out / "metrics_comparisons.csv").open()))
    got = {(c["block"], c["metric"], c["A"], c["B"], c["scope"]): c for c in comps}
    c = got[("capped", "logloss", "be_eval_top5", "tabpfn8", "classification")]
    assert c["tasks"] == "1" and c["aggregate"] == "GMR (A/B)"
    assert got[("capped", "mae", "be_eval_top5", "mnca_eval_top5", "regression")]["tasks"] == "1"
    assert got[("capped", "mrr", "be_eval_top5", "knn", "all")]["tasks"] == "2"
    assert got[("capped", "ndcg@10", "be_eval_pick1", "mnca_eval_pick1", "all")]["aggregate"].startswith("mean")
    assert got[("capped", "auc", "be_eval_top5", "tabm_eval_top5", "classification")]["tasks"] == "0"
    assert not any(c["metric"] == "em" for c in comps)   # EM = accuracy, reported once
    per = list(csv.DictReader((out / "metrics_per_task.csv").open()))
    row = next(p for p in per if p["line"] == "tabpfn8" and p["task"] == CLS)
    want = np.mean([sm.prediction_metrics(pfn[(CLS, s)], tsg.load_data(CLS, s).y_test.numpy(),
                                          "classification")["logloss"] for s in sg.EVAL_SEEDS])
    assert float(row["logloss"]) == pytest.approx(want)
    miss = list(csv.DictReader((out / "metrics_missing.csv").open()))
    assert any(m["line"] == "tabm_eval_top5" and m["kind"] == "prediction" for m in miss)
    assert any(m["line"] == "catboost_eval_top5" and m["reason"].startswith("not applicable") for m in miss)
    md = (out / "metrics.md").read_text()
    assert "proxy relevance" in md and "small by construction" in md and "no claim of a win" in md

    # a TabPFN unit on another split stops the summary
    real = sm.read_pfn

    def other_split(*a, **k):
        g, why = real(*a, **k)
        return (None, why) if g is None else (dict(g, split="0" * 64), None)
    with monkeypatch.context() as mp:
        mp.setattr(sm, "read_pfn", other_split)
        with pytest.raises(ValueError, match="differs"), contextlib.redirect_stderr(io.StringIO()):
            sm.summarize(study, tmp_path / "bad", tasks=[REG, CLS])

    rows = sm.inspect_rows(study, REG, 50, full_stem=REG)
    by = {r["arm"]: r for r in rows}
    assert by["be_eval"]["weights"] is True and by["be_eval"]["test_prediction"][1] == 1
    assert by["tabpfn8"]["prediction_metrics"].startswith("computable")
    assert by["catboost_eval"]["retrieval_metrics"].startswith("not applicable")
    assert by["tabm_eval"].get("recorded") == "no complete unit"
