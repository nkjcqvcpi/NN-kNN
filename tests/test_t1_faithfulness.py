"""F1 deletion test (model/t1/faithfulness.py, tools/t1_faithfulness.py) on hand-checkable engines.

Exploratory, our choice, not a PI decision (night 2026-11-30)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from model.t1.baselines import ActivationEngine  # noqa: E402
from model.t1 import faithfulness as fa  # noqa: E402


def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()


def cls_engine(top_k=None):
    # 2 queries, 4 cases; labels 0, 1, 1, 0
    Z = np.array([[3.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.5, 2.4]])
    return ActivationEngine.from_arrays(Z, np.array([0, 1, 1, 0]), np.array([0, 1]), top_k=top_k, num_classes=2)


@pytest.mark.parametrize("top_k", [None, 2])
def test_no_deletion_equals_engine_predict(top_k):
    eng = cls_engine(top_k)
    P = fa.masked_rows_predict(eng)
    np.testing.assert_allclose(P, eng.predict(np.ones(eng.n, bool)), atol=1e-12)


def test_remove_and_keep_by_hand_all_case():
    eng = cls_engine()
    # row 0: remove the top case (slot 0, label 0) -> softmax over [2, 1, 0] with labels 1, 1, 0
    P = fa.masked_rows_predict(eng, remove_idx=np.array([[0], [2]]))
    w = softmax(np.array([2.0, 1.0, 0.0]))
    np.testing.assert_allclose(P[0], [w[2], w[0] + w[1]], atol=1e-12)
    # row 1: remove slot 2 -> scores [0, 1, 2.4] on labels 0, 1, 0
    w = softmax(np.array([0.0, 1.0, 2.4]))
    np.testing.assert_allclose(P[1], [w[0] + w[2], w[1]], atol=1e-12)
    # keep only slots 0 and 1 of row 0
    K = fa.masked_rows_predict(eng, keep_idx=np.array([[0, 1], [2, 3]]))
    w = softmax(np.array([3.0, 2.0]))
    np.testing.assert_allclose(K[0], [w[0], w[1]], atol=1e-12)
    w = softmax(np.array([2.5, 2.4]))
    np.testing.assert_allclose(K[1], [w[1], w[0]], atol=1e-12)


def test_pre_topk_next_case_enters():
    eng = cls_engine(top_k=1)
    # top-1: row 0 shows slot 0 (label 0); removing it lets slot 1 (label 1) in
    P = fa.masked_rows_predict(eng, remove_idx=np.array([[0], [2]]))
    np.testing.assert_allclose(P, [[0.0, 1.0], [1.0, 0.0]], atol=1e-12)


def test_all_removed_gives_engine_empty_prediction():
    eng = cls_engine()
    P = fa.masked_rows_predict(eng, remove_idx=np.tile(np.arange(4), (2, 1)))
    np.testing.assert_allclose(P, 0.5)


def test_score_order_ties_by_slot_and_random_orders_are_permutation_prefixes():
    S = np.array([[1.0, 2.0, 2.0, 0.0]])
    assert fa.score_order(S).tolist() == [[1, 2, 0, 3]]
    assert fa.score_order(S, descending=False).tolist() == [[3, 0, 1, 2]]
    R = fa.random_orders(5, 7, 3, seed=1, width=4)
    assert len(R) == 3 and R[0].shape == (5, 4)
    for o in R:
        assert all(len(set(r)) == 4 for r in o.tolist())
    R2 = fa.random_orders(5, 7, 3, seed=1, width=4)
    assert all(np.array_equal(a, b) for a, b in zip(R, R2))


def test_explanation_size_and_full_weights():
    W = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8], [0.4, 0.4, 0.2]])
    s = fa.explanation_size(W)
    assert s[0.5].tolist() == [1, 1, 2]  # 0.5 reaches 0.5 exactly
    assert s[0.9].tolist() == [3, 2, 3]
    eng = cls_engine(top_k=2)
    Wf = fa.full_weights(eng)
    np.testing.assert_allclose(Wf.sum(1), 1.0)
    assert (Wf > 0).sum(1).tolist() == [2, 2]
    np.testing.assert_allclose(Wf[0, :2], softmax(np.array([3.0, 2.0])))


def test_twin_majority_vote_tie_goes_to_first_ranked_class():
    eng = ActivationEngine.from_arrays(np.zeros((2, 4)), np.array([1, 0, 0, 1]), np.array([0, 0]), num_classes=2)
    order = np.array([[0, 1, 2, 3], [1, 0, 3, 2]])
    assert fa.twin_prediction(eng, order, 1).tolist() == [1, 0]
    assert fa.twin_prediction(eng, order, 2).tolist() == [1, 0]  # 1-1 tie: the class ranked first
    assert fa.twin_prediction(eng, order, 3).tolist() == [0, 1]
    reg = ActivationEngine.from_arrays(np.zeros((1, 3)), np.array([1.0, 2.0, 6.0]), np.array([0.0]),
                                       task_type="regression")
    np.testing.assert_allclose(fa.twin_prediction(reg, np.array([[2, 0, 1]]), 2), [3.5])


def test_deletion_metrics_act_beats_random_and_skips_large_m():
    rng = np.random.default_rng(0)
    nq, n = 40, 30
    Z = rng.normal(size=(nq, n)) * 3
    lab = rng.integers(0, 3, n)
    y = rng.integers(0, 3, nq)
    eng = ActivationEngine.from_arrays(Z, lab, y, num_classes=3)
    orders = {"act": fa.score_order(Z)}
    rnd = fa.random_orders(nq, n, 5, seed=0, width=n)
    m = fa.deletion_metrics(eng, orders, ms=(1, 5, 30), random_orders_list=rnd)
    assert m["act_comp_m1"] > m["random_comp_m1"]
    assert m["act_comp_m5"] > m["random_comp_m5"]
    assert np.isnan(m["act_comp_m30"]) and np.isnan(m["random_comp_m30"])
    assert m["act_aopc_comp"] == pytest.approx(np.mean([m["act_comp_m1"], m["act_comp_m5"]]))
    # comprehensiveness by hand for m = 1 under all-case
    P0 = eng.predict(np.ones(n, bool))
    c0 = P0.argmax(1)
    top = orders["act"][:, :1]
    P1 = fa.masked_rows_predict(eng, remove_idx=top)
    assert m["act_comp_m1"] == pytest.approx(np.mean(P0[np.arange(nq), c0] - P1[np.arange(nq), c0]))
    assert m["act_flip_m1"] == pytest.approx(np.mean(P1.argmax(1) != c0))


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("top_k", [None, 3])
def test_unit_faithfulness_runs_and_checks(task, top_k):
    rng = np.random.default_rng(1)
    nq, n = 25, 60
    Xq, Xc = rng.normal(size=(nq, 2)), rng.normal(size=(n, 2))
    D = fa.euclidean_distances(Xq, Xc)
    b = rng.normal(size=n) * 0.3
    Z = b[None, :] - D  # tau 1
    lab = rng.integers(0, 2, n) if task == "classification" else rng.normal(size=n)
    y = rng.integers(0, 2, nq) if task == "classification" else rng.normal(size=nq)
    eng = ActivationEngine.from_arrays(Z, lab, y, task_type=task, top_k=top_k, num_classes=2 if task == "classification" else None)
    out = fa.unit_faithfulness(eng, learned_dist=b[None, :] - Z, euclid_dist=D, n_random=3, seed=0)
    assert out["deletion_base_max_abs_diff"] < 1e-12
    assert out["n_cases"] == n and out["n_queries"] == nq
    # with zero bias the learned distance and the Euclidean distance give the same ranking as the scores
    eng0 = ActivationEngine.from_arrays(-D, lab, y, task_type=task, top_k=top_k, num_classes=2 if task == "classification" else None)
    o0 = fa.unit_faithfulness(eng0, learned_dist=D, euclid_dist=D, n_random=2, seed=0)
    for m in fa.MS:
        a, l, e = o0[f"act_comp_m{m}"], o0[f"learned_dist_comp_m{m}"], o0[f"euclid_comp_m{m}"]
        assert (np.isnan(a) and np.isnan(l)) or (a == pytest.approx(l) and a == pytest.approx(e))
    key = "twin_agree_m1" if task == "classification" else "twin_absdiff_m1"
    assert key in out and ("twin_agree_mk" in out or "twin_absdiff_mk" in out)
    if top_k is not None:
        assert out["mass90_median"] <= top_k


def test_euclidean_distances_match_direct():
    rng = np.random.default_rng(2)
    A, B = rng.normal(size=(7, 3)), rng.normal(size=(5, 3))
    np.testing.assert_allclose(fa.euclidean_distances(A, B, chunk=3),
                               np.sqrt(((A[:, None] - B[None]) ** 2).sum(-1)), atol=1e-10)


def test_light_records_equals_load_run(tmp_path, monkeypatch):
    from model.common import tracking as tr
    from model.t1 import records
    import t1_faithfulness as tool
    monkeypatch.setenv("NNKNN_IGNORE_BUSY", "1")
    key = records.key("smoke_faith", "e", "d", "c", "s1")
    row = {"dataset": "d", "seed": 1, "test_accuracy_pre": 0.75, "nested": {"b": 1, "a": [1, 2]}}
    with tr.open_run(key, config={"fixture": "faith"}, root=tmp_path) as run:
        run.log_records("retrieval_events", [{"query_index": i, "x": [0.5] * 20} for i in range(50)])
        run.log_record("row", records.ordered(row))
        run.save_state("checkpoint", {"w": torch.arange(3)})
    unit = tr.unit_dir(key, tmp_path)
    light = tool.light_records(unit, ["row", "state/checkpoint"])
    full = tr.load_run(unit, arrays=False)
    assert light["_status"] == "complete"
    assert records.unordered(light["row"]) == records.record(full, "row") == row
    assert light["state/checkpoint"] == full._single["state/checkpoint"]
    st = tool.load_named_state(unit, light, "checkpoint")
    assert np.array_equal(np.asarray(st["w"]), np.arange(3))
    small = tool.unit_records(unit, ["row", "state/checkpoint"])
    assert small["row"] == row and small["_status"] == "complete"
    monkeypatch.setattr(tool, "LIGHT_ABOVE", 0)  # force the streaming reader
    big = tool.unit_records(unit, ["row", "state/checkpoint"])
    assert big["row"] == row and big["_status"] == "complete"


# --------------------------------------------------------------------------- review fixes (2026-12-01)


def tied_core():
    """Cases 0 and 1 are duplicates with different labels and equal biases: their scores tie exactly at the first
    (top_k = 1) place; ``model.retrieve`` keeps what ``torch.topk`` keeps (as tests/test_t1_fixes_20261126.py)."""
    from model.common.core import CoreConfig, build_model
    X = torch.tensor([[1.0, 1.0], [1.0, 1.0], [5.0, 5.0], [-5.0, 5.0], [0.5, 1.5]])
    y = torch.tensor([0, 1, 0, 1, 0])
    model = build_model(X, y, CoreConfig(task_type="classification", top_k=1, pre_topk_mask=True, tau=.5, seed=0), 2)
    with torch.no_grad():
        model.biases.fill_(0.0)
    return model.eval(), torch.tensor([[0.0, 0.0], [0.2, 0.1], [1.0, 1.2]]), torch.tensor([0, 0, 1])


def retrieve_prediction(model, xq, mask):
    n = model.case_count()
    with torch.no_grad():
        r = model.retrieve(xq[None], exclude_identical=False, case_mask=torch.as_tensor(mask))
    w = torch.zeros(n, dtype=torch.float64)
    w[r["case_indices"]] = r["weights"][0].double()
    p = (w @ model.labels[:n].double().view(n, -1)).numpy()
    return p / max(p.sum(), 1e-12)


def test_pre_topk_deletion_follows_model_retrieve_with_exact_ties():
    model, Xq, yq = tied_core()
    eng = ActivationEngine(model, Xq, yq)
    assert eng.Z_select is not None and eng.topk == 1
    n = model.case_count()
    order = fa.score_order(eng.Z)
    for m in (1, 2, 3):
        Pr = fa.masked_rows_predict(eng, remove_idx=order[:, :m])
        Pk = fa.masked_rows_predict(eng, keep_idx=order[:, :m])
        for i in range(len(Xq)):
            rem = np.ones(n, dtype=bool)
            rem[order[i, :m]] = False
            np.testing.assert_allclose(Pr[i], retrieve_prediction(model, Xq[i], rem), atol=1e-6)
            np.testing.assert_allclose(Pk[i], retrieve_prediction(model, Xq[i], ~rem), atol=1e-6)
    # the tie matters: the engine's own (score, slot) rule would keep the other duplicate
    own = ActivationEngine.__new__(ActivationEngine)
    own.__dict__.update(eng.__dict__)
    own.Z_select = None
    assert np.abs(fa.masked_rows_predict(own) - fa.masked_rows_predict(eng)).max() > 0.5


def test_aopc_over_m_up_to_k():
    rng = np.random.default_rng(3)
    eng = ActivationEngine.from_arrays(rng.normal(size=(10, 30)) * 2, rng.integers(0, 2, 30), rng.integers(0, 2, 10),
                                       top_k=5, num_classes=2)
    m = fa.deletion_metrics(eng, {"act": fa.score_order(eng.Z)}, ms=(1, 2, 5, 10, 20), k=5)
    assert m["act_aopc_comp_lek"] == pytest.approx(np.mean([m["act_comp_m1"], m["act_comp_m2"], m["act_comp_m5"]]))
    assert m["act_aopc_comp"] == pytest.approx(np.mean([m[f"act_comp_m{x}"] for x in (1, 2, 5, 10, 20)]))
    # keeping the top m >= k cases by score under the pre-top-k mask leaves the prediction unchanged
    assert m["act_suff_m5"] == pytest.approx(0.0, abs=1e-12) and m["act_suff_m10"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(fa.deletion_metrics(eng, {"act": fa.score_order(eng.Z)}, ms=(1,))["act_aopc_comp_lek"])


def test_split_check_and_same_state():
    import t1_faithfulness as tool
    from model.t1 import records

    class D:
        meta = {"split_indices": {"train": [3, 1], "validation": [0], "test": [2], "maintenance": []}}
    man = records.ordered({"task": {"split_indices": {"train": [3, 1], "validation": [0], "test": [2],
                                                       "maintenance": []}}})
    assert tool.split_check(D, man) == "equal"
    assert tool.split_check(D, records.ordered({"task": {}})) == "not_recorded"
    bad = records.ordered({"task": {"split_indices": {"train": [1, 3], "validation": [0], "test": [2]}}})
    with pytest.raises(AssertionError, match="train"):
        tool.split_check(D, bad)
    model, _, _ = tied_core()
    st = {k: v.clone() for k, v in model.state_dict().items()}
    assert tool.same_state(model, st)
    st["biases"] = st["biases"] + 1.0
    assert not tool.same_state(model, st)


def test_chunked_frame_scan_finds_records_in_big_frames(tmp_path, monkeypatch):
    """Frames above SCAN_CHUNK are searched in chunks; a needle split across a chunk border is still found."""
    import t1_faithfulness as tool
    from model.common import tracking as tr
    from model.t1 import records
    monkeypatch.setenv("NNKNN_IGNORE_BUSY", "1")
    key = records.key("smoke_faith", "e", "d", "c", "s2")
    row = {"dataset": "d", "seed": 2, "test_rmse_pre": 0.5}
    with tr.open_run(key, config={"fixture": "faith2"}, root=tmp_path) as run:
        run.log_records("retrieval_events", [{"query_index": i, "x": [0.25] * 50} for i in range(400)])
        run.log_record("row", records.ordered(row))
    unit = tr.unit_dir(key, tmp_path)
    ref = tool.light_records(unit, ["row"])
    for chunk in (7, 64, 1000):
        monkeypatch.setattr(tool, "SCAN_CHUNK", chunk)
        got = tool.light_records(unit, ["row"])
        assert got["_status"] == "complete" and records.unordered(got["row"]) == row == records.unordered(ref["row"])


def test_resume_reuses_only_lines_with_the_same_settings(tmp_path, monkeypatch):
    import json
    import t1_faithfulness as tool
    calls = []

    def fake_data(cfg, seed):
        calls.append(seed)
        raise RuntimeError("stop after the resume decision")
    monkeypatch.setattr(tool, "data_for", fake_data)
    out = tmp_path / "out"
    (out / "units").mkdir(parents=True)
    dest = out / "units" / "allcaseF__iris.jsonl"
    old = {"seed": 50, "status": "ok", "max_queries": 2000, "n_random": 10}
    dest.write_text("\n".join(json.dumps({**old, "model": m}) for m in ("core", "F")) + "\n")
    job = (str(tmp_path), "allcaseF", "iris", (50,), 2000, 10, str(out))
    tool.run_job(job)
    assert calls == []  # same settings: reused
    tool.run_job((str(tmp_path), "allcaseF", "iris", (50,), 500, 10, str(out)))
    assert calls == [50]  # other max_queries: not reused
    last = [json.loads(x) for x in dest.read_text().splitlines()][-2:]
    assert all(x["status"] == "error" for x in last)
