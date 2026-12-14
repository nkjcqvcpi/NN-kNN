"""Stage 1 round 6 of the SOTA-gap plan (DECLARATION section 16: family ``nnknn_bea`` = ``nnknn_be`` plus a jointly
trained adaptation network, arm ``bea``) on small synthetic data; no dataset or recorded run is read (exploratory,
our choice, not a PI decision). Tolerances are numerical, never bitwise."""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json

import numpy as np
import pytest
import torch

from test_t1_sota_stage1_20261213 import CLS, REG, _gd, _quiet, _small, _split, fake  # noqa: F401
from test_t1_sota_stage1_r3_20261213 import FROZEN_SHA256
from test_t1_sota_stage2_20261214 import BE_PFN
from test_t1_sota_stage2_r5_20261214 import BE_EVAL, R5

from model.common import tracking
from model.common.artifacts import config_id
from model.t1 import nnknn_wide2 as w2
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1
from tools import t1_sota_stage2 as s2

MNCA = dict(dim=16, d_block=24, n_blocks=1, dropout=0.0, temperature=1.0, sample_rate=1.0, lr=3e-3,
            weight_decay=2e-4, n_frequencies=6, frequency_scale=0.05, d_embedding=4)
BE = dict(w2.parity_params(MNCA), dropout=0.1, sample_rate=0.5, members=4)
BEA = dict(BE, **w2.ADAPT_FIXED)
TASKS = ["classification", "regression"]


def _pair(monkeypatch, task, n=90, seed=3, **change):
    """(split, be model, bea model) built with the same seed and the same be parameters."""
    full = _split(monkeypatch, task, n=n)
    d = _gd(full)
    be = w2.build(dict(BE, **change), d, seed, "cpu", w2.BE)
    bea = w2.build(dict(BEA, **change), d, seed, "cpu", w2.BEA)
    return full, be, bea


def _step(model, b, cand, seed=0):
    torch.manual_seed(seed)
    return model.step_extras(w2.step_retrieval(model, model.cases_in, b, cand, queries_are_candidates=True))


def _fit(monkeypatch, task, epochs=4, n=90, params=BEA):
    full = _split(monkeypatch, task, n=n)
    model, info = w2.fit(dict(params), _gd(full), 3, epochs, 10, family=w2.BEA, device="cpu")
    return full, model, info


def _batch(model, seed=0, size=12, rate=0.5):
    g = torch.Generator().manual_seed(seed)
    n = model.case_count()
    b = torch.randperm(n, generator=g)[:size]
    return b, torch.cat([b, w2.mnca_extra(n, b, rate, g)])


# --------------------------------------------------------------------------- step 0: bea equals be


@pytest.mark.parametrize("task", TASKS)
def test_step0_bea_equals_be_on_the_same_weights(monkeypatch, task):
    full, be, bea = _pair(monkeypatch, task)
    enc_be, enc_bea = be.encoder.state_dict(), bea.encoder.state_dict()
    assert enc_be.keys() == enc_bea.keys()
    for k in enc_be:
        assert torch.allclose(enc_be[k].float(), enc_bea[k].float(), atol=1e-7), k   # the same initial encoder
    assert torch.count_nonzero(bea.delta[3].weight) == 0 and torch.count_nonzero(bea.delta[3].bias) == 0
    p_be, p_bea = w2.predict(be, full.X_val), w2.predict(bea, full.X_val)
    assert p_be.shape == p_bea.shape and np.allclose(p_be, p_bea, atol=1e-5)
    # one training step on the same batch and candidates (same dropout masks in the encoder): the same loss
    be.train()
    bea.train()
    b, cand = _batch(be)
    l_be, _ = w2.task_loss(be, _step(be, b, cand), full.y_train[b])
    l_bea, _ = w2.task_loss(bea, _step(bea, b, cand), full.y_train[b])
    assert float(l_bea.detach()) == pytest.approx(float(l_be.detach()), rel=1e-4, abs=1e-6)


def test_classification_scale_reproduces_the_one_hot_vote():
    a = w2.ADAPT_FIXED["adapt_scale"]
    assert a == pytest.approx(-np.log(1e-7))
    for C in (2, 3, 10, 26):
        c0 = torch.softmax(a * torch.eye(C), -1)
        off = float(c0[0, 1])
        assert off <= 1e-7 * (1 + 1e-6)
        # (C - 1) x 1e-7 at most, plus float32 rounding of the diagonal (a few ulp of 1.0, 1.2e-7 each)
        assert float((c0 - torch.eye(C)).abs().max()) <= (C - 1) * 1e-7 + 5e-7


# --------------------------------------------------------------------------- gradients and the optimiser


@pytest.mark.parametrize("task", TASKS)
def test_gradients_reach_delta_and_training_moves_it(monkeypatch, task):
    full, _, bea = _pair(monkeypatch, task)
    bea.train()
    b, cand = _batch(bea)
    loss, _ = w2.task_loss(bea, _step(bea, b, cand), full.y_train[b])
    loss.backward()
    g_last = bea.delta[3].weight.grad
    assert g_last is not None and float(g_last.abs().sum()) > 0          # the zero last layer gets a gradient
    assert float(bea.delta[0].weight.grad.abs().sum()) == 0              # nothing flows through W2 = 0 yet
    opt = w2.make_optimizer(bea, bea.spec["params"])
    ids = {id(t) for g in opt.param_groups for t in g["params"]}
    assert all(id(t) in ids for t in bea.delta.parameters())             # trained with the encoder's AdamW group
    assert len(opt.param_groups) == 1
    _, model, info = _fit(monkeypatch, task, epochs=4)
    assert float(model.delta[3].weight.detach().abs().sum()) > 0
    assert all(0 < h["adapted_mass"] <= 1 + 1e-6 for h in info["history"])
    with torch.no_grad():
        r = model.retrieve(full.X_val)
        plain = (r["member_weights"] @ model.base_contributions(model.labels)).mean(0)
    if task == "regression":   # the adaptation changes the prediction after a few epochs
        assert not torch.allclose(r["prediction"], plain, atol=1e-6)
    # classification: delta must grow to the order of a = 16.1 before a vote moves (DECLARATION 16.2); after a few
    # steps the change of a predicted probability is below float32 resolution, so only the moved weights are checked


def test_be_training_loop_and_optimizer_unchanged(monkeypatch):
    """The hooks are no-ops for be: one optimiser group of the encoder's parameters only, no extra history key."""
    full = _split(monkeypatch, "regression")
    model, info = w2.fit(dict(BE), _gd(full), 3, 2, 10, family=w2.BE, device="cpu")
    opt = w2.make_optimizer(model, model.spec["params"])
    assert [len(g["params"]) for g in opt.param_groups] == [len(list(model.encoder.parameters()))]
    assert "adapted_mass" not in info["history"][0] and type(model) is w2.WideCBR2
    assert w2.model_class(w2.BE) is w2.WideCBR2 and w2.model_class(w2.BEA) is w2.AdaptiveCBR


# --------------------------------------------------------------------------- named cases, explicit adaptation


@pytest.mark.parametrize("task", TASKS)
def test_retrieve_contributions_sum_to_the_prediction(monkeypatch, task):
    full, model, info = _fit(monkeypatch, task, epochs=3, n=120)
    with torch.no_grad():
        r = model.retrieve(full.X_test, contributions=True)
    w, c = r["weights"], r["contributions"]
    assert c.shape == (len(full.y_test), model.case_count(), model.labels.shape[1])
    assert torch.allclose((w[..., None] * c).sum(1), r["prediction"], atol=1e-5)
    assert np.allclose(r["prediction"].numpy(), w2.predict(model, full.X_test), atol=1e-5)
    c0 = model.base_contributions(model.labels)
    if task == "classification":
        assert torch.allclose(c.sum(-1), torch.ones(c.shape[:2]), atol=1e-5) and torch.all(c >= 0)
    # a case no member adapts keeps its label as its contribution
    adapted = torch.zeros(w.shape, dtype=torch.bool)
    K = min(model.topk, model.case_count())
    idx = r["member_weights"].topk(K, dim=-1).indices
    for j in range(model.members):
        adapted.scatter_(1, idx[j], True)
    assert torch.allclose(c[~adapted], c0.expand_as(c)[~adapted], atol=1e-6)
    # state round trip
    back = w2.from_state(dict(model_state=model.state_dict(), info=info))
    assert isinstance(back, w2.AdaptiveCBR)
    assert np.allclose(w2.predict(back, full.X_test), w2.predict(model, full.X_test), atol=1e-6)


def test_top_k_restriction_adds_the_remaining_mass_with_zero_delta(monkeypatch):
    """With K below the number of cases, only each member's top-K cases are adapted; the rest contribute y_i."""
    full, model, _ = _fit(monkeypatch, "regression", epochs=3, params=dict(BEA, adapt_topk=5))
    with torch.no_grad():
        r = model.retrieve(full.X_val, contributions=True)
        wk = r["member_weights"]
        tw, idx = wk.topk(5, dim=-1)
        u, v = model._parts(r["member_query_features"], r["member_case_features"])
        adapted = model._adapted(u, v, idx, model.labels)                     # [k, B, 5, 1]
        member = wk @ model.labels + (tw[..., None] * (adapted - model.labels[idx])).sum(-2)
    assert torch.allclose(member.mean(0), r["prediction"], atol=1e-6)
    assert torch.all(r["adapted_mass"] < 1)


def test_linear_split_equals_the_layer_on_the_concatenation(monkeypatch):
    _, _, bea = _pair(monkeypatch, "regression")
    torch.nn.init.normal_(bea.delta[3].weight)
    bea.eval()
    g = torch.Generator().manual_seed(1)
    q, c = torch.randn(3, 4, 16, generator=g), torch.randn(3, 7, 16, generator=g)
    idx = torch.randint(0, 7, (3, 4, 5), generator=g)
    with torch.no_grad():
        u, v = bea._parts(q, c)
        mine = bea._adapted(u, v, idx, torch.zeros(7, 1))
        hc = c[torch.arange(3)[:, None, None], idx]                              # [3, 4, 5, 16]
        hq = q[:, :, None, :].expand_as(hc)
        ref = bea.delta(torch.cat([hq - hc, hq, hc], dim=-1))
    assert torch.allclose(mine, ref, atol=1e-5)


# --------------------------------------------------------------------------- masks identical to be


@pytest.mark.parametrize("task", TASKS)
def test_candidate_and_eligibility_masks_identical_to_be(monkeypatch, task):
    full, be, bea = _pair(monkeypatch, task)
    be.train()
    bea.train()
    for seed in range(5):
        b, cand = _batch(be, seed=seed, rate=0.3 + 0.1 * seed)
        r_be, r_bea = _step(be, b, cand), _step(bea, b, cand)
        assert torch.equal(r_be["excluded"], r_bea["excluded"])
        own = cand[None, :] == b[:, None]
        assert torch.equal(r_bea["excluded"], own)
        assert torch.allclose(r_be["weights"], r_bea["weights"], atol=1e-6)
        assert torch.all(r_bea["weights"][:, own] == 0)              # a query never retrieves itself in training
        m = bea.mixture(r_bea["weights"], r_bea["query_features"], r_bea["case_features"], bea.labels[cand])
        hit = cand[m["top_index"]] == b[None, :, None]                # own case among a member's top-K ...
        assert torch.all(m["top_weights"][hit] == 0)                  # ... only with weight 0
    bea.eval()
    ids = torch.tensor([0, 5, 9, 17])
    with torch.no_grad():
        rr = bea.retrieve(full.X_train[ids], query_case_ids=ids, contributions=True)
    assert torch.all(rr["weights"][torch.arange(4), ids] == 0)
    assert torch.allclose((rr["weights"][..., None] * rr["contributions"]).sum(1), rr["prediction"], atol=1e-5)


# --------------------------------------------------------------------------- chunking


@pytest.mark.parametrize("task", TASKS)
def test_chunked_and_unchunked_agree(monkeypatch, task):
    full, model, _ = _fit(monkeypatch, task, epochs=3, n=120, params=dict(BEA, dropout=0.0))
    with torch.no_grad():
        whole = w2.predict(model, full.X_val)
        r_whole = model.retrieve(full.X_val, contributions=True)
    monkeypatch.setattr(w2, "DELTA_ELEMENTS", 1)        # one query row per adaptation chunk
    monkeypatch.setattr(w2, "EVAL_ELEMENTS", 50)        # one query row per evaluation chunk
    model._case_cache = None
    assert model.eval_rows() == 1 and model._chunk_rows(model.members, 256) == 1
    with torch.no_grad():
        chunked = w2.predict(model, full.X_val)
        r_chunk = model.retrieve(full.X_val, contributions=True)
    assert np.allclose(chunked, whole, atol=1e-5)
    assert torch.allclose(r_chunk["contributions"], r_whole["contributions"], atol=1e-5)
    # training: the checkpointed chunks give the loss and gradient of one pass
    model.train()
    b, cand = _batch(model)
    grads = []
    for elements in (1, 1 << 30):
        monkeypatch.setattr(w2, "DELTA_ELEMENTS", elements)
        model.zero_grad()
        loss, _ = w2.task_loss(model, _step(model, b, cand), full.y_train[b])
        loss.backward()
        grads.append((float(loss.detach()), model.delta[3].weight.grad.clone(), model.delta[0].weight.grad.clone(),
                      model.encoder.linear.weight.grad.clone()))
    assert grads[0][0] == pytest.approx(grads[1][0], rel=1e-5, abs=1e-7)
    for a, b_ in zip(grads[0][1:], grads[1][1:]):
        assert torch.allclose(a, b_, atol=1e-5, rtol=1e-4)


# --------------------------------------------------------------------------- configurations and files


def test_bea_draws_equal_be_draws():
    be = s1.arm_entries("be")
    bea = s1.arm_entries("bea")
    assert len(bea) == 32
    for e, f in zip(bea, be):
        assert {k: v for k, v in e["params"].items() if k not in w2.ADAPT_FIXED} == f["params"]
        assert {k: e["params"][k] for k in w2.ADAPT_FIXED} == w2.ADAPT_FIXED
        assert e["paired_with"] == f["cid"] and e["cid"] == config_id(e["params"]) != f["cid"]
        w2.check_parameters(e["params"], w2.BEA)
    assert [c for c, _ in s1.declared("bea")] == [e["cid"] for e in bea]
    doc = json.loads((tsg.PACK / s1.STAGE1_DIR / "bea.json").read_text())
    assert doc["family"] == "nnknn_bea" and doc["round"] == 6 and doc["declaration"].endswith("#16")
    assert doc["tasks"] == list(sg.FOCUS_GUARD) and doc["dev_seeds"] == list(sg.DEV_SEEDS)
    a = s1.ARMS["bea"]
    assert (a["family"], a["stage"], a["kind"], a["device"]) == ("nnknn_bea", "s1", "screen", "cuda")
    assert "bea" in s1.GPU_ARMS and "bea" not in s1.ROUND1_ARMS + s1.ROUND2_ARMS


def test_parameter_checks():
    with pytest.raises(ValueError):
        w2.check_parameters(dict(BEA, cls_loss="exact"), w2.BEA)
    with pytest.raises(ValueError):
        w2.check_parameters(dict(BE), w2.BEA)                 # the adaptation settings are required
    with pytest.raises(ValueError):
        w2.check_parameters(dict(BEA), w2.BE)                 # and belong to nnknn_bea only
    with pytest.raises(ValueError):
        w2.check_parameters(dict(BEA, adapt_topk=0), w2.BEA)
    assert w2.adapt_width(w2.check_parameters(dict(BEA), w2.BEA)) == 3   # round(0.125 x 24)
    assert {w2.adapt_width(p) for _, p in s1.declared("bea")} <= {32, 64, 128}


def test_existing_hashes_and_files_unchanged():
    for name, sha in dict(FROZEN_SHA256, **{"be_pfn.json": BE_PFN}).items():
        path = tsg.PACK / s1.STAGE1_DIR / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
    be_eval = tsg.PACK / s2.STAGE2_DIR / "be_eval.json"
    assert hashlib.sha256(be_eval.read_bytes()).hexdigest() == BE_EVAL
    assert set(s1.config_files()) == {tsg.PACK / s1.STAGE1_DIR / n for n in FROZEN_SHA256} | {
        tsg.PACK / s1.STAGE1_DIR / "be_pfn.json"}           # the round 1-3 set, as pinned before
    files = s1.config_files(rounds=s1.ALL_ROUNDS)
    bea = tsg.PACK / s1.STAGE1_DIR / "bea.json"
    assert set(files) == set(s1.config_files()) | {bea}
    for path, text in files.items():
        assert path.read_text() == text, path.name
    assert set(s2.config_files(rounds=(4, 5))) == {tsg.PACK / s2.STAGE2_DIR / f"{a}.json" for a in ("be_eval",) + R5}
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0


# --------------------------------------------------------------------------- the driver


def test_job_lines_and_timing(fake, monkeypatch):
    line = s1.job_lines("bea")
    assert len(line) == 1 and line[0]["argv"][-2:] == ["--device", "cuda"]
    argv = line[0]["argv"]
    assert argv[argv.index("--arm") + 1] == "bea" and argv[argv.index("--tasks") + 1:][:16] == list(sg.FOCUS_GUARD)
    be = s1.job_lines("be")[0]
    assert be["est_seconds"] < line[0]["est_seconds"] < be["est_seconds"] * s1.BEA_COST
    assert len(s1.job_lines("bea", timing=True)) == 2
    monkeypatch.setattr(s1, "TIMING_TASK", REG)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        rows = s1.run_timing("s1_t6", "bea", "cpu", 2)
    assert len(rows) == 3 and all(r["family"] == "nnknn_bea" and r["seconds_per_epoch"] > 0 for r in rows)


def test_end_to_end_and_summary_rows(fake, monkeypatch, tmp_path):
    _small(monkeypatch, n=2)
    study = "s1_r6"
    tasks = [CLS, REG]
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("be", "bea"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
        with pytest.raises(SystemExit, match="development seeds"):
            tsg.main(["run", "--arm", "bea", "--study", study, "--tasks", REG, "--seeds", "50"])
    cid = s1.declared("bea")[0][0]
    u = tracking.load_unit(s1.screen_key(study, "bea", REG, cid, 21), config=None, arrays=True)
    model = s1.screen_model("bea", u)
    assert isinstance(model, w2.AdaptiveCBR)
    data = fake.load(REG, 21)
    assert np.allclose(w2.predict(model, data.X_val), u.array("validation_prediction"), atol=1e-5)
    row = records.unordered(u.record("row"))
    assert row["family"] == "nnknn_bea" and row["early_stop_rows"] == "A"
    out = tmp_path / "res"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        s1.summarize(study, out, tasks=tasks)
    comps = list(csv.DictReader(open(out / "comparisons.csv")))
    by = {(c["A"], c["B"], c["scope"]): c for c in comps}
    rule = [c for c in comps if c["A"] == "bea" and c["B"] == "be"]
    assert len(rule) == 3
    main = next(c for c in rule if c["scope"].startswith("16 rule"))
    assert main["tasks"] == "2" and main["verdict"] in ("keep", "H7 not supported") and main["threshold"] == "0.98"
    sec = next(c for c in rule if "regression" in c["scope"])
    assert sec["tasks"] == "1" and sec["verdict"] in ("helps on regression", "not shown")
    cls = next(c for c in rule if "classification" in c["scope"])
    assert cls["tasks"] == "1" and cls["verdict"] == "-"
    for t in ("top5", "selAB_top5"):
        same = [c for c in comps if c["A"] == f"bea_{t}" and c["B"] == f"be_{t}"]
        assert same and same[0]["tasks"] == "2"
        assert any(c["A"] == f"bea_{t}" and c["B"] == "tabpfn8_B" for c in comps)
    assert any(k[0] == "bea" and k[1] == "mnca_s1" for k in by)
    choices = list(csv.DictReader(open(out / "choices.csv")))
    assert {"bea", "bea_top5", "bea_selAB_top5"} <= {r["arm"] for r in choices}
    assert "Round 6" in (out / "summary.md").read_text()
