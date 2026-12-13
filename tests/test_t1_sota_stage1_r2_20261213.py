"""Stage 1 round 2 of the SOTA-gap plan (model/t1/nnknn_wide2.py: ``nnknn_wide2`` and ``nnknn_be``; the arms wide2,
wide2_par, mnca_s1, be, wide2_rf, be_rf of tools/t1_sota_stage1.py) on small synthetic data; no dataset or recorded
run is read (exploratory, our choice, not a PI decision)."""
from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from test_t1_sota_stage1_20261213 import CLS, REG, _gd, _quiet, _small, _split, fake  # noqa: F401

from model.common import tracking
from model.t1 import allcase_pair_adapter as adapter
from model.t1 import modernnca_baseline as mb
from model.t1 import native_baselines as nb
from model.t1 import nnknn_wide2 as w2
from model.t1 import records
from model.t1 import sota_gap as sg
from tools import t1_sota_gap as tsg
from tools import t1_sota_stage1 as s1

MNCA = dict(dim=16, d_block=24, n_blocks=1, dropout=0.0, temperature=1.0, sample_rate=1.0, lr=3e-3,
            weight_decay=2e-4, n_frequencies=6, frequency_scale=0.05, d_embedding=4)
W2 = dict(w2.parity_params(MNCA), dropout=0.1, sample_rate=0.5)
BE = dict(W2, members=4)
# round-1 files (plan.json and the five round-1 arms) as committed at b9598cc: frozen, recorded units depend on them
ROUND1_SHA256 = {
    "plan.json": "b693d5ee353f53116f80b4696b193f843926f486ed10d8552ca7be4733be7ce6",
    "ac.json": "12755d2cf39f3f5aca832b2004a6b5218c44108791267cb165747dfd29a05517",
    "ac_hyg.json": "9c0024ddae9a15c44b53950c5774633df1300a925ac0449bbee3031ea79283a7",
    "acd.json": "d3b08b506a5f5918973af07926e27653ea080e1e5a8749f6ad54a00f14bb7161",
    "wide.json": "eecb764129e1898d2dea7ff8f8fc76e54a498cf10ee03661178d96415c99cc4d",
    "wide_fact.json": "657afeb5905c1179cddead67d0186fc562e6734efa1a0f3a7018b1f69584e156",
}


def _fit(monkeypatch, task, params=W2, family=w2.FAMILY, epochs=3, patience=10, n=90):
    full = _split(monkeypatch, task, n=n)
    model, info = w2.fit(dict(params), _gd(full), 3, epochs, patience, family=family, device="cpu")
    return full, model, info


# --------------------------------------------------------------------------- the prediction rule


@pytest.mark.parametrize("family,params", [(w2.FAMILY, W2), (w2.BE, BE)])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_output_is_a_convex_combination_of_stored_labels(monkeypatch, task, family, params):
    full, model, _ = _fit(monkeypatch, task, params, family, epochs=2)
    pred = w2.predict(model, full.X_test)
    with torch.no_grad():
        r = model.retrieve(full.X_test)
    w = r["weights"]
    assert torch.all(w >= 0) and torch.allclose(w.sum(1), torch.ones(len(w)), atol=1e-6)
    assert np.allclose(pred, (w @ model.labels).numpy(), atol=1e-6)
    assert torch.allclose(torch.softmax(r["scores"] / model.tau, 1), w, atol=1e-5)
    if task == "classification":
        assert np.all(pred >= 0) and np.allclose(pred.sum(1), 1.0, atol=1e-6)
    else:
        y = full.y_train.numpy()
        assert pred.min() >= y.min() - 1e-6 and pred.max() <= y.max() + 1e-6


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_ensemble_mean_attention_sums_to_one_and_gives_the_prediction(monkeypatch, task):
    full, model, _ = _fit(monkeypatch, task, BE, w2.BE, epochs=2)
    assert model.members == 4
    with torch.no_grad():
        r = model.retrieve(full.X_val)
    wk = r["member_weights"]
    assert wk.shape == (4, len(full.y_val), model.case_count())
    assert torch.allclose(wk.sum(-1), torch.ones(4, len(full.y_val)), atol=1e-6)     # each member's own attention
    assert torch.allclose(r["weights"], wk.mean(0), atol=1e-7)                        # the mean attention ...
    assert torch.allclose(r["weights"].sum(1), torch.ones(len(full.y_val)), atol=1e-6)  # ... sums to 1
    members = torch.stack([wk[j] @ model.labels for j in range(4)])                  # member predictions
    pred = torch.as_tensor(w2.predict(model, full.X_val))
    assert torch.allclose(pred, members.mean(0), atol=1e-6)                           # their mean ...
    assert torch.allclose(pred, r["weights"] @ model.labels, atol=1e-6)               # ... = mean-attention labels
    assert not torch.allclose(wk[0], wk[1])                                           # the adapters differ


def test_ensemble_loss_is_the_mean_of_member_losses(monkeypatch):
    full, model, _ = _fit(monkeypatch, "classification", dict(BE, cls_loss="exact"), w2.BE, epochs=1)
    model.train()
    n = model.case_count()
    b = torch.arange(10)
    cand = torch.cat([b, torch.arange(10, n)])
    r = w2.step_retrieval(model, model.cases_in, b, cand, queries_are_candidates=True)
    loss, _ = w2.task_loss(model, r, full.y_train[b])
    per = []
    for j in range(model.members):
        rj = dict(r, logits=r["logits"][j:j + 1], weights=r["weights"][j:j + 1])
        per.append(w2.task_loss(model, rj, full.y_train[b])[0])
    assert float(loss.detach()) == pytest.approx(float(torch.stack(per).detach().mean()), rel=1e-6)


# --------------------------------------------------------------------------- own-case exclusion


@pytest.mark.parametrize("sampling,encode", [("mnca", "separate"), ("mnca", "joint"), ("uniform", "joint"),
                                             ("uniform", "separate")])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_own_case_gets_zero_weight_in_training_and_retrieval(monkeypatch, task, sampling, encode):
    p = dict(W2, sampling=sampling, encode=encode, batch_size=16 if sampling == "uniform" else None)
    full, model, _ = _fit(monkeypatch, task, p, epochs=1)
    model.train()
    n = model.case_count()
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        b = torch.randperm(n, generator=g)[:8]
        if sampling == "mnca":
            cand = torch.cat([b, w2.mnca_extra(n, b, 0.5, g)])
        else:
            cand = torch.randperm(n, generator=g)[:n // 2]
        r = w2.step_retrieval(model, model.cases_in, b, cand, queries_are_candidates=sampling == "mnca")
        own = cand[None, :] == b[:, None]
        assert torch.all(r["weights"][:, own] == 0)
        assert torch.all(r["excluded"] == own)
        assert torch.allclose(r["weights"].sum(-1), torch.ones_like(r["weights"].sum(-1)), atol=1e-6)
        assert torch.isfinite(w2.task_loss(model, r, full.y_train[b])[0])
    if sampling == "mnca":   # ModernNCA's extra candidates lie outside the batch
        e = w2.mnca_extra(n, b, 0.5, g)
        assert len(e) == int((n - len(b)) * 0.5) and not set(e.tolist()) & set(b.tolist())
    model.eval()
    ids = torch.tensor([0, 5, 9, 17])
    with torch.no_grad():
        rr = model.retrieve(full.X_train[ids], query_case_ids=ids)
    assert torch.all(rr["weights"][torch.arange(4), ids] == 0)


# --------------------------------------------------------------------------- BatchNorm modes for candidate encoding


def test_batch_norm_modes_of_candidate_encoding(monkeypatch):
    full, model, _ = _fit(monkeypatch, "classification", dict(W2, dropout=0.0), epochs=2)
    enc = model.encoder
    bns = [m for m in enc.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    assert len(bns) == 2   # one MLP block's BN + the final BN
    # eval: stored cases and queries use the running statistics, the cache equals a fresh eval-mode encoding
    model.eval()
    with torch.no_grad():
        c1 = model.case_embeddings()
        assert model._case_cache is not None
        ref = copy.deepcopy(enc).eval()(model.cases_in)
        assert torch.allclose(c1, ref, atol=1e-6)
        q = model.retrieve(full.X_train[:5])["query_features"]
        assert torch.allclose(q, ref[0, :5], atol=1e-5)   # one row alone gets the same embedding as among all
    before = [b.running_mean.clone() for b in bns]
    model.train()
    assert model._case_cache is None   # train() clears the cache
    # train, separate passes: the queries' batch statistics come from the batch rows alone, the extra candidates'
    # from the extra rows alone, and each pass updates the running statistics (two updates per step)
    n = model.case_count()
    b, extra = torch.arange(12), torch.arange(12, n)
    snap = copy.deepcopy(enc)
    counts = [int(x.num_batches_tracked) for x in bns]
    r = w2.step_retrieval(model, model.cases_in, b, torch.cat([b, extra]), queries_are_candidates=True)
    alone_q = copy.deepcopy(snap).train()(model.cases_in[b])
    alone_e = copy.deepcopy(snap).train()(model.cases_in[extra])
    d_ref = torch.cdist(alone_q[0], torch.cat([alone_q[0], alone_e[0]]))
    assert torch.allclose(r["distances"][0], d_ref, atol=1e-3)
    assert [int(x.num_batches_tracked) for x in bns] == [c + 2 for c in counts]
    assert any(not torch.allclose(x.running_mean, y) for x, y in zip(bns, before))
    # joint: one pass over batch and candidates, one update
    model.spec["params"]["encode"] = "joint"
    counts = [int(x.num_batches_tracked) for x in bns]
    w2.step_retrieval(model, model.cases_in, b, torch.cat([b, extra]), queries_are_candidates=True)
    assert [int(x.num_batches_tracked) for x in bns] == [c + 1 for c in counts]


def test_no_final_batch_norm_without_blocks_under_the_mnca_rule():
    p = w2.check_parameters(dict(W2, n_blocks=0))
    enc = w2.Encoder2(5, 5, p, None, 0)
    assert enc.norm is None and not enc.has_batch_norm
    enc = w2.Encoder2(5, 5, dict(p, final_norm="always"), None, 0)
    assert isinstance(enc.norm, torch.nn.BatchNorm1d)


@pytest.mark.parametrize("columns", [4, 5, 6, 7, 30])
def test_ensemble_adapter_sign_rows_are_distinct(columns):
    g = torch.Generator().manual_seed(11)
    for members in (8, 16):
        a = w2._adapter_signs(members, [3] * columns, g)
        assert a.shape == (members, 3 * columns) and set(a.unique().tolist()) <= {-1.0, 1.0}
        rows = a[:, ::3]
        assert torch.equal(a, torch.repeat_interleave(rows, 3, dim=1))   # one sign per chunk
        assert len({tuple(r.tolist()) for r in rows}) == members
    assert w2._adapter_signs(16, [1, 1, 1], g).shape == (16, 3)   # 8 patterns < 16 members: repeats allowed


@pytest.mark.parametrize("n", [5, 37, 300, 1024, 1025, 2049, 3977])
@pytest.mark.parametrize("rate", [0.2, 0.5, 0.8])
def test_epoch_loop_batches_and_candidates_match_modernnca(n, rate):
    """The mnca sampling of nnknn_wide2 draws ModernNCA's batch count, batch sizes and candidate-subsample sizes."""
    g = torch.Generator().manual_seed(5)
    ours = w2.mnca_batches(n, g)
    k = mb.batch_count(n)
    assert len(ours) == k
    assert sorted(len(b) for b in ours) == sorted(len(b) for b in mb.batches(n, k))
    assert sorted(torch.cat(ours).tolist()) == list(range(n))
    extras = []
    for b in ours:
        extra = w2.mnca_extra(n, b, rate, g)
        pool = n - len(b)
        assert len(extra) == int(pool * rate)   # ModernNCA: retrival_size = int(data_size * sample_rate)
        assert not set(extra.tolist()) & set(b.tolist()) and len(set(extra.tolist())) == len(extra)
        extras.append(len(extra))
    assert min(extras) == mb.check_pool(n, k, dict(sample_rate=rate, n_blocks=0))


def test_epoch_loop_early_stopping_tolerance_matches_modernnca():
    """ModernNCA improves when val < best - 1e-9 and stops when bad > patience; nnknn_wide2's stop_metric loss too."""
    from model.t1 import nnknn_wide as nw
    best = 0.5
    assert nw.improved((best - 2e-9,), (best,)) and not nw.improved((best - 5e-10,), (best,))
    assert nw.improved((0.3,), None)
    assert w2.check_parameters(dict(W2))["stop_metric"] == "loss"
    assert nw.criterion_key(dict(loss=0.4, error=0.1), "loss") == (0.4,)


def test_epoch_loop_records_modernnca_batch_count(monkeypatch):
    full, model, info = _fit(monkeypatch, "regression", epochs=2, n=90)
    n = model.case_count()
    assert all(h["batches"] == mb.batch_count(n) for h in info["history"])


def test_grid_index_reads_a_recorded_trial_record():
    """grid_index on parameters as a trial record stores and reads them (ordered JSON round trip), also with ints
    drifted to floats."""
    for i, g in enumerate(s1.mnca_configs()):
        rec = records.unordered(json.loads(json.dumps(records.ordered(dict(parameters=g)))))
        assert s1.grid_index(dict(rec["parameters"])) == i
        drifted = {k: (float(v) if isinstance(v, int) and not isinstance(v, bool) else v) for k, v in g.items()}
        assert s1.grid_index(drifted) == i
    with pytest.raises(AssertionError, match="not a point of the grid"):
        s1.grid_index(dict(s1.mnca_configs()[0], lr=0.123456))


def test_lazy_bias_adam_moves_only_the_sampled_cases():
    b = torch.nn.Parameter(torch.zeros(10))
    opt = w2.LazyBiasAdam(b, 0.1)
    b.grad = torch.ones(10)
    opt.step(torch.tensor([1, 3]))
    assert b[1] < 0 and b[3] < 0 and torch.all(b[[0, 2, 4, 5, 6, 7, 8, 9]] == 0)
    b.grad = torch.zeros(10)
    moved = b.detach().clone()
    opt.step(torch.tensor([5]))
    assert torch.equal(b.detach()[[1, 3]], moved[[1, 3]])   # no momentum drift of cases outside the step


# --------------------------------------------------------------------------- parity with ModernNCA-q


def _pair(monkeypatch, task, n_blocks, seed=3):
    """A ModernNCA-q network and the nnknn_wide2 parity model with copied weights on the same quantile inputs."""
    full = _split(monkeypatch, task)
    d = _gd(full)
    params = dict(MNCA, n_blocks=n_blocks)
    pre = nb.QuantileNumeric(d["numeric_columns"], seed).fit(d["X_train"])
    Xq = pre.transform(d["X_train"])
    d_out = full.num_classes if task == "classification" else 1
    torch.manual_seed(seed)
    net = mb.ModernNCABaseline(mb.model_spec(params, Xq.shape[1], d_out, d["numeric_columns"]), Xq, d["y_train"])
    model = w2.build(w2.parity_params(params), d, seed, "cpu")
    assert torch.allclose(model.cases_in, Xq, atol=1e-6)   # the same quantile transform (same fit, same seed)
    w2.copy_from_modernnca(model, net.net)
    return full, d, pre, net, model


@pytest.mark.parametrize("n_blocks", [0, 1])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_parity_configuration_equals_modernnca_forward(monkeypatch, task, n_blocks):
    full, d, pre, net, model = _pair(monkeypatch, task, n_blocks)
    # evaluation: the same prediction on the validation rows
    ref = mb.predict(net, pre.transform(full.X_val))
    mine = w2.predict(model, full.X_val)
    assert np.allclose(mine.reshape(ref.shape), ref, atol=1e-4)
    # one training step: same batch, all rows outside it as candidates (sample_rate 1, no dropout): same loss, same
    # encoder gradient, same BatchNorm running statistics afterwards
    net.train()
    model.train()
    X, y = net.candidate_x, d["y_train"]
    n = len(y)
    b = torch.arange(0, n, 2)
    pool = torch.arange(1, n, 2)
    out = net.net(X[b], y[b], X[pool], y[pool], True)
    ref_loss = F.nll_loss(out, y[b]) if task == "classification" else F.mse_loss(out, y[b])
    r = w2.step_retrieval(model, model.cases_in, b, torch.cat([b, pool]), queries_are_candidates=True)
    loss, skipped = w2.task_loss(model, r, y[b])
    assert skipped == 0 and float(loss.detach()) == pytest.approx(float(ref_loss.detach()), rel=1e-4, abs=1e-6)
    ref_loss.backward()
    loss.backward()
    assert torch.allclose(model.encoder.linear.weight.grad, net.net.encoder.weight.grad, atol=1e-4, rtol=1e-3)
    if n_blocks:
        assert torch.allclose(model.encoder.norm.running_mean, net.net.post_encoder[-1].running_mean, atol=1e-5)
        assert int(model.encoder.norm.num_batches_tracked) == int(net.net.post_encoder[-1].num_batches_tracked) == 2


def test_parity_params_map_every_modernnca_parameter():
    p = w2.check_parameters(w2.parity_params(MNCA))
    assert {k: p[k] for k in w2.MNCA_EQUIVALENT} == w2.MNCA_EQUIVALENT
    assert p["tau"] == MNCA["temperature"] and p["d_block"] == MNCA["d_block"] and p["plr"]
    for e in s1.arm_entries("wide2_par"):
        w2.check_parameters(e["params"])
        mn = s1.mnca_configs()[e["mnca_index"]]
        assert e["params"] == w2.parity_params(mn) and e["mnca_cid"] == tsg_config_id(mn)
    assert [s1.grid_index(p) for p in s1.mnca_configs()] == list(range(32))


def tsg_config_id(p):
    from model.common.artifacts import config_id
    return config_id(p)


# --------------------------------------------------------------------------- reuse tools, state round trip


@pytest.mark.parametrize("family,params", [(w2.FAMILY, dict(W2, case_bias=True, lr_bias=1e-2)), (w2.BE, BE)])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_pair_rf_context_deletion_tools_and_state_round_trip(monkeypatch, task, family, params):
    from tools import t1_explain_eval as ee
    full, model, info = _fit(monkeypatch, task, params, family, epochs=2, n=120)
    back = w2.from_state(dict(model_state=model.state_dict(), info=info))
    assert np.allclose(w2.predict(back, full.X_test), w2.predict(model, full.X_test), atol=1e-6)
    ctx = adapter.build_context(model, full, 10)
    assert np.allclose(ctx["val"]["p0_all"], w2.predict(model, full.X_val), atol=1e-5)
    assert not np.any(ctx["train"]["indices"] == np.arange(len(full.y_train))[:, None])
    A = ee.core_arrays(model)
    s = np.concatenate([z for _, z, _ in ee.retrieval_blocks(model, full.X_test)]) * A["inv_tau"]
    out, full_pred = ee.deletion(s, A["Y"], task, 0, n_random=2)
    assert np.allclose(full_pred["ret"].reshape(len(s), -1), w2.predict(model, full.X_test), atol=1e-5)


def test_parameter_checks():
    with pytest.raises(ValueError):
        w2.check_parameters(dict(W2, batch_size=64))             # mnca sampling fixes the batches
    with pytest.raises(ValueError):
        w2.check_parameters(dict(W2, block="plain"))             # plain blocks have no d_block
    with pytest.raises(ValueError):
        w2.check_parameters(BE)                                  # members belong to nnknn_be
    with pytest.raises(ValueError):
        w2.check_parameters(dict(BE, members=1), w2.BE)
    with pytest.raises(ValueError):
        w2.check_parameters(dict(W2, input="minmax"))


# --------------------------------------------------------------------------- configurations


def test_round2_configurations_and_frozen_round1_files():
    w = s1.arm_entries("wide2")
    assert len(w) == 32 and len({e["cid"] for e in w}) == 32
    for e in w:
        p = w2.check_parameters(e["params"])
        assert p["input"] == "quantile" and p["sampling"] == "mnca" and p["block"] == "mnca" and not p["learn_tau"]
    be = s1.arm_entries("be")
    assert [e["paired_with"] for e in be] == [e["cid"] for e in w]
    assert [e["params"]["members"] for e in be] == [8, 16] * 16
    for e in be:
        w2.check_parameters(e["params"], w2.BE)
    m = s1.arm_entries("mnca_s1")
    assert len(m) == 32 and all(set(e["params"]) == mb.PARAMETERS for e in m)
    assert s1.arm_tasks("mnca_s1") == s1.arm_tasks("wide2_par") == tuple(t for t in sg.FOCUS_GUARD
                                                                          if t != "classification__tabarena_363702")
    # the round-1 files are byte-identical to the committed ones, and generation still reproduces them
    files = s1.config_files()
    for name, sha in ROUND1_SHA256.items():
        path = tsg.PACK / s1.STAGE1_DIR / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, name
        assert files[path] == path.read_text(), name
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["configs", "--check"]) == 0


# --------------------------------------------------------------------------- the driver


def test_round2_refuses_evaluation_seeds_and_the_skipped_task(fake, monkeypatch):
    monkeypatch.setattr(tsg, "stems", lambda: (CLS, REG, "classification__tabarena_363702"))
    for arm in s1.ROUND2_ARMS:
        with pytest.raises(SystemExit, match="development seeds"):
            tsg.main(["run", "--arm", arm, "--study", "s1_test", "--tasks", REG, "--seeds", "50"])
    with pytest.raises(SystemExit, match="not applicable"):
        tsg.main(["run", "--arm", "mnca_s1", "--study", "s1_test", "--tasks", "classification__tabarena_363702"])
    with pytest.raises(SystemExit, match="no --configs"):
        tsg.main(["run", "--arm", "wide2_par", "--study", "s1_test", "--tasks", REG, "--configs", "0:1"])
    with pytest.raises(SystemExit, match="not readable"):   # no recorded native_baselines run under the fake root
        tsg.main(["run", "--arm", "wide2_par", "--study", "s1_test", "--tasks", REG])


def test_round2_end_to_end_and_summary(fake, monkeypatch, tmp_path):
    _small(monkeypatch, n=2)
    monkeypatch.setattr(s1, "winner_index", lambda stem, root=None: 1)   # stands for the recorded winner
    study = "s1_r2"
    tasks = [CLS, REG]
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        for arm in ("wide", "wide2", "be", "mnca_s1", "wide2_par", "ac"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks, "--device", "cpu"]) == 0
        for arm in ("ac_rf", "wide2_rf", "be_rf"):
            assert tsg.main(["run", "--arm", arm, "--study", study, "--tasks", *tasks]) == 0
    par_cid = s1.declared("wide2_par")[1][0]
    u = tracking.load_unit(s1.screen_key(study, "wide2_par", REG, par_cid, 20), config=None, arrays=True)
    assert u is not None and "model" in u.states()
    assert tracking.load_unit(s1.screen_key(study, "wide2_par", REG, s1.declared("wide2_par")[0][0], 20),
                              config=None, arrays=False) is None   # only the winner's point is run
    mu = tracking.load_unit(s1.screen_key(study, "mnca_s1", CLS, s1.declared("mnca_s1")[0][0], 21), config=None,
                            arrays=True)
    model = s1.screen_model("mnca_s1", mu)
    assert isinstance(model, nb.NativeModernNCA)
    pred = nb.predict(model, fake.load(CLS, 21).X_val)
    assert np.allclose(pred, mu.array("validation_prediction"), atol=1e-6)
    out = tmp_path / "res"
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        s1.summarize(study, out, tasks=tasks)
    comps = {(c["A"], c["B"], c["scope"]): c for c in csv.DictReader(open(out / "comparisons.csv"))}
    pairs = {(a, b): c for (a, b, _), c in comps.items()}
    for pair in (("wide2_par", "mnca_s1"), ("wide2_par", "mnca_s1_w"), ("mnca_s1_w", "mnca_s1"), ("wide2", "wide"),
                 ("wide2", "mnca_s1"), ("be", "wide2"), ("be", "mnca_s1"), ("wide2_rf", "ac_rf"), ("be_rf", "ac_rf"),
                 ("wide2_rf", "mnca_s1"), ("be_rf", "mnca_s1"), ("wide", "mnca_s1"), ("wide2_rf", "wide2"),
                 ("be_rf", "be")):
        assert int(pairs[pair]["tasks"]) == 2, pair
    assert pairs[("wide2_par", "mnca_s1_w")]["verdict"] in ("parity", "difference")
    assert pairs[("wide2_par", "mnca_s1_w")]["threshold"] == "0.97-1.03"
    # the recorded winner vs the cross-seed choice mixes in the selection leak: a reference row, no rule
    assert pairs[("wide2_par", "mnca_s1")]["verdict"] == "-" and pairs[("wide2_par", "mnca_s1")]["rule"] == "reference"
    assert not pairs[("wide2_par", "mnca_s1")]["threshold"]
    assert pairs[("be", "wide2")]["verdict"] in ("keep", "drop")
    assert pairs[("be_rf", "tabpfn8_B")]["verdict"] == "-" and pairs[("be_rf", "tabpfn8_B")]["tasks"] == "0"
    assert pairs[("wide", "mnca_q")]["scope"].endswith("(leaky reference)")
    choices = list(csv.DictReader(open(out / "choices.csv")))
    par = [r for r in choices if r["arm"] == "wide2_par"]
    assert len(par) == 4 and all(r["option"] == par_cid and r["n_options"] == "1" for r in par)
    assert {r["arm"] for r in choices} >= {"wide2", "be", "mnca_s1", "mnca_s1_w", "wide2_rf", "be_rf"}
    assert all(r["selected_on"] != r["scoring_seed"] for r in choices)
    assert "leaky reference" in (out / "summary.md").read_text()
    spread = list(csv.DictReader(open(out / "screen_spread.csv")))
    assert {r["arm"] for r in spread} == {"wide", "wide2", "be", "mnca_s1"} and len(spread) == 4 * 2 * 2
    for r in spread:
        assert int(r["n_configs"]) == 2 and 1 <= int(r["pick_rank"]) <= 2
        assert float(r["oracle_err"]) <= float(r["pick_err"]) and float(r["err_min"]) == float(r["oracle_err"])
    assert int(pairs[("wide_oracle", "mnca_q")]["tasks"]) == 0   # S0-2 not run here


def test_round2_job_lines_and_timing(fake, monkeypatch, tmp_path):
    for arm in ("wide2", "be", "wide2_par"):
        lines = s1.job_lines(arm)
        assert len(lines) == 1 and lines[0]["argv"][-2:] == ["--device", "cuda"]
        assert lines[0]["argv"][lines[0]["argv"].index("--tasks") + 1:][:len(s1.arm_tasks(arm))] == \
            list(s1.arm_tasks(arm))
    assert s1.job_lines("wide2_par")[0]["est_seconds"] < s1.job_lines("wide2")[0]["est_seconds"] / 10
    m = s1.job_lines("mnca_s1")
    for stem in s1.arm_tasks("mnca_s1"):
        for s in sg.DEV_SEEDS:
            got = []
            for j in m:
                a = j["argv"]
                assert "--device" not in a   # mnca_s1 runs on the CPU
                if a[a.index("--tasks") + 1] == stem and a[a.index("--seeds") + 1] == str(s):
                    lo, hi = map(int, a[a.index("--configs") + 1].split(":"))
                    got += list(range(lo, hi))
            assert sorted(got) == list(range(32))
    assert not any("classification__tabarena_363702" in j["argv"] for j in m)
    rf = s1.job_lines("be_rf")
    assert len(rf) == len(sg.FOCUS_GUARD) * 2 * 2 * s1.FINALISTS
    monkeypatch.setattr(s1, "TIMING_TASK", REG)
    with _quiet(), contextlib.redirect_stderr(io.StringIO()):
        rows = s1.run_timing("s1_t", "be", "cpu", 2)
        rows += s1.run_timing("s1_t", "mnca_s1", "cpu", 2)
    assert all(r["seconds_per_epoch"] > 0 and r["epochs_run"] == 2 for r in rows)
    assert sorted({r["arm"] for r in s1.timing_rows("s1_t", epochs=2)}) == ["be", "mnca_s1"]
    out = tmp_path / "be_t.jsonl"
    with contextlib.redirect_stderr(io.StringIO()):
        assert tsg.main(["jobs", "--arm", "be", "--timing", "--out", str(out)]) == 0
    assert len(out.read_text().splitlines()) == 2
    plan = json.loads((tsg.PACK / s1.STAGE1_DIR / "plan_r2.json").read_text())
    assert set(plan["arms"]) == set(s1.ROUND2_ARMS) and plan["thresholds"]["parity"] == [0.97, 1.03]
