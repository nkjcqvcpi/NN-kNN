"""Per-set votes over the audited all-case core (model/t1/audit_vote.py; round 9 plan
reports/2026-12-16-replan-after-heuzi-findings.md, F8). Exploratory. Tiny synthetic fits only, every comparison with a
tolerance (none is bit-exact). Nothing here writes under runs/.
"""
from __future__ import annotations

import contextlib
import copy
import io
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.t1 import allcase_fix as acf  # noqa: E402
from model.t1 import audit_ablate as aa  # noqa: E402
from model.t1 import audit_vote as av  # noqa: E402
from tools import t1_grid_search as gs  # noqa: E402

BASE = dict(pre_topk_mask=False, representation="raw", top_k=5, lr_case=0.05, glocal_fw_set_num=1, tau=0.5)
LAMBDAS = {"classification": dict(lambda_case_bias=1.0),
           "regression": dict(lambda_case_bias=1.0, lambda_expdist=0.1)}
FAMS = ("nnknn_aa_all_i", "nnknn_aa_vote", "nnknn_aa_umix")
RTOL = 1e-4


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _xy(task, n, d=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 2.0 * y
    else:
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    return torch.tensor(X), torch.tensor(y)


def _data(task, n=40, nv=12):
    X, y = _xy(task, n)
    Xv, yv = _xy(task, nv, seed=1)
    return dict(X_train=X, y_train=y, X_val=Xv, y_val=yv, task=task, classes=3 if task == "classification" else None)


def _params(task, **change):
    return dict(BASE, **LAMBDAS[task], **change)


def _fit(family, task, epochs=5, patience=3, seed=7, **change):
    with _quiet():
        return gs.fit_candidate(family, _params(task, **change), _data(task), seed, epochs, patience)


def _built(family, task, S=4, representation="raw", n=30, seed=3):
    """A built (untrained) model of ``family`` through the module's own spec path."""
    from model.common.core import CoreConfig
    data = _data(task, n=n)
    params = _params(task, glocal_fw_set_num=S, representation=representation)
    sw = av.family_switches(family)
    core, audit = aa.check_parameters(family, params, task, sw)
    cc = CoreConfig(task_type=task, seed=seed, epochs=2, patience=1, **gs.nnknn_core_settings(core))
    spec = aa.make_spec(family, sw, params, audit, cc, data, seed)
    spec.update(vote_mode=av.FAMILIES[family]["mode"], vote_sets=S, mixing_frozen=True)
    torch.manual_seed(seed)
    with _quiet():
        return av.build(data["X_train"], data["y_train"], cc, data["classes"], spec), data


def _close(a, b, rtol=RTOL, atol=1e-6):
    a, b = (np.asarray(x.detach() if torch.is_tensor(x) else x, dtype=np.float64) for x in (a, b))
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol)


# --------------------------------------------------------------------------- the family table and the dispatch


def test_families_use_the_all_i_switches_and_are_separate_from_audit_ablate():
    for fam in av.FAMILIES:
        assert av.family_switches(fam) == aa.family_switches("nnknn_aa_all_i")
        assert fam not in aa.FAMILIES
    assert gs.AUDIT_VOTE == frozenset(av.FAMILIES)
    assert gs.AUDIT_ABLATE == frozenset(aa.FAMILIES)
    others = (gs.ALLCASE_FIX | gs.NNKNN_VARIANTS | gs.PREP_VARIANTS | gs.ABLATE_CORE | gs.AUDIT_ABLATE
              | gs.SKLEARN_COMPARATORS | gs.NNKNN_WIDE | gs.ALLCASE_HYG)
    assert not gs.AUDIT_VOTE & others


@pytest.mark.parametrize("family", sorted(av.FAMILIES))
def test_same_parameter_checks_as_all_i(family):
    for task in ("classification", "regression"):
        p = _params(task)
        assert aa.check_parameters(family, p, task, av.family_switches(family)) == \
            aa.check_parameters("nnknn_aa_all_i", p, task)
        bad = dict(p, lambda_case_bias=0.0)
        with pytest.raises(ValueError):
            av.fit(family, bad, _data(task), 1, 1, 1, gs.nnknn_core_settings)
        extra = dict(p, lambda_expdist=0.1) if task == "classification" else {k: v for k, v in p.items()
                                                                               if k != "lambda_expdist"}
        with pytest.raises(ValueError):
            av.fit(family, extra, _data(task), 1, 1, 1, gs.nnknn_core_settings)
    with pytest.raises(ValueError):
        av.family_switches("nnknn_aa_all_i")


# --------------------------------------------------------------------------- S = 1: the three families coincide


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_one_set_vote_umix_and_all_i_agree(task, representation):
    fits = {f: _fit(f, task, representation=representation) for f in FAMS}
    ref_model, ref = fits["nnknn_aa_all_i"]
    Xq = _data(task)["X_val"] + 0.05
    for fam in ("nnknn_aa_vote", "nnknn_aa_umix"):
        model, info = fits[fam]
        assert (info["best_epoch"], info["epochs_run"]) == (ref["best_epoch"], ref["epochs_run"])
        for key in ("train_loss", "train_task_loss", "val_loss", "val_task"):
            assert _close([h[key] for h in info["history"]], [h[key] for h in ref["history"]]), (fam, key)
        if task == "regression":
            assert _close([h["train_locality"] for h in info["history"]],
                          [h["train_locality"] for h in ref["history"]])
            assert _close([h["val_locality"] for h in info["history"]], [h["val_locality"] for h in ref["history"]])
        assert _close(gs.prediction(model, fam, Xq, task), gs.prediction(ref_model, "nnknn_aa_all_i", Xq, task))
        assert _close(model.base.biases.detach(), ref_model.base.biases.detach())
        assert _close(model.base.glocal_weightor.feature_weights.detach(),
                      ref_model.base.glocal_weightor.feature_weights.detach())


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_one_set_same_start_and_same_loss_on_one_batch(task):
    # identical parameters: the vote's and umix's batch loss and gradients equal all_i's
    models = {}
    for fam in FAMS:
        if fam == "nnknn_aa_all_i":
            m, data = _built("nnknn_aa_umix", task, S=1)
            m = aa.AuditFix(m.spec, m.base)
            m.base.glocal_weights.requires_grad_(True)
        else:
            m, data = _built(fam, task, S=1)
        models[fam] = m
    ref = models["nnknn_aa_all_i"]
    for fam in ("nnknn_aa_vote", "nnknn_aa_umix"):
        models[fam].load_state_dict(ref.state_dict())
    b = torch.arange(16)
    X, y = data["X_train"], data["y_train"]
    vals = {}
    for fam, m in models.items():
        r = m.retrieve(X[b], query_case_ids=b)
        task_loss, _ = m.task_loss(r, y[b])
        loss = task_loss + m.bias_penalty(1.0)
        if task == "regression":
            loss = loss + m.locality(r, y[b])[0]
        m.zero_grad()
        loss.backward()
        vals[fam] = (float(loss.detach()), r["weights"].detach(), m.base.biases.grad.clone(),
                     m.base.glocal_weightor.feature_weights.grad.clone())
    for fam in ("nnknn_aa_vote", "nnknn_aa_umix"):
        for a, b_ in zip(vals[fam], vals["nnknn_aa_all_i"]):
            assert _close(a, b_), fam


# --------------------------------------------------------------------------- the vote: maths and gradients


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_vote_is_the_mean_of_per_set_retrievals(task):
    m, data = _built("nnknn_aa_vote", task, S=4)
    X = data["X_val"]
    with torch.no_grad():
        r = m.retrieve(X)
        P = av.patterns(m.base)
        n = m.base.case_count()
        c = m.base._extract_features(torch.arange(n))
        per_set = []
        for s in range(P.shape[0]):
            d = acf.weighted_distance(X, c, P[s].expand(n, -1))  # the elementwise form, one set at a time
            w = torch.softmax((m.base.biases[:n] - d) / m.base.tau, dim=1)
            assert _close(r["set_distances"][s], d)
            assert _close(r["set_weights"][s], w)
            per_set.append(m.aggregate(w))
        assert _close(r["weights"], r["set_weights"].mean(0))
        assert _close(av.predict(m, X), torch.stack(per_set).mean(0))
        # softmax(scores / tau) is the mean attention
        assert _close(torch.softmax(r["scores"] / m.base.tau, dim=1), r["weights"])
        if task == "classification":
            loss, skipped = m.task_loss(r, data["y_val"])
            p_true = torch.stack(per_set).mean(0)[torch.arange(len(X)), data["y_val"]]
            assert skipped == 0 and _close(loss, -torch.log(p_true).mean())
        else:
            loss, _ = m.task_loss(r, data["y_val"])
            assert _close(loss, ((torch.stack(per_set).mean(0).view(-1) - data["y_val"]) ** 2).mean())
            # locality: the audited term per set, averaged
            terms = [aa.AuditFix.locality(m, dict(weights=r["set_weights"][s], support=r["set_support"][s]),
                                          data["y_val"])[1] for s in range(4)]
            assert _close(m.locality(r, data["y_val"])[1], torch.stack(terms).mean())


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_vote_gradients_reach_every_pattern_and_not_G(task, representation):
    m, data = _built("nnknn_aa_vote", task, S=4, representation=representation)
    b = torch.arange(20)
    r = m.retrieve(data["X_train"][b], query_case_ids=b)
    loss, _ = m.task_loss(r, data["y_train"][b])
    if task == "regression":
        loss = loss + m.locality(r, data["y_train"][b])[0]
    loss.backward()
    g = m.base.glocal_weightor.feature_weights.grad
    assert g is not None and torch.isfinite(g).all()
    assert (g.abs().sum(1) > 0).all(), g  # every F_s gets a gradient
    assert m.base.glocal_weights.grad is None and not m.base.glocal_weights.requires_grad
    assert m.base.biases.grad is not None and torch.isfinite(m.base.biases.grad).all()
    from model.common.core import make_optimizer
    opt = make_optimizer(m.base, aa.CoreConfig(task_type=task, lr_case=0.01))
    assert all(p is not m.base.glocal_weights for grp in opt.param_groups for p in grp["params"])


@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_dropping_tiny_distance_gradients_changes_nothing_measurable(monkeypatch, representation):
    # low temperature: many attention gradients are near zero; flush_subnormal only drops entries below 1e-30
    m, data = _built("nnknn_aa_vote", "classification", S=4, representation=representation)
    m.base.tau = 0.02
    b = torch.arange(24)
    grads = []
    for flush in (av.FLUSH_GRAD, 0.0):
        monkeypatch.setattr(av, "FLUSH_GRAD", flush)
        m.zero_grad()
        r = m.retrieve(data["X_train"][b], query_case_ids=b)
        m.task_loss(r, data["y_train"][b])[0].backward()
        grads.append([p.grad.clone() for p in m.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1])
    for a, b_ in zip(*grads):
        assert torch.isfinite(a).all() and _close(a, b_, rtol=1e-6, atol=1e-12)


def test_id_leave_one_out_excludes_the_query_in_every_set():
    m, data = _built("nnknn_aa_vote", "classification", S=4)
    b = torch.tensor([0, 5, 9, 17])
    with torch.no_grad():
        r = m.retrieve(data["X_train"][b], query_case_ids=b)
    rows = torch.arange(len(b))
    assert (r["set_weights"][:, rows, b] == 0).all()
    assert not r["set_support"][:, rows, b].any()
    assert r["excluded"][rows, b].all() and int(r["excluded"].sum()) == len(b)
    assert (r["weights"][rows, b] == 0).all()
    assert _close(r["set_weights"].sum(-1), torch.ones(4, len(b)))
    # the self pair is at distance exactly 0 in every set, yet nothing else is excluded (ID only)
    assert (r["set_distances"][:, rows, b] == 0).all()
    # the mixture scores stay finite (no -inf in the graph) and the loss is finite
    assert torch.isfinite(r["scores"]).all()
    loss, skipped = m.task_loss(r, data["y_train"][b])
    assert skipped == 0 and math.isfinite(float(loss))


def test_umix_uses_the_mean_pattern_for_every_case_and_keeps_G_fixed():
    m, info = _fit("nnknn_aa_umix", "classification", glocal_fw_set_num=4, epochs=4)
    G0 = m.base.glocal_weights.detach().clone()
    assert not m.base.glocal_weights.requires_grad
    av.check_uniform_mixing(m.base)
    W = m.weights()
    mean_p = av.patterns(m.base).mean(0, keepdim=True).expand_as(W)
    assert _close(W, mean_p)
    assert torch.equal(G0, m.base.glocal_weights)
    v, _ = _fit("nnknn_aa_vote", "classification", glocal_fw_set_num=4, epochs=4)
    assert _close(v.weights(), av.patterns(v.base).mean(0, keepdim=True).expand_as(v.weights()))
    av.check_uniform_mixing(v.base)


def test_all_three_start_from_the_same_parameters_for_s_above_one():
    starts = {}
    for fam in FAMS:
        with _quiet():
            m, _ = gs.fit_candidate(fam, _params("classification", glocal_fw_set_num=4), _data("classification"),
                                    7, 0, 1)  # zero epochs: the built model
        starts[fam] = {k: v.clone() for k, v in m.state_dict().items()}
    for fam in ("nnknn_aa_vote", "nnknn_aa_umix"):
        assert starts[fam].keys() == starts["nnknn_aa_all_i"].keys()
        for k in starts[fam]:
            assert torch.equal(starts[fam][k], starts["nnknn_aa_all_i"][k]), (fam, k)


# --------------------------------------------------------------------------- fit, records, reload


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("family", sorted(av.FAMILIES))
def test_fit_records_what_all_i_records_and_state_round_trips(task, family):
    model, info = _fit(family, task, glocal_fw_set_num=3, epochs=4)
    ref_model, ref = _fit("nnknn_aa_all_i", task, glocal_fw_set_num=3, epochs=4)
    assert set(info) == set(ref)
    assert [set(h) for h in info["history"][:1]] == [set(h) for h in ref["history"][:1]]
    assert set(info["spec"]) == set(ref["spec"]) | {"vote_mode", "vote_sets", "mixing_frozen"}
    assert info["spec"]["family"] == family and info["spec"]["vote_sets"] == 3
    assert info["audit"]["role"] == av.FAMILIES[family]["role"]
    assert all(math.isfinite(h["train_loss"]) for h in info["history"])
    # the grid's records: diagnostics keys are a superset of the audit's
    data = _data(task)
    Xt, yt = data["X_val"], data["y_val"]
    diag = av.diagnostics(model, Xt, yt)
    ref_diag = aa.diagnostics(ref_model, Xt, yt)
    assert set(ref_diag) <= set(diag)
    assert diag["vote_sets"] == 3
    if family == "nnknn_aa_vote":
        assert len(diag["vote_set_test_error"]) == 3
    # state save (as TrialUnit.model stores it) and reload
    from model.t1 import records
    state = copy.deepcopy(records.storable(dict(model_state=model.state_dict(), info=info)))
    again = av.from_state(state)
    assert type(again) is type(model) and not again.base.glocal_weights.requires_grad
    assert _close(av.predict(again, Xt), gs.prediction(model, family, Xt, task), rtol=1e-6)


def test_stage_tools_fit_and_predict_through_the_grid():
    # Stage 1 / Stage 2 reach the family through s1.fit_family and s1.screen_prediction (both fall back to the grid)
    from tools import t1_sota_stage1 as s1
    data = _data("regression")
    for fam in sorted(av.FAMILIES):
        with _quiet():
            model, info = s1.fit_family(fam, _params("regression", glocal_fw_set_num=2), data, 5, 3, 2)
        p = s1.screen_prediction(model, fam, data["X_val"], "regression")
        assert p.shape == (len(data["y_val"]), 1) and np.isfinite(p).all()
        assert _close(p, av.predict(av.from_state(dict(model_state=model.state_dict(), info=info)), data["X_val"]),
                      rtol=1e-6)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_vote_attention_tracks_gradients_only_where_a_loss_reads_it(task):
    # the log-space classification loss reads only the scores; regression's MSE and locality read the attentions
    m, data = _built("nnknn_aa_vote", task, S=4)
    b = torch.arange(12)
    r = m.retrieve(data["X_train"][b], query_case_ids=b)
    assert r["scores"].requires_grad
    assert r["weights"].requires_grad == (task == "regression")
    assert r["set_weights"].requires_grad == (task == "regression")
    with torch.no_grad():
        r0 = m.retrieve(data["X_train"][b], query_case_ids=b)
    assert _close(r0["weights"], r["weights"].detach()) and not r0["weights"].requires_grad
