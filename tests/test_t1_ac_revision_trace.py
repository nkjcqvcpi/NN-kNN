"""Verify that a Revise trace isolates the label change from admission."""
import numpy as np
import pytest
import torch

from model.t1 import ac_audit, ac_contrast as cc, ac_revise, audit_ablate, insert_clean
from model.t1.ac_audit_reuse import Reuse
from model.t1.ac_delta_release import DifferenceReuse
from tools import t1_ac_revision_trace as trace


def test_equal_budget_and_replay():
    p = np.tile([.6, .4], (25, 1))
    p[7] = [.5, .5]
    req = trace.requests(p, None, None, None, 1)
    np.testing.assert_array_equal(req["risk"], [0, 7])
    assert len(np.unique(req["random"])) == 2
    np.testing.assert_array_equal(req["random"], trace.requests(p, None, None, None, 1)["random"])
    reg = trace.requests(np.zeros((5, 1)), np.arange(5)[:, None],
                         np.arange(5)[:, None], np.ones((5, 1)), 42)
    np.testing.assert_array_equal(reg["risk"], [4])


@pytest.mark.parametrize("cls", [True, False])
def test_closed_form_matches_literal_review_and_no_feedback_leak(monkeypatch, cls):
    monkeypatch.setattr(ac_audit, "EPOCHS", 1)
    x = torch.randn(53, 4, generator=torch.Generator().manual_seed(76))
    params = dict(representation="raw", glocal_fw_set_num=2, lr_feature=None, lr_bias=.01,
                  lr_weights=.01, tau=.8, lambda_case_bias=0.)
    if cls:
        y = torch.arange(len(x)) % 3
    else:
        params["lambda_expdist"] = 0.
        y = x[:, 0] * .4
    data = dict(task="classification" if cls else "regression", classes=3 if cls else None,
                X_train=x[:20], y_train=y[:20], X_val=x[20:24], y_val=y[20:24])
    model, _ = ac_audit.fit(params, data, 2)
    train = x[:20].numpy().astype(float)
    target = model.base.labels[:20].numpy().reshape(20, -1)
    head = cc.fit_kernel(train, target, "gauss", [.1])
    fixed = DifferenceReuse(model, dict(kernel=head), dict(base=.25, kernel=.75), "fixed")
    prefix, later = x[24:44], x[44:]
    mem = ac_revise.propose(Reuse(model, "base", None), prefix, 51)
    p, frozen = fixed.predict(prefix), fixed.predict(later)
    selected = trace.requests(p, target, mem["indices"], mem["weights"], 51)
    verified = y[24:44].numpy()

    def run(v):
        return trace.forecast(fixed, later, mem, p, v, selected, frozen)

    pred = run(verified)
    unchanged = run(p.argmax(1) if cls else p.ravel())
    np.testing.assert_allclose(unchanged["delta"], frozen, atol=1e-12)
    np.testing.assert_array_equal(unchanged["pseudo"], pred["pseudo"])
    for k, ids in selected.items():
        alt = verified.copy()
        mask = np.setdiff1d(np.arange(len(alt)), ids)
        alt[mask] = (alt[mask] + 1) % 3 if cls else alt[mask] + 5
        np.testing.assert_array_equal(run(alt)[k], pred[k])
    with torch.no_grad():
        extended = insert_clean.with_inserted(model, prefix, y[24:44], mem["bias"], mem["glocal"])
        extended = audit_ablate.AuditFix(model.spec, extended.base).eval()
        w = extended.retrieve(later)["weights"].numpy().astype(float)
        w /= w.sum(1, keepdims=True)
        cases = extended.base.cases.numpy()
        vote = w @ extended.base.labels.numpy().reshape(len(cases), -1)
        q = cc.values(fixed.fitted, train, later.numpy(), cls)[:, 0]
        f = cc.values(fixed.fitted, train, cases, cls)[:, 0]
        # Explicitly adapt each retained case before weighting.
        value = vote + (w[..., None] * (q[:, None] - f)).sum(1)
        expected = .25 * vote + .75 * (cc.prob(value) if cls else value)
        np.testing.assert_allclose(pred["verified"], expected, atol=1.e-10)
        np.testing.assert_allclose(pred["new_mass"], w[:, 20:].sum(1))
        if not cls:
            np.testing.assert_allclose(pred["verified"] - pred["pseudo"],
                                       w[:, 20:] @ (verified[:, None] - p), atol=1.e-10)
    assert model.base.case_count() == len(train)
    np.testing.assert_array_equal(fixed.predict(later), frozen)


def test_exposure_separates_pre_and_post_reuse():
    p = np.eye(2)[[0, 1, 1, 0]]
    corrected = np.eye(2)[[1, 0, 0, 1]]
    pred = dict(pre_pseudo=p, pre_verified=corrected, pseudo=p,
                verified=np.eye(2)[[1, 1, 0, 1]], edited_top10=np.array([1, 1, 0, 0]),
                edited_mass=np.array([.5, .1, .02, .01]))
    top, rest = trace.exposure("classification__iris", 51, pred, np.array([1, 0, 0, 0]))
    assert (top["n"], top["before_help"], top["after_help"], top["both_help"]) == (2, 2, 1, 1)
    assert (rest["flips"], rest["after_help"], rest["after_harm"]) == (2, 1, 1)
