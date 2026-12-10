"""Audit ablation 2026-12-08 (configs/t1/audit_ablate_20261208/): model/t1/audit_ablate.py, the opt-in families
``nnknn_aa_*`` (exploratory, our choice, not a PI decision). The design's eleven checks on tiny synthetic data, all with
tolerances (none is bit-exact), plus the family table and a state round trip. Nothing here writes under runs/.
"""
from __future__ import annotations

import contextlib
import io
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from model.t1 import allcase_fix as af  # noqa: E402
from model.t1 import audit_ablate as aa  # noqa: E402
from model.t1 import data as data_module  # noqa: E402

BASE = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=4, tau=0.5)
RTOL = 1e-5


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def _settings():
    from tools.t1_grid_search import nnknn_core_settings
    return nnknn_core_settings


def _fake_xy(task, n=60, d=3, seed=0, duplicate=True):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    if task == "classification":
        y = (np.arange(n) % 3).astype(np.int64)
        X[:, 0] += 4.0 * y
    else:
        y = (X[:, 0] - 0.5 * X[:, 1] + 0.1 * rng.normal(size=n)).astype(np.float32)
    if duplicate:
        X[1] = X[0]
        y[1] = y[0]
    return X, y


def _split(monkeypatch, task, seed=50, **kw):
    X, y = _fake_xy(task, **kw)
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (X.copy(), y.copy(), {}))
    return data_module.make_splits("fake", task, seed, test_frac=.2, val_frac=.2)


def _data(full):
    return dict(X_train=full.X_train, y_train=full.y_train, X_val=full.X_val, y_val=full.y_val, task=full.task_type,
                classes=full.num_classes)


def _tensor_data(task, n=40, nv=12, **kw):
    X, y = _fake_xy(task, n=n, **kw)
    Xv, yv = _fake_xy(task, n=nv, seed=1, duplicate=False)
    return dict(X_train=torch.tensor(X), y_train=torch.tensor(y), X_val=torch.tensor(Xv), y_val=torch.tensor(yv),
                task=task, classes=3 if task == "classification" else None)


def _model(task="classification", switches=None, params=None, n=12, d=3, seed=0, X=None, y=None, **extra):
    """A built (untrained) AuditFix on fake rows."""
    from model.common.core import CoreConfig
    if X is None:
        Xn, yn = _fake_xy(task, n=n, d=d, seed=seed, duplicate=False)
        X, y = torch.tensor(Xn), torch.tensor(yn)
    sw = aa.check_switches(switches or aa.CONTROL)
    params = dict(BASE, **(params or {}))
    core = {k: v for k, v in params.items() if k != "lambda_expdist"}
    cc = CoreConfig(task_type=task, seed=seed, epochs=2, patience=1, **_settings()(core))
    data = dict(X_train=X, y_train=y, task=task, classes=3 if task == "classification" else None)
    audit = {"lambda_expdist": params["lambda_expdist"]} if "lambda_expdist" in params else {}
    spec = aa.make_spec("test", sw, params, audit, cc, data, seed)
    spec.update(extra)
    with _quiet():
        return aa.build(X, y, cc, data["classes"], spec)


def _rel_close(a, b, rtol=RTOL, atol=1e-7):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return a.shape == b.shape and np.allclose(a, b, rtol=rtol, atol=atol)


# --------------------------------------------------------------------------- 1. AuditFix reproduces allcase_fix


ACFT = dict(aa.ALL, bias_penalty="none", locality="off")  # acft: centred penalty at lambda 0 is inert, no locality


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("acf_family,switches,representation", [
    ("nnknn_ac", aa.CONTROL, "raw"), ("nnknn_ac", aa.CONTROL, "mlp"), ("nnknn_acg", aa.ACG, "raw"),
    ("nnknn_acft", ACFT, "raw"), ("nnknn_acft", ACFT, "mlp")])
def test_1_auditfix_reproduces_allcase_fix_training(task, acf_family, switches, representation):
    # train/val tensors given directly: training rows 0, 1 and 2, 3 are exact duplicates, so the id_or_distance
    # branch (distance mask, its fill, the post-mask renormalisation) really runs in the acft cases
    data = _tensor_data(task)
    for name in ("X_train", "y_train"):
        data[name][3] = data[name][2]
    params = dict(BASE, representation=representation)
    with _quiet():
        ref, ref_info = af.fit(acf_family, params, data, 7, 6, 2, _settings())
        got, info = aa.fit("audit_test", params, data, 7, 6, 2, _settings(), switches=switches)
    assert (info["best_epoch"], info["epochs_run"]) == (ref_info["best_epoch"], ref_info["epochs_run"])
    assert _rel_close([h["val_loss"] for h in info["history"]], [h["val_loss"] for h in ref_info["history"]])
    assert _rel_close([h["train_loss"] for h in info["history"]], [h["train_loss"] for h in ref_info["history"]])
    Xq = data["X_val"] + 0.05
    assert _rel_close(aa.predict(got, Xq), af.predict(ref, Xq))
    excluded = [h["train_distance_excluded_pairs"] for h in info["history"]]
    if switches["loo"] == "id_or_distance":
        assert all(n > 0 for n in excluded), excluded  # both duplicate pairs left out every epoch
        assert excluded == [h["train_distance_excluded_pairs"] for h in ref_info["history"]]
    else:
        assert all(n == 0 for n in excluded)


# --------------------------------------------------------------------------- 2. retrieve ignores spec['loo'] and mode


def test_2_retrieve_does_not_depend_on_loo_switch_or_module_mode():
    X, y = _fake_xy("classification", n=12, duplicate=True)
    m = _model(switches=aa.ALL, params=dict(lambda_case_bias=0.1), X=torch.tensor(X), y=torch.tensor(y))
    q = m.base.cases[:4] + torch.tensor([0.0, 0.0, 0.0])
    ids = torch.arange(4)
    outs = []
    for loo in aa.LOOS:
        m.spec["loo"] = loo
        for mode in (True, False):
            m.train(mode)
            for kwargs in (dict(), dict(query_case_ids=ids), dict(query_case_ids=ids, distance_exclusion=True),
                           dict(distance_exclusion=True)):
                r = m.retrieve(q, **kwargs)
                outs.append((str(sorted(kwargs)), r["weights"].detach(), r["support"]))
    by_args: dict = {}
    for key, w, sup in outs:
        by_args.setdefault(key, []).append((w, sup))
    for key, items in by_args.items():
        w0, s0 = items[0]
        assert all(torch.allclose(w, w0, rtol=0, atol=1e-7) and torch.equal(s, s0) for w, s in items), key
    # the pair-RF Retriever's call (ids only) keeps the duplicate case 1 for query 0
    r = m.retrieve(q[:1], query_case_ids=ids[:1])
    assert r["weights"][0, 0] == 0 and r["weights"][0, 1] > 0


# --------------------------------------------------------------------------- 3. mask: zero true mass, left out


def test_3_mask_counts_zero_true_mass_and_log_space_leaves_it_out():
    X, y = _fake_xy("classification", n=30, duplicate=False)
    X[0] = X[3] + 0.01  # row 0 sits in the class-0 cluster ...
    y[0] = 2  # ... but is labelled class 2: its top-2 under the mask holds no class-2 case
    data = _tensor_data("classification")
    data.update(X_train=torch.tensor(X), y_train=torch.tensor(y))
    params = dict(BASE, top_k=2, glocal_fw_set_num=1)
    with _quiet():
        model, info = aa.fit("nnknn_aa_mskl", params, data, 7, 3, 5, _settings())
    assert info["spec"]["pre_topk"] == 2 and info["spec"]["loss"] == "log_space" and info["spec"]["loss_active"]
    for h in info["history"]:
        assert h["train_zero_true_mass_count"] >= 1
        assert h["train_queries_left_out"] == h["train_zero_true_mass_count"]
        assert math.isclose(h["train_zero_true_mass"], h["train_zero_true_mass_count"] / 30)
    model.train()
    r = model.retrieve(model.base.cases[:1], query_case_ids=torch.tensor([0]))
    assert int(r["support"].sum()) == 2 and not bool(r["support"][0, 0])
    zero, tiny = aa.true_mass_counts(model, r, torch.tensor([2]))
    assert (zero, tiny) == (1, 0)
    loss, skipped = model.task_loss(r, torch.tensor([2]))
    assert skipped == 1 and float(loss.detach()) == 0.0
    # the floored loss on the same row: P_t = 0, a finite floored value and no gradient to the scores' cases
    model.spec["loss"] = "class_mass_floor"
    floored, _ = model.task_loss(r, torch.tensor([2]))
    assert math.isfinite(float(floored.detach())) and float(floored.detach()) > 15


# --------------------------------------------------------------------------- 4. entmax15_exact backward


def test_4_entmax15_exact_backward_matches_finite_differences_core_backward_does_not():
    from model.nnknn_model import normalize_cases
    z = torch.tensor([[0.25, 0.10, -0.20]], dtype=torch.float64, requires_grad=True)
    h = 1e-5
    first = lambda s: normalize_cases(s, normalizer="entmax15", tau=1.0, dim=-1)[0, 0]  # noqa: E731
    e = torch.tensor([[0.0, h, 0.0]], dtype=torch.float64)
    fd = float((first(z.detach() + e) - first(z.detach() - e)) / (2 * h))
    core = float(torch.autograd.grad(first(z), z)[0][0, 1])
    exact = float(torch.autograd.grad(aa.Entmax15Exact.apply(z, 1.0)[0, 0], z)[0][0, 1])
    assert math.isclose(fd, -0.543005, abs_tol=1e-5) and math.isclose(core, -0.663943, abs_tol=1e-5)
    assert math.isclose(exact, fd, rel_tol=1e-4)
    assert not math.isclose(core, fd, rel_tol=1e-2)  # the audit's probe: the retired backward is wrong
    # random scores, a temperature and excluded entries (filled with -1e9 as the core does): full Jacobian check
    g = torch.Generator().manual_seed(3)
    z = torch.randn(4, 7, generator=g, dtype=torch.float64)
    z[1, :3] = -1e9
    tau = 0.7
    v = torch.randn(4, 7, generator=g, dtype=torch.float64)
    zz = z.clone().requires_grad_(True)
    grad = torch.autograd.grad((aa.Entmax15Exact.apply(zz, tau) * v).sum(), zz)[0]
    f = lambda s: float((normalize_cases(s, normalizer="entmax15", tau=tau, dim=-1) * v).sum())  # noqa: E731
    num = torch.zeros_like(z)
    for i in range(4):
        for j in range(7):
            if z[i, j] < -1e8:
                continue
            dz = torch.zeros_like(z)
            dz[i, j] = h
            num[i, j] = (f(z + dz) - f(z - dz)) / (2 * h)
    assert torch.allclose(grad, num, rtol=1e-4, atol=1e-7)
    assert (grad[1, :3] == 0).all()
    # forward unchanged: the core's values
    assert torch.allclose(aa.Entmax15Exact.apply(z, tau), normalize_cases(z, normalizer="entmax15", tau=tau, dim=-1))


# --------------------------------------------------------------------------- 5. log-space with entmax is refused


def test_5_log_space_with_entmax_raises():
    for normalizer in ("entmax15_exact", "entmax15_core"):
        with pytest.raises(ValueError, match="log-space"):
            aa.check_switches(dict(aa.CONTROL, normalizer=normalizer, loss="log_space"))
        with pytest.raises(ValueError, match="log-space"):
            aa.fit("x", dict(BASE), _tensor_data("classification"), 7, 2, 1, _settings(),
                   switches=dict(aa.ALL, normalizer=normalizer, bias_penalty="none"))
    # the phase-3 "ALL + entmax15_exact" family therefore runs with the floored loss
    assert aa.family_switches("nnknn_aa_all_x")["loss"] == "class_mass_floor"
    # an entmax model whose spec is edited to log-space after construction still refuses at the loss
    m = _model(switches=dict(aa.CONTROL, normalizer="entmax15_exact"))
    m.spec["loss"] = "log_space"
    r = m.retrieve(m.base.cases[:2] + 0.1)
    with pytest.raises(ValueError, match="log-space"):
        m.task_loss(r, torch.tensor([0, 1]))


# --------------------------------------------------------------------------- 6. locality


def test_6_locality_example_scaling_and_legacy_identity(monkeypatch):
    wk = torch.tensor([[0.5, 0.5]], dtype=torch.float64)
    y = torch.tensor([3.0], dtype=torch.float64)
    yc = y.view(-1, 1) + torch.tensor([[1.0, 2.0]], dtype=torch.float64)  # gaps 1 and 2, equal weights
    L = aa.audited_locality(wk, yc, y, sigma_y=1e-9)  # negligible tolerance
    assert math.isclose(float(L), 2.5, rel_tol=1e-6) and math.isclose(0.1 * float(L), 0.25, rel_tol=1e-6)
    # target units: rescaling targets and sigma_y by a scales the term by a^2
    g = torch.Generator().manual_seed(0)
    wk = torch.rand(5, 4, generator=g, dtype=torch.float64) + 0.05
    wk = wk / wk.sum(1, keepdim=True)
    y = torch.randn(5, generator=g, dtype=torch.float64)
    yc = torch.randn(5, 4, generator=g, dtype=torch.float64) * 2
    sigma = 0.37
    base = aa.audited_locality(wk, yc, y, sigma)
    for a in (0.1, 3.0, 50.0):
        assert math.isclose(float(aa.audited_locality(wk, a * yc, a * y, a * sigma)), a ** 2 * float(base), rel_tol=1e-9)
    # legacy at lambda equals audited at lambda / sigma_y^2 (weights above the eps clamp)
    lam = 0.3
    legacy = aa.legacy_locality(wk, yc, y, sigma, lam)
    # (rel 1e-6: reg_locality_reg_loss casts the query targets to float32)
    assert math.isclose(float(legacy), lam / sigma ** 2 * float(base), rel_tol=1e-6)
    # post-attention top-K: renormalised within K, all-zero rows uniform over the eligible entries
    w = torch.tensor([[0.1, 0.6, 0.0, 0.3], [0.0, 0.0, 0.0, 0.0]])
    sup = torch.tensor([[True, True, False, True], [True, False, True, True]])
    idx, wn, valid = aa.post_topk(w, sup, 2)
    assert idx[0].tolist() == [1, 3] and torch.allclose(wn[0], torch.tensor([2 / 3, 1 / 3]))
    assert valid.all() and torch.allclose(wn[1], torch.tensor([0.5, 0.5]))
    # in training: the early-stopping criterion is MSE + lambda L, the plain MSE recorded next to it
    full = _split(monkeypatch, "regression")
    with _quiet():
        _, info = aa.fit("nnknn_aa_la", dict(BASE, lambda_expdist=0.5), _data(full), 7, 3, 2, _settings())
    assert info["spec"]["locality_active"] and info["spec"]["sigma_y"] > 0
    for h in info["history"]:
        assert math.isclose(h["val_criterion"], h["val_mse_plain"] + 0.5 * h["val_locality"], rel_tol=1e-9)
        assert h["val_loss"] == h["val_criterion"] and h["train_locality"] >= 0
        assert h["grad_reg_norm"]["all"] > 0
    with pytest.raises(ValueError, match="regression"):
        aa.fit("nnknn_aa_la", dict(BASE, lambda_expdist=0.5), _tensor_data("classification"), 7, 2, 1, _settings())


# --------------------------------------------------------------------------- 7. bias penalties and split gradients


def test_7_centred_penalty_shift_invariant_and_split_gradients_add_up():
    b = torch.arange(12, dtype=torch.float32)
    m = _model(switches=dict(aa.CONTROL, bias_penalty="centred"), params=dict(lambda_case_bias=0.5))
    p = _model(switches=dict(aa.CONTROL, bias_penalty="plain"), params=dict(lambda_case_bias=0.5))
    for model in (m, p):
        with torch.no_grad():
            model.base.biases.copy_(b)
    c0, p0 = float(m.bias_penalty(0.5).detach()), float(p.bias_penalty(0.5).detach())
    with torch.no_grad():
        m.base.biases.add_(100.0)
        p.base.biases.add_(100.0)
    assert math.isclose(float(m.bias_penalty(0.5).detach()), c0, rel_tol=1e-5)
    assert not math.isclose(float(p.bias_penalty(0.5).detach()), p0, rel_tol=1e-2)
    # task + regulariser gradients (taken separately) add up to the gradient of their sum
    from model.common.core import CoreConfig, make_optimizer
    m.train()
    cc = CoreConfig(task_type="classification", **_settings()(dict(BASE, lambda_case_bias=0.5)))
    opt = make_optimizer(m.base, cc)
    groups = aa.parameter_groups(m, opt)
    params = groups["all"]
    r = m.retrieve(m.base.cases[:6] + 0.2, query_case_ids=torch.arange(6))
    task, _ = m.task_loss(r, torch.tensor([0, 1, 2, 0, 1, 2]))
    reg = m.bias_penalty(0.5)
    gt, gr = aa.split_gradients(task, params), aa.split_gradients(reg, params)
    opt.zero_grad()
    (task + reg).backward()
    for p_, a, c in zip(params, gt, gr):
        total = p_.grad if p_.grad is not None else torch.zeros_like(p_)
        assert torch.allclose(a + c, total, rtol=1e-5, atol=1e-8)
    norms = aa.group_norms(groups, {id(q): a for q, a in zip(params, gt)})
    opt_groups = [k for k in norms if k not in ("bias", "all")]
    assert math.isclose(norms["all"] ** 2, sum(norms[k] ** 2 for k in opt_groups), rel_tol=1e-6)
    rn = aa.group_norms(groups, {id(q): a for q, a in zip(params, gr)})
    assert rn["bias"] > 0 and math.isclose(rn["bias"], rn["all"], rel_tol=1e-6) and rn["glocal"] == 0.0
    # in training: the penalty acts, stays out of the validation criterion, and is recorded per group
    data = _tensor_data("classification")
    with _quiet():
        _, info = aa.fit("nnknn_aa_bc", dict(BASE, lambda_case_bias=0.5), data, 7, 2, 1, _settings())
    assert info["spec"]["bias_penalty_active"] and info["spec"]["bias_penalty"] == "centred"
    # the floored class loss is the control value: not marked active (like every other *_active flag)
    assert info["spec"]["loss"] == "class_mass_floor" and not info["spec"]["loss_active"]
    hist = info["history"]
    # epoch 1, first batch: every bias holds the uniform warm start, so the centred penalty has no gradient yet
    assert hist[0]["grad_reg_norm"]["bias"] == pytest.approx(0.0, abs=1e-12) and hist[-1]["grad_reg_norm"]["bias"] > 0
    for h in hist:
        assert h["val_criterion"] == h["val_task"] and 0.0 <= h["clip_fraction"] <= 1.0
    with pytest.raises(ValueError, match="exactly"):
        aa.fit("nnknn_aa_bc", dict(BASE), data, 7, 2, 1, _settings())
    with pytest.raises(ValueError, match="positive"):
        aa.fit("nnknn_aa_bc", dict(BASE, lambda_case_bias=0.0), data, 7, 2, 1, _settings())


# --------------------------------------------------------------------------- 8. identical patterns


def test_8_identical_init_zero_mixing_gradient_and_equal_pattern_gradients():
    m = _model(switches=dict(aa.ACG, pattern_init="identical"))
    Fw = m.base.glocal_weightor.feature_weights
    assert torch.allclose(Fw, Fw[:1].expand_as(Fw))
    G = m.base.glocal_weights
    assert torch.allclose(G, torch.full_like(G, 0.25))
    m.train()
    r = m.retrieve(m.base.cases[:6] + 0.3, query_case_ids=torch.arange(6))
    loss, _ = m.task_loss(r, torch.tensor([0, 1, 2, 0, 1, 2]))
    loss.backward()
    assert float(G.grad.abs().max()) < 1e-7
    assert float(Fw.grad.abs().max()) > 0 and torch.allclose(Fw.grad, Fw.grad[:1].expand_as(Fw.grad), rtol=1e-5,
                                                               atol=1e-9)
    # the warm start was recomputed with the identical patterns
    assert m.base.t1_bias_init.get("after") == "identical patterns"
    with pytest.raises(ValueError, match="S > 1"):
        _model(switches=dict(aa.ACG, pattern_init="identical"), params=dict(glocal_fw_set_num=1))


# --------------------------------------------------------------------------- 9. target shape


def test_9_target_shape_flat_and_column_agree_two_columns_raise():
    m = _model(task="regression")
    m.train()
    y = torch.randn(6)
    grads = []
    for target in (y, y.view(-1, 1)):
        m.zero_grad()
        r = m.retrieve(m.base.cases[:6] + 0.1, query_case_ids=torch.arange(6))
        loss, _ = m.task_loss(r, target)
        loss.backward()
        grads.append((float(loss.detach()), m.base.biases.grad.clone(), m.base.glocal_weightor.feature_weights.grad.clone()))
    assert math.isclose(grads[0][0], grads[1][0], rel_tol=1e-6)
    assert torch.allclose(grads[0][1], grads[1][1]) and torch.allclose(grads[0][2], grads[1][2])
    r = m.retrieve(m.base.cases[:6] + 0.1)
    with pytest.raises(ValueError, match="one value per row"):
        m.task_loss(r, torch.randn(6, 2))
    data = _tensor_data("regression")
    data["y_train"] = data["y_train"].view(-1, 1).repeat(1, 2)
    with pytest.raises(ValueError, match="one value per row"):
        aa.fit("nnknn_aa_idd", dict(BASE), data, 7, 2, 1, _settings())
    # documented: the core's train_model broadcast ([B] predictions against [B, 1] targets -> [B, B])
    pred = torch.tensor([2.0, -2.0], requires_grad=True)
    broadcast = torch.mean((pred - torch.tensor([[2.0], [-2.0]])) ** 2)
    (g_b,) = torch.autograd.grad(broadcast, pred)
    flat = torch.mean((pred - torch.tensor([2.0, -2.0])) ** 2)
    (g_f,) = torch.autograd.grad(flat, pred)
    assert math.isclose(float(broadcast.detach()), 8.0) and torch.allclose(g_b, torch.tensor([2.0, -2.0]))
    assert float(flat.detach()) == pytest.approx(0.0) and torch.allclose(g_f, torch.zeros(2))


# --------------------------------------------------------------------------- 10. eval mode


def _committed_reuse_stub():
    """A stand-in for model/t1/reuse.py, which carries another author's uncommitted edits: sync.py imports only
    ``adapter_optimizer`` from it, copied here verbatim from the committed file (git HEAD), so this test never runs the
    working-tree reuse.py."""
    import types
    from model.device_utils import adam_kwargs_for_device

    def adapter_optimizer(params, lr: float, weight_decay: float, device) -> torch.optim.Optimizer:
        """Adam without weight decay (unchanged default); decoupled AdamW otherwise."""
        if weight_decay == 0:
            return torch.optim.Adam(params, lr=lr, **adam_kwargs_for_device(device))
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, **adam_kwargs_for_device(device))
    stub = types.ModuleType("model.t1.reuse")
    stub.adapter_optimizer = adapter_optimizer
    return stub


def test_10_projector_mode_free_at_dropout_zero_and_sync_adapter_phase_in_eval_mode(monkeypatch):
    from model.nnknn_model import MLPFeatureProjector
    torch.manual_seed(0)
    proj = MLPFeatureProjector(hidden_dims=(8, 4), dropout=0.0)
    x = torch.randn(5, 3)
    with torch.no_grad():
        proj(x)
    assert not any(isinstance(mod, (torch.nn.Dropout, torch.nn.BatchNorm1d)) for mod in proj.modules())
    proj.train()
    a = proj(x)
    proj.eval()
    assert torch.allclose(a, proj(x), atol=1e-7)
    assert any(isinstance(mod, torch.nn.Dropout) for mod in MLPFeatureProjector((8, 4), dropout=0.5).modules())
    # model/t1/sync.py (committed; read-only): the adapter-only phase runs the encoder in eval mode. sync.py is
    # imported afresh against the committed reuse.adapter_optimizer (stub above), never the working-tree reuse.py;
    # monkeypatch restores sys.modules and the package attributes afterwards.
    import importlib
    import model.t1 as t1_package
    from model.common.core import CoreConfig, build_model
    monkeypatch.setitem(sys.modules, "model.t1.reuse", _committed_reuse_stub())
    monkeypatch.setattr(t1_package, "reuse", sys.modules["model.t1.reuse"], raising=False)
    # record the current state (present or absent) so that the undo restores it, then import sync afresh
    monkeypatch.setitem(sys.modules, "model.t1.sync", None)
    monkeypatch.setattr(t1_package, "sync", None, raising=False)
    del sys.modules["model.t1.sync"]
    delattr(t1_package, "sync")
    sync = importlib.import_module("model.t1.sync")
    assert sync.adapter_optimizer is sys.modules["model.t1.reuse"].adapter_optimizer
    SyncConfig, train_synchronized = sync.SyncConfig, sync.train_synchronized
    X, y = _fake_xy("classification", n=30, duplicate=False)
    Xv, yv = _fake_xy("classification", n=9, seed=1, duplicate=False)
    data = SimpleNamespace(X_train=torch.tensor(X), y_train=torch.tensor(y), X_val=torch.tensor(Xv),
                           y_val=torch.tensor(yv), num_classes=3)
    cc = CoreConfig(task_type="classification", representation="mlp", mlp_dims=(8, 4), mlp_dropout=0.5, tau=0.5,
                    top_k=5, pre_topk_mask=False, seed=0, batch_size=16)
    with _quiet():
        model = build_model(data.X_train, data.y_train, cc, 3)
    calls = []
    fe = model.feature_extractor
    fe.register_forward_hook(lambda mod, inp, out: calls.append(
        (mod.training, torch.is_grad_enabled(), any(p.requires_grad for p in mod.parameters()))))
    sc = SyncConfig(schedule="independent", w_pre=1.0, w_post=0.0, w_near=0.0, v_post=1.0, v_delta=0.0, v_small=0.0,
                    output_mode="nominal_residual_scores", epochs=2, patience=1, seed=0, diagnostics_every=0)
    with _quiet():
        train_synchronized(model, data, cc, sc, None, near_scale=1.0)
    adapter_phase = [c for c in calls if c[1] and not c[2]]  # gradients on, encoder frozen
    retrieval_phase = [c for c in calls if c[1] and c[2]]
    assert adapter_phase and all(not training for training, _, _ in adapter_phase)
    assert retrieval_phase and all(training for training, _, _ in retrieval_phase)


# --------------------------------------------------------------------------- 11. explanation top-K


def test_11_explanation_topk_never_returns_an_excluded_case():
    X, y = _fake_xy("classification", n=8, duplicate=True)  # case 1 duplicates case 0
    m = _model(switches=aa.ALL, params=dict(lambda_case_bias=0.1), X=torch.tensor(X), y=torch.tensor(y))
    ids = torch.arange(8)
    ex = aa.explanation_topk(m, m.base.cases, 3, query_case_ids=ids, distance_exclusion=True)
    r = m.retrieve(m.base.cases, query_case_ids=ids, distance_exclusion=True)
    for i in range(8):
        chosen = ex["indices"][i][ex["valid"][i]]
        assert not r["excluded"][i, chosen].any()
        assert i not in chosen.tolist()
        # the K highest attentions of the full vector
        top = torch.topk(r["weights"][i].masked_fill(r["excluded"][i], -1), 3).values
        assert torch.allclose(r["weights"][i, chosen].sort(descending=True).values, top)
        assert torch.isclose(ex["weights"][i].sum(), torch.tensor(1.0))
    assert not (0 in ex["indices"][1].tolist() or 1 in ex["indices"][0].tolist())  # distance-excluded duplicate
    # K above the eligible count: padding with -1, never an excluded case
    big = aa.explanation_topk(m, m.base.cases[:1], 20, query_case_ids=ids[:1], distance_exclusion=True)
    assert int(big["valid"].sum()) == 6 and (big["indices"][0] == -1).sum() == 2
    # with the pre-top-k mask: only the K cases inside the mask can be explained
    msk = _model(switches=dict(aa.CONTROL, pre_topk=aa.TOPK), params=dict(top_k=3), X=torch.tensor(X),
                 y=torch.tensor(y))
    e2 = aa.explanation_topk(msk, msk.base.cases[:2] + 0.5, 5)
    assert int(e2["valid"].sum(1).max()) == 3 and int(e2["support"].sum(1).max()) == 3


# --------------------------------------------------------------------------- extra: the family table and reload


def test_family_table_and_state_round_trip(monkeypatch):
    assert set(aa.PHASES[1]) == {"nnknn_aa_idd", "nnknn_aa_dloo", "nnknn_aa_entx", "nnknn_aa_msk", "nnknn_aa_gid",
                                 "nnknn_aa_bc", "nnknn_aa_la"}
    assert set(aa.PHASES[2]) == {"nnknn_aa_bp", "nnknn_aa_ll", "nnknn_aa_all", "nnknn_aa_all_g", "nnknn_aa_all_tac",
                                 "nnknn_aa_all_i", "nnknn_aa_all_b", "nnknn_aa_all_c", "nnknn_aa_all_m"}
    for fam in aa.FAMILIES:
        aa.family_switches(fam)
    assert aa.family_switches("nnknn_aa_all") == aa.check_switches(aa.ALL)
    diff = {f: {k for k in aa.CONTROL if aa.family_switches(f)[k] != aa.ALL[k]}
            for f in aa.PHASES[2] if f.startswith("nnknn_aa_all")}
    assert diff == dict(nnknn_aa_all=set(), nnknn_aa_all_g={"weighting"}, nnknn_aa_all_tac=set(),
                        nnknn_aa_all_i={"loo"}, nnknn_aa_all_b={"bias_penalty"}, nnknn_aa_all_c={"locality"},
                        nnknn_aa_all_m={"pre_topk"})
    assert aa.required_keys(aa.ALL, "classification") == af.BASE_PARAMETERS | {"lambda_case_bias"}
    assert aa.required_keys(aa.ALL, "regression") == af.BASE_PARAMETERS | {"lambda_case_bias", "lambda_expdist"}
    for task, fam, params in (("regression", "nnknn_aa_all", dict(lambda_case_bias=0.1, lambda_expdist=0.2)),
                              ("classification", "nnknn_aa_all_m", dict(lambda_case_bias=0.1)),
                              ("classification", "nnknn_aa_entx", {}), ("regression", "nnknn_aa_gsc", {}),
                              ("regression", "nnknn_aa_ll", dict(lambda_expdist=0.2))):
        full = _split(monkeypatch, task)
        with _quiet():
            model, info = aa.fit(fam, dict(BASE, **params), _data(full), 7, 3, 2, _settings())
        state = dict(model_state={k: v.detach().clone() for k, v in model.state_dict().items()}, info=info)
        with _quiet():
            again = aa.from_state(state)
        assert _rel_close(aa.predict(again, full.X_test), aa.predict(model, full.X_test), rtol=1e-6)
        diag = aa.diagnostics(again, full.X_test, full.y_test)
        assert diag["audit_spec"]["normalizer"] == info["spec"]["normalizer"]
        assert diag["test_empty_rows"] == 0 and 0 <= diag["test_top1_not_nearest_share"] <= 1
        if task == "regression":
            assert diag["sigma_y"] == info["spec"]["sigma_y"] and diag["test_topk_excess"] >= 0
        else:
            assert 0 <= diag["test_zero_true_mass_share"] <= 1
    with pytest.raises(ValueError, match="classification"):
        aa.fit("nnknn_aa_mskl", dict(BASE), _data(_split(monkeypatch, "regression")), 7, 2, 1, _settings())


# --------------------------------------------------------------------------- the tool (tools/t1_audit_ablate.py)
# Nothing below writes under the real runs/ or results/: units go to tmp_path (NNKNN_RUNS), summaries to tmp_path.


def _tool():
    from tools import t1_audit_ablate as tat
    return tat


def test_grid_search_opt_in_set_is_the_family_table():
    import tools.t1_grid_search as gs
    assert gs.AUDIT_ABLATE == frozenset(aa.FAMILIES)
    assert not gs.AUDIT_ABLATE & (gs.ALLCASE_FIX | gs.ABLATE_CORE | gs.PREP_VARIANTS | gs.NNKNN_VARIANTS)


def test_jobs_lines_match_the_r760_queue_format_and_the_design_counts():
    tat = _tool()
    tasks = list(tat.stems())
    assert len(tasks) == 29
    keys = {"name", "cwd", "argv", "log", "est_seconds", "mem_gb"}
    flags = {"regression__yacht": True, "regression__car": True}
    counts = {}
    for phase in ("1", "rf1", "2", "rf2", "summary"):
        lines = tat.phase_jobs(phase, tasks, flags=flags)
        counts[phase] = len(lines)
        assert all(set(j) == keys and "after" not in j for j in lines)
        assert len({j["name"] for j in lines}) == len(lines)
        for j in lines:
            assert j["cwd"] == "/mnt/largedata/NN-KNN/neural-cbr" and j["argv"][0] == "/mnt/largedata/NN-KNN/.venv/bin/python"
            assert j["log"].startswith("/mnt/largedata/NN-KNN/logs/audit_ablate_20261208_r760/")
            assert isinstance(j["est_seconds"], int) and j["est_seconds"] > 0 and j["mem_gb"] >= 2
            if phase in ("1", "2"):
                _, tool, cfg, of, fam, w, one, st, study, out, outdir = j["argv"]
                stem = cfg.rsplit("/", 1)[1].split("__")
                assert tool == "tools/t1_grid_search.py" and of == "--only-family" and fam.startswith("nnknn_aa_")
                assert (w, one, st, study, out) == ("--workers", "1", "--study", "audit_ablate_20261208_r760", "--out")
                assert outdir == f"results/t1/audit_ablate_20261208_r760/grid/{stem[0]}__{stem[1]}/{fam}"
            elif phase.startswith("rf"):
                assert j["argv"][1:4] == ["tools/t1_audit_ablate.py", "pairrf", "--study"]
                assert j["argv"][5] == "--tasks" and j["argv"][7] == "--seeds" and j["argv"][9] == "--arms"
    # design section 7: 162 training lines (idd 29, dloo 10, entx 29, msk 29, gid 21, bc 29, la 15); rf1 = 486 + 87;
    # phase 2 with 2 flagged tasks: 6 x 29 + 2 x 15 + 2; rf2 = 3 per phase-2 training line
    assert counts == {"1": 162, "rf1": 573, "2": 206, "rf2": 618, "summary": 1}
    # the phase-1 fixed configs are generated from committed files alone and are up to date
    for path, text in tat.p1_outputs(None):
        assert path.read_text() == text, path.name
    # the pilot plan rule on the recorded training sizes, and its 7 lines
    plan = tat.pilot_plan({t: v[0] for t, v in tat.SIZES.items()})
    assert plan["bias"] == ["classification__tabarena_363681", "classification__zebra", "regression__car",
                            "regression__body_fat"]
    assert plan["locality"] == ["regression__car", "regression__body_fat", "regression__airfoil"]
    pl = tat.pilot_jobs(plan)
    assert len(pl) == 7 and all(set(j) == keys for j in pl)
    assert pl[0]["argv"][1:4] == ["tools/t1_audit_ablate.py", "pilot", "--study"]
    assert pl[0]["argv"][-6:] == ["--lambdas", "0.01", "0.1", "1.0", "10.0", "100.0"]
    ext = tat.pilot_jobs(plan, extend=True)
    assert ext[-1]["argv"][-1] == "100.0" and ext[0]["argv"][-1] == "1000.0" and ext[0]["name"].endswith("_ext")


def test_pilot_rule_on_synthetic_gradient_ratios():
    tat = _tool()
    hist = [dict(epoch=e, grad_task_norm=dict(bias=2.0, all=4.0), grad_reg_norm=dict(bias=0.02 * e, all=1.0))
            for e in range(1, 4)] + [dict(epoch=4, grad_task_norm=dict(bias=0.0), grad_reg_norm=dict(bias=1.0))]
    r, per = tat.unit_ratio(hist, "bias")
    assert r == pytest.approx(0.02) and math.isnan(per[-1])
    assert tat.unit_ratio(hist, "all")[0] == pytest.approx(0.25)
    # median over tasks; the grid starts at the smallest lambda whose median ratio >= 0.01, three decades
    got = tat.pilot_rule({0.01: 0.0004, 0.1: 0.004, 1.0: 0.04, 10.0: 0.4, 100.0: 4.0})
    assert got["outcome"] == "ok" and got["grid"] == [1.0, 10.0, 100.0] and not got["lower_edge"]
    assert tat.pilot_rule({0.01: 0.01, 0.1: 0.1})["grid"] == [0.01, 0.1, 1.0]
    assert tat.pilot_rule({0.01: 1e-5, 0.1: float("nan")})["outcome"] == "extend"
    plan = dict(bias=["a", "b", "c"], locality=["r"])
    scale = {"a": 1e-2, "b": 2e-2, "c": 1.0}  # r = scale x lambda; median task b

    def rows(extend):
        out = [dict(term="bias", task=t, lam=lam, ratio_median=s * lam) for t, s in scale.items()
               for lam in tat.term_lambdas("bias", extend)]
        return out + [dict(term="locality", task="r", lam=lam, ratio_median=1e-6 * lam)
                      for lam in tat.term_lambdas("locality", extend)]
    res = tat.summarize_pilot(rows(False), plan)
    assert res["bias"]["grid"] == [1.0, 10.0, 100.0] and res["bias"]["outcome"] == "ok"
    assert res["locality"]["outcome"] == "extend" and res["locality"]["grid"] is None
    res = tat.summarize_pilot(rows(True), plan, extend=True)
    assert res["locality"]["outcome"] == "failed_after_extension" and res["locality"]["lambdas"][-1] == 100.0


def test_configs_render_lambda_grids_and_yaml_round_trip(tmp_path, monkeypatch):
    import yaml
    tat = _tool()
    assert tat._num(1e-5) == "0.00001" and yaml.safe_load(tat._num(100.0)) == 100.0
    monkeypatch.setattr(tat, "PACK", tmp_path)
    outs = dict((p.name, t) for p, t in tat.p1_outputs({"bias": [0.1, 1.0, 10.0], "locality": [0.01, 0.1, 1.0]}))
    assert len([n for n in outs if n.endswith("__bc.yaml")]) == 29 and len([n for n in outs if n.endswith("__la.yaml")]) == 15
    cfg = yaml.safe_load(outs["regression__yacht__la.yaml"])
    assert cfg["families"] == ["nnknn_aa_la"] and cfg["finalists"] == 1 and cfg.get("selection", "grid") == "grid"
    assert (cfg["screen_epochs"], cfg["screen_patience"]) == (cfg["refit_epochs"], cfg["refit_patience"]) == (300, 40)
    assert cfg["development_seeds"] == [20, 21] and cfg["grids"]["nnknn_aa_la"]["lambda_expdist"] == [0.01, 0.1, 1.0]
    (tmp_path / "regression__yacht__la.yaml").write_text(outs["regression__yacht__la.yaml"])
    cands = tat.arm_candidates_from(tmp_path / "regression__yacht__la.yaml", "regression__yacht", "la")
    assert sorted(p["lambda_expdist"] for p in cands.values()) == [0.01, 0.1, 1.0]
    for p in cands.values():
        aa.check_parameters("nnknn_aa_la", p, "regression")
    # phase 2 at given selections: ALL arms at tau_acft (all_tac at tau_ac), keys exactly as each family requires
    info = tat.task_info("regression__yacht")
    sel = dict(lambda_b=0.5, lambda_loc=0.2, tau_acft=1.0, ll_flag=True)
    for arm in tat.P2_ARMS:
        p = tat.p2_params(arm, info, sel)
        aa.check_parameters(tat.fam(arm), p, "regression")
        assert p["tau"] == (info["tau_ac"] if not arm.startswith("all") or arm == "all_tac" else 1.0)
    assert tat.ll_select({"a": (1.0, False), "b": (0.3, False), "c": (1e-6, True), "d": (3.0, False)}) == ["c", "b", "d"]


def test_compute_selected_takes_sigma_y_from_dev_seeds_only(monkeypatch):
    """The ll flag (sigma_y, MAD == 0) is a selection: it reads the training targets of dev seeds 20 / 21 only."""
    tat = _tool()
    asked = []
    scale = {20: 3.0, 21: 5.0}

    def load(stem, seed):
        asked.append(seed)
        y = np.linspace(-1.0, 1.0, 41) * scale.get(seed, 1000.0)
        return SimpleNamespace(y_train=y.astype(np.float32))
    monkeypatch.setattr(tat, "selected_value", lambda stem, arm, seeds, root=None: (0.1, [f"{arm}-{stem}"]))
    monkeypatch.setattr(tat, "tau_acft_of", lambda stem, seeds, source_root=None: (1.0, [f"acft-{stem}"]))
    tasks = ["regression__yacht", "classification__iris"]
    sel = tat.compute_selected(tasks, tat.SEEDS, load=load)
    assert sorted(set(asked)) == list(tat.DEV_SEEDS) and asked.count(20) == 1
    row = sel["regression__yacht"]
    assert set(row["sigma_y_seeds"]) == {"20", "21"}
    per = [float(aa.robust_scale(torch.as_tensor(load("x", s).y_train))[0]) for s in tat.DEV_SEEDS]
    assert row["sigma_y"] == pytest.approx(float(np.median(per))) and row["mad_zero"] is False
    assert row["ll_flag"]  # |ln sigma_y^2| > ln 4 with sigma_y about 2.4 (the eval-seed scale 1000 is never seen)
    assert sel["classification__iris"]["sigma_y"] is None and not sel["classification__iris"]["ll_flag"]


def test_reload_check_is_relative_for_regression():
    tat = _tool()
    assert tat.reproduces(0.05 * (1 + 5e-6), 0.05, "regression")
    assert not tat.reproduces(0.050008, 0.05, "regression")  # 1.6e-4 relative: refused (an absolute 1e-5 passed it)
    assert tat.reproduces(2.0 + 1.5e-5, 2.0, "regression") and not tat.reproduces(2.0 + 3e-5, 2.0, "regression")
    assert tat.reproduces(0.0, 0.0, "regression") and not tat.reproduces(1e-9, 0.0, "regression")
    assert tat.reproduces(0.1, 0.1 + 1e-10, "classification") and not tat.reproduces(0.1, 0.11, "classification")


def _fake_cells(tat, tasks, arms, seeds, rng):
    cells = {}
    for t in tasks:
        cls = tat.task_type_of(t) == "classification"
        info = tat.task_info(t)
        for a in arms:
            if not tat.applies(a, info, t == "regression__yacht"):
                continue
            for pipe in tat.PIPES:
                if pipe == "rf" and not tat.has_rf(a):
                    continue
                for s in seeds:
                    if cls:
                        wrong = int(rng.integers(0, 20))
                        c = dict(test_error=wrong / 100, err=wrong / 100, n=100, wrong=wrong)
                    else:
                        e = float(rng.uniform(0.3, 0.6)) * (0.9 if a == "all" else 1.0)
                        c = dict(test_error=e, err=e, n=100, wrong=None)
                    cells.setdefault((f"{a}_{pipe}", t), {})[s] = c
    return cells


def test_summarize_on_a_synthetic_study_writes_point_blocks_and_flags_missing_units(tmp_path, monkeypatch):
    import csv
    tat = _tool()
    tasks, seeds = list(tat.stems()), list(tat.SEEDS)
    arms = tat.expected_arms(2)
    cells = _fake_cells(tat, tasks, arms, seeds, np.random.default_rng(0))
    diag = [dict(task=t, seed=s, arm=a, w_neg_entry_share=0.1, top1_collapsed=1, n_queries=50, test_neff_median=3.0,
                 epochs_run=40, best_epoch=30, hit_budget=False, grad_task_all=1.0, grad_reg_all=0.1)
            for t in tasks[:3] for s in seeds for a in arms]
    missing = []
    monkeypatch.setattr(tat, "collect", lambda *a, **k: (cells, diag, {}, list(missing), []))
    monkeypatch.setattr(tat, "ll_flags", lambda: {"regression__yacht": True})
    monkeypatch.setattr(tat, "selected_file", lambda: {})
    monkeypatch.setattr(tat, "pilot_table", lambda root=None: ([], "no pilot plan"))
    monkeypatch.setattr(tat, "lambda_curves", lambda *a, **k: [])
    out = tmp_path / "res"
    with _quiet():
        assert tat.summarize("aa_test", tasks, seeds, out) == 0
    for pid, short, title, untrained in tat.POINTS:
        text = (out / "audit_points" / f"{pid}.md").read_text()
        assert text.rstrip().endswith("Conclusion:") and text.count("Conclusion:") == 1
        assert "|---" in text, pid  # every audit entry carries a table before its Conclusion line
        if untrained:
            assert "No trained arm" in text and "| point | evidence | unit test | reason |" in text, pid
            assert (untrained[0] or "none") in text, pid
    p5 = (out / "audit_points" / "P5-loo-id-or-distance.md").read_text()
    for needle in ("add-one", "reverse", "leave-one-out", "| idd vs ac | ret | all |", "| idd vs ac | rf | all |",
                   "dloo vs idd", "all_i vs all", "GMR > 1", "GMR < 1", "Holm p", "Interaction", "Diagnostics"):
        assert needle in p5, needle
    assert "| ll vs la |" in (out / "audit_points" / "P6-regression-locality-target-units.md").read_text()
    comp = list(csv.DictReader(open(out / "comparisons.csv")))
    prim = [r for r in comp if r["kind"] == "primary"]
    assert all(r["p_holm"] in ("", "nan") for r in prim if r["scope"] in ("S1", "repr_mlp"))
    assert all(r["descriptive"] == "True" for r in prim if r["A"] in ("ll", "dloo"))  # n < 10; dloo by declaration
    hl = [r for r in prim if r["hfamily"] == "H5" and r["scope"] == "all" and r["pipeline"] == "ret"]
    assert {(r["A"], r["B"]) for r in hl} == {("all", "ac"), ("all", "acft")} and all(r["tasks"] == "29" for r in hl)
    assert not [r for r in comp if r["pipeline"] == "rf" and "acl" in (r["A"], r["B"])]
    gid = next(r for r in prim if r["A"] == "gid" and r["scope"] == "all" and r["pipeline"] == "ret")
    assert gid["tasks_in_scope"] == "21"
    matrix = list(csv.DictReader(open(out / "ablation_matrix.csv")))
    assert [r["point"] for r in matrix] == [p[0] for p in tat.POINTS]
    p3 = next(r for r in matrix if r["point"].startswith("P3"))
    assert "test_11" in p3["unit_test"] and p3["not_trained"]
    app = (out / "audit_append.md").read_text()
    assert "not a PI decision" in app and "INCOMPLETE" not in app and app.count("Conclusion:") == len(tat.POINTS) + 1  # + the headline
    for name in ("per_task.csv", "diagnostics.csv", "interactions.csv", "selected.csv", "completeness.csv",
                 "ablation_matrix.md", "audit_points/ALL-headline.md"):
        assert (out / name).is_file(), name
    # a missing unit: still writes everything, says so, exits 2
    missing.append("regression__yacht s50 all_ret (nnknn_aa_all evaluation unit)")
    with _quiet():
        assert tat.summarize("aa_test", tasks, seeds, out) == 2
    assert "INCOMPLETE" in (out / "audit_append.md").read_text()
    assert list(csv.DictReader(open(out / "completeness.csv")))[0]["status"] == "missing"


@pytest.mark.parametrize("task,stem", [("classification", "classification__iris"), ("regression", "regression__yacht")])
def test_grid_branch_pairrf_and_summary_end_to_end(monkeypatch, tmp_path, task, stem):
    sys.path.insert(0, str(REPO / "tests"))
    import test_t1_insert_clean as tic
    import tools.t1_grid_search as gs
    from model.common import tracking
    from model.common.artifacts import config_id
    from model.t1 import records
    from tools import t1_insert_clean as itc
    tat = _tool()
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    full = tic._split(monkeypatch, task, n=90)
    cfg = tic._patch_task(monkeypatch, stem, full)
    seed, study = 50, "aa_test"
    tic._record_full_core(stem, full, cfg, seed)
    with _quiet():
        itc.run_split(tat.INS_STUDY, stem, seed, arms=("full",))

    def loader(s):
        return full
    loader.definition = {"dataset": cfg["dataset"], "splits": cfg["splits"]}
    p = dict(cfg["params"])
    with _quiet():  # the opt-in grid branches: fit, prediction, diagnostics
        row = gs.run_trial(Path("/nonexistent") / stem / "nnknn_aa_idd", "nnknn_aa_idd", config_id(p), p,
                           "evaluation", loader, seed, 4, 2, test=True, study=study)
    assert row["status"] == "completed" and row["active_case_count"] == len(full.y_train)
    assert row["allcase_fix_diagnostics"]["audit_spec"]["loo"] == "id_or_distance"

    def cands(s, arm):
        if arm != "idd":
            raise FileNotFoundError(arm)
        return {config_id(p): p}
    monkeypatch.setattr(tat, "arm_candidates", cands)
    monkeypatch.setattr(tat, "ll_flags", lambda: {})
    with _quiet():
        tat.run_pairrf(study, stem, seed, ("idd",))
    ev = tracking.load_unit(itc.ukey(study, stem, "idd_eval", seed), config=None, arrays=False)
    r = records.record(ev, "rows")[0]
    assert r["retrieval_error"] == pytest.approx(tat.trial_error(row)["err"], rel=1e-5, abs=1e-6)
    out = tmp_path / "res"
    monkeypatch.setattr(tat, "expected_arms", lambda upto: ("ac", "idd"))
    with _quiet():
        assert tat.summarize(study, [stem], [seed], out) == 0
    d = {x["arm"]: x for x in __import__("csv").DictReader(open(out / "diagnostics.csv"))}
    assert set(d) == {"ac", "idd"} and d["idd"]["epochs_run"] not in ("", None)
    p5 = (out / "audit_points" / "P5-loo-id-or-distance.md").read_text()
    assert "| idd vs ac | rf |" in p5 and p5.rstrip().endswith("Conclusion:")
    # an expected arm without units: listed as missing, exit 2
    monkeypatch.setattr(tat, "expected_arms", lambda upto: ("ac", "idd", "entx"))
    with _quiet():
        assert tat.summarize(study, [stem], [seed], out) == 2
    assert "entx_ret" in (out / "completeness.csv").read_text()


def test_declaration_and_r760_unit_paths(tmp_path):
    tat = _tool()
    text = (tat.PACK / "DECLARATION.md").read_text(encoding="utf-8")
    assert "exploratory, our choice, not a PI decision" in text and tat.DEFAULT_STUDY in text and tat.PILOT_STUDY in text
    for word in ("not edited", "Holm", "never retrained", "id_or_distance", "Conclusion:", "pilot_plan.json",
                 "lambda_grid.json", "selected.json", "Risks", "append-only"):
        assert word in text, word
    from model.common.tracking import MAX_PATH
    from model.t1 import records
    from tools import t1_insert_clean as itc
    root = tmp_path.resolve()
    units = [(s, tat.fam(a), "evaluation", "0" * 16, "s52") for s in tat.stems() for a in tat.AA_ARMS]
    units += [(itc.EXPERIMENT, s, u, "s52") for s in tat.stems() for u in tat.planned_units(tat.RF1_ARMS + tat.RF2_ARMS)]
    units += [(s, f, "pilot", "0" * 16, "s20") for s in tat.stems() for f in ("nnknn_aa_bc", "nnknn_aa_la")]
    longest = max(records.event_path_length(tat.DEFAULT_STUDY, *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20


def test_pilot_runner_records_validation_only_units_and_pilot_summary(monkeypatch, tmp_path):
    import json
    sys.path.insert(0, str(REPO / "tests"))
    import test_t1_insert_clean as tic
    from model.common import tracking
    from tools import t1_insert_clean as itc
    tat = _tool()
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    monkeypatch.setattr(tat, "PACK", tmp_path / "pack")
    full = tic._split(monkeypatch, "regression", n=60)
    tic._patch_task(monkeypatch, "regression__yacht", full)
    test_seen = []
    real_predict = aa.predict
    monkeypatch.setattr(aa, "predict", lambda m, X: test_seen.append(X is full.X_test) or real_predict(m, X))
    with _quiet():
        rows = tat.run_pilot(tat.PILOT_STUDY, "regression__yacht", "locality", [0.1, 1.0], root, epochs=3,
                             data_of=lambda s, seed: full)
    assert not any(test_seen)  # the test rows never reach the model
    assert [r["lam"] for r in rows] == [0.1, 1.0] and all(not r["test_stream_evaluated"] for r in rows)
    assert all(r["epochs_run"] == 3 and len(r["ratio_per_epoch"]) == 3 and r["ratio_group"] == "all" for r in rows)
    assert rows[1]["ratio_median"] > rows[0]["ratio_median"] > 0  # the regulariser gradient scales with lambda
    key = tat.pilot_key(tat.PILOT_STUDY, "regression__yacht", "locality", 0.1)
    assert key.unit[:3] == ("regression__yacht", "nnknn_aa_la", "pilot") and key.unit[-1] == "s20"
    opened = []
    real = tracking.open_run
    monkeypatch.setattr(tracking, "open_run", lambda *a, **k: opened.append(a) or real(*a, **k))
    with _quiet():
        tat.run_pilot(tat.PILOT_STUDY, "regression__yacht", "locality", [0.1, 1.0], root, epochs=3,
                      data_of=lambda s, seed: full)
    assert opened == []  # complete units are never recomputed
    # pilot-summary: a plan whose units are missing exits 2 (no bias units, and lambdas 0.01 / 10 never ran)
    (tmp_path / "pack").mkdir()
    plan = dict(bias=["regression__yacht"], locality=["regression__yacht"])
    (tmp_path / "pack" / "pilot_plan.json").write_text(json.dumps(plan))
    with _quiet():
        assert tat.main(["pilot-summary", "--root", str(root), "--out", str(tmp_path / "pres")]) == 2
    assert not (tmp_path / "pack" / "lambda_grid.json").exists()
    # with units for every lambda of both terms the rule passes: the ratio grows linearly in lambda (about 0.025 at
    # bias lambda 1 and 0.056 at locality lambda 0.1 on this data), so the grids start there
    with _quiet():
        tat.run_pilot(tat.PILOT_STUDY, "regression__yacht", "bias", [0.1, 1.0], root, epochs=3,
                      data_of=lambda s, seed: full)
    monkeypatch.setattr(tat, "PILOT_LAMBDAS", dict(tat.PILOT_LAMBDAS, bias=(0.1, 1.0), locality=(0.1, 1.0)))
    with _quiet():
        assert tat.main(["pilot-summary", "--root", str(root), "--out", str(tmp_path / "pres")]) == 0
    assert (tmp_path / "pres" / "pilot.csv").is_file()
    doc = json.loads((tmp_path / "pack" / "lambda_grid.json").read_text())
    assert doc["status"] == tat.STATUS and {t: doc["terms"][t]["outcome"] for t in plan} == dict(bias="ok", locality="ok")
    grids = tat.lambda_grid()  # what `configs --phase 1` reads
    assert grids == {"bias": [1.0, 10.0, 100.0], "locality": [0.1, 1.0, 10.0]}
    for g in grids.values():  # three consecutive decades
        assert len(g) == 3 and all(b == pytest.approx(10 * a) for a, b in zip(g, g[1:]))
    # (rendering these grids into the bc / la configs: test_configs_render_lambda_grids_and_yaml_round_trip)
    assert itc.task_config("regression__yacht")["params"]["tau"] == 0.5


# --------------------------------------------------------------------------- phase 3: the fair test (2026-12-09)


P3_NEW = ("ac_lb", "acg_lb", "acg_t", "entx_t", "msk_t", "all_t", "all_fin", "entx_tw")


def test_phase3_families_and_zero_lambda_only_in_all_fin(monkeypatch):
    tat = _tool()
    assert set(tat.P3_ARMS) == set(P3_NEW) | {"all_lb"}  # all_lb is the already-declared phase-3 family
    assert all(aa.FAMILIES[tat.fam(a)]["phase"] == 3 for a in tat.P3_ARMS)
    sw = {a: aa.family_switches(tat.fam(a)) for a in tat.P3_ARMS}
    assert sw["ac_lb"] == aa.check_switches(aa.CONTROL) and sw["acg_lb"] == sw["acg_t"] == aa.check_switches(aa.ACG)
    assert {k for k in aa.CONTROL if sw["entx_t"][k] != aa.CONTROL[k]} == {"normalizer"}
    assert sw["entx_tw"] == sw["entx_t"] == aa.family_switches("nnknn_aa_entx")  # stage 3c: only the tau grid differs
    assert {k for k in aa.CONTROL if sw["msk_t"][k] != aa.CONTROL[k]} == {"pre_topk"}
    assert sw["all_lb"] == sw["all_t"] == sw["all_fin"] == aa.check_switches(aa.ALL)
    zero = dict(BASE, lambda_case_bias=0.0, lambda_expdist=0.0)
    aa.check_parameters("nnknn_aa_all_fin", zero, "regression")
    for fam in ("nnknn_aa_all", "nnknn_aa_all_t", "nnknn_aa_all_lb", "nnknn_aa_bc"):
        with pytest.raises(ValueError, match="positive"):
            aa.check_parameters(fam, dict(BASE, lambda_case_bias=0.0, **({"lambda_expdist": 0.1} if fam != "nnknn_aa_bc"
                                                                          else {})), "regression")
    with pytest.raises(ValueError):
        aa.check_parameters("nnknn_aa_all_fin", dict(BASE, lambda_case_bias=-1.0, lambda_expdist=0.0), "regression")
    # lambda 0 switches the term off: all_fin at (0, 0) trains exactly as ALL without the penalty and the locality
    full = _split(monkeypatch, "regression")
    with _quiet():
        m0, i0 = aa.fit("nnknn_aa_all_fin", zero, _data(full), 7, 3, 2, _settings())
        m1, i1 = aa.fit("nnknn_aa_all", dict(BASE), _data(full), 7, 3, 2, _settings(),
                        switches=dict(aa.ALL, bias_penalty="none", locality="off"))
    assert not i0["spec"]["bias_penalty_active"] and not i0["spec"]["locality_active"]
    assert i0["history"][-1]["val_locality"] is None
    assert _rel_close(aa.predict(m0, full.X_test), aa.predict(m1, full.X_test), rtol=1e-6)
    # a positive lambda keeps the term on (the only change for every other family)
    with _quiet():
        _, i2 = aa.fit("nnknn_aa_all_fin", dict(BASE, lambda_case_bias=0.0, lambda_expdist=0.1), _data(full), 7, 2, 1,
                       _settings())
    assert i2["spec"]["locality_active"] and not i2["spec"]["bias_penalty_active"]


def test_phase3_configs_budgets_grids_and_jobs(tmp_path, monkeypatch):
    import yaml
    tat = _tool()
    sel = tat.selected_file()
    assert len(sel) == 29
    outs = dict((p.name, t) for p, t in tat.p3a_outputs(sel))
    assert len(outs) == 87
    for path, text in tat.p3a_outputs(sel):  # the committed phase-3a configs are up to date
        assert path.read_text() == text, path.name
    lb = yaml.safe_load(outs["regression__yacht__p3lb.yaml"])
    assert lb["selection"] == "fixed" and (lb["refit_epochs"], lb["refit_patience"]) == (600, 60)
    info = tat.task_info("regression__yacht")
    assert lb["families"] == ["nnknn_aa_ac_lb", "nnknn_aa_acg_lb", "nnknn_aa_all_lb"]
    assert {k: v[0] for k, v in lb["grids"]["nnknn_aa_ac_lb"].items()} == info["params"]
    assert {k: v[0] for k, v in lb["grids"]["nnknn_aa_all_lb"].items()} == tat.p2_params("all", info, sel["regression__yacht"])
    t = yaml.safe_load(outs["classification__zebra__p3t.yaml"])
    assert (t["screen_epochs"], t["screen_patience"], t["refit_epochs"], t["refit_patience"], t["finalists"]) == (
        60, 15, 300, 40, 3)  # the nnknn_acft re-selection settings
    zi = tat.task_info("classification__zebra")
    for f in ("nnknn_aa_acg_t", "nnknn_aa_entx_t", "nnknn_aa_msk_t"):
        assert t["grids"][f]["tau"] == [f_ * zi["tau_ac"] for f_ in (0.5, 1.0, 2.0, 4.0)]
    assert t["grids"]["nnknn_aa_msk_t"]["top_k"] == [5, 10, 20] and t["grids"]["nnknn_aa_acg_t"]["top_k"] == [10]
    at = yaml.safe_load(outs["classification__zebra__p3at.yaml"])
    g = at["grids"]["nnknn_aa_all_t"]
    assert (at["refit_epochs"], at["refit_patience"], at["screen_epochs"]) == (600, 60, 60)
    assert sel["classification__zebra"]["tau_acft"] in g["tau"] and len(g["tau"]) == 5  # tau_acft is off the x grid
    assert g["lambda_case_bias"] == [sel["classification__zebra"]["lambda_b"]] and "lambda_expdist" not in g
    # phase 3b at a given all_t selection: 0 is selectable, lambda_loc only on regression
    monkeypatch.setattr(tat, "PACK", tmp_path)
    sel3 = {k: dict(tau_all_t=2.0 * tat.task_info(k)["tau_ac"]) for k in sel}
    outs_b = dict((p.name, t) for p, t in tat.p3b_outputs(sel, sel3))
    assert len(outs_b) == 29
    for name, stem, n in (("regression__yacht__p3c.yaml", "regression__yacht", 30),
                          ("classification__iris__p3c.yaml", "classification__iris", 6)):
        cfg = yaml.safe_load(outs_b[name])
        gr = cfg["grids"]["nnknn_aa_all_fin"]
        assert gr["lambda_case_bias"] == [0.0, 0.01, 0.1, 1.0, 10.0, 100.0] and gr["tau"] == [sel3[stem]["tau_all_t"]]
        assert gr.get("lambda_expdist", None) == ([0.0, 0.001, 0.01, 0.1, 1.0] if n == 30 else None)
        (tmp_path / name).write_text(outs_b[name])
        cands = tat.arm_candidates_from(tmp_path / name, stem, "all_fin")
        assert len(cands) == n
        for p in cands.values():
            aa.check_parameters("nnknn_aa_all_fin", p, tat.task_type_of(stem))
        with pytest.raises(ValueError, match="budget"):  # the 600/60 config is refused for a 300/40 arm
            tat.arm_candidates_from(tmp_path / name, stem, "all")
    # the job lines: one training line per task and family, pair RF per task, seed and arm
    tasks = list(tat.stems())
    counts = {ph: len(tat.phase_jobs(ph, tasks, sel=sel)) for ph in ("3a", "3b", "rf3a", "rf3b", "summary3")}
    assert counts == {"3a": 203, "3b": 29, "rf3a": 609, "rf3b": 87, "summary3": 1}
    s3 = tat.phase_jobs("summary3", tasks)[0]
    assert s3["argv"][-2:] == ["--upto", "3"] and s3["name"] == "aa_summary3"
    j = next(x for x in tat.phase_jobs("3a", ["regression__yacht"], sel=sel) if x["name"].endswith("_all_t"))
    assert j["argv"][2].endswith("regression__yacht__p3at.yaml") and j["argv"][4] == "nnknn_aa_all_t"
    assert tat.p3_candidates("all_fin", info, None) == 30 and tat.p3_candidates("msk_t", info, None) == 12


def test_compute_selected_p3_reads_the_all_t_evaluation_units(monkeypatch):
    tat = _tool()
    asked = []
    monkeypatch.setattr(tat, "selected_value", lambda stem, arm, seeds, root=None, key=None:
                        asked.append((arm, key)) or (1.0, [f"{arm}-{stem}"]))
    out = tat.compute_selected_p3(["regression__yacht"])
    assert asked == [("all_t", "tau")]
    assert out["regression__yacht"]["tau_all_t"] == 1.0 and out["regression__yacht"]["ratio_to_tau_ac"] == 2.0


def test_configs_3b_per_task_then_complete_equals_one_shot(tmp_path, monkeypatch):
    """configs --phase 3b --tasks: a task whose all_t units are missing blocks only itself; writing the ready tasks
    first and the last one later gives the same selected_p3.json and p3c configs as one run over all 29."""
    import json
    tat = _tool()
    real_selected = (tat.PACK / "selected.json").read_text()
    tasks = list(tat.stems())
    late = "regression__tabarena_363705"
    assert late in tasks
    missing = {late}

    def selected_value(stem, arm, seeds, root=None, key=None):
        assert (arm, key) == ("all_t", "tau")
        if stem in missing:
            raise FileNotFoundError(f"{stem}: nnknn_aa_all_t evaluation unit not recorded")
        return 2.0 * tat.task_info(stem)["tau_ac"], [f"runs/{stem}/all_t/s{s}" for s in seeds]

    monkeypatch.setattr(tat, "selected_value", selected_value)

    def pack(name):
        repo = tmp_path / name
        p = repo / "configs" / "t1" / "audit_ablate_20261208"
        p.mkdir(parents=True)
        (p / "selected.json").write_text(real_selected)
        monkeypatch.setattr(tat, "REPO", repo)
        monkeypatch.setattr(tat, "PACK", p)
        return p

    def files(p):
        return {f.name: f.read_text() for f in sorted(p.iterdir()) if f.name != "selected.json"}

    def run(*argv):
        with _quiet():
            return tat.main(list(argv))

    # one shot, all 29 ready
    missing.clear()
    one = pack("one")
    assert run("configs", "--phase", "3b") == 0
    want = files(one)
    assert len([n for n in want if n.endswith("__p3c.yaml")]) == 29 and "selected_p3.json" in want
    assert not any(n.endswith(".tmp") for n in want)
    # incremental: the one-shot run refuses while a task is missing, the named ready tasks go through
    missing.add(late)
    inc = pack("inc")
    with pytest.raises(FileNotFoundError, match=late):
        run("configs", "--phase", "3b")
    assert files(inc) == {}
    ready = [t for t in tasks if t != late]
    assert run("configs", "--phase", "3b", "--tasks", *ready[:10]) == 0
    assert run("configs", "--phase", "3b", "--tasks", *ready[10:]) == 0  # merged, first ten kept
    part = files(inc)
    assert sorted(json.loads(part["selected_p3.json"])["tasks"]) == sorted(ready)
    assert {n: t for n, t in part.items() if n.endswith("__p3c.yaml")} == {
        n: t for n, t in want.items() if n.endswith("__p3c.yaml") and not n.startswith(late)}
    # jobs: the named tasks need only their own p3c configs; all 29 still need all 29
    out = tmp_path / "jobs.jsonl"
    assert run("jobs", "--phase", "3b", "--out", str(out), "--tasks", *ready) == 0
    assert len(out.read_text().splitlines()) == 28
    with pytest.raises(SystemExit, match="configs not written yet"):
        run("jobs", "--phase", "3b", "--out", str(out))
    with pytest.raises(SystemExit, match="--check"):
        run("configs", "--phase", "3b", "--check", "--tasks", late)
    with pytest.raises(SystemExit, match="only for --phase 3b"):
        run("configs", "--phase", "2", "--tasks", late)
    # the late task finishes (named by its bare dataset name): same files as the one-shot run
    missing.clear()
    assert run("configs", "--phase", "3b", "--tasks", "tabarena_363705") == 0
    assert files(inc) == want
    assert run("configs", "--phase", "3b", "--check") == 0
    assert run("configs", "--phase", "3b") == 0  # a later full run changes nothing
    assert files(inc) == want


def test_summarize_phase3_comparisons_by_task_type_and_p7_untestable(tmp_path, monkeypatch):
    import csv
    tat = _tool()
    tasks, seeds = list(tat.stems()), list(tat.SEEDS)
    arms = tat.expected_arms(3)
    assert set(tat.P3_ARMS) <= set(arms)
    cells = _fake_cells(tat, tasks, arms, seeds, np.random.default_rng(1))
    diag = [dict(task=t, seed=s, arm=a, n_queries=50, top1_collapsed=0, tiny_true_mass_share=0.0,
                 train_tiny_true_mass_best=0.0, train_tiny_true_mass_max=0.0, epochs_run=600, best_epoch=590,
                 hit_budget=True)
            for t in tasks for s in seeds for a in arms]
    sel = {t: {"acg_t.tau": 1.0, "msk_t.tau": 0.5, "msk_t.top_k": 5, "all_fin.lambda_case_bias": 0.0,
               "all_fin.lambda_expdist": 1.0, "entx_tw.tau": 8 * tat.task_info(t)["tau_ac"]} for t in tasks}
    sel["regression__yacht"]["entx_tw.tau"] = 32 * tat.task_info("regression__yacht")["tau_ac"]
    sel["classification__iris"]["entx_tw.tau"] = 2 * tat.task_info("classification__iris")["tau_ac"]
    monkeypatch.setattr(tat, "collect", lambda *a, **k: (cells, diag, sel, [], []))
    monkeypatch.setattr(tat, "ll_flags", lambda: {"regression__yacht": True})
    monkeypatch.setattr(tat, "selected_file", lambda: {})
    monkeypatch.setattr(tat, "pilot_table", lambda root=None: ([], "no pilot plan"))
    monkeypatch.setattr(tat, "lambda_curves", lambda *a, **k: [])
    out = tmp_path / "res"
    with _quiet():
        assert tat.summarize("aa_test", tasks, seeds, out, upto=3) == 0
    comp = list(csv.DictReader(open(out / "comparisons.csv")))
    prim = [r for r in comp if r["kind"] == "primary"]
    for scope, n in (("all", 29), ("classification", 14), ("regression", 15)):
        got = {(r["hfamily"], r["A"], r["B"]) for r in prim if r["scope"] == scope and r["pipeline"] == "ret"
               and r["hfamily"] in ("H6", "H7", "H8")}
        assert got == {("H6", "acg_t", "ac"), ("H6", "acg_lb", "ac_lb"), ("H7", "entx_t", "ac"), ("H7", "msk_t", "ac"),
                       ("H7", "entx_tw", "ac"), ("H8", "all_lb", "ac_lb"), ("H8", "all_fin", "ac_lb"),
                       ("H8", "all_fin", "ac")}, scope
        # stage 3c: entx_tw vs ac shares H7's Holm family with entx_t vs ac and msk_t vs ac
        assert {r["holm_family_size"] for r in prim if r["scope"] == scope and r["hfamily"] == "H7"} == {"3"}
        refs3 = {(r["A"], r["B"], r["pipeline"]) for r in comp if r["kind"] == "reference" and r["scope"] == scope}
        assert {(a, b, pp) for a in ("entx_tw",) for b in ("entx_t", "entx") for pp in tat.PIPES} <= refs3
        assert all(r["tasks"] == str(n) for r in prim if r["scope"] == scope and r["hfamily"] == "H8")
    h7 = next(r for r in prim if r["A"] == "entx_t" and r["scope"] == "all" and r["pipeline"] == "ret")
    assert h7["helps_if"] == "GMR > 1" and h7["role"] == "fair reverse"
    refs = {(r["point"], r["A"], r["B"]) for r in comp if r["kind"] == "reference" and r["scope"] == "all"}
    assert {("budget", "ac_lb", "ac"), ("P11", "all_t", "all_lb"), ("coef", "all_fin", "all_t")} <= refs
    # P7: every classification unit recorded zero true-class mass below the floor -> untestable, not "no effect"
    p7 = [r for r in prim if r["point"] == "P7"]
    assert p7 and all(r["reading"] == tat.P7_UNTESTABLE for r in p7)
    p7md = (out / "audit_points" / "P7-log-space-class-loss.md").read_text()
    assert "untestable on these tasks" in p7md and "no detectable difference" not in p7md
    assert "untestable on these tasks" in (out / "ablation_matrix.md").read_text()
    block = (out / "audit_points" / "PHASE3-fair-test.md").read_text()
    for needle in ("Scope all:", "Scope classification:", "Scope regression:", "| fair headline | all_fin vs ac | ret |",
                   "| fair reverse | msk_t vs ac | rf |", "all_fin.lambda_case_bias.where", "zero: 29", "hit_budget",
                   "| fair reverse | entx_tw vs ac | ret |", "| reference | entx_tw vs entx_t | rf |",
                   "| reference | entx_tw vs entx | ret |", "| entx_tw.tau.where | interior: 27, lower edge (2x): 1, "
                   "upper edge (32x): 1 | interior: 13, lower edge (2x): 1 | interior: 14, upper edge (32x): 1 |",
                   "| entx_tw.tau_over_tau_ac | 2.0: 1, 32.0: 1, 8.0: 27 |", "| entx_tw |"):
        assert needle in block, needle
    assert block.rstrip().endswith("Conclusion:") and block.count("Conclusion:") == 1
    srows = list(csv.DictReader(open(out / "selected_p3.csv")))
    assert srows[0]["msk_t.top_k"] == "5" and srows[0]["all_fin.lambda_case_bias.where"] == "zero"
    assert next(r for r in srows if r["task"] == "regression__yacht")["all_fin.lambda_expdist.where"] == "upper edge"
    where = {r["task"]: r["entx_tw.tau.where"] for r in srows}
    assert where["regression__yacht"] == "upper edge (32x)" and where["classification__iris"] == "lower edge (2x)"
    assert where["regression__airfoil"] == "interior" and "entx_t.tau.where" not in srows[0]
    app = (out / "audit_append.md").read_text()
    assert app.count("Conclusion:") == len(tat.POINTS) + 2  # + the headline and the phase-3 block
    assert "fair add-one ret" in (out / "ablation_matrix.md").read_text()
    assert __import__("json").loads((out / "summary.json").read_text())["p7_log_space"] == "untestable"
    # one unit with true-class mass in (0, 1e-6) on some epoch makes P7 testable: the declared reading again
    diag[0] = dict(diag[0], task="classification__iris", train_tiny_true_mass_max=0.01)
    with _quiet():
        assert tat.summarize("aa_test", tasks, seeds, out, upto=3) == 0
    comp = list(csv.DictReader(open(out / "comparisons.csv")))
    assert not any(r["reading"].startswith("untestable") for r in comp)
    assert tat.p7_status([]) is None


def test_phase3_declaration_and_unit_paths(tmp_path):
    tat = _tool()
    text = (tat.PACK / "DECLARATION.md").read_text(encoding="utf-8")
    for word in ("## 8. Phase 3", "2026-12-09", "nnknn_aa_all_fin", "selected_p3.json", "600/60", "{0, 0.01, 0.1, 1, 10, 100}",
                 "{0, 0.001, 0.01, 0.1, 1}", "untestable on these tasks", "F1", "F6", "Stage 3c", "2026-12-10",
                 "nnknn_aa_entx_tw", "{2, 4, 8, 16, 32} x tau_ac", "22 of 29", "exploratory", "jobs --phase rf3c"):
        assert word in text, word
    from model.common.tracking import MAX_PATH
    from model.t1 import records
    from tools import t1_insert_clean as itc
    root = tmp_path.resolve()
    units = [(s, tat.fam(a), stage, "0" * 16, sd) for s in tat.stems() for a in tat.P3_ARMS
             for stage, sd in (("evaluation", "s52"), ("screen", "s21"), ("refit", "s21"))]
    units += [(itc.EXPERIMENT, s, u, "s52") for s in tat.stems() for u in tat.planned_units(tat.P3_ARMS)]
    longest = max(records.event_path_length(tat.DEFAULT_STUDY, *u, root=root) for u in units)
    assert longest - len(str(root)) + len("/mnt/largedata/NN-KNN/runs") < MAX_PATH - 20


# --------------------------------------------------------------------------- stage 3c: entx_tw (2026-12-10)


def test_phase3c_entx_tw_configs_grid_and_jobs(tmp_path, monkeypatch):
    """p3w configs: committed and up to date, entx_t's p3t entry with only tau widened to {2, 4, 8, 16, 32} x tau_ac,
    written from committed files only (no selected.json / runs needed); jobs 3c / rf3c."""
    import yaml
    tat = _tool()
    outs = dict((p.name, t) for p, t in tat.p3w_outputs())
    assert len(outs) == 29 and all(n.endswith("__p3w.yaml") for n in outs)
    for name, text in outs.items():  # the committed stage-3c configs are up to date
        assert (tat.PACK / name).read_text() == text, name
    for stem in tat.stems():
        w = yaml.safe_load(outs[f"{stem}__p3w.yaml"])
        t = yaml.safe_load((tat.PACK / f"{stem}__p3t.yaml").read_text())
        assert w["families"] == ["nnknn_aa_entx_tw"]
        keys = ("development_seeds", "evaluation_seeds", "screen_epochs", "screen_patience", "refit_epochs",
                "refit_patience", "finalists", "torch_threads", "splits", "datasets")
        assert {k: w[k] for k in keys} == {k: t[k] for k in keys}, stem  # entx_t's settings
        gw, gt = w["grids"]["nnknn_aa_entx_tw"], t["grids"]["nnknn_aa_entx_t"]
        assert {k: v for k, v in gw.items() if k != "tau"} == {k: v for k, v in gt.items() if k != "tau"}
        tau_ac = tat.task_info(stem)["tau_ac"]
        assert gw["tau"] == [pytest.approx(f * tau_ac, rel=1e-12) for f in (2.0, 4.0, 8.0, 16.0, 32.0)]
        assert gt["tau"][-2:] == gw["tau"][:2]  # the two grids overlap at 2x and 4x
        cands = tat.arm_candidates_from(tat.PACK / f"{stem}__p3w.yaml", stem, "entx_tw")
        assert len(cands) == 5 == tat.p3_candidates("entx_tw", tat.task_info(stem), None)
        for p in cands.values():
            aa.check_parameters("nnknn_aa_entx_tw", p, tat.task_type_of(stem))
    # committed files only: no selected.json and no run root are read
    monkeypatch.setattr(tat, "selected_file", lambda: (_ for _ in ()).throw(AssertionError("selected.json read")))
    monkeypatch.setattr(tat, "arm_source", lambda *a, **k: (_ for _ in ()).throw(AssertionError("runs read")))
    with _quiet():
        assert tat.main(["configs", "--phase", "3c", "--check"]) == 0
    repo = tmp_path / "repo"
    pack = repo / "configs" / "t1" / "audit_ablate_20261208"
    monkeypatch.setattr(tat, "REPO", repo)
    monkeypatch.setattr(tat, "PACK", pack)
    with _quiet():
        assert tat.main(["configs", "--phase", "3c", "--check"]) == 1  # not written yet
        with pytest.raises(SystemExit, match="configs not written yet"):
            tat.main(["jobs", "--phase", "3c", "--out", str(tmp_path / "j.jsonl")])
        assert tat.main(["configs", "--phase", "3c"]) == 0
        assert tat.main(["configs", "--phase", "3c", "--check"]) == 0
    assert {f.name: f.read_text() for f in pack.iterdir()} == outs
    (pack / "regression__yacht__p3w.yaml").write_text("stale\n")
    with _quiet():
        assert tat.main(["configs", "--phase", "3c", "--check"]) == 1
    # jobs: one training line per task (the p3w config, family entx_tw), pair RF per task and seed
    tasks = list(tat.stems())
    jobs = tat.phase_jobs("3c", tasks)
    assert len(jobs) == 29 and len(tat.phase_jobs("rf3c", tasks)) == 87
    j = next(x for x in jobs if x["name"] == "aa_train_regression__yacht_entx_tw")
    assert j["argv"][2].endswith("regression__yacht__p3w.yaml") and j["argv"][4] == "nnknn_aa_entx_tw"
    rf = tat.phase_jobs("rf3c", ["regression__yacht"])
    assert [x["argv"][-1] for x in rf] == ["entx_tw"] * 3
    info = tat.task_info("regression__yacht")
    assert tat.p3_fits("entx_tw", info, None) == pytest.approx(5 * 2 * 0.2 + 3 * 2 + 3)
    assert "entx_tw" in tat.RF3C_ARMS and tat.CONFIG_OF["entx_tw"] == "p3w"


def test_summarize_upto3_with_entx_tw_absent_treats_it_as_missing(tmp_path, monkeypatch):
    """entx_tw units not recorded yet: collect lists them as missing (configs present or not), summarize --upto 3
    still writes every file, the entx_tw rows are not computable and the other phase-3 rows are unchanged; exit 2."""
    import csv
    tat = _tool()
    tasks, seeds = list(tat.stems()), list(tat.SEEDS)
    # the real collect: no p3w config (arm_candidates raises) and committed configs with an empty run root
    empty = tmp_path / "runs"
    empty.mkdir()
    for pack in (tmp_path / "nopack", tat.PACK):
        monkeypatch.setattr(tat, "PACK", pack)
        tat.arm_candidates.cache_clear()
        cells, diag, sel, missing, unavailable = tat.collect(tat.DEFAULT_STUDY, ["regression__yacht"], seeds,
                                                             ("entx_tw",), empty, empty, empty, empty, {})
        assert cells == {} and diag == [] and unavailable == []
        assert missing == [f"regression__yacht s{s} entx_tw_ret (nnknn_aa_entx_tw evaluation unit)" for s in seeds]
    tat.arm_candidates.cache_clear()
    # summarize with every other arm present
    arms = [a for a in tat.expected_arms(3) if a != "entx_tw"]
    cells = _fake_cells(tat, tasks, arms, seeds, np.random.default_rng(2))
    lost = [f"{t} s{s} entx_tw_ret (nnknn_aa_entx_tw evaluation unit)" for t in tasks for s in seeds]
    monkeypatch.setattr(tat, "collect", lambda *a, **k: (cells, [], {}, list(lost), []))
    monkeypatch.setattr(tat, "ll_flags", lambda: {"regression__yacht": True})
    monkeypatch.setattr(tat, "selected_file", lambda: {})
    monkeypatch.setattr(tat, "pilot_table", lambda root=None: ([], "no pilot plan"))
    monkeypatch.setattr(tat, "lambda_curves", lambda *a, **k: [])
    out = tmp_path / "res"
    with _quiet():
        assert tat.summarize("aa_test", tasks, seeds, out, upto=3) == 2
    comp = list(csv.DictReader(open(out / "comparisons.csv")))
    tw = [r for r in comp if "entx_tw" in (r["A"], r["B"]) and r["pipeline"] in tat.PIPES]
    assert tw and all(r["tasks"] == "0" and r["reading"] in ("not computable", "reference, not corrected") for r in tw)
    h7 = [r for r in comp if r["hfamily"] == "H7" and r["scope"] == "all" and r["pipeline"] == "ret"]
    assert {r["A"] for r in h7} == {"entx_t", "msk_t", "entx_tw"}
    assert all(r["holm_family_size"] == "2" for r in h7)  # only the computable rows are corrected
    assert all(r["tasks"] == "29" for r in h7 if r["A"] != "entx_tw")
    done = list(csv.DictReader(open(out / "completeness.csv")))
    assert len(done) == 87 and all("entx_tw" in r["item"] and r["status"] == "missing" for r in done)
    assert "INCOMPLETE STUDY (87 unit(s) missing)" in (out / "audit_append.md").read_text()
    assert (out / "audit_points" / "PHASE3-fair-test.md").is_file() and (out / "selected_p3.csv").is_file()
