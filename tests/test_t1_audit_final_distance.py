"""Streaming initial radii and the opt-in AC-Audit matrix distance path."""
import dataclasses
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.common.core import CoreConfig  # noqa: E402
from model.t1 import allcase_fix as acf  # noqa: E402
from model.t1 import audit_ablate as aa  # noqa: E402
from model.t1 import audit_radius  # noqa: E402
from tools.t1_grid_search import nnknn_core_settings  # noqa: E402


def _build(task, fast, *, x=None, sets=4):
    family = "nnknn_aa_all_i"
    if x is None:
        x = torch.randn(37, 7, generator=torch.Generator().manual_seed(11))
        x[-1] = x[0]
    params = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01,
                  glocal_fw_set_num=sets, tau=0.5, lambda_case_bias=0.1)
    if task == "regression":
        y, classes = x[:, 0] - x[:, 1], None
        params["lambda_expdist"] = 0.1
    else:
        y, classes = torch.arange(len(x)) % 3, 3
    data = dict(X_train=x, y_train=y, task=task, classes=classes)
    core, audit = aa.check_parameters(family, params, task)
    cc = CoreConfig(task_type=task, seed=9, epochs=1, **nnknn_core_settings(core))
    spec = aa.make_spec(family, aa.family_switches(family), params, audit, cc, data, cc.seed)
    if fast:
        spec["fast_distance"] = True
    return aa.build(x, y, cc, classes, spec), cc


@pytest.mark.parametrize("fast", [False, True])
def test_fifth_radius_reduced_before_next_block(monkeypatch, fast):
    sizes = []
    topk = torch.topk

    def check_block(d, k, **kwargs):
        if k == 5:
            sizes.append(d.shape)
        return topk(d, k, **kwargs)

    monkeypatch.setattr(acf, "eval_rows", lambda n, dims, **kw: 7)
    monkeypatch.setattr(torch, "topk", check_block)
    model, _ = _build("classification", fast)
    assert sizes == [(7, 37)] * 5 + [(2, 37)]
    x = model.base.cases
    d = acf.weighted_distance(x, x, model.weights()).detach()
    d.fill_diagonal_(torch.inf)
    ref = float(d.kthvalue(5, dim=1).values.mean())
    if fast:
        assert model.base.case_default_bias == pytest.approx(ref)
    else:
        assert model.base.case_default_bias == ref
    assert model.base.t1_bias_init["value"] == model.base.case_default_bias


def test_zero_radius_fallback_excludes_identity_but_keeps_duplicates():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0]]).repeat_interleave(6, dim=0)
    model, _ = _build("classification", True, x=x, sets=1)
    info = audit_radius._radius(model, 8.0)
    assert info["B"] == 0 and info["fallback"] == "mean_nearest_positive"
    assert info["tau"] == pytest.approx(5.0 / 8)
    r = model.retrieve(x[:1], query_case_ids=[0])
    assert not r["support"][0, 0] and r["support"][0, 1:].all()
    assert torch.equal(r["distances"][0, :6], torch.zeros(6))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_fast_distance_values_and_backward(device, dtype):
    rng = torch.Generator().manual_seed(17)
    c = torch.randn(41, 23, generator=rng, dtype=dtype)
    q = torch.randn(9, 23, generator=rng, dtype=dtype)
    w = torch.rand(c.shape, generator=rng, dtype=dtype) + 0.3
    q[0] = c[0]
    c[1] = q[0]
    c[1, 0] = torch.nextafter(c[1, 0], torch.tensor(torch.inf, dtype=dtype))
    c[2:13] = q[1]
    c[13:24] = q[2]
    c[13:24, 0] = torch.nextafter(c[13:24, 0], torch.tensor(torch.inf, dtype=dtype))
    args = tuple(v.to(device).requires_grad_() for v in (q, c, w))
    out = acf.fast_distance(*args)
    ref = acf.weighted_distance(*args)
    assert out[0, 0] == 0 and out[0, 1] > 0
    assert (out[1, 2:13] == 0).all()
    assert (out[2, 13:24] > 0).all()
    torch.testing.assert_close(out, ref)
    upstream = torch.randn(out.shape, generator=rng, dtype=dtype).to(device)
    for actual, expected in zip(torch.autograd.grad(out, args, upstream), torch.autograd.grad(ref, args, upstream)):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_validation_one_retrieval_per_block_and_state_replay(monkeypatch, task):
    model, cc = _build(task, True)
    x = torch.randn(13, 7, generator=torch.Generator().manual_seed(27))
    y = torch.arange(len(x)) % 3 if task == "classification" else x[:, 0] - x[:, 1]
    info = dict(core=dataclasses.asdict(cc), spec=dict(model.spec), case_default_bias=model.base.case_default_bias)
    restored = aa.from_state(dict(model_state=model.state_dict(), info=info))
    assert restored.spec["fast_distance"]
    model.spec.pop("fast_distance")
    baseline = aa.validation(model, x, y)
    pred = aa.predict(model, x)
    calls = []
    retrieve = restored.retrieve

    def track(rows, **kwargs):
        calls.append(len(rows))
        return retrieve(rows, **kwargs)

    monkeypatch.setattr(restored, "retrieve", track)
    monkeypatch.setattr(acf, "eval_rows", lambda n, dims, **kw: 5)
    restored.train()
    got = aa.validation(restored, x, y)
    assert restored.base.training and calls == [5, 5, 3]
    assert got.keys() == baseline.keys()
    for k, expected in baseline.items():
        if expected is None:
            assert got[k] is None
        else:
            assert got[k] == pytest.approx(expected, rel=1e-5, abs=1e-7)
    np.testing.assert_allclose(aa.predict(restored, x), pred, rtol=1e-5, atol=1e-6)


def test_matrix_eval_chunks_scale_with_case_count():
    n = 32_000
    fast = acf.eval_rows(n, 1000, fast_distance=True)
    assert fast == acf.eval_rows(n, 2, fast_distance=True)
    assert fast > acf.eval_rows(n, 1000)
    assert fast * n <= 1 << 22
