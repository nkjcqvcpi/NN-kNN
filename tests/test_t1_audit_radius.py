"""Synthetic AC-Audit checks for the training radius and matrix distance path."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.t1 import allcase_fix as acf  # noqa: E402
from model.t1 import audit_ablate as aa  # noqa: E402
from model.t1 import audit_radius as radius  # noqa: E402
from tools.t1_grid_search import nnknn_core_settings  # noqa: E402


def _example(task="classification", n=70):
    x = torch.randn(n + 8, 4, generator=torch.Generator().manual_seed(11))
    x[n - 1] = x[0]
    params = dict(pre_topk_mask=False, representation="raw", top_k=10, lr_case=0.01, glocal_fw_set_num=1,
                  radius_divisor=8, lambda_case_bias=0.1)
    if task == "classification":
        y = torch.arange(len(x)) % 2
    else:
        params.update(representation="mlp", glocal_fw_set_num=4, lambda_expdist=0.1)
        y = x[:, :1] * 0.5
    data = dict(task=task, classes=2 if task == "classification" else None,
                X_train=x[:n], y_train=y[:n], X_val=x[n:], y_val=y[n:])
    return params, data


def _round_trip(model, info, data):
    assert all(t.device.type == "cpu" for t in model.state_dict().values())
    assert all(v.device.type == "cpu" for s in info["optimizer_state"]["state"].values()
               for v in s.values() if torch.is_tensor(v))
    restored = aa.from_state(dict(model_state=model.state_dict(), info=info))
    assert restored.spec["matrix_distance"] == model.spec["matrix_distance"]
    assert restored.base.tau == model.base.tau == model.base.config["tau"] == info["core"]["tau"]
    np.testing.assert_allclose(aa.predict(restored, data["X_val"]), aa.predict(model, data["X_val"]),
                               rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_radius_matches_fixed_temperature_training(task):
    params, data = _example(task)
    model, info = radius.fit(params, data, 7, 2, 1)
    assert not model.spec["matrix_distance"]
    record = info["radius"]
    assert record["k"] == 5 and record["divisor"] == params["radius_divisor"]
    assert record["B"] == info["bias_init"]["value"] > 0
    assert model.base.tau == record["tau"] == record["B"] / record["divisor"]
    assert record["fallback"] is None and not record["floored"]
    if task == "classification":
        # The single initial pattern is uniform. The last row duplicates the first.
        x = data["X_train"]
        d = torch.linalg.vector_norm(x[:, None] - x[None, :], dim=-1)
        d.fill_diagonal_(torch.inf)
        assert record["B"] == pytest.approx(d.kthvalue(5, dim=1).values.mean().item())
    fixed = dict(params, tau=record["tau"])
    fixed.pop("radius_divisor")
    ref, ref_info = aa.fit("nnknn_aa_all_i", fixed, data, 7, 2, 1, nnknn_core_settings)
    assert info["core"] == ref_info["core"]
    assert info["best_epoch"] == ref_info["best_epoch"]
    for key in ("train_loss", "val_loss"):
        assert [h[key] for h in info["history"]] == pytest.approx([h[key] for h in ref_info["history"]])
    np.testing.assert_allclose(aa.predict(model, data["X_val"]), aa.predict(ref, data["X_val"]),
                               rtol=1e-5, atol=1e-7)
    _round_trip(model, info, data)


@pytest.mark.parametrize("scale,fallback", [(5.0, "mean_nearest_positive"), (1.0, "unit_scale")])
def test_degenerate_radius_keeps_duplicates_and_excludes_only_self(scale, fallback):
    params, data = _example(n=12)
    x = data["X_train"].zero_()
    if scale == 5.0:
        x[6:, :2] = torch.tensor([3.0, 4.0])
    model, info = radius.fit(params, data, 7, 1, 1)
    assert info["bias_init"]["value"] == info["radius"]["B"] == 0.0
    assert info["radius"]["fallback"] == fallback
    assert info["radius"]["scale"] == pytest.approx(scale)
    assert model.base.tau == pytest.approx(scale / params["radius_divisor"])
    assert np.isfinite(info["best_val"])
    r = model.retrieve(x[:1], query_case_ids=[0])
    assert not r["support"][0, 0] and r["support"][0, 1:].all()
    _round_trip(model, info, data)


@pytest.mark.parametrize("divisor", [None, 0, -1, True, float("inf"), float("nan")])
def test_reject_invalid_divisor(divisor):
    params, data = _example()
    with pytest.raises(ValueError, match="radius_divisor"):
        radius.fit(dict(params, radius_divisor=divisor), data, 7, 1, 1)


def test_temperature_floor_and_parameter_contract():
    params, data = _example()
    with pytest.raises(ValueError, match="radius_divisor"):
        radius.fit(dict(params, tau=0.5), data, 7, 1, 1)
    with pytest.raises(ValueError, match="at least two"):
        radius.fit(params, _example(n=1)[1], 7, 1, 1)
    model, info = radius.fit(dict(params, radius_divisor=1e12), data, 7, 1, 1)
    assert info["radius"]["floored"] and model.base.tau == radius.MIN_TAU


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix_distance_and_gradients_with_duplicate_and_almost_duplicate(dtype):
    rng = torch.Generator().manual_seed(8)
    c = torch.randn(31, 23, generator=rng, dtype=dtype)
    q = torch.randn(7, 23, generator=rng, dtype=dtype)
    W = torch.rand(c.shape, generator=rng, dtype=dtype) + 0.2
    q[0] = c[0]
    c[1] = c[0]
    c[1, 0] = torch.nextafter(c[1, 0], torch.tensor(torch.inf, dtype=dtype))
    args = tuple(x.requires_grad_() for x in (q, c, W))
    out = radius.matrix_distance(*args)
    ref = acf.weighted_distance(*args)
    assert out[0, 0] == 0 and out[0, 1] > 0
    torch.testing.assert_close(out, ref)
    upstream = torch.randn(out.shape, generator=rng, dtype=dtype)
    grads = torch.autograd.grad(out, args, upstream)
    expected = torch.autograd.grad(ref, args, upstream)
    for actual, target in zip(grads, expected):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, target, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("n,active", [(800, False), (801, True)])
def test_training_size_selects_distance_and_preserves_it_on_reload(n, active):
    params, data = _example(n=n)
    model, info = radius.fit(params, data, 7, 1, 1)
    assert model.spec["matrix_distance"] is active
    assert info["history"][0]["train_self_retained_pairs"] == 0
    x = data["X_train"]
    r = model.retrieve(x[:1], query_case_ids=[0])
    assert r["distances"][0, -1] == 0 and r["support"][0, -1]
    _round_trip(model, info, data)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_train_on_cuda_return_on_cpu(task):
    params, data = _example(task, n=801)
    model, info = radius.fit(params, data, 7, 1, 1, device="cuda")
    assert np.isfinite(info["best_val"])
    assert info["history"][0]["train_self_retained_pairs"] == 0
    _round_trip(model, info, data)


def test_record_and_reuse_without_refitting(tmp_path, monkeypatch):
    from model.common import tracking
    from model.t1 import records
    from tools import t1_audit_radius as runner

    monkeypatch.setattr(runner, "EPOCHS", 2)
    stem, seed = "classification__zebra", 50
    data = runner.data_api.load_data(stem, seed)
    unit = runner.run_one("check", stem, seed, 1, data, root=tmp_path)
    cid, _ = runner.options(stem)[1]
    key = runner.unit_key("check", stem, cid, seed)
    assert not tracking.verify_run(tracking.unit_dir(key, tmp_path))
    loaded = tracking.load_unit(key, config=unit.config, root=tmp_path, arrays=True)
    state = loaded.load_state("model")
    model = aa.from_state(state)
    assert records.record(loaded, "row")["radius"] == state["info"]["radius"]
    np.testing.assert_allclose(aa.predict(model, data.X_test), loaded.array("test_prediction"), atol=1e-7)
    np.testing.assert_array_equal(loaded.array("test_target"), data.y_test.numpy())
    monkeypatch.setattr(radius, "fit", lambda *a, **kw: pytest.fail("refit a completed unit"))
    again = runner.run_one("check", stem, seed, 1, data, root=tmp_path)
    assert again.info.result_digest == unit.info.result_digest
