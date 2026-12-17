"""Check the declared Round 9 audit path with duplicate rows and column targets."""
import pytest
import torch
from tools import t1_sota_stage1 as stage1, t1_sota_stage2 as stage2


@pytest.mark.parametrize("stem", ["classification__zebra", "regression__yacht"])
def test_round9_low_tau_training(stem, monkeypatch):
    monkeypatch.setenv("NNKNN_DEVICE", "cpu")
    task = stem.split("__")[0]
    cls = task == "classification"
    _, params = next((cid, p) for cid, p in stage2.r9_declared("aca_lt", stem)
                     if p["representation"] == "raw" and p["tau"] == .05
                     and p["lr_case"] == .05 and p["glocal_fw_set_num"] == 4)
    x = torch.randn(32, 3, generator=torch.Generator().manual_seed(50))
    x[1] = x[0]
    y = torch.arange(len(x)) % 2 if cls else x[:, :1] * 2
    data = dict(task=task, classes=2 if cls else None, X_train=x[:24], X_val=x[24:],
                y_train=y[:24], y_val=y[24:])
    family = stage2.ARMS["aca_lt"]["family"]
    model, info = stage1.fit_family(family, params, data, 50, 2, 2)
    assert info["core"]["lr_glocal"] == info["core"]["lr_case"] == .05
    assert model.spec["loo"] == "id" and model.spec["bias_penalty_active"]
    assert model.spec["locality_active"] == (not cls)
    assert all(h["train_self_retained_pairs"] == h["empty_rows"] == 0 for h in info["history"])
    r = model.retrieve(x[:1], query_case_ids=[0])
    assert not r["support"][0, 0] and r["support"][0, 1:].all()
    assert r["weights"][0, 1] > 0
    assert torch.isfinite(r["weights"]).all()
    w = model.effective(24)
    assert (w > 0).all() and torch.allclose(w.mean(1), torch.ones(24), rtol=1e-5)
    loss, skipped = model.task_loss(r, y[:1])
    assert not skipped and torch.isfinite(loss)
    if cls:
        # The nearest duplicate belongs to the other class. Compare against
        # an independent double-precision partition-function calculation.
        logits = r["scores"][0, 1:].double() / .05
        expected = logits.logsumexp(0) - logits[y[1:24] == y[0]].logsumexp(0)
        assert loss.item() == pytest.approx(expected.item(), rel=1e-5, abs=1e-6)
    else:
        assert info["history"][-1]["val_locality"] is not None


@pytest.mark.parametrize("arm,extra", [("aca_lt", 0), ("aca_cut", 2)])
def test_cutoff_only_during_training(arm, extra, monkeypatch):
    """A duplicate pair contributes exactly two ordered non-self exclusions with cutoff."""
    monkeypatch.setenv("NNKNN_DEVICE", "cpu")
    _, params = next((cid, p) for cid, p in stage2.r9_declared(arm, "classification__zebra")
                     if p["representation"] == "raw" and p["tau"] == .05
                     and p["lr_case"] == .05 and p["glocal_fw_set_num"] == 4)
    x = torch.randn(80, 3, generator=torch.Generator().manual_seed(50))
    x[65] = x[0]
    y = torch.arange(80) % 2
    data = dict(task="classification", classes=2, X_train=x[:72], y_train=y[:72],
                X_val=x[:8], y_val=y[:8])
    model, info = stage1.fit_family(stage2.ARMS[arm]["family"], params, data, 50, 3, 40)
    for h in info["history"]:
        assert h["train_self_retained_pairs"] == 0
        assert h["train_distance_excluded_pairs"] == extra
        assert h["batches"] == 2
    # An external query with matching features has no training ID.
    assert model.retrieve(x[:1])["support"].all()
    assert info["core"]["batch_size"] == 64
    assert info["core"]["weight_decay"] == pytest.approx(1e-5)
    assert info["best_val"] == pytest.approx(min(h["val_criterion"] for h in info["history"]))
