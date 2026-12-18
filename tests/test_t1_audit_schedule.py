"""AC-Audit continuation on synthetic rows, with deterministic validation curves."""
import copy
import dataclasses
import os
import sys
from pathlib import Path

import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.common.core import CoreConfig  # noqa: E402
from model.t1 import audit_ablate as aa  # noqa: E402
from model.t1 import audit_radius  # noqa: E402
from tools import t1_audit_schedule as schedule  # noqa: E402
from tools.t1_grid_search import nnknn_core_settings  # noqa: E402


def _example(task="classification"):
    x = torch.randn(80, 4, generator=torch.Generator().manual_seed(17))
    params = dict(pre_topk_mask=False, representation="mlp", top_k=10, lr_case=0.01,
                  glocal_fw_set_num=4, tau=0.5, lambda_case_bias=0.1)
    if task == "classification":
        y, classes = torch.arange(len(x)) % 3, 3
    else:
        params["lambda_expdist"] = 0.1
        y, classes = x[:, 0] - 0.5 * x[:, 1], None
    data = dict(task=task, classes=classes, X_train=x[:70], y_train=y[:70], X_val=x[70:], y_val=y[70:])
    return params, data


def _inputs(data):
    return data["X_train"], data["y_train"], data["X_val"], data["y_val"]


def _previous_stage(task):
    params, data = _example(task)
    model, info = aa.fit("nnknn_aa_all_i", params, data, 7, 1, 1, nnknn_core_settings)
    assert info["best_epoch"] == 1
    state = info["optimizer_state"]
    assert _steps(state) == {2}
    restored = aa.from_state(dict(model_state=model.state_dict(), info=info))
    cc = dataclasses.replace(CoreConfig(**info["core"]), epochs=4, patience=1,
                             lr_case=0.002, lr_glocal=0.003, lr_feature=0.0004)
    return restored, data, cc, state


def _steps(state):
    return {int(v["step"]) for v in state["state"].values()}


def _rates(opt):
    return {group["name"]: group["lr"] for group in opt.param_groups}


def _same_state(actual, expected):
    assert actual["param_groups"] == expected["param_groups"]
    torch.testing.assert_close(actual["state"], expected["state"], rtol=0, atol=0)


def _observe_order(monkeypatch, model):
    batches = []
    retrieve = model.retrieve

    def tracked(x, **kwargs):
        ids = kwargs.get("query_case_ids")
        if ids is not None:
            batches.append(ids.detach().cpu().clone())
        return retrieve(x, **kwargs)

    monkeypatch.setattr(model, "retrieve", tracked)
    return batches


def _check_order(batches, seed, epochs):
    generator = torch.Generator().manual_seed(seed)
    expected = [torch.randperm(70, generator=generator) for _ in range(epochs)]
    assert [len(b) for b in batches] == [64, 6] * epochs
    torch.testing.assert_close(torch.cat(batches), torch.cat(expected))


def test_default_training_starts_at_epoch_one_and_uses_config_seed(monkeypatch):
    family = "nnknn_aa_all_i"
    params, data = _example()
    core, audit = aa.check_parameters(family, params, data["task"])
    cc = CoreConfig(task_type=data["task"], seed=7, epochs=2, patience=1, **nnknn_core_settings(core))
    spec = aa.make_spec(family, aa.family_switches(family), params, audit, cc, data, cc.seed)
    results = []
    for kwargs in ({}, dict(optimizer_state=None, order_seed=None, keep_initial=False)):
        model = aa.build(data["X_train"], data["y_train"], cc, data["classes"], spec)
        batches = _observe_order(monkeypatch, model)
        curve = iter([0.8, 0.6])
        monkeypatch.setattr(aa, "validation", lambda *args: dict(val_criterion=next(curve)))
        opt, info = aa.train(model, *_inputs(data), cc, **kwargs)
        _check_order(batches, cc.seed, 2)
        assert info["best_epoch"] == 2 and info["best_val"] == 0.6
        assert [h["val_loss"] for h in info["history"]] == [0.8, 0.6]
        assert _steps(opt.state_dict()) == {4}
        results.append((model.state_dict(), opt.state_dict()))
    torch.testing.assert_close(results[0][0], results[1][0])
    _same_state(results[0][1], results[1][1])


def test_resume_restores_epoch_zero_with_new_rates_if_criterion_worsens(monkeypatch):
    model, data, cc, state = _previous_stage("regression")
    old_state, initial = copy.deepcopy(state), copy.deepcopy(model.state_dict())
    # Plain MSE improves, but the full regression validation criterion gets worse.
    curve = iter([(0.4, 0.5), (0.3, 0.6), (0.2, 0.7)])
    seen = []

    def validate(current, x, y):
        seen.append(current.base.biases.detach().clone())
        mse, total = next(curve)
        return dict(val_task=mse, val_mse_plain=mse, val_criterion=total)

    monkeypatch.setattr(aa, "validation", validate)
    opt, info = aa.train(model, *_inputs(data), cc, optimizer_state=state, order_seed=11, keep_initial=True)
    assert info["best_epoch"] == 0 and info["best_val"] == 0.5
    assert info["epochs_run"] == 2  # bad > patience
    torch.testing.assert_close(seen[0], initial["base.biases"])
    assert not torch.equal(seen[1], seen[0])
    torch.testing.assert_close(model.state_dict(), initial, rtol=0, atol=0)
    assert _rates(opt) == dict(case=cc.lr_case, glocal=cc.lr_glocal, feature=cc.lr_feature)
    assert _steps(opt.state_dict()) == {2}
    torch.testing.assert_close(opt.state_dict()["state"], old_state["state"], rtol=0, atol=0)
    _same_state(state, old_state)


def test_resume_continues_adam_and_restores_best_new_epoch(monkeypatch):
    model, data, cc, state = _previous_stage("classification")
    old_state = copy.deepcopy(state)
    batches = _observe_order(monkeypatch, model)
    curve = iter([0.8, 0.5, 0.6, 0.7])
    snapshots, actual_rates, events = [], [], []
    make_optimizer = aa.make_optimizer

    def observe_optimizer(*args):
        opt = make_optimizer(*args)
        opt.register_step_pre_hook(lambda current, args, kwargs: actual_rates.append(_rates(current)))
        return opt

    def validate(current, x, y):
        snapshots.append(copy.deepcopy(current.state_dict()))
        return dict(val_criterion=next(curve))

    def observe_validation(epoch, val, current, optimizer):
        assert current is model
        events.append((epoch, val["val_criterion"], _steps(optimizer.state_dict())))

    monkeypatch.setattr(aa, "make_optimizer", observe_optimizer)
    monkeypatch.setattr(aa, "validation", validate)
    opt, info = aa.train(model, *_inputs(data), cc, optimizer_state=state, order_seed=0, keep_initial=True,
                         on_validation=observe_validation)
    assert events == [(0, 0.8, {2}), (1, 0.5, {4}), (2, 0.6, {6}), (3, 0.7, {8})]
    assert info["best_epoch"] == 1 and info["best_val"] == 0.5
    assert info["epochs_run"] == 3
    _check_order(batches, 0, 3)  # zero is a valid seed distinct from cc.seed
    expected_rates = dict(case=cc.lr_case, glocal=cc.lr_glocal, feature=cc.lr_feature)
    assert actual_rates == [expected_rates] * 6 and _rates(opt) == expected_rates
    assert _steps(opt.state_dict()) == {4}  # two inherited steps plus the two in the best epoch
    torch.testing.assert_close(model.state_dict(), snapshots[1], rtol=0, atol=0)
    _same_state(state, old_state)


def test_resume_rejects_mismatched_optimizer_groups():
    model, data, cc, state = _previous_stage("classification")
    state["param_groups"][0]["name"] = "different"
    with pytest.raises(ValueError, match="Optimizer groups"):
        aa.train(model, *_inputs(data), cc, optimizer_state=state)


def _parent(task, *, use_radius=False):
    params, data = _example(task)
    if use_radius:
        del params["tau"]
        model, info = audit_radius.fit(dict(params, radius_divisor=8), data, 7, 1, 1)
    else:
        model, info = aa.fit("nnknn_aa_all_i", params, data, 7, 1, 1, nnknn_core_settings)
    return dict(model_state=model.state_dict(), info=info), data


@pytest.mark.parametrize("arm,factor,clip,sizes", [
    ("hold", 1.0, 0.5, [64, 6]),
    ("drop", 0.2, 0.5, [64, 6]),
    ("clip5", 1.0, 5.0, [64, 6]),
    ("even", 1.0, 0.5, [35, 35]),
])
def test_fit_tail_actual_rates_clipping_and_batch_sizes(monkeypatch, arm, factor, clip, sizes):
    parent, data = _parent("classification", use_radius=True)
    before = copy.deepcopy(parent)
    monkeypatch.setattr(schedule, "EXTRA_EPOCHS", 1)
    make_optimizer = aa.make_optimizer
    clip_grad_norm = torch.nn.utils.clip_grad_norm_
    retrieve = aa.AuditFix.retrieve
    rates, limits, batches = [], [], []

    def watch_optimizer(*args):
        opt = make_optimizer(*args)
        opt.register_step_pre_hook(lambda current, args, kwargs: rates.append(_rates(current)))
        return opt

    def watch_clip(parameters, max_norm, *args, **kwargs):
        limits.append(max_norm)
        return clip_grad_norm(parameters, max_norm, *args, **kwargs)

    def watch_retrieve(model, x, **kwargs):
        ids = kwargs.get("query_case_ids")
        if ids is not None:
            batches.append(ids.clone())
        return retrieve(model, x, **kwargs)

    monkeypatch.setattr(aa, "make_optimizer", watch_optimizer)
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", watch_clip)
    monkeypatch.setattr(aa.AuditFix, "retrieve", watch_retrieve)
    states = schedule.fit_tail(parent, data, arm, order_seed=23)
    assert set(states) == {"model"}
    info = states["model"]["info"]
    assert info["start_epoch"] == 1 and info["order_seed"] == 23
    assert info["radius"] == before["info"]["radius"]
    assert info["initial_validation"]["val_criterion"] == pytest.approx(before["info"]["best_val"])
    assert info["lr_factor"] == factor and info["core"]["grad_clip"] == clip
    expected = {g: before["info"]["core"]["lr_" + g] * factor for g in ("case", "glocal", "feature")}
    assert rates == [expected, expected] and limits == [clip, clip]
    assert {g["name"]: g["lr"] for g in info["optimizer_state"]["param_groups"]} == expected
    assert {g: info["core"]["lr_" + g] for g in expected} == expected
    assert [len(b) for b in batches] == sizes
    torch.testing.assert_close(torch.cat(batches), torch.randperm(70, generator=torch.Generator().manual_seed(23)))
    replay = aa.validation(aa.from_state(states["model"]), data["X_val"], data["y_val"])
    assert replay["val_criterion"] == pytest.approx(info["best_val"])
    torch.testing.assert_close(parent["model_state"], before["model_state"], rtol=0, atol=0)
    _same_state(parent["info"]["optimizer_state"], before["info"]["optimizer_state"])


def test_fit_tail_regression_replays_both_saved_criteria(monkeypatch):
    parent, data = _parent("regression")
    monkeypatch.setattr(schedule, "EXTRA_EPOCHS", 2)
    states = schedule.fit_tail(parent, data, "drop", order_seed=19)
    assert set(states) == {"model", "plain"}
    for name, criterion in (("model", "val_criterion"), ("plain", "val_task")):
        info = states[name]["info"]
        assert info["criterion"] == criterion
        assert "radius" not in info
        replay = aa.validation(aa.from_state(states[name]), data["X_val"], data["y_val"])
        assert replay[criterion] == pytest.approx(info["best_val"])
        assert _steps(info["optimizer_state"]) == {2 + 2 * info["best_epoch"]}


def test_fit_tail_plain_and_regularised_can_select_different_states(monkeypatch):
    parent, data = _parent("regression")
    monkeypatch.setattr(schedule, "EXTRA_EPOCHS", 2)
    parent["info"]["best_val"] = 0.5
    curve = iter([(0.4, 0.5), (0.3, 0.45), (0.2, 0.6)])
    snapshots = []

    def validate(current, x, y):
        snapshots.append(copy.deepcopy(current.state_dict()))
        task, total = next(curve)
        return dict(val_task=task, val_mse_plain=task, val_criterion=total)

    monkeypatch.setattr(aa, "validation", validate)
    states = schedule.fit_tail(parent, data, "hold", order_seed=19)
    for name, epoch, best in (("model", 1, 0.45), ("plain", 2, 0.2)):
        info = states[name]["info"]
        assert (info["best_epoch"], info["best_val"]) == (epoch, best)
        assert _steps(info["optimizer_state"]) == {2 + 2 * epoch}
        torch.testing.assert_close(aa.from_state(states[name]).state_dict(), snapshots[epoch], rtol=0, atol=0)


def test_fit_tail_rejects_validation_replay_mismatch_before_update(monkeypatch):
    parent, data = _parent("classification")
    parent["info"]["best_val"] += 1.0
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *args, **kwargs: pytest.fail("unexpected update"))
    with pytest.raises(ValueError, match="Validation replay mismatch"):
        schedule.fit_tail(parent, data, "hold", order_seed=23)
