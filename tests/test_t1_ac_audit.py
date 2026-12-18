"""AC-Audit optimizer, full-data plan and run records on synthetic rows only."""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.common import tracking  # noqa: E402
from model.common.artifacts import config_id  # noqa: E402
from model.t1 import ac_audit as ac, audit_ablate as aa, audit_radius, data as data_module, records  # noqa: E402
from tools import t1_audit_final as final, t1_audit_release as publish  # noqa: E402
from tools.t1_grid_search import nnknn_core_settings  # noqa: E402


IRIS = "classification__iris"


def _example(task="classification", representation="mlp"):
    x = torch.randn(82, 5, generator=torch.Generator().manual_seed(19))
    x[69] = x[0]
    p = dict(representation=representation, glocal_fw_set_num=4, tau=0.5,
             lr_bias=0.002, lr_weights=0.01, lr_feature=0.0004 if representation == "mlp" else None,
             lambda_case_bias=0.1)
    if task == "classification":
        y, classes = torch.arange(len(x)) % 3, 3
    else:
        y, classes = x[:, :1] - 0.25 * x[:, 1:2], None
        p["lambda_expdist"] = 0.1
    data = dict(task=task, classes=classes, X_train=x[:70], y_train=y[:70], X_val=x[70:], y_val=y[70:])
    return p, data


@pytest.mark.parametrize("change", [
    {"lr_bias": 0}, {"lr_weights": -1}, {"lr_feature": None}, {"lr_feature": float("inf")},
    {"lambda_case_bias": -0.1}, {"lambda_case_bias": True}, {"glocal_fw_set_num": 1.5},
    {"glocal_fw_set_num": 0}, {"tau": float("nan")}, {"tau": 0}, {"radius_divisor": 8},
    {"lr_case": 0.01}, {"representation": "raw"}, {"representation": "unknown"}, {"lambda_expdist": 0},
])
def test_validate_rejects_invalid_settings(change):
    p, _ = _example()
    with pytest.raises(ValueError):
        ac.validate(dict(p, **change), "classification")


def test_validate_temperature_and_task_contract():
    p, _ = _example("regression", "raw")
    del p["tau"]
    with pytest.raises(ValueError):
        ac.validate(p, "regression")
    for d in (0, True, -2, float("inf")):
        with pytest.raises(ValueError):
            ac.validate(dict(p, radius_divisor=d), "regression")
    p.update(radius_divisor=8, lambda_expdist=0, lambda_case_bias=0)
    assert ac.validate(p, "regression") == p
    with pytest.raises(ValueError):
        ac.validate(p, "unknown")
    del p["lambda_expdist"]
    with pytest.raises(ValueError):
        ac.validate(p, "regression")


def test_schedule_respects_full_batches_and_update_limits():
    assert ac.BATCH == 64
    assert ac.schedule(2) == ac.schedule(4096) == (300, 40)
    assert ac.schedule(4097) == (295, 39)
    assert ac.schedule(8192) == (150, 20)
    assert ac.schedule(64 * 19_200 + 1) == (1, 0)
    with pytest.raises(ValueError):
        ac.schedule(1)


@pytest.mark.parametrize("representation", ["raw", "mlp"])
def test_independent_rates_and_no_explicit_penalties(monkeypatch, representation):
    p, data = _example("regression", representation)
    p.update(lambda_case_bias=0, lambda_expdist=0)
    monkeypatch.setattr(ac, "EPOCHS", 1)
    monkeypatch.setattr(aa.AuditFix, "bias_penalty", lambda *a: pytest.fail("bias penalty active"))
    monkeypatch.setattr(aa.AuditFix, "locality", lambda *a: pytest.fail("locality active"))
    observed = []
    make = ac.optimizer

    def watch(model, cc):
        opt = make(model, cc)
        b = model.base
        expected = {"bias": [b.biases], "weights": [b.glocal_weights, b.glocal_weightor.feature_weights]}
        if representation == "mlp":
            expected["feature"] = list(b.feature_extractor.parameters())
        groups = {g["name"]: g for g in opt.param_groups}
        assert groups.keys() == expected.keys()
        for name, params in expected.items():
            assert {id(v) for v in groups[name]["params"]} == {id(v) for v in params}
            assert groups[name]["weight_decay"] == 1e-5
        opt.register_step_pre_hook(lambda o, *args: observed.append({g["name"]: g["lr"] for g in o.param_groups}))
        return opt

    monkeypatch.setattr(ac, "optimizer", watch)
    model, info = ac.fit(p, data, 7)
    rates = dict(bias=p["lr_bias"], weights=p["lr_weights"])
    if representation == "mlp":
        rates["feature"] = p["lr_feature"]
    assert observed == [rates, rates]
    assert info["core"]["lr_case"] == p["lr_bias"] and info["core"]["lr_glocal"] == p["lr_weights"]
    assert not model.spec["bias_penalty_active"] and not model.spec["locality_active"]
    row = info["history"][0]
    assert row["train_loss"] == row["train_task_loss"]
    assert row["val_loss"] == row["val_mse_plain"] and row["val_locality"] is None
    assert {g["name"]: g["lr"] for g in info["optimizer_state"]["param_groups"]} == rates


@pytest.mark.parametrize("task,representation,use_radius", [
    ("classification", "raw", False), ("regression", "mlp", False), ("classification", "mlp", True),
])
def test_tied_rates_match_original_audit_and_replay(monkeypatch, task, representation, use_radius):
    p, data = _example(task, representation)
    p.update(lr_bias=0.01, lr_weights=0.01, lr_feature=0.001 if representation == "mlp" else None)
    if use_radius:
        del p["tau"]
        p["radius_divisor"] = 8.0
    before = dict(p)
    monkeypatch.setattr(ac, "EPOCHS", 2)
    monkeypatch.setattr(ac, "PATIENCE", 1)
    model, info = ac.fit(p, data, 7)
    assert p == before and info["audit"]["parameters"] == p
    legacy = {k: v for k, v in p.items() if not k.startswith("lr_")}
    legacy.update(pre_topk_mask=False, top_k=10, lr_case=p["lr_bias"])
    if use_radius:
        reference, old = audit_radius.fit(legacy, data, 7, 2, 1)
        assert info["radius"] == old["radius"]
        assert info["core"]["tau"] == info["radius"]["B"] / 8
    else:
        reference, old = aa.fit(ac.FAMILY, legacy, data, 7, 2, 1, nnknn_core_settings)
    assert info["best_epoch"] == old["best_epoch"]
    assert [h["val_loss"] for h in info["history"]] == pytest.approx(
        [h["val_loss"] for h in old["history"]], rel=1e-5, abs=1e-7)
    expected = aa.predict(reference, data["X_val"])
    np.testing.assert_allclose(ac.predict(model, data["X_val"]), expected, rtol=1e-5, atol=1e-6)
    restored = ac.from_state(dict(model_state=model.state_dict(), info=info))
    assert restored.base.tau == info["core"]["tau"] and not restored.training
    np.testing.assert_allclose(ac.predict(restored, data["X_val"]), expected, rtol=1e-5, atol=1e-6)
    r = ac.retrieval(restored, data["X_train"][:1], query_case_ids=[0])
    assert r["weights"][0, 0] == 0 and r["weights"][0, 69] > 0
    assert r["weights"].shape == (1, 70)
    invalid = dict(info, spec=dict(info["spec"], loo="distance"))
    with pytest.raises(ValueError, match="AC-Audit"):
        ac.from_state(dict(model_state=model.state_dict(), info=invalid))


def test_best_checkpoint_optimizer_and_batch_coverage(monkeypatch):
    p, data = _example()
    monkeypatch.setattr(ac, "EPOCHS", 8)
    monkeypatch.setattr(ac, "PATIENCE", 1)
    seen, snapshots, progress = [], [], []
    retrieve = aa.AuditFix.retrieve
    curve = iter([0.4, 0.6, 0.5])

    def observe(model, x, **kwargs):
        seen.append(kwargs["query_case_ids"].clone())
        return retrieve(model, x, **kwargs)

    def validation(model, x, y):
        snapshots.append(copy.deepcopy(model.state_dict()))
        return dict(val_criterion=next(curve))

    monkeypatch.setattr(aa.AuditFix, "retrieve", observe)
    monkeypatch.setattr(aa, "validation", validation)
    model, info = ac.fit(p, data, 7, progress=lambda ep, row: progress.append((ep, row["val_loss"])))
    assert progress == [(1, 0.4), (2, 0.6), (3, 0.5)]
    assert (info["best_epoch"], info["epochs_run"]) == (1, 3)
    torch.testing.assert_close(model.state_dict(), snapshots[0], rtol=0, atol=0)
    assert {int(v["step"]) for v in info["optimizer_state"]["state"].values()} == {2}
    assert [len(b) for b in seen] == [64, 6] * 3
    for i in range(0, 6, 2):
        torch.testing.assert_close(torch.cat(seen[i:i+2]).sort().values, torch.arange(70))


def test_seed_plans_preserve_untouched_parameters():
    templates = copy.deepcopy(final.seeds())
    assert set(templates) == set(final.gap.stems())
    for task, entries in templates.items():
        assert set(entries) == {"50", "51", "52"}
        for seed, entry in entries.items():
            p = entry["params"]
            assert final.source_key(task, int(seed)).run_id == entry["source"]
            plan = final.plan(task, int(seed))
            penalties = {k: v for k, v in p.items() if k.startswith("lambda_")}
            zero = {k: 0 for k in penalties}
            changes = dict(anchor={}, bias=dict(lr_bias=p["lr_bias"] * 0.1),
                           metric=dict(lr_weights=3 * p["lr_weights"]), nobias=dict(lambda_case_bias=0),
                           soft={k: v * 0.1 for k, v in penalties.items()})
            if p["representation"] == "mlp":
                changes["encoder"] = dict(lr_feature=p["lr_feature"] * 3)
            if task.startswith("regression"):
                changes.update(nolocal=dict(lambda_expdist=0), none=zero)
            changes["joint"] = {**zero, **changes["bias"], **changes.get("encoder", {})}
            assert plan == {arm: dict(p, **patch) for arm, patch in changes.items()}
            for option in plan.values():
                ac.validate(option, task.split("__")[0])
    assert templates == final.seeds()


def test_reuse_uncapped_anchor_without_loading_data(monkeypatch, tmp_path):
    assert IRIS not in final.stage.binding_tasks()
    bound = final.stage.binding_tasks()[0]
    assert final.unit_key("new", bound, 50, "anchor") != final.source_key(bound, 50)
    key = final.source_key(IRIS, 50)
    assert final.unit_key("new", IRIS, 50, "anchor") == key
    monkeypatch.setattr(final.data_api, "load", lambda *a: pytest.fail("reused anchor loaded data"))
    with pytest.raises(ValueError, match="Missing uncapped source"):
        final.run_one("new", IRIS, 50, "anchor", root=tmp_path)
    with tracking.open_run(key, config={"synthetic": True}, root=tmp_path) as run:
        run.log_final({"synthetic": 1})
    reused = final.run_one("new", IRIS, 50, "anchor", root=tmp_path)
    assert reused.final()["synthetic"] == 1


def test_record_and_reuse(tmp_path, monkeypatch):
    x = np.random.default_rng(9).normal(size=(150, 4)).astype(np.float32)
    y = np.arange(150, dtype=np.int64) % 3
    monkeypatch.setattr(data_module, "_load_raw", lambda *a: (x.copy(), y.copy(), {}))
    data = data_module.make_splits("iris", "classification", 50, test_frac=0.2, val_frac=0.2)
    monkeypatch.setattr(final.data_api, "load", lambda *a: data)
    monkeypatch.setattr(ac, "EPOCHS", 2)
    study, arm = "smoke", "bias"
    first = final.run_one(study, IRIS, 50, arm, root=tmp_path)
    key = final.unit_key(study, IRIS, 50, arm)
    u = tracking.load_unit(key, config=first.config, arrays=True, root=tmp_path)
    row, scores = records.record(u, "row"), records.record(u, "scores")
    assert row["candidate_id"] == config_id(final.plan(IRIS, 50)[arm])
    assert row["n_train"] == 90 and row["early_stop_rows"] == "A"
    assert "max_train" not in u.config["data"]["splits"]
    assert scores["A"]["n"] == scores["B"]["n"] == 15
    assert scores["test"]["err"] == row["test_error"]
    state = u.load_state("model")
    assert state["info"]["optimizer_state"]["state"]
    model = ac.from_state(state)
    for part, features, target in (("test", data.X_test, data.y_test), ("validation", data.X_val, data.y_val)):
        np.testing.assert_array_equal(u.array(part + "_target"), target.numpy())
        np.testing.assert_allclose(u.array(part + "_prediction"), ac.predict(model, features), rtol=1e-5, atol=1e-7)
    d = final.stage.r9_fit_data(data, 50)
    assert aa.validation(model, d["X_val"], d["y_val"])["val_criterion"] == pytest.approx(state["info"]["best_val"])
    monkeypatch.setattr(ac, "fit", lambda *a, **kw: pytest.fail("complete unit retrained"))
    repeat = final.run_one(study, IRIS, 50, arm, root=tmp_path)
    assert first.info.result_digest == repeat.info.result_digest

    # Publish only after a complete validation ranking, state check and CPU replay.
    monkeypatch.setattr(records, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(final.gap, "stems", lambda: (IRIS,))
    monkeypatch.setattr(final.sg, "EVAL_SEEDS", (50,))
    picked = dict(task=IRIS, seed=50, arm="final", selected_arm=arm, source=key.run_id,
                  result_digest=first.info.result_digest)
    monkeypatch.setattr(publish.summary, "seed_rows", lambda *a: [picked])
    out = records.RESULTS / "t1" / study
    out.mkdir(parents=True)
    manifest, default = out / "selection.json", tmp_path / "default.json"
    monkeypatch.setattr(publish.release, "MANIFEST", default)
    entries = publish.summary.manifests([picked])["final"]
    manifest.write_text(json.dumps(entries))
    verified, = publish.verify(study, root=tmp_path)
    assert not default.exists()
    assert verified["adam_steps"] == row["best_epoch"] * 2
    publish.verify(study, root=tmp_path, install=True)
    assert json.loads(default.read_text()) == entries
    manifest.write_text(json.dumps([dict(entries[0], arm="joint")]))
    with pytest.raises(ValueError, match="validation ranks"):
        publish.verify(study, root=tmp_path, install=True)
    assert json.loads(default.read_text()) == entries
    manifest.write_text("[]")
    with pytest.raises(ValueError, match="number of selected"):
        publish.verify(study, root=tmp_path, install=True)
    assert json.loads(default.read_text()) == entries
