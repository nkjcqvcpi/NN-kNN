"""Exercise the read-only AC-Audit API using small recorded, untrained models."""
import dataclasses
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

os.environ.setdefault("NNKNN_DEVICE", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.common import tracking  # noqa: E402
from model.common.core import CoreConfig, build_model  # noqa: E402
from model.nnknn_model import NN_KNN_Model  # noqa: E402
from model.t1 import ac_audit as ac, ac_audit_release as release, audit_ablate as aa  # noqa: E402
from model.t1.data import T1Data  # noqa: E402
from tools.t1_sota_gap import split_sha  # noqa: E402


def _record(root, kind="classification", arm="joint", config_change=None, spec_change=None):
    task, seed = kind + "__toy", 51
    x = torch.randn(27, 4, generator=torch.Generator().manual_seed(9))
    classes = 3 if kind == "classification" else None
    y = torch.arange(len(x)) % 3 if classes else x[:, 0] - x[:, 2]
    split = dict(train=list(range(18)), validation=list(range(18, 23)), test=list(range(23, 27)), maintenance=[])
    data = T1Data("toy", kind, x[:18], y[:18], x[18:23], y[18:23], x[23:], y[23:], num_classes=classes,
                  meta=dict(split_indices=split, split_seed=seed))
    cc = CoreConfig(task_type=kind, seed=seed, glocal_fw_set_num=4, top_k=10, pre_topk_mask=False,
                    representation="mlp", bias_init="manual")
    spec = aa.make_spec(ac.FAMILY, aa.family_switches(ac.FAMILY), dict(top_k=10), {}, cc,
                        dict(task=kind, classes=classes, X_train=data.X_train, y_train=data.y_train), seed)
    spec.update(spec_change or {})
    model = aa.AuditFix(spec, build_model(data.X_train, data.y_train, cc, classes)).cpu().eval()
    state = dict(model_state=model.state_dict(), info=dict(core=dataclasses.asdict(cc), spec=spec,
                                                         case_default_bias=model.base.case_default_bias))
    source = f"t1/r/{task}/{ac.FAMILY}/{arm}/abc/s{seed}"
    config = dict(task=task, seed=seed, family=ac.FAMILY, split_sha256=split_sha(data))
    row = dict(config, arm=arm, n_train=18, n_val=5, n_test=4, diverged=None)
    if arm != "radius":  # old radius runs store the arm only in the row
        config["arm"] = arm
    config.update(config_change or {})
    with tracking.open_run(source, config=config, root=root) as run:
        run.log_record("row", row)
        run.log_array("validation_target", data.y_val.numpy())
        run.log_array("test_target", data.y_test.numpy())
        run.save_state("model", state)
        digest = run.complete()
    entry = dict(task=task, seed=seed, source=source, result_digest=digest,
                 arm="anchor" if arm in ("aca_eval", "radius") else arm)
    manifest = root / "selection.json"
    manifest.write_text(json.dumps([entry]), encoding="utf-8")
    return dict(task=task, seed=seed, manifest=manifest, root=root), model, data


@pytest.mark.parametrize("kind,arm", [
    ("classification", "aca_eval"), ("regression", "radius"), ("classification", "anchor"), ("regression", "joint")
])
def test_release_roundtrip(tmp_path, monkeypatch, kind, arm):
    args, expected, data = _record(tmp_path, kind, arm)

    def forbidden(*args, **kwargs):
        pytest.fail("Releasing a checkpoint may not train or use the base retriever")

    monkeypatch.setattr(ac, "fit", forbidden)
    monkeypatch.setattr(NN_KNN_Model, "retrieve", forbidden)
    monkeypatch.setattr(release.data_api, "load", forbidden)
    # Start from states different from the construction seed.
    torch.rand(7)
    np.random.random()
    before = tracking.state_digest(tracking.capture_rng())
    restored = ac.load(**args)
    assert before == tracking.state_digest(tracking.capture_rng())
    assert isinstance(restored, aa.AuditFix) and not restored.training
    np.testing.assert_array_equal(ac.predict(expected, data.X_test), ac.predict(restored, data.X_test))
    weights = ac.retrieval(restored, data.X_train[:2], query_case_ids=[0, 1])["weights"]
    assert torch.equal(weights.diagonal(), torch.zeros(2))
    monkeypatch.setattr(release.data_api, "load", lambda task, seed: data)
    paired, loaded = ac.load_with_data(**args)
    assert loaded is data
    torch.testing.assert_close(paired.state_dict(), expected.state_dict(), rtol=0, atol=0)
    assert before == tracking.state_digest(tracking.capture_rng())


def test_invalid_manifest_and_missing_unit(tmp_path, monkeypatch):
    args, _, _ = _record(tmp_path)
    manifest = args.pop("manifest")
    monkeypatch.setattr(release, "MANIFEST", manifest)
    entry, = json.loads(manifest.read_text(encoding="utf-8"))
    for change, message in (({"arm": "bias"}, "arm"), ({"result_digest": "f" * 64}, "result_digest")):
        manifest.write_text(json.dumps([dict(entry, **change)]), encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            release.load(**args)
    for rows in ([], [entry, entry]):
        manifest.write_text(json.dumps(rows), encoding="utf-8")
        with pytest.raises(ValueError, match="one selection"):
            release.load(**args)
    manifest.write_text(json.dumps([dict(entry, source="t1/r/missing")]), encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        release.load(**args)


@pytest.mark.parametrize("change", [{"task": "classification__other"}, {"seed": 50}, {"family": "nnknn_ac"}])
def test_reject_wrong_config(tmp_path, change):
    args, _, _ = _record(tmp_path, config_change=change)
    with pytest.raises(ValueError, match="config"):
        release.load(**args)


def test_reject_wrong_checkpoint_family(tmp_path):
    args, _, _ = _record(tmp_path, spec_change=dict(family="nnknn_aa_all"))
    with pytest.raises(ValueError, match="model.*family"):
        release.load(**args)


def test_reject_unpaired_data_and_restore_rng_on_error(tmp_path, monkeypatch):
    args, _, data = _record(tmp_path)

    def altered(task, seed):
        random.random()
        return bad

    monkeypatch.setattr(release.data_api, "load", altered)
    split = dict(data.meta["split_indices"], train=list(reversed(range(18))))
    before = tracking.state_digest(tracking.capture_rng())
    for change, message in ((dict(meta=dict(data.meta, split_indices=split)), "split"),
                            (dict(X_train=data.X_train.flip(0)), "cases"),
                            (dict(y_train=data.y_train.roll(1)), "Training target"),
                            (dict(y_val=data.y_val.roll(1)), "validation target"),
                            (dict(y_test=data.y_test.roll(1)), "test target")):
        bad = dataclasses.replace(data, **change)
        with pytest.raises(ValueError, match=message):
            release.load_with_data(**args)
        assert before == tracking.state_digest(tracking.capture_rng())
