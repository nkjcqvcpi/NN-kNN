"""Read a selected AC-Audit checkpoint without fitting or selecting a model.

Use `model, data = load_with_data("classification__iris", 50)` and
`ac_audit.predict(model, data.X_test)`. The wrapper owns the audited metric.
The returned data uses full-training target units for regression.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit, audit_final_data as data_api, records
from model.t1.audit_ablate import AuditFix, family_switches
from model.t1.data import T1Data

MANIFEST = Path(__file__).resolve().parents[2] / "configs" / "t1" / "ac_audit" / "selection.json"


def _entry(task, seed, manifest):
    path = MANIFEST if manifest is None else Path(manifest)
    rows = json.loads(path.read_text(encoding="utf-8"))
    keys = {"task", "seed", "source", "result_digest", "arm"}
    if not isinstance(rows, list) or any(not isinstance(r, dict) or not keys <= r.keys() for r in rows):
        raise ValueError(f"Invalid AC-Audit manifest {path}")
    matches = [r for r in rows if (r["task"], r["seed"]) == (task, seed)]
    if len(matches) != 1:
        raise ValueError(f"Expected one selection for {task} s{seed} in {path}, found {len(matches)}")
    entry = matches[0]
    if not isinstance(entry["source"], str) or not entry["source"].startswith("t1/"):
        raise ValueError(f"Expected a full T1 source run ID for {task} s{seed}")
    return entry


def _restore(entry, root, with_data):
    source, task, seed = entry["source"], entry["task"], entry["seed"]
    unit = tracking.load_unit(source, config=None, root=root, arrays=with_data)
    if unit is None:
        raise FileNotFoundError(f"No complete AC-Audit unit for {source}")
    if unit.info.run_id != source or unit.info.result_digest != entry["result_digest"]:
        raise ValueError(f"Source or result_digest mismatch for {source}")
    config, row = unit.config, records.record(unit, "row")
    for name, values in (("config", config), ("row", row)):
        if (values.get("task"), values.get("seed"), values.get("family")) != (task, seed, ac_audit.FAMILY):
            raise ValueError(f"Wrong {name} task, seed or family for {source}")
    # The two original selection studies are reused as anchors on unchanged splits.
    arm = row["arm"]
    if config.get("arm", arm) != arm or entry["arm"] != (
            "anchor" if arm in ("aca_eval", "radius") else arm):
        raise ValueError(f"Selected arm mismatch for {source}")
    if row.get("diverged") or "model" not in unit.states():
        raise ValueError(f"No usable model for {source}")
    state = unit.load_state("model", map_location="cpu")
    # load_state verifies the file. Bind its decoded contents to the state digest
    # included in result_digest, which deliberately omits torch file metadata.
    if tracking.state_digest(state) != unit.states()["model"]["state_sha256"]:
        raise ValueError(f"Model state digest mismatch for {source}")
    spec, core = state["info"]["spec"], state["info"]["core"]
    task_type = task.split("__", 1)[0]
    if ((spec["task"], spec["seed"], spec["family"]) != (task_type, seed, ac_audit.FAMILY)
            or (core["task_type"], core["seed"]) != (task_type, seed)
            or any(spec.get(k) != v for k, v in family_switches(ac_audit.FAMILY).items())):
        raise ValueError(f"Wrong model task, seed or family for {source}")
    model = ac_audit.from_state(state).cpu().eval()
    if model.base.case_count() != row["n_train"]:
        raise ValueError(f"Training case count mismatch for {source}")
    return model, unit, row


def _checked_data(task, seed, model, unit, row):
    from tools.t1_sota_gap import split_sha

    data = data_api.load(task, seed)
    split = split_sha(data)
    if (f"{data.task_type}__{data.name}" != task or data.meta["split_seed"] != seed
            or split != unit.config["split_sha256"] or split != row["split_sha256"]
            or (row["n_train"], row["n_val"], row["n_test"]) !=
            (len(data.y_train), len(data.y_val), len(data.y_test))):
        raise ValueError(f"Full training split mismatch for {unit.info.run_id}")
    base = model.base
    if (not torch.equal(base.active_case_ids(), torch.arange(len(data.y_train)))
            or not torch.equal(base.cases, data.X_train)):
        raise ValueError(f"Training cases or order mismatch for {unit.info.run_id}")
    if data.task_type == "classification":
        labels = torch.nn.functional.one_hot(data.y_train, data.num_classes).float()
    else:
        labels = data.y_train.reshape(-1, 1)
    if not torch.equal(base.labels, labels):
        raise ValueError(f"Training target mismatch for {unit.info.run_id}")
    for part, y in (("validation", data.y_val), ("test", data.y_test)):
        if not np.array_equal(unit.array(part + "_target"), y.numpy()):
            raise ValueError(f"{part} target mismatch for {unit.info.run_id}")
    return data


def _load(task, seed, root, manifest, device, with_data):
    entry = _entry(task, seed, manifest)
    rng = tracking.capture_rng()
    try:
        model, unit, row = _restore(entry, root, with_data)
        if with_data:
            data = _checked_data(task, seed, model, unit, row)
            return model.to(device), data
        return model.to(device)
    finally:
        # The shared core seeds NumPy and Torch when rebuilding a model.
        tracking.restore_rng(rng)


def load(task: str, seed: int, *, root=None, manifest=None, device="cpu") -> AuditFix:
    """Return the verified evaluation-mode wrapper. No dataset access is required."""
    return _load(task, seed, root, manifest, device, False)


def load_with_data(task: str, seed: int, *, root=None, manifest=None, device="cpu") -> tuple[AuditFix, T1Data]:
    """Return the wrapper and paired CPU data, checking training cases and all targets."""
    return _load(task, seed, root, manifest, device, True)
