"""REUSE stage on the all-case protocol: Heuzi's retrieved-pairs Random Forest on recorded all-case F units.

Exploratory, our choice, not a PI decision (configs/t1/handoff_20261126/p5-pair-rf/DECLARATION.md).

It loads the recorded units of study ``handoff_allcaseF_r760`` (never retrains them), rebuilds the frozen retrieval
of an arm (``core``: the pretrained core ``_core__tuned``; ``F``: the jointly trained retrieval in ``tuned__F``),
checks that the recomputed retrieval reproduces the recorded validation and test metrics, fits Heuzi's ar3
``local_pair_random_forest`` recipe (retrieved-only pairs, RandomForest 64 trees, depth 12, max_features 0.7,
leaf 5 or 20) on training rows only, chooses leaf x mode (``res``/``ren``, model/t1/allcase_pair_adapter.py) on
validation only, and scores test once for the chosen one. A direct-tree control (Heuzi's ar2 ``direct_trees``:
ExtraTrees on the same frozen representation, no cases; leaf 1/5/20 chosen on validation) runs beside it.

Units: runs/t1/<study>/pairrf_v1/<dataset>/{ctx_<arm>, <arm>_l0, <arm>_l1, <arm>_eval, <arm>_d0..d2, <arm>_deval}/s<seed>
(unit names get ``_K<K>`` when ``--K`` is not 10). A complete unit is reused, an interrupted one resumes.

Run:        tools/t1_allcase_pair_rf.py --study handoff_pairrf_r760 --tasks regression__yacht --seeds 50 51 52
Summarize:  tools/t1_allcase_pair_rf.py --study handoff_pairrf_r760 --mode summarize
            (reads only run units; writes results/t1/<study>/)
``--source-runs`` (run mode) names the run root that holds the source study when it is not the run root of the
output (``$NNKNN_RUNS``); the source units are only read, each in one verified pass (see _HeaderCheckedLoader), and
the context units keep the control rows the summary needs, so summarize reads only this study's units.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
from dataclasses import replace
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

os.environ.setdefault("NNKNN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np
import torch

from model.common import tracking
from model.t1 import records
from model.t1 import allcase_pair_adapter as adapter
from model.t1.alternative_adaptation import point_predict, retrieved_pairs
from model.t1.alternative_training import fit_point_forests
from model.t1.pairwise_adaptation import metrics
from model.t1.pairwise_training import fit_forest

EXPERIMENT = "pairrf_v1"
SOURCE_STUDY = "handoff_allcaseF_r760"
CONFIG_DIR = REPO / "configs" / "t1" / "handoff_20261126" / "p1-allcase" / "allcaseF"
TASKS = tuple(sorted(p.stem for p in CONFIG_DIR.glob("*.yaml")))
SEEDS = (50, 51, 52)
ARMS = ("core", "F")
FAMILIES = ("pair", "direct")
DEFAULT_K = 10
NO_F = ("regression__diabets",)  # its F is the frozen-core reuse arm: arm F would repeat arm core
REUSE_LABEL = {"classification": "tuned__nominal_residual_scores_combined",
               "regression": "tuned__aggregate_regression_combined"}
ARM_SOURCE = {"core": ("_core__tuned", "tuned__retrieval_only"), "F": ("tuned__F", "tuned__F")}
PARITY_ATOL, PARITY_RTOL = 2e-6, 1e-5
PROTOCOL = dict(version=1, declaration="configs/t1/handoff_20261126/p5-pair-rf/DECLARATION.md",
    status="exploratory_our_choice_not_a_PI_decision", source_study=SOURCE_STUDY,
    retrieval="recorded_all_case_weights_recomputed_frozen_topK_by_weight",
    representation="frozen_query_and_case_features_standardised_on_training_cases",
    train_queries="training_rows_leave_one_out_by_case_id",
    pairs="heuzi_ar2_retrieved_only_topK_renormalised_equal_query_mass_both_directions",
    estimator="heuzi_ar3_local_pair_random_forest_unchanged",
    modes="res_residual_on_all_case_p0__ren_heuzi_rule_on_renormalised_topK",
    selection="val_error_then_val_task_loss_then_candidate_then_res_before_ren",
    direct_control="heuzi_ar2_direct_trees_extra_trees_on_frozen_representation",
    direct_selection="val_error_then_val_task_loss_then_candidate", test="selected_only_once",
    parity=f"p0_all_metrics_equal_recorded_rows_atol{PARITY_ATOL}_rtol{PARITY_RTOL}")


@functools.cache
def heuzi():
    """Heuzi's candidate grids and selection rule (imported lazily: the import chain is slow)."""
    from tools import t1_alternative_redesign as a
    from tools import t1_pair_random_forest as rf
    from tools import t1_pairwise_redesign as p
    return dict(pair=dict(rf.CANDIDATES["local_pair_random_forest"]), direct=dict(a.CANDIDATES["direct_trees"]),
                choose=p.choose_candidate, pair_digest=rf.pair_digest)


def suffix(K):
    return "" if K == DEFAULT_K else f"_K{K}"


def task_type_of(task):
    return task.split("__", 1)[0]


# ----------------------------------------------------------------------------- source units


@functools.cache
def task_setup(task):
    from tools.t1_run import Runner, load_config
    cfg = load_config(CONFIG_DIR / f"{task}.yaml")
    probe = object.__new__(Runner)
    probe.cfg, probe.study, probe.exp = cfg, SOURCE_STUDY, cfg["experiment"]
    ds = cfg["datasets"][0]
    return probe, ds, probe.dataset_key(ds)


def dataset_key(task):
    return task_setup(task)[2]


class _HeaderCheckedLoader:
    """TFRecord reader with the interface ``tracking._read_segment`` uses (``RawEventFileLoader(path).Load()``).

    It checks every record's header CRC but not its payload CRC: TensorBoard's stub computes CRC32C in pure Python
    (about 3 MB/s, i.e. ~20 min per pass over a 3.4 GB source unit). Payload integrity still rests on the unit's
    ``result_digest`` (sha256 over every data record, compared with ``_run/complete`` by ``tracking._scan``: a changed
    byte either fails to decode, which marks the unit invalid, or changes the digest) and on each state file's sha256
    (``load_state``). Like TensorBoard's reader it stops silently at a short or damaged record; ``_read_segment``
    then classifies the tail."""

    def __init__(self, path):
        self.path = path

    def Load(self):
        crc = tracking.masked_crc32c
        with open(self.path, "rb", buffering=1 << 20) as fh:
            while True:
                head = fh.read(12)
                if len(head) < 12 or crc(head[:8]) != struct.unpack("<I", head[8:])[0]:
                    return
                n = struct.unpack("<Q", head[:8])[0]
                data = fh.read(n)
                if len(data) < n or len(fh.read(4)) < 4:
                    return
                yield data


@contextlib.contextmanager
def header_checked_reading():
    """Read event files with ``_HeaderCheckedLoader`` inside the block (source units only; restored afterwards)."""
    module = vars(tracking)
    had, old = "RawEventFileLoader" in module, module.get("RawEventFileLoader")
    tracking.RawEventFileLoader = _HeaderCheckedLoader
    try:
        yield
    finally:
        if had:
            tracking.RawEventFileLoader = old
        else:
            del tracking.RawEventFileLoader


def source_key(task, seed, label):
    probe, _, dkey = task_setup(task)
    return records.key(SOURCE_STUDY, probe.exp, dkey, label, f"s{seed}")


def header_identity(key, root):
    """config_identity of a unit read from the ``_run/begin`` headers of its event files only (no full pass), or None
    when the unit has no event file, the headers disagree or carry no identity. Used only to find an existing context
    unit; a context unit is made only after a full verified pass over its source units."""
    found = set()
    for path in tracking._event_files(tracking.unit_dir(key, root)):
        for raw in _HeaderCheckedLoader(path).Load():
            event = tracking.event_pb2.Event.FromString(raw)
            begin = next((v for v in event.summary.value if v.tag == "_run/begin"), None) \
                if event.HasField("summary") else None
            if begin is not None:
                value = tracking._decode(begin, event.step).value
                found.add((value.get("run_id"), value.get("config_identity")))
                break
    if len(found) != 1:
        return None
    run_id, identity = found.pop()
    return identity if run_id == key.run_id and isinstance(identity, str) else None


class SourceView:
    """What a job keeps of a parsed source unit: identity, config, its row and manifest records and its state files.
    The parsed event stream (multi-GB on the transfer tasks) is dropped as soon as the view is made."""

    def __init__(self, unit):
        self.run_id, self.path, self.config = unit.info.run_id, unit.path, unit.config
        self.identity = unit.info.config_identity or tracking.config_identity(unit.config)
        def optional(name):  # a core unit (_core__tuned) has neither a row nor a manifest
            try:
                return records.record(unit, name)
            except KeyError:
                return None
        self.row, self.manifest = optional("row"), optional("manifest")
        self._states = unit.states()

    def load_state(self, name):
        """As ``RunData.load_state``: the file's size and sha256 are checked against the unit's record."""
        f = self._states[name]["file"]
        return tracking._load_torch(self.path / f["relpath"], f["sha256"], f["bytes"], "cpu")


def source_unit(task, seed, label, root):
    """A complete recorded source unit, read in ONE verified pass (``load_unit`` would make two), as a SourceView."""
    _, ds, _ = task_setup(task)
    key = source_key(task, seed, label)
    try:
        with header_checked_reading():
            unit = tracking.load_run(tracking.unit_dir(key, root), arrays=False)
    except tracking.TrackingError as exc:
        raise FileNotFoundError(f"recorded source unit {key.run_id} is missing or incomplete under "
                                f"{tracking.runs_root(root)} (it is never trained here): {exc}") from exc
    if unit.info.run_id != key.run_id:
        raise tracking.TrackingError(f"{unit.path} holds run {unit.info.run_id}, not {key.run_id}")
    if unit.config["seed"] != seed or unit.config["dataset"]["name"] != ds["name"]:
        raise ValueError(f"{key.run_id} records another task or seed")
    return SourceView(unit)


def recorded_error(row, stream, kind, stage):
    """Error of a recorded row: RMSE (standardised target units) or 1 - accuracy, ``stage`` pre or post."""
    if kind == "classification":
        return 1. - float(row[f"{stream}_accuracy_{stage}"])
    return float(row[f"{stream}_rmse_{stage}"])


def split_sha256(split_indices):
    payload = {k: list(map(int, split_indices[k])) for k in ("train", "validation", "test")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def load_data(task, seed, manifest):
    """The task's splits, checked against the split indices recorded in the source unit's manifest."""
    probe, ds, _ = task_setup(task)
    data = probe.data_for(ds, seed)
    recorded = manifest["task"]["split_indices"]
    for name in ("train", "validation", "test"):
        if list(map(int, recorded[name])) != list(map(int, data.meta["split_indices"][name])):
            raise AssertionError(f"{task} s{seed}: {name} split differs from the recorded source split")
    return data


def arm_model(arm, unit, data):
    if arm == "core":
        model = records.unpack(unit.load_state("objects"))["model"]
    else:  # pattern of tools/t1_adaptation_gate.cache_inputs
        from model.common.core import CoreConfig, build_model
        state = unit.load_state("checkpoint")
        cc = replace(CoreConfig(**state["model_description"]["core"]), bias_init="manual")
        labels = state["model_state"]["labels"]
        targets = labels.argmax(1) if data.task_type == "classification" else labels.flatten()
        model = build_model(state["model_state"]["cases"], targets, cc, data.num_classes)
        model.load_state_dict(state["model_state"], strict=True)
    return model.eval().requires_grad_(False)


def control_labels(task, arm):
    """Source rows a context unit keeps for the summary, so that summarize never parses a source unit again:
    arm core keeps retrieval-only and the frozen-core reuse arm, arm F keeps F."""
    if arm == "core":
        return {"retrieval_only": "tuned__retrieval_only", "reuse": REUSE_LABEL[task_type_of(task)]}
    return {"F": "tuned__F"}


def source_labels(task, arm):
    model_label, parity_label = ARM_SOURCE[arm]
    return dict(source=model_label, parity=parity_label,
                **{f"control_{k}": v for k, v in control_labels(task, arm).items()})


def source_ids(task, seed, arm, root):
    """Source run ids with their header identities (cheap: no full pass), as in a context unit's config."""
    out = {}
    for name, label in source_labels(task, arm).items():
        key = source_key(task, seed, label)
        out[name] = dict(unit=key.run_id, identity=header_identity(key, root))
    return out


def source_for(task, seed, arm, root):
    """What a context needs from the source study (one verified pass per source unit): the ids for the config, the
    parity row, the control rows and a loader for model and data. A missing control unit is recorded as None."""
    views, ids = {}, {}
    for name, label in source_labels(task, arm).items():
        if label not in views:
            try:
                views[label] = source_unit(task, seed, label, root)
            except FileNotFoundError:
                if not name.startswith("control_"):
                    raise
                views[label] = None
        view = views[label]
        ids[name] = dict(unit=source_key(task, seed, label).run_id, identity=None if view is None else view.identity)
    model_unit, parity_unit = views[ARM_SOURCE[arm][0]], views[ARM_SOURCE[arm][1]]
    controls = {name: None if views[label] is None else dict(label=label, unit=views[label].run_id,
                                                             row=views[label].row)
                for name, label in control_labels(task, arm).items()}

    def load():
        data = load_data(task, seed, parity_unit.manifest)
        return arm_model(arm, model_unit, data), data

    return dict(ids=ids, parity_unit=parity_unit.run_id, parity_row=parity_unit.row, controls=controls, load=load)


# ----------------------------------------------------------------------------- units


def ukey(study, task, unit, seed):
    return records.key(study, EXPERIMENT, dataset_key(task), unit, f"s{seed}")


def numpy_state(value):
    if isinstance(value, torch.Tensor):
        return value.cpu().numpy()
    if isinstance(value, dict):
        return {k: numpy_state(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [numpy_state(v) for v in value]
    return value


def parity(context, row):
    out = {}
    for split in ("val", "test"):
        part = context[split]
        got = metrics(part["p0_all"], part["target"], context["task_type"])["error"]
        want = recorded_error(row, split, context["task_type"], "pre")
        out[split] = dict(recomputed=got, recorded=want, abs_diff=abs(got - want),
                          ok=bool(np.isclose(got, want, atol=PARITY_ATOL, rtol=PARITY_RTOL)))
    return out


def mass_summary(context):
    return {f"{s}_topk_mass_{k}": float(f(context[s]["mass"])) for s in ("train", "val", "test")
            for k, f in (("mean", np.mean), ("p10", lambda m: np.quantile(m, .1)), ("min", np.min))}


def context_config(task, seed, arm, K, ids):
    return dict(experiment=EXPERIMENT, role="context", protocol=PROTOCOL, task=task, seed=seed, arm=arm, K=K,
                source_study=SOURCE_STUDY, sources=ids)


def recorded_context(key, config):
    existing = tracking.load_unit(key, config=config, arrays=False)
    if existing is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return existing, numpy_state(existing.load_state("context"))
    return None


def prepare_context(study, task, seed, arm, K, source_root):
    key = ukey(study, task, f"ctx_{arm}{suffix(K)}", seed)
    # cheap path first: the source identities from the event-file headers find a recorded context without a full pass
    ids = source_ids(task, seed, arm, source_root)
    if all(v["identity"] for n, v in ids.items() if not n.startswith("control_")):
        try:
            if (found := recorded_context(key, context_config(task, seed, arm, K, ids))) is not None:
                return found
        except tracking.ConfigMismatchError:
            pass  # e.g. a control unit that is incomplete: decided below with the identities of the full pass
    src = source_for(task, seed, arm, source_root)
    config = context_config(task, seed, arm, K, src["ids"])
    if (found := recorded_context(key, config)) is not None:
        return found
    with tracking.open_run(key, config=config) as run:
        run.load_resume()  # the context is deterministic: an interrupted session computes it again
        model, data = src["load"]()
        context = adapter.build_context(model, data, K)
        context["core_hash"] = tracking.state_digest(model.state_dict())
        context["split_indices_sha256"] = split_sha256(data.meta["split_indices"])
        check = parity(context, src["parity_row"])
        run.log_record("parity", dict(check, source_unit=src["parity_unit"]))
        if not all(v["ok"] for v in check.values()):
            raise AssertionError(f"{task} s{seed} arm {arm}: recomputed retrieval does not reproduce the recorded "
                                 f"row: {check}")
        if tracking.state_digest(model.state_dict()) != context["core_hash"]:
            raise AssertionError("retrieval model changed while making the context")
        run.save_state("context", records.storable(context))
        run.log_record("controls", src["controls"])  # recorded source rows the summary compares against
        info = dict(task=task, seed=seed, arm=arm, K=context["K"], core_hash=context["core_hash"],
            split_indices_sha256=context["split_indices_sha256"], n_train=len(context["train"]["target"]),
            n_val=len(context["val"]["target"]), n_test=len(context["test"]["target"]),
            feature_dim=int(context["case_z"].shape[1]), positive_weight_self_pairs=0,
            val_parity_abs_diff=check["val"]["abs_diff"], test_parity_abs_diff=check["test"]["abs_diff"],
            **mass_summary(context))
        run.log_record("context", info)
        run.log_final({k: v for k, v in info.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        records.save_rng(run)
    print(f"[context] {task} s{seed} {arm}: parity val {check['val']['abs_diff']:.2e} "
          f"test {check['test']['abs_diff']:.2e}, top-{context['K']} mass val mean {info['val_topk_mass_mean']:.3f}",
          flush=True)
    return tracking.load_unit(key, config=config, arrays=False), context


def candidate_config(task, seed, arm, K, family, cid, context_unit):
    return dict(experiment=EXPERIMENT, role="candidate", protocol=PROTOCOL, task=task, seed=seed, arm=arm, K=K,
        family=family, candidate=cid, settings=heuzi()[family][cid], context_unit=context_unit.info.run_id,
        context_config_identity=tracking.config_identity(context_unit.config))


def run_candidate(study, task, seed, arm, K, family, cid, context_unit, context, pairs):
    key = ukey(study, task, f"{arm}_{cid}{suffix(K)}", seed)
    config = candidate_config(task, seed, arm, K, family, cid, context_unit)
    existing = tracking.load_unit(key, config=config, arrays=False)
    if existing is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return existing
    settings, kind, part = heuzi()[family][cid], context["task_type"], context["val"]
    started = time.perf_counter()
    with tracking.open_run(key, config=config) as run:
        row = dict(task=task, task_type=kind, seed=seed, arm=arm, K=context["K"], family=family, candidate=cid,
                   unit=key.run_id)
        if family == "pair":
            model, info = fit_forest(context, pairs(), settings, seed=seed, run=run)
            prediction = adapter.predict_modes(model, context, part)
            row.update(pair_digest=heuzi()["pair_digest"](pairs()), n_pairs=len(pairs()["a"]))
            for mode in adapter.MODES:
                row.update({f"val_{k}_{mode}": v for k, v in
                            metrics(prediction[mode], part["target"], kind, part["p0_all"]).items()})
        else:
            model, info = fit_point_forests(context, settings, seed=seed, run=run)
            prediction = dict(final=point_predict(model, part["query_z"], kind, context["case_targets"].shape[1]))
            row.update({f"val_{k}": v for k, v in metrics(prediction["final"], part["target"], kind,
                                                          part["p0_all"]).items()})
        row.update(selected_epoch=info["selected_epoch"], epochs_run=info["epochs_run"],
                   elapsed_seconds=time.perf_counter() - started)
        run.save_state("model", records.pack(model))
        run.save_state("val_predictions", records.storable(dict(prediction, p0_all=part["p0_all"],
                                                                target=part["target"])))
        run.log_record("row", row)
        run.log_record("history", info["history"])
        run.log_final({k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        records.save_rng(run)
    print(f"[candidate] {key.run_id}: " + ", ".join(f"{k}={v:.6f}" for k, v in row.items()
          if k.startswith("val_error")), flush=True)
    return tracking.load_unit(key, config=config, arrays=False)


def options_of(family, rows):
    if family == "pair":
        return [dict(candidate=r["candidate"], mode=m, unit=r["unit"], val_error=r[f"val_error_{m}"],
                     val_task_loss=r[f"val_task_loss_{m}"]) for r in rows for m in adapter.MODES]
    return [dict(candidate=r["candidate"], mode="final", unit=r["unit"], val_error=r["val_error"],
                 val_task_loss=r["val_task_loss"]) for r in rows]


def choose(family, options):
    if family == "pair":
        return min(options, key=adapter.selection_key)
    return heuzi()["choose"](options)


def predict(family, model, context, part):
    if family == "pair":
        return adapter.predict_modes(model, context, part)
    return dict(final=point_predict(model, part["query_z"], context["task_type"], context["case_targets"].shape[1]))


def evaluate_selected(study, task, seed, arm, K, family, candidates, context):
    """Test is scored here, once, for the candidate (and mode) chosen on validation only."""
    rows = [records.record(u, "row") for u in candidates]
    options = options_of(family, rows)
    chosen = choose(family, options)
    key = ukey(study, task, f"{arm}_{'eval' if family == 'pair' else 'deval'}{suffix(K)}", seed)
    config = dict(experiment=EXPERIMENT, role="selected", protocol=PROTOCOL, task=task, seed=seed, arm=arm, K=K,
        family=family, candidates=[dict(unit=u.info.run_id, config_identity=tracking.config_identity(u.config))
                                   for u in candidates],
        selected_candidate=chosen["candidate"], selected_mode=chosen["mode"], selected_unit=chosen["unit"])
    existing = tracking.load_unit(key, config=config, arrays=False)
    if existing is not None:
        print(f"[recorded] {key.run_id}", flush=True)
        return existing
    selected = next(u for u in candidates if u.info.run_id == chosen["unit"])
    kind, mode = context["task_type"], chosen["mode"]
    with tracking.open_run(key, config=config) as run:
        run.load_resume()
        run.log_record("selection", dict(chosen=chosen, options=options))  # frozen before any test prediction
        model = records.unpack(selected.load_state("model"))
        restored = predict(family, model, context, context["val"])[mode]
        if not np.array_equal(restored, selected.load_state("val_predictions")[mode].numpy()):
            raise AssertionError("restored validation prediction differs from the candidate unit")
        part = context["test"]
        final = predict(family, model, context, part)[mode]
        if not np.array_equal(final, predict(family, model, context, part)[mode]):
            raise AssertionError("non-deterministic test inference")
        measured = metrics(final, part["target"], kind, part["p0_all"])
        row = dict(task=task, task_type=kind, seed=seed, arm=arm, K=context["K"], family=family,
            method="pair_random_forest" if family == "pair" else "direct_extra_trees",
            selected_candidate=chosen["candidate"], selected_mode=mode,
            selected_leaf=heuzi()[family][chosen["candidate"]]["min_samples_leaf"],
            val_error=chosen["val_error"], val_task_loss=chosen["val_task_loss"],
            unit=key.run_id, candidate_unit=chosen["unit"], core_hash=context["core_hash"],
            split_indices_sha256=context["split_indices_sha256"],
            test_retrieval_error=metrics(part["p0_all"], part["target"], kind)["error"],
            test_ren_base_error=metrics(part["p0"], part["target"], kind)["error"],
            test_topk_mass_mean=float(np.mean(part["mass"])),
            **{"test_" + k: v for k, v in measured.items()})
        run.save_state("test_predictions", records.storable(dict(final=final, p0_all=part["p0_all"],
                                                                 target=part["target"])))
        run.log_record("row", row)
        run.log_final({k: v for k, v in row.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
        records.save_rng(run)
    print(f"[selected] {key.run_id}: {chosen['candidate']}/{mode} test={row['test_error']:.6f} "
          f"(retrieval {row['test_retrieval_error']:.6f})", flush=True)
    return tracking.load_unit(key, config=config, arrays=False)


def planned_units(task, arms, K, families):
    out = []
    for arm in arms:
        if arm == "F" and task in NO_F:
            continue
        out.append(f"ctx_{arm}{suffix(K)}")
        if "pair" in families:
            out += [f"{arm}_{c}{suffix(K)}" for c in ("l0", "l1")] + [f"{arm}_eval{suffix(K)}"]
        if "direct" in families:
            out += [f"{arm}_{c}{suffix(K)}" for c in ("d0", "d1", "d2")] + [f"{arm}_deval{suffix(K)}"]
    return out


def run_split(study, task, seed, arms=ARMS, K=DEFAULT_K, families=FAMILIES, source_root=None):
    for arm in arms:
        if arm == "F" and task in NO_F:
            print(f"[skip] {task} s{seed} arm F: its F is the frozen-core reuse arm (same retrieval as arm core)",
                  flush=True)
            continue
        context_unit, context = prepare_context(study, task, seed, arm, K, source_root)
        pairs = functools.cache(lambda: retrieved_pairs(context))
        for family in families:
            cids = list(heuzi()[family])
            candidates = [run_candidate(study, task, seed, arm, K, family, c, context_unit, context, pairs)
                          for c in cids]
            evaluate_selected(study, task, seed, arm, K, family, candidates, context)


# ----------------------------------------------------------------------------- summary


def try_unit(key, root=None):
    try:
        return tracking.load_unit(key, config=None, root=root, arrays=False)
    except (FileNotFoundError, tracking.TrackingError):
        return None


def gmr(pairs):
    logs = [math.log(a / b) for a, b in pairs if a > 0 and b > 0]
    return (math.exp(sum(logs) / len(logs)) if logs else None), len(logs)


def wtl(pairs, eps=1e-6):  # recorded rows hold float32 accuracies: 1 - acc differs by ~3e-8
    w = sum(a < b - eps for a, b in pairs)
    l = sum(a > b + eps for a, b in pairs)
    return dict(win=w, tie=len(pairs) - w - l, loss=l)


def recorded_controls(study, task, seed, K):
    """Control rows kept by the context units (ctx_core: retrieval_only, reuse; ctx_F: F); None where absent."""
    out = dict(retrieval_only=None, reuse=None, F=None)
    for arm in ARMS:
        unit = try_unit(ukey(study, task, f"ctx_{arm}{suffix(K)}", seed))
        if unit is not None:
            out.update({k: v and v["row"] for k, v in records.record(unit, "controls").items()})
    return out


def summarize(study, tasks, seeds, arms, K, out_dir=None):
    """Reads only this study's run units (the context units carry the recorded control rows)."""
    from tools.t1_adaptation_diagnostics import regression_diagnostics
    rows, missing = [], []
    for task in tasks:
        kind = task_type_of(task)
        for seed in seeds:
            src = recorded_controls(study, task, seed, K)
            f_row, f_source = ((src["F"], "tuned__F") if task not in NO_F else (src["reuse"], REUSE_LABEL[kind]))
            for arm in arms:
                if arm == "F" and task in NO_F:
                    continue
                pair = try_unit(ukey(study, task, f"{arm}_eval{suffix(K)}", seed))
                direct = try_unit(ukey(study, task, f"{arm}_deval{suffix(K)}", seed))
                if pair is None:
                    missing.append(f"{task} s{seed} {arm}")
                    continue
                r = records.record(pair, "row")
                out = dict(task=task, task_type=kind, seed=seed, arm=arm, K=r["K"],
                    rf_test_error=r["test_error"], rf_val_error=r["val_error"], rf_leaf=r["selected_leaf"],
                    rf_mode=r["selected_mode"], rf_test_helped=r["test_helped"], rf_test_harmed=r["test_harmed"],
                    base_test_error=r["test_retrieval_error"], ren_base_test_error=r["test_ren_base_error"],
                    test_topk_mass_mean=r["test_topk_mass_mean"],
                    direct_test_error=None if direct is None else records.record(direct, "row")["test_error"],
                    retrieval_only_test_error=None if src["retrieval_only"] is None else
                        recorded_error(src["retrieval_only"], "test", kind, "pre"),
                    reuse_test_error=None if src["reuse"] is None else recorded_error(src["reuse"], "test", kind, "post"),
                    F_post_test_error=None if f_row is None else recorded_error(f_row, "test", kind, "post"),
                    F_pre_test_error=None if f_row is None else recorded_error(f_row, "test", kind, "pre"),
                    F_source=f_source)
                if kind == "regression":
                    pred = pair.load_state("test_predictions")
                    s, _, _ = regression_diagnostics(pred["p0_all"].numpy().reshape(-1), pred["final"].numpy().reshape(-1),
                                                     pred["target"].numpy().reshape(-1))
                    active = len(pred["target"]) - s["count_unchanged"]
                    out.update(rf_wrong_direction_rate=s["count_wrong_direction"] / active if active else None,
                               rf_worsened_rate=s["worsened"] / s["n"])
                rows.append(out)
    controls = ("base_test_error", "ren_base_test_error", "retrieval_only_test_error", "reuse_test_error",
                "F_post_test_error", "F_pre_test_error", "direct_test_error")
    summary = dict(study=study, experiment=EXPERIMENT, K=K, status="exploratory, our choice, not a PI decision",
                   n_rows=len(rows), missing=missing, arms={})
    for arm in arms:
        arm_summary = {}
        for kind in ("classification", "regression"):
            sub = [r for r in rows if r["arm"] == arm and r["task_type"] == kind]
            if not sub:
                continue
            by_task = {}
            for r in sub:
                by_task.setdefault(r["task"], []).append(r)
            block = dict(n_tasks=len(by_task), n_rows=len(sub),
                         mean_rf_test_error=float(np.mean([r["rf_test_error"] for r in sub])),
                         modes={m: sum(r["rf_mode"] == m for r in sub) for m in adapter.MODES},
                         leaves={str(v): sum(r["rf_leaf"] == v for r in sub) for v in sorted({r["rf_leaf"] for r in sub})})
            for c in controls:
                per_row = [(r["rf_test_error"], r[c]) for r in sub if r[c] is not None]
                per_task = [(float(np.mean([r["rf_test_error"] for r in rs])), float(np.mean([r[c] for r in rs])))
                            for rs in by_task.values() if all(r[c] is not None for r in rs)]
                g, n = gmr(per_task)
                block[c] = dict(mean_control=float(np.mean([b for _, b in per_row])) if per_row else None,
                                wtl_rows=wtl(per_row), wtl_tasks=wtl(per_task), gmr_tasks=g, gmr_n=n)
            if kind == "regression":
                rates = [r["rf_wrong_direction_rate"] for r in sub if r.get("rf_wrong_direction_rate") is not None]
                block["mean_wrong_direction_rate"] = float(np.mean(rates)) if rates else None
                block["mean_worsened_rate"] = float(np.mean([r["rf_worsened_rate"] for r in sub]))
            else:
                block["fixed"] = int(sum(r["rf_test_helped"] for r in sub))
                block["harmed"] = int(sum(r["rf_test_harmed"] for r in sub))
            arm_summary[kind] = block
        summary["arms"][arm] = arm_summary
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"pairrf{suffix(K)}"
    if rows:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with open(out_dir / f"{name}_rows.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=1))
    lines = [f"# {study} / {EXPERIMENT} summary (K={K})", "", "Exploratory, our choice, not a PI decision. "
             "Errors: classification error, regression RMSE in train-standardised units; test scored once per "
             "(task, seed, arm). W/T/L counts the RF adapter against each control (win = lower error); GMR = "
             "geometric mean over tasks of RF error / control error (seed means; tasks with a zero error left out).",
             "", f"Rows: {len(rows)}; missing: {len(missing)}", ""]
    for arm, blocks in summary["arms"].items():
        for kind, b in blocks.items():
            lines += [f"## arm {arm}, {kind} ({b['n_tasks']} tasks, {b['n_rows']} rows)", "",
                      f"RF mean test error {b['mean_rf_test_error']:.6f}; modes {b['modes']}; leaves {b['leaves']}", "",
                      "| control | mean control | W/T/L tasks | W/T/L rows | GMR (n) |", "|---|---:|---|---|---|"]
            for c in controls:
                v = b[c]
                fmt = lambda d: f"{d['win']}/{d['tie']}/{d['loss']}"
                lines.append(f"| {c} | {'' if v['mean_control'] is None else format(v['mean_control'], '.6f')} | "
                             f"{fmt(v['wtl_tasks'])} | {fmt(v['wtl_rows'])} | "
                             f"{'' if v['gmr_tasks'] is None else format(v['gmr_tasks'], '.4f')} ({v['gmr_n']}) |")
            extra = (f"wrong-direction rate {b['mean_wrong_direction_rate']}, worsened rate {b['mean_worsened_rate']}"
                     if kind == "regression" else f"fixed {b['fixed']}, harmed {b['harmed']}")
            lines += ["", extra, ""]
    (out_dir / f"{name}_summary.md").write_text("\n".join(lines) + "\n")
    print(f"[summary] {len(rows)} rows, {len(missing)} missing -> {out_dir}", flush=True)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--study", required=True)
    parser.add_argument("--mode", choices=("run", "summarize"), default="run")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--K", type=int, default=DEFAULT_K)
    parser.add_argument("--source-runs", default=None,
                        help="run mode: run root holding the source study (default: the output run root)")
    parser.add_argument("--out", default=None, help="summary directory (default: results/t1/<study>)")
    args = parser.parse_args(argv)
    records.check_study(args.study)
    if args.K < 1:
        parser.error("--K must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.mode == "summarize":
        return summarize(args.study, args.tasks, args.seeds, args.arms, args.K, args.out)
    for task in args.tasks:
        records.check_unit_paths(args.study, [(EXPERIMENT, dataset_key(task), u, f"s{s}")
                                              for u in planned_units(task, args.arms, args.K, args.families)
                                              for s in args.seeds])
    for task in args.tasks:
        for seed in args.seeds:
            run_split(args.study, task, seed, args.arms, args.K, args.families, args.source_runs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
