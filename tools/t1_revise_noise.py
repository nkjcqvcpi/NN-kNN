"""REVISE on real classification tasks with injected label noise (study revnoise_20261130). Exploratory, our choice,
not a PI decision (configs/t1/revnoise_20261130/DECLARATION.md).

    python tools/t1_revise_noise.py configs/t1/revnoise_20261130/classification__iris__n10.yaml --study S \\
        [--seeds 50] [--only-dataset iris] [--out results/t1/S/inputs]

``--study S`` is required; every run is a unit under ``runs/t1/S/<experiment>/<task>/<condition>/s<seed>/`` exactly as
``tools/t1_run.py`` records it (``NNKNN_RUNS`` overrides the run root). ``--out`` keeps only the inputs (source
snapshot, data snapshot).

``NoiseRunner`` is ``tools/t1_run.Runner`` with two overrides:

* ``data_for``: the task's usual split (``Runner.data_for``), then ``model.t1.label_noise.inject_label_noise`` on the
  training labels with ``datasets[i].label_noise.rate``/``salt`` and the run seed. Validation and test stay clean.
  Detector settings (``revise.detectors``: raw K, learned K rule, distance, tie rule, spec version) and the noise salt
  are read from the config, so they are part of every unit's config identity.
* ``run_revise``: ``Runner.run_revise`` (941e234) with the flaggers of ``model.t1.revise_detectors`` and budgets given
  as fractions of the training set (``revise.budget_fracs``; b = floor(f * n + 0.5)). Stages: ``_core`` (the core trained
  on the noisy labels with the task's all-case F core settings) and ``_revise`` (every detector scored once on that
  core, then every method x budget: simulated reviewer M1/M2, matched control MC, and the drop repair). One condition
  unit ``<method>_f<pct>`` per method and budget, with M0/M1/M2/MC weights, interventions and the ``row`` record.

Never retrained: a complete unit is skipped, a complete stage is loaded (``Runner.stage``). Works with the committed
``tools/t1_run.py`` and with later versions that keep ``Runner.stage``/``core_stage``/``skip``/``finish``.
"""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("NNKNN_DEVICE", "cpu")

import numpy as np  # noqa: E402
import torch  # noqa: E402

from model.t1 import records  # noqa: E402
from model.t1.label_noise import inject_label_noise  # noqa: E402
from model.t1.provenance import CaseStatisticsStore, active_cohorts, score_cases  # noqa: E402
from model.t1.revise_detectors import (ALL_DETECTORS, DETECTOR_SPEC, ActivationEngine, budget_count,  # noqa: E402
                                       detector_keys, frac_tag, noise_flagging_ablation)
from tools import t1_run  # noqa: E402
from tools.t1_run import Runner, audit, load_config, score_cfg_for  # noqa: E402


class NoiseRunner(Runner):
    """``Runner`` whose ``revise`` type runs on a real task with injected training-label noise."""

    def data_for(self, ds, seed):
        data = super().data_for(ds, seed)
        noise = ds.get("label_noise")
        if not noise:
            raise ValueError(f"dataset {ds['name']}: revnoise needs datasets[].label_noise.rate")
        if "salt" not in noise:  # stated in the config so that it is part of every unit's config identity
            raise ValueError(f"dataset {ds['name']}: datasets[].label_noise.salt is required")
        return inject_label_noise(data, float(noise["rate"]), int(seed), int(noise["salt"]))

    def revise_units(self, n_train):
        rv = self.cfg["revise"]
        out = []
        for method in rv["methods"]:
            for frac in rv["budget_fracs"]:
                b = budget_count(frac, n_train)
                out.append((f"{method}_{frac_tag(frac)}",
                            {"method": method, "review_budget": b, "review_budget_frac": float(frac)}))
        return out

    def run_revise(self, ds, seed):
        data = self.data_for(ds, seed)
        truth = np.asarray(data.case_truth["corrupted"], dtype=bool)
        true_labels = np.asarray(data.meta["true_labels"])
        rv = self.cfg["revise"]
        n = len(data.y_train)
        units = self.revise_units(n)
        budgets = [(float(f), budget_count(f, n)) for f in rv["budget_fracs"]]
        core = self.core_stage(ds, seed, data, units)

        def ablation():  # every detector, method and budget in one call: the revise stage
            model, cc, tr = core["model"], core["cc"], core["tr"]
            store = CaseStatisticsStore()
            audit(model, data, self.cfg, store, 0)
            ids = model.active_case_ids().cpu().numpy()
            scores = score_cases(ids, active_cohorts(model), model.biases[: model.case_count()].detach().cpu().numpy(),
                                 store, score_cfg_for(self.cfg))
            detectors = list(dict.fromkeys([*ALL_DETECTORS, *rv["methods"]]))
            keys, info = detector_keys(model, data, scores, seed, truth, methods=detectors,
                                       raw_k=int(rv["detectors"]["raw_k"]))
            engine_test = ActivationEngine(model, data.X_test, data.y_test)
            rows = noise_flagging_ablation(
                model, data, keys, cc, truth_corrupted=truth, true_labels=true_labels, budgets=budgets,
                methods=rv["methods"], retrain_epochs=rv["retrain_epochs"], run_id=f"{self.exp}-s{seed}",
                core_optimizer=tr.optimizer, retrain_lr_scale=float(rv["retrain_lr_scale"]), capture_artifacts=True,
                matched_training_control=bool(rv.get("matched_training_control", False)), engine_test=engine_test)
            for r in rows:
                r.update({f"detector_{k}": v for k, v in info.items()})
            return {"rows": rows, "detector_keys": {k: torch.as_tensor(v) for k, v in keys.items()},
                    "detector_info": info}
        revised = None if core is None else self.stage(ds, seed, "revise", units, ablation)
        if revised is None:  # every run is complete: restore their RNG states in order
            for label, cond in units:
                self.skip(ds, seed, label, cond)
            return
        cc, tr = core["cc"], core["tr"]
        for r in revised["rows"]:
            label = f"{r['method']}_{frac_tag(r['review_budget_frac'])}"
            cond = {"method": r["method"], "review_budget": r["review_budget"],
                    "review_budget_frac": r["review_budget_frac"]}
            if self.skip(ds, seed, label, cond):
                continue
            artifacts = r.pop("_artifacts")
            final_model = artifacts["final_model"]
            revised_data = copy.copy(data)
            revised_data.y_train = artifacts["y_train_corrected"]
            final_store = CaseStatisticsStore()
            audit(final_model, revised_data, self.cfg, final_store, rv["retrain_epochs"])
            stages = artifacts["stages"]
            for stage, checkpoint in stages.items():
                checkpoint["model_description"] = {"core": cc.__dict__, "stage": stage}
                checkpoint["evaluation_metrics"] = r[stage]
                checkpoint["training_targets"] = data.y_train if stage in {"M0", "MC"} else artifacts["y_train_corrected"]
            m = {k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
            for ck in stages:
                for k, v in r[ck].items():
                    m[f"test_{ck}_{k}"] = v
            for fk in (key for key in r if "flips_" in key):
                for k, v in r[fk].items():
                    m[f"{fk}_{k}"] = v
            self.finish(ds=ds, seed=seed, cond_label=label, cond=cond, data=data, model=final_model, store=final_store,
                        archive=None, metrics=m,
                        history={"core": tr.history, "retrain": artifacts["history"],
                                 "matched_control": artifacts.get("control_history", [])}, events=[],
                        components={"retrieve": "NN-kNN core (trained on noisy training labels)", "reuse_or_adapter": "off",
                                    "revise": f"flagger {r['method']} + simulated oracle reviewer on injected label noise "
                                              "(revnoise_20261130); drop repair recorded as test_M1drop_*",
                                    "retain": "none", "mcb": "off", "component_synchronization": "off"},
                        budgets={"review_budget": r["review_budget"], "review_budget_frac": r["review_budget_frac"],
                                 "retrain_epochs": rv["retrain_epochs"],
                                 "matched_control_epochs": r.get("matched_control_epochs", 0)},
                        maintenance={"policy": "none"},
                        model_desc={"core": cc.__dict__, "stage": "M2", "statistics_training_targets": "M2.pt:training_targets"},
                        extra_files={"interventions.json": r["interventions"]},
                        binary_files={**{f"{stage}.pt": checkpoint for stage, checkpoint in stages.items()},
                                      "intervention_state.pt": artifacts["intervention_log"]},
                        optimizer=artifacts["final_optimizer"])


def check_config(cfg) -> None:
    if cfg.get("type") != "revise":
        raise ValueError("revnoise configs have type: revise")
    rv = cfg.get("revise") or {}
    if "budgets" in rv:
        raise ValueError("revnoise budgets are fractions: use revise.budget_fracs, not revise.budgets")
    fracs = rv.get("budget_fracs")
    if not fracs:
        raise ValueError("revise.budget_fracs is required")
    for f in fracs:
        budget_count(f, 100)
    if len({frac_tag(f) for f in fracs}) != len(fracs):
        raise ValueError("budget_fracs give duplicate labels")
    spec = rv.get("detectors")
    if not isinstance(spec, dict) or set(spec) != set(DETECTOR_SPEC):
        raise ValueError(f"revise.detectors must state exactly {sorted(DETECTOR_SPEC)} (part of the unit identity)")
    for k, v in DETECTOR_SPEC.items():
        if k == "raw_k":
            if isinstance(spec[k], bool) or not isinstance(spec[k], int) or spec[k] < 1:
                raise ValueError("revise.detectors.raw_k must be a positive integer")
        elif spec[k] != v:
            raise ValueError(f"revise.detectors.{k} = {spec[k]!r}; this code implements {v!r}")
    unknown = set(rv.get("methods", [])) - set(ALL_DETECTORS)
    if unknown or not rv.get("methods"):
        raise ValueError(f"revise.methods must be a non-empty subset of {ALL_DETECTORS}; unknown {sorted(unknown)}")
    if int(cfg.get("torch_threads", 1)) != 1:
        raise ValueError("revnoise runs with torch_threads 1")
    for ds in cfg["datasets"]:
        if ds.get("task_type") != "classification":
            raise ValueError("revnoise is classification only")
        noise = ds.get("label_noise") or {}
        rate = noise.get("rate")
        if rate is None or not 0.0 < float(rate) < 1.0:
            raise ValueError(f"dataset {ds.get('name')}: label_noise.rate in (0, 1) is required")
        if isinstance(noise.get("salt"), bool) or not isinstance(noise.get("salt"), int):
            raise ValueError(f"dataset {ds.get('name')}: label_noise.salt (an integer) is required")
        if noise.get("model", "uniform_other_class") != "uniform_other_class":
            raise ValueError(f"dataset {ds.get('name')}: only label_noise.model uniform_other_class is implemented")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--out", default=str(REPO / "results" / "t1" / "revnoise_20261130_inputs"),
                    help="inputs only: the source snapshot zip and the data snapshots")
    ap.add_argument("--only-dataset", default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--study", required=True,
                    help="every run is recorded as a unit under NN-KNN/runs/t1/<study>/<experiment>/ (or $NNKNN_RUNS)")
    args = ap.parse_args()
    try:
        records.check_study(args.study)
    except (FileNotFoundError, ValueError) as exc:
        ap.error(f"--study: {exc}")
    if os.environ.get("NNKNN_DETERMINISTIC") == "1":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    cfg = load_config(Path(args.config))
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    try:
        check_config(cfg)
    except ValueError as exc:
        ap.error(str(exc))
    runner = NoiseRunner(cfg, Path(args.out), args.study)
    seeds = args.seeds if args.seeds else cfg["seeds"]
    t1_run.check_unit_lengths(ap, runner, cfg, seeds, args.only_dataset)
    for ds in cfg["datasets"]:
        if args.only_dataset and ds["name"] != args.only_dataset:
            continue
        for seed in seeds:
            t0 = time.time()
            runner.check_recorded(ds, int(seed))
            runner.run_revise(ds, int(seed))
            print(f"[timing] {cfg['experiment']} {ds['name']} s{seed}: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
