"""Builds configs/t1/revnoise_20261130/classification__<task>__n10|n20.yaml from the p1 all-case F configs."""
import sys
from pathlib import Path
import yaml

REPO = Path("/srv/cyclone/workspace/NN-KNN/neural-cbr")
SRC = REPO / "configs/t1/handoff_20261126/p1-allcase/allcaseF"
REF = REPO / "configs/t1/handoff_20261126/p1-allcase/plan/revision_stress__classification__synthetic_reference.yaml"
OUT = REPO / "configs/t1/revnoise_20261130"
TASKS = ["balance", "breast_cancer", "digits", "iris", "wine", "zebra", "zebra_special", "tabarena_363614",
         "tabarena_363623", "tabarena_363626", "tabarena_363681", "tabarena_363702", "tabarena_363704", "tabarena_363711"]
RATES = {"n10": 0.1, "n20": 0.2}
METHODS = ["provenance_only", "bias_only", "random", "oracle", "knn_shapley", "knn_shapley_raw", "loo_value",
           "self_confidence", "knn_shapley_raw_valref"]
ref = yaml.safe_load(REF.read_text())
OUT.mkdir(parents=True, exist_ok=True)
n = 0
for task in TASKS:
    src = SRC / f"classification__{task}.yaml"
    c = yaml.safe_load(src.read_text())
    assert c["base"] == "../../../_base.yaml"
    assert c["core"]["pre_topk_mask"] is False and all(v["pre_topk_mask"] is False for v in c["core_by_dataset"].values())
    for tag, rate in RATES.items():
        ds = [dict(d) for d in c["datasets"]]
        assert len(ds) == 1 and ds[0]["task_type"] == "classification"
        ds[0]["label_noise"] = {"rate": rate, "salt": 20261130, "model": "uniform_other_class"}
        out = {
            "base": "../_base.yaml",  # the same configs/t1/_base.yaml the source names as ../../../_base.yaml
            "experiment": f"revnoise_{tag}",
            "type": "revise",
            "status": "exploratory_revnoise_20261130",
            "torch_threads": 1,
            "seeds": [50, 51, 52],
            "core": c["core"],
            "statistics": c["statistics"],
            "retention": ref["retention"],
            "splits": c["splits"],
            "datasets": ds,
            "core_by_dataset": c["core_by_dataset"],
            "core_selection_source": c["core_selection_source"],
            "revise": {"budget_fracs": [0.05, 0.10], "methods": METHODS, "retrain_epochs": 5,
                       "retrain_lr_scale": 0.1, "matched_training_control": True,
                       # = model.t1.revise_detectors.DETECTOR_SPEC (checked by tools/t1_revise_noise.check_config)
                       "detectors": {"spec_version": 1, "raw_k": 5, "learned_k": "core_top_k",
                                     "distance": "euclidean_exact_round12", "ties": "case_id"}},
        }
        head = (f"# revnoise_20261130 (exploratory, our choice, not a PI decision; see DECLARATION.md).\n"
                f"# Core = the all-case F core of pack p1: base, core, core_by_dataset, core_selection_source, statistics,\n"
                f"# splits and datasets copied verbatim from configs/t1/handoff_20261126/p1-allcase/allcaseF/classification__{task}.yaml\n"
                f"# (base path rewritten to the same configs/t1/_base.yaml). Retention block from revision_stress synthetic_reference.\n"
                f"# Label noise {int(rate*100)}% (uniform to another class) in the TRAINING labels only, after the split, seeded by (seed, rate, salt);\n"
                f"# validation and test stay clean (early stopping uses clean validation). Built by mkcfg.py in this folder.\n"
                f"# Run: tools/t1_revise_noise.py <this file> --study <study> --seeds <s>\n")
        (OUT / f"classification__{task}__{tag}.yaml").write_text(head + yaml.safe_dump(out, sort_keys=False))
        n += 1
print(n, "configs ->", OUT)
