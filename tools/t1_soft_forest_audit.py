"""Independent saved-state checks and a no-recomputation replay of complete units."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from unittest.mock import patch

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
import numpy as np
import torch
from model.common import tracking
from model.t1 import records
from tools import t1_soft_forest as d
from tools.t1_forest_direction_audit import classification as probability_diagnostics


def audit(study,tasks,seeds):
    units=[]
    for task in tasks:
        for seed in seeds:
            for step in ("i","w0","w1","f","j","ew","ef","ej"):
                key=d.key_for(study,task,seed,step)
                unit=tracking.load_unit(key,config=None,arrays=False)
                if unit is None:
                    raise ValueError(f"Audit requires complete units before replay: {key.run_id}")
                units.append((task,seed,step,unit))
    counts=dict(import_topologies=0,candidate_states=0,selected_test_metrics=0,
        retained_resume_directories=0,completed_units_reused=0)
    for task in tasks:
        for seed in seeds:
            group={step:unit for t,s,step,unit in units if t==task and s==seed}
            cu,context=d.a.source_context(task,seed)
            classification = context["task_type"] == "classification"
            source=d.previous.source_family(task,seed,d.FAMILY,cu)
            rf=records.unpack(source["candidate"].load_state("model"))
            imported=group["i"].load_state("adapter")["forest"]
            topology=imported["topology"]
            if classification:
                np.testing.assert_array_equal(topology["classes"].numpy(), rf.classes_)
            offset=0
            for estimator in rf.estimators_:
                tree=estimator.tree_
                sl=slice(offset,offset+tree.node_count)
                for name,expected in (("left",tree.children_left),("right",tree.children_right)):
                    np.testing.assert_array_equal(topology[name][sl].numpy(),np.where(expected>=0,expected+offset,-1))
                np.testing.assert_array_equal(topology["feature"][sl].numpy(),tree.feature)
                np.testing.assert_array_equal(topology["threshold"][sl].numpy(),tree.threshold)
                values = tree.value[:, 0, :]
                if classification:
                    values = values / values.sum(1, keepdims=True)
                np.testing.assert_array_equal(topology["values"][sl].numpy(), values)
                offset+=tree.node_count
            assert offset==len(topology["left"])
            counts["import_topologies"]+=1
            for step in ("w0","w1","f","j"):
                unit=group[step]
                saved=unit.load_state("adapter")["forest"]
                for name in ("left","right","feature","threshold","values","roots","tree_index","classes"):
                    torch.testing.assert_close(saved["topology"][name],topology[name],rtol=0,atol=0)
                assert torch.isfinite(saved["state"]["thresholds"]).all()
                assert torch.isfinite(saved["state"]["leaf_values"]).all()
                row=records.record(unit,"row")
                if step=="j":
                    state=unit.load_state("core_state")
                    assert d.p.s.state_hash(state)==row["selected_core_hash"]
                else:
                    assert row["selected_core_hash"]==context["core_hash"]
                resume=tracking.unit_dir(d.key_for(study,task,seed,step))/"weights"/"resume"
                assert resume.is_dir() and any(resume.iterdir()), f"Missing retained resume: {resume}"
                counts["retained_resume_directories"]+=1
                counts["candidate_states"]+=1
            for step in ("ew","ef","ej"):
                unit=group[step]
                row=records.record(unit,"row")
                saved=unit.load_state("test_predictions")
                y=saved["target"].numpy()
                pred=saved["final"].numpy().astype(np.float64)
                pre=saved["p0"].numpy().astype(np.float64)
                np.testing.assert_array_equal(saved["target"].numpy(),context["test"]["target"])
                if classification:
                    diag = probability_diagnostics(pre, pred, y)
                    error = diag["post_wrong"] / diag["n"]
                    before = diag["pre_wrong"] / diag["n"]
                    np.testing.assert_allclose(diag["mean_final_nll"], row["test_task_loss"], rtol=2e-6, atol=1e-8)
                    assert diag["fixed"] == row["test_helped"] and diag["harmful_flip"] == row["test_harmed"]
                else:
                    error = np.sqrt(np.square(pred.reshape(-1) - y.reshape(-1)).mean())
                    before = np.sqrt(np.square(pre.reshape(-1) - y.reshape(-1)).mean())
                assert np.isclose(error,row["test_error"],atol=1e-8,rtol=2e-7)
                assert np.isclose(before,row["test_pre_error"],atol=1e-8,rtol=2e-7)
                if step!="ej":
                    np.testing.assert_array_equal(saved["p0"].numpy(),context["test"]["p0"])
                counts["selected_test_metrics"]+=1
    def forbidden(*args,**kwargs):
        raise AssertionError("complete-unit replay tried fitting, inference, or model/data reconstruction")
    with ExitStack() as stack:
        for obj,name in ((d,"train_soft_forest"),(d,"predict_cached"),(d,"predict_online"),
                (d,"cached_terms"),(d.p.s.n,"load_data"),(records,"unpack"),
                (d.PairForestAdapter,"from_checkpoint"),(d.SoftForest,"from_sklearn")):
            stack.enter_context(patch.object(obj,name,forbidden))
        for task in tasks:
            for seed in seeds:
                d.run_split(study,task,seed)
                counts["completed_units_reused"]+=8
    result=dict(study=study,tasks=list(tasks),seeds=list(seeds),checks=counts,
        note="Saved states/predictions only; replay forbids fitting, prediction and model/data reconstruction")
    out=REPO/"results"/"adaptation_improvement"/study
    out.mkdir(parents=True,exist_ok=True)
    (out/"independent_audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
    return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",required=True)
    parser.add_argument("--tasks",nargs="+",default=list(d.TASKS))
    parser.add_argument("--seeds",nargs="+",type=int,default=list(d.SEEDS))
    args=parser.parse_args(argv)
    records.check_study(args.study)
    return audit(args.study,args.tasks,args.seeds)


if __name__=="__main__":
    raise SystemExit(main())
