"""Read and audit recorded soft-forest results; no fitting or new inference."""
from __future__ import annotations

from collections import Counter
import json
import numpy as np

from model.common import tracking
from model.t1 import records
from model.t1.pairwise_adaptation import metrics
from tools import t1_soft_forest as d
from tools import t1_adapter_dropout as drop
from tools.t1_adaptation_diagnostics import regression_diagnostics
from tools.t1_forest_direction_audit import classification as probability_diagnostics

BASELINES = ("retrieval", "rf_sequential", "rf_alternating")
NNCDH_BASELINES = ("nncdh_original_seq20", "nncdh_original_joint20", "nncdh_query_joint20")
SOFT_METHODS = ("soft_forest_frozen", "soft_forest_frozen_continued", "soft_forest_joint")
LABELS = dict(retrieval="Frozen retrieval", rf_sequential="RF: frozen retrieval",
    rf_alternating="RF: alternating", nncdh_original_seq20="NN-CDH: original, sequential, dropout 20%",
    nncdh_original_joint20="NN-CDH: original, joint, dropout 20%",
    nncdh_query_joint20="NN-CDH: query-aware + prediction, joint, dropout 20%",
    soft_forest_frozen="Soft RF: frozen (stage 1)",
    soft_forest_frozen_continued="Soft RF: frozen continuation",
    soft_forest_joint="Soft RF: joint continuation")


def must_load(key, config):
    unit=tracking.load_unit(key,config=config,arrays=False)
    if unit is None:
        raise ValueError(f"Missing completed unit: {key.run_id}")
    return unit


def historical_dropout_unit(task, seed, adapter, scheme, refs, sources):
    """Read the recorded schema; do not turn a newer default into a new old run.

    The frozen Diabetes reference predates ReuseConfig.omit_nominal_channel.
    Only that explicitly false, absent field is removed when checking this
    historical reference. Training/resume identity rules are not changed.
    """
    zero=drop.zero_unit(task,seed,adapter,scheme,refs,sources)
    key=drop.key_for("ad1",task,seed,adapter,scheme,.2)
    unit=must_load(key,None)
    expected=drop.config_for(task,seed,adapter,scheme,.2,refs,zero)
    old=unit.config["training_config"]
    if (expected["engine"]=="reuse" and "omit_nominal_channel" not in old
            and expected["training_config"].get("omit_nominal_channel") is False):
        del expected["training_config"]["omit_nominal_channel"]
    return must_load(key,expected)


def measured_row(method, task, seed, unit, saved, context, original=None):
    saved=d.p.numpy_state(saved)
    if not np.array_equal(saved["target"],context["test"]["target"]):
        raise AssertionError("test targets differ")
    kind = context["task_type"]
    result=metrics(saved["final"],saved["target"],kind,saved["p0"])
    if original is not None and not np.isclose(original["test_error"],result["error"],rtol=1e-5,atol=2e-6):
        raise AssertionError("saved predictions/metrics differ")
    row=dict(original or {},method=method,task=task,task_type=context["task_type"],seed=seed,unit=unit,
        test_pre_error=metrics(saved["p0"],saved["target"],context["task_type"])["error"],
        **{"test_"+k:v for k,v in result.items()})
    arrays = [saved[k] for k in ("p0", "final", "target")]
    if kind == "classification":
        diagnostic = probability_diagnostics(*arrays)
        del diagnostic["true_probability_drop"]
        if original is not None:
            np.testing.assert_allclose(diagnostic["mean_final_nll"], original["test_task_loss"], rtol=2e-6, atol=1e-8)
        row["test_pre_task_loss"] = diagnostic["mean_pre_nll"]
    else:
        diagnostic, _, _ = regression_diagnostics(*(array.reshape(-1) for array in arrays))
        diagnostic = {k: v for k, v in diagnostic.items() if not k.startswith("oracle_")}
    behavior=dict(task=task,seed=seed,method=method,unit=unit,**diagnostic)
    return row,behavior


def aggregate(rows, keys, value):
    grouped={}
    for row in rows:
        group=tuple(row[k] for k in keys)
        grouped.setdefault(group,[]).append(row[value])
    return [dict(zip(keys,key),n=len(values),mean=float(np.mean(values)),
        std=float(np.std(values,ddof=1)) if len(values)>1 else 0.) for key,values in grouped.items()]


def summarize(study,tasks,seeds):
    kinds = {task.split("__", 1)[0] for task in tasks}
    if len(kinds) != 1:
        raise ValueError("Summarize one task type at a time to keep error units comparable")
    classification = kinds == {"classification"}
    methods = BASELINES + (() if classification else NNCDH_BASELINES) + SOFT_METHODS
    rows,behavior,candidates,imports,histories=[],[],[],[],[]
    checks=Counter()
    for task in tasks:
        for seed in seeds:
            cu,context=d.a.source_context(task,seed)
            source=d.previous.source_family(task,seed,d.FAMILY,cu)
            refs,sources=d.p.s.references(task,seed)
            reg=d.regularizers(refs)
            imported=must_load(d.key_for(study,task,seed,"i"),d.import_config(task,seed,source,cu))
            imp=records.record(imported,"row")
            if imp["hard_fidelity_max_abs"]>1e-12:
                raise AssertionError("RF import fidelity failed")
            imports.append(imp)
            checks["imports"]+=1
            warm=[must_load(d.key_for(study,task,seed,cid),d.candidate_config(task,seed,cid,imported,refs[2],imported,reg)) for cid in d.TEMPERATURES]
            winner=d.choose_warm(warm)
            continuation=[must_load(d.key_for(study,task,seed,cid),d.candidate_config(task,seed,cid,imported,refs[2],winner,reg)) for cid in ("f","j")]
            for unit in [*warm,*continuation]:
                row=records.record(unit,"row")
                values=d.p.numpy_state(unit.load_state("val_predictions"))
                measured=metrics(values["final"],values["target"],context["task_type"],values["p0"])
                if not np.array_equal(values["target"],context["val"]["target"]):
                    raise AssertionError("validation target mismatch")
                for name in ("error","task_loss"):
                    if not np.isclose(measured[name],row["val_"+name],atol=1e-9,rtol=1e-7):
                        raise AssertionError("validation metric mismatch")
                if row["scheme"] == "sequential":
                    np.testing.assert_array_equal(values["p0"],context["val"]["p0"])
                    if row["selected_core_hash"] != context["core_hash"]:
                        raise AssertionError("frozen retrieval changed")
                if any(k.startswith("test_") for k in row):
                    raise AssertionError("candidate used test evaluation")
                saved=unit.load_state("adapter")["forest"]
                state=saved["state"]
                if len(state["left"])!=imp["nodes"] or len(state["leaf_values"])!=imp["leaves"]:
                    raise AssertionError("imported topology size changed")
                if not np.isclose(float(state["temperature"]),row["temperature"]):
                    raise AssertionError("temperature differs")
                candidates.append(row)
                histories.extend(dict(task=task,seed=seed,candidate=row["candidate"],**h) for h in records.record(unit,"history"))
                checks["candidates_validation_and_structure"]+=1
            for method,units,chosen,tag in (("soft_forest_frozen",warm,winner,"ew"),
                    ("soft_forest_frozen_continued",[continuation[0]],continuation[0],"ef"),
                    ("soft_forest_joint",[continuation[1]],continuation[1],"ej")):
                unit=must_load(d.key_for(study,task,seed,tag),d.selected_config(task,seed,method,units,chosen))
                original=records.record(unit,"row")
                row,diag=measured_row(method,task,seed,unit.info.run_id,unit.load_state("test_predictions"),context,original)
                saved=d.p.numpy_state(unit.load_state("test_predictions"))
                if method != "soft_forest_joint":
                    np.testing.assert_array_equal(saved["p0"],context["test"]["p0"])
                warm_seconds=records.record(winner,"row")["elapsed_seconds"]
                row["selected_path_training_seconds"]=warm_seconds+(0. if method=="soft_forest_frozen" else row["elapsed_seconds"])
                row["total_candidate_search_seconds"]=sum(records.record(u,"row")["elapsed_seconds"] for u in warm)+(0. if method=="soft_forest_frozen" else row["elapsed_seconds"])
                rows.append(row);behavior.append(diag)
                checks["selected_tests"]+=1
            base=context["test"]
            row,diag=measured_row("retrieval",task,seed,cu.info.run_id,dict(p0=base["p0"],final=base["p0"],target=base["target"]),context)
            row["test_neighbor_target_gap"]=d.label_gap(context,base)
            rows.append(row);behavior.append(diag)
            for method,unit in (("rf_sequential",source["selected"]),
                    ("rf_alternating",must_load(d.previous.key_for("ar4",task,seed,"erl"),None))):
                original=records.record(unit,"row")
                if method=="rf_alternating" and (unit.config["protocol"]!=d.previous.PROTOCOL or unit.config["family"]!=d.FAMILY):
                    raise AssertionError("unmatched alternating RF")
                row,diag=measured_row(method,task,seed,unit.info.run_id,unit.load_state("test_predictions"),context,original)
                part=base if method=="rf_sequential" else d.p.numpy_state(unit.load_state("test_context"))
                row["test_neighbor_target_gap"]=d.label_gap(context,part)
                rows.append(row);behavior.append(diag)
            checks["reference_tests"] += len(BASELINES)
            if not classification:
                for method,adapter,scheme in (("nncdh_original_seq20","original","sequential"),
                        ("nncdh_original_joint20","original","joint"),("nncdh_query_joint20","query_aware","joint")):
                    unit=historical_dropout_unit(task,seed,adapter,scheme,refs,sources)
                    original,=records.rows(unit,"rows")
                    row,diag=measured_row(method,task,seed,unit.info.run_id,unit.load_state("test_predictions"),context,original)
                    rows.append(row);behavior.append(diag)
                checks["reference_tests"] += len(NNCDH_BASELINES)
    task_means=aggregate(rows,("task","method"),"test_error")
    families=aggregate(task_means,("method",),"mean")
    if classification:
        task_losses = aggregate(rows, ("task", "method"), "test_task_loss")
        family_losses = aggregate(task_losses, ("method",), "mean")
        for means, losses in ((task_means, task_losses), (families, family_losses)):
            for row, loss in zip(means, losses, strict=True):
                row.update(mean_log_loss=loss["mean"], std_log_loss=loss["std"])
    pooled=[]
    for method in methods:
        group=[r for r in behavior if r["method"]==method]
        if classification:
            totals = {key: sum(r[key] for r in group) for key in
                ("n", "pre_wrong", "post_wrong", "fixed", "harmful_flip", "unchanged_label", "true_probability_decreased")}
            n = totals["n"]
            pooled.append(dict(method=method, **totals,
                pooled_error=totals["post_wrong"] / n,
                pooled_log_loss=sum(r["mean_final_nll"] * r["n"] for r in group) / n))
            continue
        totals={k:sum(r[k] for r in group) for k in group[0] if k.startswith("count_") or k.endswith("_sse") or k in ("n","improved","worsened")}
        n=totals["n"]
        pooled.append(dict(method=method,**totals,wrong_direction_pct=100*totals["count_wrong_direction"]/n,
            harmful_overshoot_pct=100*totals["count_overshoot_harms"]/n,harmful_pct=100*totals["worsened"]/n,
            mean_abs_correction=sum(r["mean_abs_correction"]*r["n"] for r in group)/n,
            pooled_rmse=float(np.sqrt(sum(r["post_mse"]*r["n"] for r in group)/n))))
    paired=[]
    controls = ("rf_sequential", "rf_alternating", "soft_forest_frozen_continued")
    if not classification:
        controls += ("nncdh_original_seq20",)
    for method in SOFT_METHODS:
        for baseline in controls:
            if method==baseline:
                continue
            for task in tasks:
                m=next(r for r in task_means if r["task"]==task and r["method"]==method)
                b=next(r for r in task_means if r["task"]==task and r["method"]==baseline)
                comparison = dict(task=task, method=method, baseline=baseline, delta=m["mean"] - b["mean"],
                    relative_pct=100 * (m["mean"] / b["mean"] - 1) if b["mean"] else None)
                if classification:
                    comparison["delta_log_loss"] = m["mean_log_loss"] - b["mean_log_loss"]
                paired.append(comparison)
    out=d.REPO/"results"/"adaptation_improvement"/study
    out.mkdir(parents=True,exist_ok=True)
    for name,values in (("comparisons",rows),("tasks",task_means),("families",families),("behavior",behavior),
            ("pooled_behavior",pooled),("candidates",candidates),("imports",imports),("history",histories),("paired",paired)):
        d.p.s.write_csv(out/(name+".csv"),values)
    audit=dict(study=study,tasks=list(tasks),seeds=list(seeds),checks=dict(checks),comparison_rows=len(rows),
        expected_new_units=len(tasks)*len(seeds)*8,reading="recorded_units_only_no_model_inference",
        hard_import_max_abs=max(r["hard_fidelity_max_abs"] for r in imports),
        joint_feature_gradient_by_task={task:max(r["correction_feature_gradient_max"] for r in candidates if r["task"]==task and r["candidate"]=="j") for task in tasks})
    (out/"audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    if classification:
        lines = classification_summary_lines(study, tasks, methods, task_means, families)
    else:
        lines=["# Differentiable pair forest: recorded local comparison","",f"Study `{study}`. Lower RMSE is better. Equal dataset means; seed SD shown in task table.","",
            "| Method | Mean RMSE |","| --- | ---: |"]
        for method in methods:
            result=next(r for r in families if r["method"]==method)
            lines.append(f"| {LABELS[method]} | {result['mean']:.6f} |")
        lines.extend(["","## Per-dataset results","","| Dataset | Method | RMSE mean | Seed SD |","| --- | --- | ---: | ---: |"])
        for task in tasks:
            for method in methods:
                row=next(r for r in task_means if r["task"]==task and r["method"]==method)
                lines.append(f"| {task} | {LABELS[method]} | {row['mean']:.6f} | {row['std']:.6f} |")
        lines.extend(["","Historical NN-CDH and alternating RF have different objectives/budgets. Frozen continuation is the matched control for joint continuation.",
            "Counts pool repeated test evaluations across seeds; they are not unique observations. The family mean weights datasets equally.",""])
    (out/"summary.md").write_text("\n".join(lines),encoding="utf-8")
    if not classification:
        plot(out,rows,tasks)
    print(json.dumps(audit,indent=2))
    print(out)
    return 0


def classification_summary_lines(study, tasks, methods, task_means, families):
    lines = ["# Differentiable pair forest experiment", "",
        f"Study `{study}` uses equal dataset means. The per-dataset table gives the standard deviation across seeds.", "",
        "| Method | Mean error (%) | Mean log loss |", "| --- | ---: | ---: |"]
    for method in methods:
        row = next(r for r in families if r["method"] == method)
        lines.append(f"| {LABELS[method]} | {100 * row['mean']:.6f} | {row['mean_log_loss']:.6f} |")
    lines.extend(["", "## Per-dataset results", "",
        "| Dataset | Method | Mean error (%) | Mean log loss | Error SD (pp) | Log loss SD |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for task in tasks:
        for method in methods:
            row = next(r for r in task_means if r["task"] == task and r["method"] == method)
            lines.append(f"| {task} | {LABELS[method]} | {100 * row['mean']:.6f} | {row['mean_log_loss']:.6f} | "
                f"{100 * row['std']:.6f} | {row['std_log_loss']:.6f} |")
    lines.extend(["", "The frozen continuation controls for the additional training given to the joint continuation.",
        "Pooled counts include repeated evaluations across split seeds.", ""])
    return lines


def plot(out,rows,tasks):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods=("retrieval","rf_sequential","soft_forest_frozen","soft_forest_frozen_continued","soft_forest_joint")
    names=("Retrieval","Hard RF","Soft RF\nfrozen","Soft RF\ncontinued","Soft RF\njoint")
    colors=("#9ca3af","#334155","#67a9cf","#2878a5","#b45b32")
    fig,axes=plt.subplots(1,len(tasks),figsize=(5*len(tasks),4.4),squeeze=False)
    for ax,task in zip(axes[0],tasks):
        values=[np.array([r["test_error"] for r in rows if r["task"]==task and r["method"]==m]) for m in methods]
        ax.bar(np.arange(len(methods)),[v.mean() for v in values],color=colors,width=.66)
        for i,v in enumerate(values):
            ax.scatter(i+np.linspace(-.14,.14,len(v)),v,color="#111827",s=16,zorder=3)
        ax.set_xticks(range(len(methods)),names,fontsize=9)
        ax.set_title(task.split("__")[1].replace("diabets","Diabetes").replace("_"," ").title())
        ax.set_ylabel("Test RMSE (standardized target)")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
        for spine in ("top","right"):
            ax.spines[spine].set_visible(False)
    fig.suptitle("RF-initialized soft forests: local regression pilot",x=.01,ha="left",fontweight="bold")
    fig.text(.01,.015,"Bars: mean across seeds 40/41/42. Dots: individual seeds. Frozen and joint continuations start from the same selected soft adapter.",fontsize=9)
    fig.tight_layout(rect=(0,.07,1,.92))
    fig.savefig(out/"comparison.png",dpi=150)
    plt.close(fig)
