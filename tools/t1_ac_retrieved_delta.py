"""Fit independent, retrieval-supervised pair encoders from three frozen fold retrievers."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.common import tracking
from model.t1 import ac_audit as ac, ac_audit_release as release, ac_retrieved_delta as rd
from model.t1 import allcase_fix as acf, records, sota_gap as sg
from tools import t1_ac_folds as folds, t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_sota_gap as gap

BASELINE = "ac_effect_20261217"
RANKS = {"add": 0, "skew": rd.SETTINGS["rank"]}
METHODS = ("base", "fixed", "add", "skew", "neural", "mixed", "conservative")
PROTOCOL = dict(version=1, settings=rd.SETTINGS, ranks=RANKS, folds=3, selection="val_brier_or_mse",
                prediction="exact_all_case", train="stratified_full_attention", conservative=.20)


@torch.no_grad()
def chunks(model, query):
    base = model.base
    n = base.case_count()
    batch = acf.eval_rows(n, base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
    for i in range(0, len(query), batch):
        sl = slice(i, i + batch)
        weights = model.retrieve(query[sl])["weights"].double()
        weights /= weights.sum(1, keepdims=True)
        yield sl, weights


@torch.no_grad()
def sample(model, query, labels, expected, gen):
    blocks = []
    for sl, weights in chunks(model, query):
        np.testing.assert_allclose(weights @ labels.double(), expected[sl], rtol=3e-5, atol=3e-5)
        blocks.append(rd.sample_graph(weights, gen))
    return torch.cat(blocks)


def crossfit(data, seed, source, labels, gen):
    fold = sg.folds(data.y_train, data.task_type, seed, 3)
    graph = torch.full((len(labels), rd.SETTINGS["strata"]), -1, dtype=torch.long)
    for j, unit in enumerate(source):
        keep, held = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
        _, query, _ = folds.prepare(data, seed, keep, held)
        model = ac.from_state(unit.load_state("model", map_location="cpu")).cpu().eval()
        part = rf.itc.numpy_state(unit.load_state("part"))
        np.testing.assert_array_equal(part["rows"], held)
        np.testing.assert_array_equal(part["subset"], keep)
        sampled = sample(model, query, labels[keep], part["p0_all"], gen)
        graph[held] = torch.as_tensor(keep)[sampled]
    return graph, torch.as_tensor(fold)


def labels(target, c):
    return (torch.nn.functional.one_hot(target.long().flatten(), c).float()
            if c > 1 else target.reshape(-1, 1).float())


@torch.no_grad()
def infer(model, data, z, y, fitted, baseline, part):
    name = "val" if part == "validation" else "test"
    query = getattr(data, "X_" + name)
    outputs = {k: baseline.array(part + "_" + k) for k in ("base", "fixed")}
    buffers = {}
    for k, state in fitted.items():
        net = rd.restore(state, z["train"].shape[1], y.shape[1])
        buffers[k] = (net(z["train"]).double(), net(z[name]).double(), [])
    for sl, weights in chunks(model, query):
        vote = weights @ y.double()
        np.testing.assert_allclose(vote, outputs["base"][sl], rtol=3e-5, atol=3e-5)
        for nodes, q, out in buffers.values():
            out.append(rd.aggregate(q[sl], nodes, weights, vote, y.shape[1] > 1).numpy())
    for k, (_, _, out) in buffers.items():
        outputs[k] = np.concatenate(out)
    outputs["neural"] = .5 * (outputs["add"] + outputs["skew"])
    return outputs


def complete(data, model, z, y, fitted, baseline):
    val = infer(model, data, z, y, fitted, baseline, "validation")
    t = labels(data.y_val, y.shape[1])
    alpha = rd.mixing(val["fixed"], val["neural"], t)
    test = infer(model, data, z, y, fitted, baseline, "test")
    for row in (val, test):
        for key, a in (("mixed", alpha), ("conservative", PROTOCOL["conservative"])):
            row[key] = (1. - a) * row["fixed"] + a * row["neural"]
    return alpha, {"validation": val, "test": test}


def sources(task, seed):
    entry = release._entry(task, seed, None)
    baseline = oo.required(rf.key(BASELINE, task, seed, "eval"))
    if baseline.config["sources"]["base"]["digest"] != entry["result_digest"]:
        raise ValueError("Wrong baseline")
    source = [oo.required(folds.key(oo.FOLD_STUDY, task, seed, j), folds.config(task, seed, j),
                          arrays=False) for j in range(3)]
    cfg = dict(protocol=PROTOCOL, baseline=rf.identity(baseline), folds=[rf.identity(u) for u in source])
    return baseline, source, cfg


def work(job):
    with threadpool_limits(limits=1):
        return evaluate(*job)


def evaluate(study, task, seed, replay):
    baseline, source, cfg = sources(task, seed)
    key = rf.key(study, task, seed, "eval")

    def calculate(run, existing=None):
        model, data = ac.load_with_data(task, seed)
        meta = records.record(baseline, "meta")
        if meta["split_sha256"] != gap.split_sha(data):
            raise ValueError("Changed input rows")
        kind = data.task_type
        names = {"validation": data.y_val, "test": data.y_test}
        z = {k: torch.from_numpy(x) for k, x in oo.standardize(data)[0].items()}
        y = labels(data.y_train, data.num_classes if kind == "classification" else 1)
        if existing is None:
            run.load_resume()
            gen = torch.Generator().manual_seed(14017 + seed)
            graph, fold = crossfit(data, seed, source, y, gen)
            pv = baseline.array("validation_base")
            iv = sample(model, data.X_val, y, pv, gen)
            fitted = {k: rd.fit(z["train"], y, graph, fold, z["val"], labels(data.y_val, y.shape[1]),
                                iv, torch.tensor(pv).float(), y.shape[1] > 1, rank, seed + j * 113)
                      for j, (k, rank) in enumerate(RANKS.items())}
            run.save_state("adapter", records.storable(fitted))
            for k, state in fitted.items():
                run.log_record(k + "_history", dict(rows=state["history"]))
        else:
            fitted = existing.load_state("adapter")
        alpha, predictions = complete(data, model, z, y, fitted, baseline)
        row = dict(task=task, seed=seed, task_type=kind, n=len(data.y_test), alpha=alpha,
                   scale=meta["scale"], split_sha256=meta["split_sha256"])
        row.update({k + "_step": s["epoch"] for k, s in fitted.items()})
        for part, pred in predictions.items():
            np.testing.assert_array_equal(names[part], baseline.array(part + "_target"))
            for k, value in pred.items():
                if not np.isfinite(value).all():
                    raise ValueError("Nonfinite prediction")
                if existing is None:
                    run.log_array(part + "_" + k, value)
                else:
                    np.testing.assert_allclose(existing.array(part + "_" + k), value, rtol=1e-5, atol=1e-6)
                if part == "test":
                    metrics = sg.score_rows(value, names[part], kind)
                    row[k] = metrics["err"] * meta["scale"]
                    row[k + "_wrong"] = metrics["wrong"]
        if existing is None:
            run.log_record("row", row)
            run.log_final({k: row[k] for k in METHODS})
        else:
            stored = records.record(existing, "row")
            for k in (*METHODS, "alpha"):
                np.testing.assert_allclose(row[k], stored[k], rtol=1e-5, atol=1e-6)
            return stored

    if replay:
        saved = oo.required(key, cfg)
        issues = tracking.verify_run(saved.info.path)
        if issues:
            raise ValueError(str(issues))
        return calculate(None, saved)
    result = records.record(gap.ensure(key, cfg, calculate), "row")
    print(task, seed, {k: round(result[k], 6) for k in METHODS}, flush=True)
    return result


def summarize(study, rows):
    from tools import t1_ac_pair_summary as pair, t1_paper_main_table as paper
    tasks, cells = {}, {}
    for task in gap.stems():
        group = [r for r in rows if r["task"] == task]
        if sorted(r["seed"] for r in group) != [50, 51, 52]:
            raise ValueError("Need all three seeds " + task)
        t = tasks[task] = dict(task=task, task_type=group[0]["task_type"], alpha=mean(r["alpha"] for r in group))
        for k in METHODS:
            cells[k, task] = {r["seed"]: dict(err=r[k], wrong=r[k + "_wrong"], raw=r[k], n=r["n"])
                              for r in group}
            t[k] = mean(r[k] for r in group)
            if t["task_type"] == "classification":
                t[k + "_accuracy_pct"] = 100 * (1. - t[k])
    summary = []
    for scope in ("all", "classification", "regression", "cls12"):
        subset = [k for k in tasks if scope == "all" or scope == tasks[k]["task_type"] or
                  (scope == "cls12" and k.startswith("classification") and "zebra" not in k)]
        tests = [(a, ref) for a in METHODS[2:] for ref in ("fixed", "base")] + [("skew", "add")]
        summary.extend(pair._compare(tasks, cells, scope, subset, a, ref) for a, ref in tests)
    adj = paper.holm({j: r["p"] for j, r in enumerate(summary) if np.isfinite(r["p"])})
    for j, r in enumerate(summary):
        r.update(p_holm=adj.get(j), holm_family_size=len(adj))
    dest = records.RESULTS / "t1" / study
    dest.mkdir(exist_ok=True, parents=True)
    for name, table in (("seeds", rows), ("tasks", list(tasks.values())), ("summary", summary)):
        gap.write_csv(dest / (name + ".csv"), table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--summary", action="store_true")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--plan", type=Path)
    g.add_argument("--tasks", nargs="+")
    p.add_argument("--seeds", type=int, nargs="+", default=[50, 51, 52])
    a = p.parse_args()
    records.check_study(a.study)
    rows = json.loads(a.plan.read_text()) if a.plan else [(t, s) for t in (a.tasks or gap.stems()) for s in a.seeds]
    jobs = [(a.study, t, s, a.summary) for t, s, *_ in rows]
    if len(set(jobs)) != len(jobs):
        p.error("Duplicate job")
    torch.set_num_threads(1)
    if a.workers == 1:
        out = list(map(work, jobs))
    else:
        with ProcessPoolExecutor(a.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            out = list(pool.map(work, jobs))
    if a.summary:
        summarize(a.study, out)


if __name__ == "__main__":
    main()
