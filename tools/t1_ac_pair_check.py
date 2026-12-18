"""Audit saved AC-Audit forests, including bootstrap samples, without refitting them.

The original ar3 builder and predictor are independent checks on the adapter.
A separate reconstruction uses only row IDs, raw weights and training labels.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from model.common import tracking
from model.t1 import records
from tools import t1_ac_pair_rf as rf, t1_pair_random_forest as ar3
from tools import t1_sota_gap as gap

SOURCE = "ac_pair_20261217"


def design(ctx):
    """Derive the bidirectional data matrix without the training pair helpers."""
    cls = ctx["task_type"] == "classification"
    part = ctx["train"]
    y, z = part["target"], ctx["case_z"]
    if cls:
        if y.ndim != 1:
            raise ValueError("Expected a class index per training row")
        np.testing.assert_array_equal(y, ctx["case_targets"].argmax(1))
    else:
        y = y.reshape(-1)
        np.testing.assert_array_equal(y, ctx["case_targets"].reshape(-1))
    np.testing.assert_allclose(part["query_z"], z, rtol=1e-5, atol=1e-5)
    raw = part["w_raw"]
    w = raw / raw.sum(axis=1, keepdims=True)
    q, col = np.nonzero(raw > 0)
    i = part["indices"][q, col]
    if np.any(i == q):
        raise AssertionError("Positive self weight")
    np.testing.assert_allclose(np.bincount(q, weights=w[q, col], minlength=len(y)), 1.)
    a, b = part["query_z"][q], z[i]
    u, v = np.vstack([a, b]), np.vstack([b, a])
    delta = y[q] == y[i] if cls else y[q] - y[i]
    wt = w[q, col]
    wt = (wt / wt.mean()).astype(np.float32)
    # The older local entry has the same unidirectional design.
    old = ar3.training_pairs({k: v for k, v in ctx.items() if k != "test"},
                             "local_pair_random_forest", 0)
    for name, value in (("query_index", q), ("case_index", i), ("a", a), ("b", b), ("weight", wt)):
        np.testing.assert_array_equal(old[name], value)
    np.testing.assert_array_equal(old["target"].ravel(), delta)
    return (np.column_stack([u, v, u-v]), np.r_[delta, delta if cls else -delta],
            np.tile(wt * .5, 2))


def check_trees(models, x, target, weight, cls, seed):
    """Recover each bootstrap from its RNG and check every leaf count and prediction."""
    seeds = np.random.RandomState(seed).randint(np.iinfo(np.int32).max, size=64)
    for index, model in enumerate(models):
        if not (type(model).__name__ == ("RandomForestClassifier" if cls else "RandomForestRegressor")
                and model.bootstrap and model.max_samples is None and model.n_features_in_ == x.shape[1]
                and model.max_depth == 12 and model.min_samples_leaf == (5, 20)[index]
                and model.max_features == .7 and len(model.estimators_) == 64):
            raise AssertionError("Unexpected RF parameters")
        np.testing.assert_array_equal([tr.random_state for tr in model.estimators_], seeds)
        np.testing.assert_array_equal(model._sample_weight, weight)
    # The pinned sklearn 1.9.1 samples with probabilities proportional to
    # the supplied weights, and fits with the bootstrap multiplicities.
    p = weight.astype(models[0]._sample_weight.dtype)
    p /= p.sum()
    total, max_delta = 0, 0.
    for j, random_state in enumerate(seeds):
        sampled = np.random.RandomState(random_state).choice(len(x), size=len(x), replace=True, p=p)
        count = np.bincount(sampled, minlength=len(x))
        for model in models:
            tr = model.estimators_[j]
            tree = tr.tree_
            route = tr.apply(x)
            leaves = np.flatnonzero(tree.children_left == -1)
            n = np.bincount(route, weights=count, minlength=tree.node_count)[leaves]
            distinct = np.bincount(route[count > 0], minlength=tree.node_count)[leaves]
            np.testing.assert_array_equal(n, tree.weighted_n_node_samples[leaves])
            np.testing.assert_array_equal(distinct, tree.n_node_samples[leaves])
            masses = np.bincount(route, weights=count * target, minlength=tree.node_count)[leaves]
            if cls:
                expected = np.column_stack([masses if c == 1 else n - masses for c in model.classes_]) / n[:, None]
            else:
                expected = (masses / n)[:, None]
            actual = tree.value[leaves, 0]
            np.testing.assert_allclose(expected, actual, rtol=1e-11, atol=1e-11)
            max_delta = max(max_delta, float(np.max(np.abs(expected - actual))))
            total += len(leaves)
    return dict(n_trees=len(seeds)*len(models), n_leaves=total, max_leaf_delta=max_delta)


def verify_modes(ctx, model, part, ren, res):
    """Check both aggregations against ar3, including the full-vote residual."""
    old = ar3.predict(model, ctx, part)
    np.testing.assert_allclose(old, ren, atol=1e-12, rtol=1e-12)
    cls = ctx["task_type"] == "classification"
    m = part["mass"] if cls else part["w_raw"].sum(1)
    pred = part["p0_all"] + m[:, None] * (old - part["p0"])
    if cls:
        pred = pred.clip(0.)
        pred /= pred.sum(1, keepdims=True)
    np.testing.assert_allclose(pred, res, atol=1e-11, rtol=1e-11)
    return float(np.max(np.abs(pred - res)))


def diagnostic(ctx, selection, pred, scale):
    """Fixed-choice comparisons. Never use these diagnostics to select a mode."""
    cls = ctx["task_type"] == "classification"
    mode = selection["winner"]["mode"]
    row = dict(mode=mode, guard=selection["use_rf"], cls=cls,
               val_base=selection["bare"]["error"] * scale,
               val_pair=selection["winner"]["val_error"] * scale)
    test = ctx["test"]
    y, base = test["target"], test["p0_all"]
    for arm, data in (("base", base), ("same", base if mode == "res" else test["p0"]), ("pair", pred)):
        score = rf.sg.score_rows(data, y, ctx["task_type"])
        row[arm] = score["err"] * scale
        row[arm + "_wrong"] = score["wrong"]
    row.update(n=len(y), mass=float(test["mass"].mean()))
    if cls:
        if y.ndim != 1 or ctx["val"]["target"].ndim != 1:
            raise ValueError("Unexpected shape for classification targets")
        # For residual aggregation, even reallocating every top-10 vote
        # to the true class cannot overcome this non-top-10 margin.
        tail = base - test["mass"][:, None]*test["p0"]
        ceiling = tail[np.arange(len(y)), y] + test["mass"]
        impossible = tail.max(1) > ceiling + 1e-6
        wrong = base.argmax(1) != y
        row.update(res_unfixable=int((wrong & impossible).sum()))
        if mode == "res" and ((pred.argmax(1) == y) & impossible).any():
            raise AssertionError("Residual bound failed")
        v = ctx["val"]["p0_all"]
        norm = v / v.sum(1, keepdims=True)
        bare = rf.metrics(norm, ctx["val"]["target"], "classification")
        row["normalised_guard_flip"] = rf.choose(selection["options"], bare)[1] != selection["use_rf"]
    return row


def check(study, task, seed, source=SOURCE, root=None):
    entry = rf.release._entry(task, seed, None)
    context = rf.load_context(source, entry, root)
    forests = {c: tracking.load_unit(rf.key(source, task, seed, c), config=rf.candidate_config(context, c),
                                     root=root) for c in ("l0", "l1")}
    unit = tracking.load_unit(rf.key(source, task, seed, "eval"), config=rf.eval_config(context, forests), root=root)
    config = dict(source=rf.identity(unit), protocol="ac_pair_leaf_check_v1")

    def compute(run):
        run.load_resume()
        ctx = rf.itc.numpy_state(context.load_state("context"))
        models = {c: records.unpack(u.load_state("model")) for c, u in forests.items()}
        x, y, w = design(ctx)
        row = check_trees(list(models.values()), x, y, w, ctx["task_type"] == "classification", seed)
        selection = records.record(unit, "selection")
        chosen = selection["winner"]
        delta = max(verify_modes(ctx, models[c], ctx["val"], u.array("validation_ren"), u.array("validation_res"))
                    for c, u in forests.items())
        model = models[chosen["candidate"]]
        stored = unit.array("test_prediction")
        if chosen["mode"] == "ren":
            np.testing.assert_allclose(ar3.predict(model, ctx, ctx["test"]), stored, atol=1e-12, rtol=1e-12)
        else:
            ren = rf.adapter.predict_modes(model, ctx, ctx["test"])["ren"]
            delta = max(delta, verify_modes(ctx, model, ctx["test"], ren, stored))
        row.update(task=task, seed=seed, max_res_delta=delta, n_directed=len(y)//2,
                   **diagnostic(ctx, selection, stored, records.record(context, "row")["scale"]))
        run.log_record("row", row)
        run.log_final(records.numeric(row))
    return gap.ensure(rf.key(study, task, seed, "audit"), config, compute, root).info.run_id


def support(ctx, pairs, forests):
    """Count non-splitting trees and quantify available negative pairs before bootstrapping."""
    chosen = pairs["weight"].astype(np.float64)
    target = pairs["target"].reshape(-1)
    stats = dict(n_pairs=len(target), stumps=sum(tr.tree_.node_count == 1
                                               for forest in forests for tr in forest.estimators_))
    if ctx["task_type"] == "classification":
        neg = target == 0
        train_rate = float(chosen[neg].sum()/chosen.sum())
        # The two leaf candidates share the bootstrap for a given tree index.
        # The expected value here is for one tree.
        val = ctx["val"]
        y = ctx["train"]["target"][val["indices"]]
        miss = (val["target"][:, None] != y)
        stats.update(negative_pairs=int(neg.sum()), weighted_negative_share=train_rate,
                     expected_neg_draws=2*len(target)*train_rate,
                     val_negative_share=float((val["weights"]*miss).sum(1).mean()))
    return stats


def read_result(job):
    study, mixed, task, seed = job
    key = rf.key(study, task, seed, "audit")
    orig = tracking.load_unit(rf.key(SOURCE, task, seed, "eval"), config=None)
    unit = tracking.load_unit(key, config=dict(source=rf.identity(orig), protocol="ac_pair_leaf_check_v1"))
    if unit is None:
        raise FileNotFoundError(key.run_id)
    row = records.record(unit, "row")
    context = rf.load_context(SOURCE, rf.release._entry(task, seed, None))
    ctx = rf.itc.numpy_state(context.load_state("context"))

    def stats(study_id, family, cids):
        candidates = [tracking.load_unit(rf.key(study_id, task, seed, cid),
                                         config=rf.candidate_config(context, cid), arrays=False) for cid in cids]
        pairs = ar3.training_pairs({k: v for k, v in ctx.items() if k != "test"}, family, seed)
        return support(ctx, pairs, [records.unpack(u.load_state("model")) for u in candidates])

    row.update(stats(SOURCE, "local_pair_random_forest", ("l0", "l1")))
    if mixed:
        row.update({"mixed_"+k: v for k, v in stats(mixed, "pair_random_forest", ("m0", "m1")).items()})
        m = rf.read_seed(mixed, task, seed, mixed_from=SOURCE)
        np.testing.assert_allclose(row["base"], m["base"]["test_error"], atol=1e-12, rtol=1e-12)
        if m["n"] != row["n"] or row["base_wrong"] != m["base"]["wrong"]:
            raise ValueError(f"Base mismatch {task}/{seed}")
        row.update(mixed=m["pair"]["test_error"], mixed_wrong=m["pair"]["wrong"],
                   mixed_guard=m["guard"]["test_error"], mixed_guard_wrong=m["guard"]["wrong"],
                   mixed_mode=m["mode"], mixed_leaf=m["leaf"], mixed_enabled=m["use_rf"])
    return row


def summarize(study, mixed, workers):
    from tools import t1_paper_main_table as paper
    from tools.t1_ac_pair_summary import prediction_metrics
    seeds, tasks = (50, 51, 52), gap.stems()
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(read_result, [(study, mixed, t, s) for t in tasks for s in seeds]))
    out = records.RESULTS / "t1" / study
    out.mkdir(parents=True, exist_ok=True)
    methods = ["base", "same", "pair"]
    pairs = [("pair", "base"), ("pair", "same"), ("same", "base")]
    if mixed:
        methods.extend(["mixed", "mixed_guard"])
        pairs.extend([("mixed", "base"), ("mixed", "pair"), ("mixed_guard", "base")])
    info = {t: dict(task_type=t.split("__")[0]) for t in tasks}
    cells = {(a, t): {r["seed"]: dict(err=r[a], raw=r[a], wrong=r[a+"_wrong"], n=r["n"])
                      for r in rows if r["task"] == t} for a in methods for t in tasks}
    scopes = dict(all=tasks, classification=[t for t in tasks if t.startswith("classification")],
                  regression=[t for t in tasks if t.startswith("regression")],
                  no_zebra=[t for t in tasks if t not in ("classification__zebra", "classification__zebra_special")])
    comparisons = []
    for scope, group in scopes.items():
        for a, b in pairs:
            c = paper.compare(cells, info, a, b, group, seeds)
            matched = [r["task"] for r in c["per_task"]]
            record = dict(scope=scope, arm=a, reference=b, n_requested=len(group),
                          **prediction_metrics(info, cells, matched, a, b, seeds), wtl=c["wtl"], p=c["p"])
            # Preserve the existing paired forest audit's column names.
            for metric in ("accuracy_pct", "rmse"):
                record["arm_" + metric] = record.pop(metric)
                record["ref_" + metric] = record.pop("reference_" + metric)
            comparisons.append(record)
    totals = dict(splits=len(rows), trees=sum(r["n_trees"] for r in rows), leaves=sum(r["n_leaves"] for r in rows),
                  max_leaf_delta=max(r["max_leaf_delta"] for r in rows), max_res_delta=max(r["max_res_delta"] for r in rows),
                  guard_flips=sum(r.get("normalised_guard_flip", False) for r in rows))
    print(totals)
    gap.write_csv(out / "checks.csv", [totals])
    gap.write_csv(out / "audit.csv", rows)
    gap.write_csv(out / "comparisons.csv", comparisons)
    return rows, comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[50, 51, 52])
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--mixed-study", help="Include the ar3 mixed-pair control during summary")
    args = parser.parse_args()
    records.check_study(args.study)
    if args.summarize:
        if args.mixed_study:
            records.check_study(args.mixed_study)
        summarize(args.study, args.mixed_study, args.workers)
        return
    if args.mixed_study:
        parser.error("--mixed-study is only for the summary")
    tasks = args.tasks or gap.stems()
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        jobs = [pool.submit(check, args.study, t, s) for t in tasks for s in args.seeds]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
