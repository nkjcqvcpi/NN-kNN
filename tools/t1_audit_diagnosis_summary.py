"""Summarize frozen AC-Audit diagnoses against the preceding release and three recorded baselines.

The official selection is never replaced. A pooled-validation ranking and three
prespecified inference interventions are diagnostics only. No model is trained.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit_release as release, records, sota_gap as sg
from model.t1 import audit_final_data, native_baselines
from tools import t1_audit_diagnosis as dx, t1_audit_final as runner, t1_audit_final_summary as selection
from tools import t1_sota_gap as gap, t1_sota_metrics as metrics, t1_sota_stage2 as stage

LINES = dict(cat="catboost_eval_pick1", tabm="tabm_eval_pick1", pfn="tabpfn8")
VARIANTS = ("old", "anchor", "final", "pooled", *dx.VIEWS)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def error(p, y, cls, scale):
    return sg.score_rows(p, y, "classification" if cls else "regression")["err"] * scale


def flat(a, cls):
    return np.argmax(a, axis=1) if cls else np.asarray(a, dtype=float).reshape(-1)


def external(study, t, s, part, y, split, root):
    line = metrics.full(part) if t in stage.binding_tasks() else part
    got, why = metrics.read_line(study, line, t, s, root)
    check(got is not None, f"{t}/{s}/{line} {why}")
    check(got["split"] == split and got["n"] == len(y) and np.isfinite(got["pred"]).all(),
          f"{t}/{s}/{line} split or predictions")
    np.testing.assert_array_equal(np.ravel(got["y"]), np.ravel(y), err_msg=f"{t}/{s}/{line}")
    return got["pred"]


def rank_stats(source, t, s, chosen, root):
    scores = {}
    for arm in runner.plan(t, s):
        unit = tracking.load_unit(runner.unit_key(source, t, s, arm), config=None, root=root, arrays=False)
        scores[arm] = records.record(unit, "scores")
    order = list(scores)
    def rank(half):
        return sorted(order, key=lambda a: sg.selection_key(scores[a][half], order.index(a)))
    pooled = rank("all")[0]
    out = dict(pooled_arm=pooled, n_options=len(order))
    for part in ("A", "B", "all"):
        ranked = rank(part)
        out[f"tied_{part}"] = sum(scores[a][part]["err"] == scores[chosen][part]["err"] for a in order)
        for model, arm in (("final", chosen), ("anchor", "anchor")):
            out[f"{model}_rank_{part}"] = ranked.index(arm) + 1
            out[f"{model}_loss_{part}"] = scores[arm][part]["loss"]
            out[f"{model}_error_{part}"] = scores[arm][part]["err"]
    return out


def collision_floor(x, y):
    """Empirical squared error forced by identical inputs within one test split."""
    _, groups = np.unique(x, axis=0, return_inverse=True)
    groups = groups.reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    avg = np.bincount(groups, weights=y) / np.bincount(groups)
    return np.square(y - avg[groups])


def unseen_categories(data, seed):
    """One-hot groups have one active column, except for unseen categories."""
    if not data.meta.get("nominal_coverage"):
        return np.zeros(len(data.y_test), dtype=bool)
    raw = native_baselines.raw_view(data, seed)
    ncols = len(raw.categorical)
    start = len(raw.numeric)
    check((data.X_train[:, start:].sum(1) == ncols).all(), "categorical encoding")
    return data.X_test[:, start:].sum(1).numpy() < ncols


def seed(study, source, baseline, task, s, root):
    unit = tracking.load_unit(dx.key(study, task, s), config=None, root=root)
    check(unit is not None and not tracking.verify_run(unit.path), f"{task}/{s} replay missing")
    meta = records.record(unit, "row")
    entry = release._entry(task, s, None)
    check(entry == meta["selected"] == unit.config["selection"], f"{task}/{s} wrong release")
    rows, options = selection.seed_rows(source, task, s, root, include_candidates=True)
    policy = {r["arm"]: r for r in rows}
    ref = policy["final"]
    check(ref["source"] == entry["source"] and ref["result_digest"] == entry["result_digest"]
          and ref["split_sha256"] == meta["split"], f"{task}/{s} final mismatch")
    cls = task.startswith("classification__")
    a = tracking.load_unit(entry["source"], config=None, root=root)
    scale = ref["scale"]
    ranks = rank_stats(source, task, s, entry["arm"], root)
    pooled = tracking.load_unit(runner.unit_key(source, task, s, ranks["pooled_arm"]), config=None, root=root)
    history = a.load_state("model", map_location="cpu")["info"]["history"]
    # Scalar bound only. Never export the identity of a test-selected candidate.
    row = dict(task=task, seed=s, name=meta["name"], dims=meta["dims"], classes=meta["classes"],
               min_recorded_error=min(v["test_error"] for v in options),
               arm=entry["arm"], n=ref["n"], n_train=ref["n_train"], scale=scale,
               best=ref["best_epoch"], ran=ref["epochs_run"], limit=runner.ac.schedule(ref["n_train"])[0],
               tau=meta["tau"], clip=mean(v["clip_fraction"] for v in history),
               **ranks)
    for label, key in (("anchor", "anchor"), ("old", "capped"), ("final", "final")):
        row[label] = policy[key]["test_error"]
        row["val_" + label] = policy[key]["val_error"]
    for part, prefix in (("validation", "val_"), ("test", "")):
        y = a.array(part + "_target").reshape(-1)
        arrays = unit.table(part)
        for k in dx.VIEWS:
            row[prefix + k] = error(arrays[k], y, cls, scale)
        row[prefix + "pooled"] = error(pooled.array(part + "_prediction"), y, cls, scale)
    # Loop ends with test rows. No row on the test side affects the ranking.
    yt = unit.array("train_y")
    attrs = {k: v for k, v in arrays.items() if k not in dx.VIEWS}
    pred = a.array("test_prediction")
    data = audit_final_data.load(task, s)
    check(gap.split_sha(data) == meta["split"], f"{task}/{s} feature alignment")
    attrs["unseen"] = unseen_categories(data, s)
    anc = tracking.load_unit(policy["anchor"]["source"], config=None, root=root)
    np.testing.assert_array_equal(anc.array("test_target").reshape(-1), y)
    p = dict(y=y, final=flat(pred, cls), anchor=flat(anc.array("test_prediction"), cls))
    if cls:
        attrs["margin"] = np.diff(np.sort(pred, axis=1)[:, -2:], axis=1).ravel()
        attrs["confidence"] = pred.max(1)
        attrs["prior"] = np.bincount(yt.astype(int), minlength=pred.shape[1])[y.astype(int)] / len(yt)
        attrs["minority"] = y != np.bincount(yt.astype(int)).argmax()
    else:
        lo, q10, _, q90, hi = meta["train_quantiles"]
        attrs.update(low=y <= q10, high=y >= q90, tail=(y <= q10) | (y >= q90),
                     collision=collision_floor(data.X_test.numpy(), y) * scale ** 2,
                     floor2=((np.clip(y.astype(float), lo, hi) - y) * scale) ** 2,
                     outside=(y < lo) | (y > hi))
    attrs.update(far=arrays["nearest_d"] >= np.quantile(arrays["nearest_d"], .75),
                 scale=np.full(len(y), scale), seed=np.full(len(y), s))
    for name, line in LINES.items():
        v = external(baseline, task, s, line, y, meta["split"], root)
        row[name] = error(v, y, cls, scale)
        p[name] = flat(v, cls)
    for name in dx.VIEWS:
        p[name] = flat(arrays[name], cls)
    return row, {**attrs, **p}


def ratio(x, y):
    return float(x / y) if y else None


def part_summary(z, cls, competitor):
    y, pred = z["y"], z["final"]
    eb, ea = z[competitor], z["anchor"]
    out = dict(n_rows=len(y), neff=float(np.median(z["neff"])), mass10=float(np.median(z["mass10"])),
               duplicate=int(z["duplicate"].sum()), conflict=int(z["conflict"].sum()),
               bias_flip=int(z["bias_flip"].sum()))
    subsets = dict(far=z["far"], duplicate=z["duplicate"], near=~z["far"], flip=z["bias_flip"],
                   unseen=z["unseen"])
    if cls:
        wrong, baseline, anchor = pred != y, eb != y, ea != y
        common = Counter(zip(y[wrong].tolist(), pred[wrong].tolist())).most_common(1)
        out.update(wrong=int(wrong.sum()), competitor_wrong=int(baseline.sum()),
                   fixed=int((anchor & ~wrong).sum()), broken=int((wrong & ~anchor).sum()),
                   lost=int((wrong & ~baseline).sum()), won=int((baseline & ~wrong).sum()),
                   common=int((wrong & baseline).sum()),
                   all_wrong=int(np.logical_and.reduce([wrong] + [z[k] != y for k in LINES]).sum()),
                   top_confusion=(f"{common[0][0][0]}->{common[0][0][1]} ({common[0][1]})" if common else ""),
                   error_neff=float(np.median(z["neff"][wrong])) if wrong.any() else None)
        subsets.update(minority=z["minority"], majority=~z["minority"], rare=z["prior"] < .1,
                       absent=z["absent10"], close=z["margin"] <= .1, confident=z["confidence"] >= .9,
                       top_correct=z["top_y"] == y, nearest_correct=z["nearest_y"] == y,
                       conflict=z["conflict"])
        for k, m in subsets.items():
            out.update({k + "_n": int(m.sum()), k + "_errors": int((wrong & m).sum()),
                        k + "_ref_errors": int((baseline & m).sum()), k + "_broken": int((wrong & ~anchor & m).sum())})
        for k in dx.VIEWS:
            out[k + "_fixed"] = int((wrong & (z[k] == y)).sum())
            out[k + "_broken"] = int((~wrong & (z[k] != y)).sum())
    else:
        residual = (pred - y) * z["scale"]
        e, b, anchor = (residual ** 2, ((eb - y) * z["scale"]) ** 2, ((ea - y) * z["scale"]) ** 2)
        idx = np.argsort(-e)[:math.ceil(len(e) * .01)]
        subsets.update(low=z["low"], high=z["high"], tail=z["tail"], middle=~z["tail"],
                       outside=z["outside"], outside10=z["outside10"], largest=np.isin(np.arange(len(e)), idx))
        out.update(sse=float(e.sum()), ref_sse=float(b.sum()), floor_share=ratio(z["floor2"].sum(), e.sum()),
                   collision_share=ratio(z["collision"].sum(), e.sum()),
                   lower_abs=int((e < b).sum()), median_abs=float(np.median(abs(residual))),
                   ref_median_abs=float(np.median(np.sqrt(b))), oracle_floor_rmse=float(np.sqrt(z["floor2"].mean())))
        for k, m in subsets.items():
            out.update({k + "_n": int(m.sum()), k + "_sse": float(e[m].sum()),
                        k + "_share": ratio(e[m].sum(), e.sum()), k + "_ref_sse": float(b[m].sum()),
                        k + "_anchor_sse": float(anchor[m].sum()),
                        k + "_mean_res": float(residual[m].mean()) if m.any() else None})
    return out


def combine(rows, batches):
    t = rows[0]["task"]
    cls = t.startswith("classification__")
    check([r["seed"] for r in rows] == list(sg.EVAL_SEEDS) and all(r["task"] == t for r in rows), t)
    z = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    n = sum(r["n"] for r in rows)
    check(all(len(v) == n for v in z.values()), t)
    desc = dict(task=t, name=rows[0]["name"], dims_min=min(r["dims"] for r in rows),
                dims_max=max(r["dims"] for r in rows), classes=rows[0]["classes"])
    for k in (*VARIANTS, *LINES, *["val_" + v for v in VARIANTS], "clip", "min_recorded_error"):
        desc[k] = mean(r[k] for r in rows)
    comp = min(LINES, key=lambda k: desc[k])
    desc["seeds_all_options_behind"] = sum(r["min_recorded_error"] > r[comp] + 1e-9 for r in rows)
    desc.update(competitor=comp, gap=desc["final"] - desc[comp],
                arms="/".join(r["arm"] for r in rows),
                exhausted=sum(r["ran"] == r["limit"] for r in rows),
                last=sum(r["best"] == r["limit"] for r in rows))
    for k in (*LINES, "old", "anchor", "pooled", *dx.VIEWS):
        for prefix in ([""] if k in LINES else ["", "val_"]):
            diffs = [r[prefix + "final"] - r[prefix + k] for r in rows]
            desc[prefix + k + "_better"] = sum(float(d) > 1e-9 for d in diffs)
            desc[prefix + k + "_worse"] = sum(float(d) < -1e-9 for d in diffs)
    by_label = []
    if cls:
        for label in np.unique(z["y"]):
            mask = z["y"] == label
            hit = {k: int((z[k][mask] == label).sum()) for k in ("final", "anchor", *LINES)}
            by_label.append(dict(task=t, label=int(label), support=int(mask.sum()),
                                 predicted=int((z["final"] == label).sum()), **hit))
        for k in ("final", "anchor", *LINES):
            desc["macro_recall_" + k] = mean(v[k] / v["support"] for v in by_label)
    else:
        # Report RMSE on queries without exact train collisions, averaging within seed first.
        for k in ("final", *LINES):
            def unique_rmse(b):
                mask = ~b["duplicate"]
                return float(np.sqrt(np.mean(((b["y"] - b[k]) * b["scale"])[mask] ** 2)))
            desc["no_match_" + k] = mean(map(unique_rmse, batches))
    return desc, dict(task=t, competitor=comp, **part_summary(z, cls, comp)), by_label


def _job(args):
    return seed(*args)


def summarize(study, source, baseline, workers, root=None):
    for label in (study, source, baseline):
        records.check_study(label, root)
    jobs = [(study, source, baseline, t, s, root) for t in gap.stems() for s in sg.EVAL_SEEDS]
    if workers == 1:
        groups = list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            groups = list(pool.map(_job, jobs))
    detail, tasks, labels, by_type = [], [], [], dict(classification=[], regression=[])
    for t in gap.stems():
        rows, batches = zip(*(g for g in groups if g[0]["task"] == t))
        task, regions, counts = combine(rows, batches)
        tasks.append(task)
        labels.extend(counts)
        by_type[sg.task_type_of(t)].append(regions)
        detail.extend(rows)
    dest = records.RESULTS / "t1" / study
    dest.mkdir(exist_ok=True, parents=True)
    for label, rows in dict(seeds=detail, tasks=tasks, labels=labels, **by_type).items():
        gap.write_csv(dest / f"{label}.csv", rows)
    print(f"Checked {len(detail)} seeds and {len(tasks)} tasks at {dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--source-study", default=runner.STUDY)
    parser.add_argument("--baseline-study", default="sota_gap_20261213_r760")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    summarize(args.study, args.source_study, args.baseline_study, args.workers)


if __name__ == "__main__":
    main()
