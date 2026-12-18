"""Fit validation mixtures of case-only transfers, with matched retrieval controls."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_case_only as local, ac_case_effects as ce, audit_final_data, records
from tools import t1_ac_neighborhood as cache, t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_sota_gap as gap

STUDY = "ac_case_20261218"
OPTIONS = dict(protocol=local.SETTINGS, version=1, euclidean_scale=8., shuffle_salt=918,
               euclidean_k=[1, 5, 10, 32, 64], restricted="original_first64", full_prior=.50)


def load_neighbors(task, seed):
    return oo.required(rf.key(cache.STUDY, task, seed, "shortlist"), cache.config(task, seed))


def inputs(unit, task, seed):
    data = audit_final_data.load(task, seed)
    meta = records.record(unit, "meta")
    if meta["split_sha256"] != gap.split_sha(data) or meta["train_size"] != len(data.X_train):
        raise ValueError("Unmatched case order or split")
    cls = data.task_type == "classification"
    y = data.y_train.numpy().ravel()
    y = np.eye(data.num_classes)[y.astype(int)] if cls else y.astype(float)[:, None]
    z, _ = oo.standardize(data)
    return data, {k: a.astype(float) for k, a in z.items()}, y, cls


def branches(unit, part, z, y, cls):
    get = lambda key: unit.array(part + "_" + key)
    ids, w, eu, dist = (get(name) for name in ("ids", "weights", "eu", "distance"))
    q = z["val" if part == "validation" else "test"]
    np.testing.assert_allclose(w.sum(1), 1., rtol=1e-10)
    dw = np.exp(-OPTIONS["euclidean_scale"] * dist / np.maximum(dist[:, -1:], 1e-12))
    dw /= dw.sum(1, keepdims=True)
    flat = np.full_like(w, 1 / w.shape[1])
    out = {}
    for k, ix, weights in (("ac", ids, w), ("flat", ids, flat), ("eu", eu, flat), ("dist", eu, dw)):
        out[k] = local.candidates(z["train"], q, y, ix, weights, cls)
    conventional = {f"k{k}": y[eu[:, :k]].mean(1) for k in OPTIONS["euclidean_k"]}
    conventional["distance"] = out["dist"]["vote"]
    out["knn"] = conventional
    out["full"] = dict(base=get("base"), **out["ac"])
    return out


def fit(parts, target, cls):
    weights = {}
    for key, predictions in parts.items():
        if key == "knn":
            weights[key] = ce.solve(predictions, target, cls, shrink=local.SETTINGS["shrink"])
        else:
            weights[key] = local.fit(predictions, target, cls, "base" if key == "full" else "vote")
    return weights


def output(groups, weights):
    results = {k: ce.mixture(v, weights[k]) for k, v in groups.items()}
    results.update(groups["full"])
    for k in ("flat", "eu", "dist"):
        results[k + "_matched"] = ce.mixture(groups[k], weights["ac"])
        results[k + "_vote"] = groups[k]["vote"]
    for k, a in results.items():
        if not np.isfinite(a).all():
            raise ValueError(k)
    return results


def work(job):
    study, task, seed = job
    unit = load_neighbors(task, seed)
    cfg = dict(source=rf.identity(unit), options=OPTIONS)

    def compute(run):
        run.load_resume()
        data, z, y, cls = inputs(unit, task, seed)
        valid = branches(unit, "validation", z, y, cls)
        weights = fit(valid, data.y_val.numpy(), cls)
        run.log_record("weights", weights)
        test = branches(unit, "test", z, y, cls)
        results = output(test, weights)
        # A negative control only. The retriever and mixture are frozen.
        labels = np.random.default_rng(seed + OPTIONS["shuffle_salt"]).permutation(y)
        ids, w = unit.array("test_ids"), unit.array("test_weights")
        permuted = local.candidates(z["train"], z["test"], labels, ids, w, cls)
        results["shuffle"] = ce.mixture(permuted, weights["ac"])
        meta = records.record(unit, "meta")
        for part, rows, target in (("validation", output(valid, weights), data.y_val),
                                   ("test", results, data.y_test)):
            run.log_array(part + "_target", target.numpy())
            for k, value in rows.items():
                if cls:
                    np.testing.assert_allclose(value.sum(1), 1., rtol=1e-5)
                    if value.min() < -1e-8:
                        raise ValueError("Negative class mass")
                run.log_array(part + "_" + k, value)
        if cls:
            truth = data.y_test.numpy().ravel()
            present = (y.argmax(1)[ids] == truth[:, None]) & (w > 0)
            meta["missing_class"] = int((~present.any(1)).sum())
            if np.any(results["ac"][~present.any(1), truth[~present.any(1)]] > 1e-10):
                raise ValueError("Class absent from case base")
        meta["methods"] = list(results)
        run.log_record("meta", meta)
        run.log_final(records.numeric(meta))

    with threadpool_limits(limits=1):
        gap.ensure(rf.key(study, task, seed, "cases"), cfg, compute)


if __name__ == "__main__":
    args = cache.parser().parse_args()
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(work, cache.jobs(args)))
