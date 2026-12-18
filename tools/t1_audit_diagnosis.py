"""Replay frozen AC-Audit checkpoints and record per-query diagnostic measurements.

No optimization, checkpoint selection, fitting or changes to the release manifest.
All interventions are fixed ahead of replay. Both validation and test are recorded.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit as ac, ac_audit_release as release, allcase_fix as acf
from model.t1 import audit_ablate as aa, records, sota_gap as sg
from tools import t1_sota_gap as data_api

VIEWS = ("cold", "warm", "flat_bias")
FACTORS = {"cold": .5, "warm": 2., "flat_bias": 1.}


def key(study, task, seed):
    return records.key(study, task, "frozen", f"s{seed}")


def duplicate_rows(x, y, q, target):
    """Exact collisions after preprocessing. A conflict means no training label matches the query."""
    a = np.concatenate((x, q), axis=0)
    _, inverse = np.unique(a, axis=0, return_inverse=True)
    lookup = {}
    for i, label in zip(inverse.reshape(-1)[:len(x)], np.ravel(y)):
        lookup.setdefault(int(i), set()).add(label)
    sets = [lookup.get(int(i), set()) for i in inverse.reshape(-1)[len(x):]]
    return dict(duplicate=np.array([bool(s) for s in sets]),
                conflict=np.array([bool(s) and v not in s for s, v in zip(sets, np.ravel(target))]))


def local_stats(w, dist, labels, y, cls):
    k = min(10, len(labels))
    mass, ids = w.topk(k, dim=1)
    ys = labels[ids]
    target = y.reshape(-1)
    out = dict(neff=w.square().sum(1).reciprocal(), mass10=mass.sum(1), top_mass=mass[:, 0],
               nearest_d=dist.amin(1), bias_flip=(dist.argmin(1) != w.argmax(1)),
               nearest_y=labels[dist.argmin(1)], top_y=labels[ids[:, 0]])
    if cls:
        out["absent10"] = ~(ys == target[:, None]).any(1)
    else:
        out["outside10"] = (target < ys.amin(1)) | (target > ys.amax(1))
    return out


@torch.no_grad()
def replay(model, x, y, train_y, reference):
    cls = model.spec["task"] == "classification"
    base, buf = model.base, {}
    step = acf.eval_rows(base.case_count(), base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
    for start in range(0, len(x), step):
        r = model.retrieve(x[start:start + step])
        w = r["weights"]
        out = local_stats(w, r["distances"], train_y.reshape(-1), y[start:start + step], cls)
        out["actual"] = model.aggregate(w)
        for name, factor in FACTORS.items():
            z = -r["distances"] if name == "flat_bias" else r["scores"]
            out[name] = model.aggregate(aa.normalize(z, "softmax", factor * base.tau))
        for name, value in out.items():
            buf.setdefault(name, []).append(value.numpy())
        del r, out, w, z
    arrays = {k: np.concatenate(v, axis=0) for k, v in buf.items()}
    actual = arrays.pop("actual")
    np.testing.assert_allclose(actual, reference, rtol=1e-5, atol=1e-5, equal_nan=False)
    if cls:
        np.testing.assert_array_equal(actual.argmax(1), reference.argmax(1))
    return arrays


def run_one(study, task, seed, root=None):
    entry = release._entry(task, seed, None)
    config = dict(kind="ac_frozen_diagnosis", version=1, selection=entry, factors=FACTORS, top=10)
    source = tracking.load_unit(entry["source"], config=None, root=root)
    if source is None or source.info.result_digest != entry["result_digest"]:
        raise ValueError(entry["source"])

    def compute(run):
        model, data = ac.load_with_data(task, seed, root=root)
        if model.topk_mask or model.spec["normalizer"] != "softmax":
            raise ValueError("Expects full softmax retrieval")
        train_y = data.y_train.numpy().reshape(-1)
        row = dict(task=task, seed=seed, split=data_api.split_sha(data), name=data.meta.get("name_on_source"),
                   n_train=len(train_y), dims=int(data.X_train.shape[1]), classes=data.num_classes,
                   tau=float(model.base.tau), selected=entry, train_quantiles=np.quantile(train_y, [0,.1,.5,.9,1]).tolist())
        run.log_record("row", records.jsonable(row))
        run.log_array("train_y", train_y)
        for part, x, y in (("validation", data.X_val, data.y_val), ("test", data.X_test, data.y_test)):
            ref = source.array(part + "_prediction")
            np.testing.assert_array_equal(source.array(part + "_target"), y.numpy())
            arrays = replay(model, x, y, data.y_train, ref)
            arrays.update(duplicate_rows(data.X_train.numpy(), train_y, x.numpy(), y.numpy()))
            run.log_table(part, arrays)
        run.log_final(dict(n_train=len(train_y), n_test=len(data.y_test)))

    return data_api.ensure(key(study, task, seed), config, compute, root)


def _job(args):
    return run_one(*args).info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--tasks", nargs="+", choices=data_api.stems(), default=data_api.stems())
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    records.check_study(args.study)
    torch.set_num_threads(1)
    jobs = [(args.study, t, s) for t in args.tasks for s in sg.EVAL_SEEDS]
    if args.workers == 1:
        out = list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            out = list(pool.map(_job, jobs))
    print("Recorded", len(out), "frozen checkpoints")


if __name__ == "__main__":
    main()
