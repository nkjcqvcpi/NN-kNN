"""Record AC-Audit and Euclidean shortlists for matched local adaptation experiments."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit_release as release, allcase_fix as acf, audit_final_data, records, sota_gap as sg
from tools import t1_sota_gap as gap, t1_ac_pair_rf as rf, t1_ac_oof as oo

STUDY = "ac_neighbors_20261218"
K = 64
PROTOCOL = dict(version=1, k=K, euclidean="standardized_full_training_columns",
                tie="lower_training_index", activation="renormalized_top_k")


def config(task, seed):
    return dict(protocol=PROTOCOL, source=release._entry(task, seed, None))


def shortlist(distance, k):
    """Stable top k for ascending distance, resolving cutoff ties by row index."""
    d = np.asarray(distance)
    if not np.isfinite(d).all() or not 0 < k <= d.shape[1]:
        raise ValueError("Invalid distance or case count")
    if d.shape[1] <= 2*k:
        return np.argsort(d, axis=1, kind="stable")[:, :k]
    ids = np.argpartition(d, k-1, axis=1)[:, :k].copy()
    ids.sort(axis=1)
    vals = np.take_along_axis(d, ids, 1)
    edge = vals.max(1, keepdims=True)
    tied = np.count_nonzero(d <= edge, axis=1) > k
    result = np.take_along_axis(ids, np.argsort(vals, axis=1, kind="stable"), 1)
    if tied.any():
        result[tied] = np.argsort(d[tied], axis=1, kind="stable")[:, :k]
    return result


@torch.no_grad()
def extract(model, data, z, part):
    x = getattr(data, "X_" + part)
    n = len(data.X_train)
    k = min(K, n)
    step = acf.eval_rows(n, model.base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
    blocks = []
    for start in range(0, len(x), step):
        sl = slice(start, start+step)
        r = model.retrieve(x[sl])
        idx = shortlist(-r["scores"].numpy(), k)
        w = np.take_along_axis(r["weights"].numpy(), idx, 1).astype(float)
        mass = w.sum(1, keepdims=True)
        if not np.all(mass > 0):
            raise ValueError("Empty neighborhood")
        d = cdist(z[part][sl], z["train"])
        eu = shortlist(d, k)
        blocks.append(dict(ids=idx.astype(np.int32), weights=w/mass, mass=mass[:, 0],
                           eu=eu.astype(np.int32), distance=np.take_along_axis(d, eu, 1)))
    return {k: np.concatenate([b[k] for b in blocks]) for k in blocks[0]}


def record(job):
    study, task, seed = job
    cfg = config(task, seed)

    def compute(run):
        run.load_resume()
        model, data = release.load_with_data(task, seed)
        z, _ = oo.standardize(data)
        source = rf.source_unit(cfg["source"], None)
        scale = audit_final_data.scale(data, gap.load_data(task, seed))
        meta = dict(task=task, seed=seed, task_type=data.task_type, scale=scale,
                    split_sha256=gap.split_sha(data), train_size=len(data.X_train))
        for part, prefix in (("val", "validation"), ("test", "test")):
            values = extract(model, data, z, part)
            for name, arr in values.items():
                run.log_array(prefix + "_" + name, arr)
            run.log_array(prefix + "_base", source.array(prefix + "_prediction"))
            meta[prefix + "_mass"] = float(values["mass"].mean())
        run.log_record("meta", meta)
        run.log_final(records.numeric(meta))

    with threadpool_limits(limits=1):
        gap.ensure(rf.key(study, task, seed, "shortlist"), cfg, compute)


def jobs(args):
    records.check_study(args.study)
    combos = [(t, s) for t in gap.stems() for s in sg.EVAL_SEEDS]
    if args.plan:
        plan = [tuple(v) for v in json.loads(args.plan.read_text())]
        if not plan or len(set(plan)) != len(plan) or not set(plan) <= set(combos):
            raise ValueError("Wrong plan")
        combos = plan
    return [(args.study, t, s) for t, s in combos]


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--plan", type=Path)
    return ap


if __name__ == "__main__":
    args = parser().parse_args()
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(record, jobs(args)))
