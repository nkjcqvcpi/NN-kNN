"""Record full-vote problem differences using the original frozen AC-Audit activations."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit as ac, records
from tools import (t1_ac_folds as folds, t1_ac_neighborhood as cache, t1_ac_neural_cdh as src,
                   t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_ac_retrieved_delta as rd,
                   t1_sota_gap as gap)

STUDY = "ac_displace_20261218"
SETTINGS = dict(version=1, quantile_count=11, max_knots=160, fourier=96, large_n=4096,
                large_fourier=48, seed_offset=879, frequencies=[.35, 1., 2., 4.])


def basis(x, seed):
    """Use a shared training-only change of coordinates without label supervision."""
    rng = np.random.default_rng(seed + SETTINGS["seed_offset"])
    n, d = x.shape
    m = SETTINGS["quantile_count"]
    cuts = np.quantile(x, np.arange(1, m+1)/(m+1), axis=0)
    pairs = [(j, v) for j in range(d) for v in np.unique(cuts[:, j]) if x[:, j].min() < v < x[:, j].max()]
    if len(pairs) > SETTINGS["max_knots"]:
        ix = rng.choice(len(pairs), SETTINGS["max_knots"], replace=False)
        pairs = [pairs[j] for j in sorted(ix)]
    count = SETTINGS["fourier"] if n <= SETTINGS["large_n"] else SETTINGS["large_fourier"]
    matrix = rng.normal(size=(d, count)) * np.resize(SETTINGS["frequencies"], count) / np.sqrt(d)
    return dict(columns=np.array([i for i, _ in pairs], dtype=np.int64),
                knots=np.array([v for _, v in pairs]), fourier=matrix)


def transform(x, state):
    x = np.asarray(x, dtype=np.float64)
    u = x[:, state["columns"]] - state["knots"]
    a = np.clip(x, -6., 6.) @ state["fourier"]
    return np.column_stack((x, np.maximum(0., u), np.cos(a), np.sin(a)))


@torch.no_grad()
def displacement(model, query, phi, support, y, vote):
    if model.base.case_count() != len(support):
        raise ValueError("Training rows do not match case memory")
    out = np.empty_like(phi, dtype=np.float32)
    stacked = torch.from_numpy(np.column_stack((y, support)))
    for sl, w in rd.chunks(model, query):
        projected = (w @ stacked).numpy()
        np.testing.assert_allclose(projected[:, :y.shape[1]], vote[sl], rtol=3.e-5, atol=3.e-5)
        out[sl] = phi[sl] - projected[:, y.shape[1]:]
    if not np.isfinite(out).all():
        raise ValueError("Non-finite full-vote feature offset")
    return out


def sources(task, seed, root):
    ctx = src.source(task, seed, root)
    units = [oo.required(folds.key(oo.FOLD_STUDY, task, seed, j), folds.config(task, seed, j),
                         arrays=False) for j in range(3)]
    cfg = dict(protocol=SETTINGS, context=rf.identity(ctx), folds=[rf.identity(u) for u in units])
    return ctx, units, cfg


def work(job):
    study, task, seed, root = job
    source, units, cfg = sources(task, seed, root)

    def compute(run):
        run.load_resume()
        ctx, fold = src.context(source, seed)
        model, data = ac.load_with_data(task, seed)
        row = records.record(source, "row")
        if gap.split_sha(data) != row["split_sha256"]:
            raise ValueError("Different split")
        x, y = ctx["case_z"], ctx["case_targets"]
        mapping = basis(x, seed)
        run.save_state("basis", records.storable(mapping))
        phi = transform(x, mapping)
        train = np.empty_like(phi, dtype=np.float32)
        for j, u in enumerate(units):
            keep, held = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
            part = gap.numpy_state(u.load_state("part"))
            np.testing.assert_array_equal(part["rows"], held)
            np.testing.assert_array_equal(part["subset"], keep)
            _, query, _ = folds.prepare(data, seed, keep, held)
            m = ac.from_state(u.load_state("model", map_location="cpu")).cpu().eval()
            train[held] = displacement(m, query, phi[held], phi[keep], y[keep], ctx["train"]["p0_all"][held])
        run.log_array("train", train)
        for k in ("val", "test"):
            q = transform(ctx[k]["query_z"], mapping)
            run.log_array(k, displacement(model, getattr(data, "X_"+k), q, phi, y, ctx[k]["p0_all"]))
        meta = dict(task=task, seed=seed, linear=x.shape[1], knots=len(mapping["columns"]),
                    columns=phi.shape[1], split_sha256=row["split_sha256"])
        run.log_record("meta", meta)
        run.log_final(records.numeric(meta))

    with threadpool_limits(limits=1):
        gap.ensure(rf.key(study, task, seed, "offset"), cfg, compute)


if __name__ == "__main__":
    parser = cache.parser()
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(work, [(*job, args.source_root) for job in cache.jobs(args)]))
