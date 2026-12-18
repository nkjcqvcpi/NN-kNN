"""Replay OOF NN-CDH under retrieval interventions and fit matched query-only controls."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_neural_cdh as cdh, records
from tools import (t1_ac_neighborhood as cache, t1_ac_neural_cdh as src,
                   t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_sota_gap as gap)

STUDY = "ac_cdh_probe_20261218"
SOURCE = "ac_ncdh_20261217"
PROTOCOL = dict(version=1, seed_offset=5109, anchor_count=5, anchors="validation_rows",
                mismatched="random_single_cycle", query_only="origin_uniform_or_zero",
                training=src.PROTOCOL)


def replace(part, donor, rows):
    """Hold the actual query fixed. Replace every retrieval output together."""
    return dict(query_z=part["query_z"],
                **{k: donor[k][rows] for k in ("indices", "weights", "mass", "p0", "p0_all")})


def interventions(val, test, seed):
    rng = np.random.default_rng(seed + PROTOCOL["seed_offset"])
    n = len(test["query_z"])
    if n < 2:
        raise ValueError("A mismatch requires at least two test queries")
    p = rng.permutation(n)
    rows = np.empty_like(p)
    rows[p] = np.roll(p, 1)
    yield "wrong", test, rows
    for j, i in enumerate(rng.permutation(len(val["query_z"]))[:PROTOCOL["anchor_count"]]):
        yield f"common{j}", val, np.full(n, i)


def origin(kind, width, classes, parts):
    """No retrieval. A single constant input makes the offset equal to the query."""
    prior = np.full((1, classes), 1./classes if kind == "classification" else 0.)
    fake = dict(case_z=np.zeros((1, width)), case_targets=prior, task_type=kind)
    out = []
    for part in parts:
        q = part["query_z"]
        n = len(q)
        vote = prior.repeat(n, axis=0)
        out.append(dict(query_z=q, indices=np.zeros((n, 1), dtype=int),
                        weights=np.ones((n, 1)), mass=np.ones(n), p0=vote, p0_all=vote))
    return fake, out


def work(job):
    study, task, seed, root = job
    source = src.source(task, seed, root)
    result = oo.required(rf.key(SOURCE, task, seed, "eval"),
                         dict(source=rf.identity(source), protocol=src.PROTOCOL), root)
    cfg = dict(source=rf.identity(result), protocol=PROTOCOL)

    def compute(run):
        run.load_resume()
        ctx, _ = src.context(source, seed)
        train, val, test = (ctx.pop(k) for k in ("train", "val", "test"))
        fitted = result.load_state("model")
        choice = records.record(result, "selection")["winner"]
        restored = cdh.predict(fitted, ctx, test)
        restored["neural"] = cdh.blend(restored, choice)
        np.testing.assert_array_equal(test["target"], result.array("test_target"))
        for k, a in restored.items():
            np.testing.assert_allclose(a, result.array("test_"+k), rtol=2.e-6, atol=1.e-6)
        out = dict(**restored, top10=test["p0"])

        def add(prefix, preds):
            if prefix != "refit":
                preds["neural"] = cdh.blend(preds, choice)
            out.update({prefix + "_" + k: v for k, v in preds.items()})

        for name, donor, rows in interventions(val, test, seed):
            run.log_array("donor_"+name, rows)
            moved = replace(test, donor, rows)
            add(name, cdh.predict(fitted, ctx, moved))
            out[name+"_top10"] = moved["p0"]
        kind = ctx["task_type"]
        fake, (tr, va, te) = origin(kind, ctx["case_z"].shape[1], ctx["case_targets"].shape[1],
                                    (train, val, test))
        add("origin", cdh.predict(fitted, fake, te))
        model = cdh.fit_features(kind == "classification", cdh.features(fake, tr),
                                 cdh.features(fake, va), train["target"], val["target"], seed)
        run.save_state("query_only", records.storable(model))
        for name, state in model.items():
            for j, m in enumerate(state["members"]):
                run.log_record(f"{name}_{j}", dict(best_epoch=m["best_epoch"], val_loss=m["history"]))
        add("refit", cdh.predict(model, fake, te))
        run.log_array("test_target", test["target"])
        for name, pred in out.items():
            run.log_array("test_"+name, pred)
        row = records.record(result, "row")
        meta = {k: row[k] for k in ("task", "seed", "task_type", "split_sha256", "scale", "arm", "alpha")}
        meta["methods"] = list(out)
        run.log_record("meta", meta)
        run.log_final(records.numeric(meta))

    with threadpool_limits(limits=1):
        gap.ensure(rf.key(study, task, seed, "probe"), cfg, compute)


if __name__ == "__main__":
    parser = cache.parser()
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(work, [(*job, args.source_root) for job in cache.jobs(args)]))
