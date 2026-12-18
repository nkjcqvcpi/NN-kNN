"""Probe dependence on matching in the historical NN-CDH pair architecture."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_cdh_pair_probe as pair, records
from tools import (t1_ac_cdh_probe as probe, t1_ac_neighborhood as cache,
                   t1_ac_neural_cdh as src, t1_ac_pair_rf as rf, t1_sota_gap as gap)

STUDY = "ac_cdh_pair_20261218"
PROTOCOL = dict(settings=pair.SETTINGS, controls=probe.PROTOCOL, protocol="pair_oof_common_input")


def work(job):
    study, task, seed, root = job
    source = src.source(task, seed, root)
    cfg = dict(source=rf.identity(source), protocol=PROTOCOL)

    def compute(run):
        run.load_resume()
        ctx, fold = src.context(source, seed)
        parts = [ctx.pop(k) for k in ("train", "val", "test")]
        train, val, test = parts
        kind = ctx["task_type"]
        fake, no_cases = probe.origin(kind, ctx["case_z"].shape[1], ctx["case_targets"].shape[1], parts)
        uniform = pair.random_references(fold, parts, seed)
        for i, part in enumerate(uniform):
            run.log_array(f"random_indices_{i}", part["indices"])
        out = dict(base=test["p0_all"], top10=test["p0"])
        for name, data, (tr, va, te) in (("pair", ctx, parts), ("random", ctx, uniform),
                                         ("refit", fake, no_cases)):
            net, log = pair.fit(data, tr, va, train["target"], val["target"], seed)
            run.save_state(name, dict(weights=net.state_dict(), optimizer=log.pop("optimizer_state")))
            run.log_record(name+"_fit", log)
            run.log_array("validation_"+name, pair.predict(net, data, va))
            out[name] = pair.predict(net, data, te)
            if name == "pair":
                out["flat"] = pair.predict(net, ctx, dict(te, weights=np.full_like(
                    te["weights"], 1./te["weights"].shape[1])))
                out["origin"] = pair.predict(net, fake, no_cases[2])
                out["uniform_sample"] = pair.predict(net, ctx, uniform[2])
                for tag, donor, rows in probe.interventions(val, test, seed):
                    run.log_array("donor_"+tag, rows)
                    out[tag+"_pair"] = pair.predict(net, ctx, probe.replace(te, donor, rows))
            if name == "random":
                out["random_matched"] = pair.predict(net, ctx, test)
                out["random_origin"] = pair.predict(net, fake, no_cases[2])
        run.log_array("test_target", test["target"])
        for name, pred in out.items():
            if not np.isfinite(pred).all():
                raise ValueError(name)
            run.log_array("test_"+name, pred)
        row = records.record(source, "row")
        meta = dict(task=task, seed=seed, task_type=kind, split_sha256=row["split_sha256"],
                    scale=row["scale"], methods=list(out))
        run.log_record("meta", meta)
        run.log_final(records.numeric(meta))

    with threadpool_limits(limits=1):
        gap.ensure(rf.key(study, task, seed, "pair"), cfg, compute)


if __name__ == "__main__":
    parser = cache.parser()
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(work, [(*job, args.source_root) for job in cache.jobs(args)]))
