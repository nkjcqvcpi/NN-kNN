"""Second retrospective feedback simulation, fit using the saved prefix only."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.common import tracking
from model.t1 import records, ac_revise as rev, ac_revise_calibration as cal, sota_gap
from tools import t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_ac_revise as sim, t1_sota_gap as gap

FIRST = "ac_rev_20261217"
EFFECT = "ac_effect_20261217"
PROTOCOL = dict(name="retrospective_forward_v1", backbones=list(cal.SOURCES), arms=list(cal.STRATEGIES),
                kernels=list(cal.KERNELS), steps=list(cal.STEPS), hit=cal.HIT, prior=rev.PRIOR,
                k=cal.K, ridge=cal.LAMBDA, forward_blocks=cal.BLOCKS, loss="Brier_or_MSE",
                safe="gain_exceeds_block_se", local="select_on_high_overlap_only",
                features="ac_oad_common_z_and_top10")
REGIONS = ("all", "hit", "rest")
ARMS = tuple(a+"_"+b for a in cal.SOURCES for b in cal.STRATEGIES)


def sources(task, seed, root):
    cfg = sim.config(task, seed, root)
    ctx = oo.required(rf.key(oo.OOF_STUDY, task, seed, "ctx"), root=root, arrays=False)
    meta = records.record(ctx, "row")
    p = oo.required(rf.key(FIRST, task, seed, "propose"), dict(cfg, split=meta["split_sha256"]), root)
    r = oo.required(rf.key(FIRST, task, seed, "revise"), rf.identity(p), root)
    fixed = oo.required(rf.key(EFFECT, task, seed, "eval"), root=root)
    ref = records.record(fixed, "meta")
    s = fixed.config["sources"]
    if (s["base"]["unit"] != cfg["entry"]["source"] or s["base"]["digest"] != cfg["entry"]["result_digest"]
            or s["corr"] != cfg["correction"] or meta["split_sha256"] != ref["split_sha256"]
            or ref["scale"] != meta["scale"]):
        raise ValueError("Different frozen reuse sources")
    early, later = p.array("prefix"), p.array("future")
    all_fixed = fixed.array("test_fixed")
    left, right = rev.partition(len(all_fixed), seed)
    np.testing.assert_array_equal(early, left)
    np.testing.assert_array_equal(later, right)
    units = dict(context=ctx, fixed=fixed, proposal=p, revised=r)
    config = dict(protocol=PROTOCOL, sources={k: rf.identity(v) for k, v in units.items()})
    return units, config, meta, early, later


def base_by_stage(units, feedback, early, later):
    fixed = units["fixed"].array("test_fixed").astype(np.float64)
    prefix = dict(correct=feedback["p"], fixed=fixed[early])
    future = dict(correct=units["revised"].array("frozen"), fixed=fixed[later])
    for group in (prefix, future):
        if group["correct"].shape != group["fixed"].shape or not np.isfinite(group["fixed"]).all():
            raise ValueError("Different shapes or invalid fixed predictions")
    return prefix, future


def metrics(pred, target, kind, scale, hit):
    y = np.asarray(target).reshape(-1)
    cls = kind == "classification"
    result = {}
    for region, keep in (("all", np.ones(len(y), bool)), ("hit", hit), ("rest", ~hit)):
        row = dict(n=int(keep.sum()))
        if keep.any():
            for arm in ARMS:
                a, b = pred[arm][keep], pred[arm.split("_")[0] + "_frozen"][keep]
                if not np.isfinite(a).all() or (cls and (np.min(a) < -1e-8 or not np.allclose(a.sum(1), 1., atol=1e-5))):
                    raise ValueError("Invalid prediction")
                sc = sota_gap.score_rows(a, y[keep], kind)
                if cls:
                    err = lambda z: (z.argmax(1) != y[keep]).astype(int)
                    changed = int((a.argmax(1) != b.argmax(1)).sum())
                else:
                    err = lambda z: np.abs(z[:, 0] - y[keep]) * scale
                    changed = int((np.abs(a-b) * scale > 1e-9).sum())
                d = err(a) - err(b)
                if region == "rest" and arm.endswith("_local") and not np.array_equal(a, b):
                    raise ValueError("Local update outside support")
                row[arm] = dict(err=sc["err"] * scale, wrong=sc["wrong"], changed=changed,
                                helped=int((d < -1e-9).sum()), harmed=int((d > 1e-9).sum()))
        result[region] = row
    return result


def seed_run(study, task, seed, root=None):
    src, cfg, meta, early, later = sources(task, seed, root)
    key = lambda role: rf.key(study, task, seed, role)
    n = meta["n_train"]
    feedback = sim.load_feedback(src["proposal"])
    prefix, future = base_by_stage(src, feedback, early, later)
    previous = src["revised"].array("verified_prefix")
    cache = {}

    def inputs():
        if not cache:
            u = src["context"]
            state = u.load_state("context", map_location="cpu")
            if tracking.state_digest(state) != u.states()["context"]["state_sha256"]:
                raise ValueError("Invalid context digest")
            part = state["test"]
            cache.update({k: part[k].numpy() for k in ("indices", "weights", "query_z")})
        return cache

    def fit(run):
        run.load_resume()
        selection, residual = cal.fit(cal.take(inputs(), early), prefix, previous, n)
        run.save_state("residual", records.storable(dict(values=residual)))
        run.log_record("selection", selection)
        run.log_final({k+"_"+a: q["alpha"] for k, v in selection.items() for a, q in v.items()})

    fit_unit = gap.ensure(key("fit"), cfg, fit, root)

    def update(run):
        run.load_resume()
        selection = records.record(fit_unit, "selection")
        residual = fit_unit.load_state("residual", map_location="cpu")["values"].numpy()
        out, hit = cal.predict(cal.take(inputs(), early), cal.take(inputs(), later), residual,
                               n, future, selection)
        for k, v in out.items():
            run.log_array(k, v)
        run.log_array("hit", hit.astype(np.int64))
        run.log_final(dict(n_hit=int(hit.sum()), n_future=len(hit)))
    forecast = gap.ensure(key("forecast"), rf.identity(fit_unit), update, root)
    score = oo.required(rf.key(FIRST, task, seed, "score"), rf.identity(src["revised"]), root)
    config = dict(forecast=rf.identity(forecast), targets=rf.identity(score))

    def evaluate(run):
        run.load_resume()
        u = oo.required(key("forecast"), rf.identity(fit_unit), root)
        target = score.array("target")
        np.testing.assert_array_equal(target, src["fixed"].array("test_target")[later])
        np.testing.assert_array_equal(previous, src["fixed"].array("test_target")[early])
        pred = {k: u.array(k) for k in ARMS}
        result = metrics(pred, target, task.split("__")[0], meta["scale"], u.array("hit").astype(bool))
        run.log_record("scores", result)
        run.log_final({k: result["all"][k]["err"] for k in ARMS})

    return gap.ensure(key("score"), config, evaluate, root)


def _job(args):
    with threadpool_limits(limits=1):
        seed_run(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=sim.SEEDS)
    args = parser.parse_args()
    records.check_study(args.study)
    if not 1 <= args.workers <= 8:
        parser.error("Expected 1-8 workers")
    jobs = [(args.study, t, s) for t in args.tasks or gap.stems() for s in args.seeds]
    torch.set_num_threads(1)
    if args.workers == 1:
        list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            list(pool.map(_job, jobs))


if __name__ == "__main__":
    main()
