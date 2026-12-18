"""Fit and replay three case-grounded families on the same AC-Audit retrieval."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import (ac_case_effects as ce, ac_change_transfer as change,
                      ac_revision_memory as memory, ac_solution_transport as transport, records)
from tools import (t1_ac_displacements as offsets, t1_ac_neighborhood as cache,
                   t1_ac_cdh_probe as probe, t1_ac_neural_cdh as src, t1_ac_oof as oo,
                   t1_ac_pair_rf as rf, t1_sota_gap as gap)

STUDY = "ac_cycle_20261218"
GROUPS = dict(episode=memory.ARMS, change=change.ARMS, neural_vote=transport.HEADS)
OPTIONS = dict(version=1, transport=transport.SETTINGS, memory=memory.SETTINGS, change=change.SETTINGS,
               shrink=.25, prior=.50, group_names={k: list(v) for k, v in GROUPS.items()},
               mismatch=probe.PROTOCOL["seed_offset"], direct="matched_centered_basis")


def load(task, seed, root):
    source = src.source(task, seed, root)
    delta = oo.required(rf.key(offsets.STUDY, task, seed, "offset"))
    if (delta.config["context"] != rf.identity(source) or delta.config["protocol"] != offsets.SETTINGS):
        raise ValueError("Incompatible stored displacements")
    return source, delta


def mix_weights(valid, target, cls):
    def solve(keys, prior=None):
        return ce.solve({k: valid[k] for k in keys}, target, cls, OPTIONS["shrink"], prior)

    def prior(groups):
        p = OPTIONS["prior"]
        return dict(base=p, **{k: (1.-p)/len(groups)/len(names) for names in groups for k in names})

    weights = {}
    for name, groups in [*((k, [v]) for k, v in GROUPS.items()), ("cycle", list(GROUPS.values()))]:
        u = prior(groups)
        weights[name] = solve(u, u)
    weights["direct"] = solve(["direct_"+name for name in change.ARMS])
    return weights


def assemble(pred, weights):
    return {k: ce.apply(w, pred) for k, w in weights.items() if k != "direct" or "direct_linear" in pred}


def train(ctx, val, delta, mapping, meta, seed):
    y = np.asarray(ctx["case_targets"], dtype=float)
    x = offsets.transform(ctx["case_z"], mapping)
    avg = np.mean(y, axis=0, keepdims=True)
    center = x.mean(0, keepdims=True)
    return dict(transport=transport.fit(ctx, val, seed), memory=memory.fit(ctx, None, seed),
                change=change.fit(delta, y, ctx["train"]["p0_all"], meta),
                direct=change.fit(x-center, y, avg, meta), center=center, mean=avg)


def components(state, ctx, part, d, mapping=None):
    cls = ctx["task_type"] == "classification"
    base = part["p0_all"]
    pred = dict(base=base, top10=part["p0"])
    pred.update(change.predict(state["change"], d, base, cls))
    pred.update(memory.predict(state["memory"], ctx, part))
    pred.update(transport.predict(state["transport"], ctx, part))
    if mapping is not None:
        x = offsets.transform(part["query_z"], mapping)
        direct = change.predict(state["direct"], x-state["center"], state["mean"], cls)
        pred.update({"direct_"+k: v for k, v in direct.items()})
    return pred


def restored(unit):
    state = unit.load_state("adapter")
    return {k: v if k == "transport" else gap.numpy_state(v) for k, v in state.items()}


def calculate(source, unit, task, seed, *, run=None, replay=None):
    ctx, _ = src.context(source, seed)
    val, test = ctx.pop("val"), ctx.pop("test")
    cls = ctx["task_type"] == "classification"
    meta = records.record(unit, "meta")
    row = records.record(source, "row")
    if meta["split_sha256"] != row["split_sha256"]:
        raise ValueError("Different split")
    mapping = gap.numpy_state(unit.load_state("basis"))
    if replay is None:
        state = train(ctx, val, unit.array("train"), mapping, meta, seed)
        run.save_state("adapter", records.storable(state))
        for name, h in state["transport"]["heads"].items():
            run.log_record(name+"_validation", dict(best_epoch=h["best_epoch"], history=h["history"]))
    else:
        state = restored(replay)
    valid = components(state, ctx, val, unit.array("val"), mapping)
    weights = mix_weights(valid, val["target"], cls) if replay is None else records.record(replay, "weights")
    valid.update(assemble(valid, weights))
    d = unit.array("test")
    pred = components(state, ctx, test, d, mapping)
    pred.update(assemble(pred, weights))
    # Negative control. Keep q and move the complete donor neighborhood.
    _, donor, ix = next(probe.interventions(val, test, seed))
    wrong = probe.replace(test, donor, ix)
    phi = offsets.transform(test["query_z"], mapping)
    mismatched = components(state, ctx, wrong, d[ix].astype(float) + (phi - phi[ix]))
    mismatched.update(assemble(mismatched, weights))
    pred.update({"wrong_"+k: v for k, v in mismatched.items()})
    if replay is None:
        run.log_array("donor", ix)
        run.log_record("weights", weights)
    for prefix, part, candidates in (("validation", val, valid), ("test", test, pred)):
        for name, a in dict(target=part["target"], **candidates).items():
            if not np.isfinite(a).all():
                raise ValueError(name)
            if name != "target":
                if a.shape != part["p0_all"].shape:
                    raise ValueError(name)
                if cls:
                    np.testing.assert_allclose(a.sum(1), 1., atol=1.e-5)
                    if np.min(a) < -1.e-6:
                        raise ValueError("Negative probability")
            tag = prefix+"_"+name
            if replay is None:
                run.log_array(tag, a)
            else:
                np.testing.assert_allclose(a, replay.array(tag), rtol=1.e-5, atol=2.e-6, err_msg=tag)
    if replay is None:
        meta.update(task_type=ctx["task_type"], scale=row["scale"], methods=list(pred))
        run.log_record("meta", meta)
        run.log_final(records.numeric(meta))


def work(job):
    study, task, seed, root, replay = job
    source, unit = load(task, seed, root)
    cfg = dict(protocol=OPTIONS, source=rf.identity(source), displacement=rf.identity(unit))
    key = rf.key(study, task, seed, "reuse")

    def compute(run):
        run.load_resume()
        calculate(source, unit, task, seed, run=run)

    with threadpool_limits(limits=1):
        if replay:
            calculate(source, unit, task, seed, replay=oo.required(key, cfg))
            print("[verified]", key.run_id, flush=True)
        else:
            gap.ensure(key, cfg, compute)


if __name__ == "__main__":
    parser = cache.parser()
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        list(pool.map(work, [(*job, args.source_root, args.replay) for job in cache.jobs(args)]))
