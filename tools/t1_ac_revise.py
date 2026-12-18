"""Retrospective simulation only. No official test table is modified.

Each task and seed produces three tracked units. The first freezes feedback
requests and predictions. The second uses only prefix solutions and commits
all future predictions. The third can then read future targets for scoring.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.common import tracking
from model.t1 import ac_audit, ac_audit_release, ac_revise as rev, audit_final_data, records, sota_gap
from tools import t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_sota_gap as gap

PROTOCOL = dict(name="retrospective_feedback_v1", salt=rev.SALT, prefix="floor_third",
                partial="floor_half_min_one", request="one_minus_max_or_top10_prediction_mse",
                prior=rev.PRIOR, k=10, initialization="vote_weighted_bias_and_glocal_logits",
                insertion="fixed_input_scaling_actual_count", pseudo="argmax_or_point",
                propagation="cosine_top10", arms=list(rev.ARMS))
PAIRS = tuple((a, "frozen") for a in rev.ARMS[1:]) + (("verified", "pseudo"), ("active", "random"))
SEEDS = (50, 51, 52)


def config(task, seed, root):
    entry = ac_audit_release._entry(task, seed, None)
    correction = oo.required(rf.key(oo.CENTERED_STUDY, task, seed, "correction"), root=root, arrays=False)
    return dict(protocol=PROTOCOL, entry=entry, correction=rf.identity(correction),
                choice=records.record(correction, "selection")["correct"])


def checked_partition(data, seed):
    idx = data.meta["split_indices"]
    combined = [i for rows in idx.values() for i in rows]
    if len(combined) != len(set(combined)) or len(idx["test"]) != len(data.X_test):
        raise ValueError("Repeated or misaligned source rows")
    return rev.partition(len(data.X_test), seed)


def load_feedback(unit):
    state = unit.load_state("feedback", map_location="cpu")
    if tracking.state_digest(state) != unit.states()["feedback"]["state_sha256"]:
        raise ValueError("Invalid feedback digest")
    return {k: v if k in ("X", "bias", "glocal") else v.numpy() for k, v in state.items()}


def scores(task, seed, pred, target, feedback, answers, meta):
    kind = task.split("__")[0]
    cls = kind == "classification"
    scale = meta["scale"]
    y = np.asarray(target).reshape(-1)
    row = dict(task=task, seed=seed, task_type=kind, n=len(y), **meta)
    errors = {}
    for a in rev.ARMS:
        z = pred[a]
        if len(z) != len(y) or not np.isfinite(z).all():
            raise ValueError("Invalid future predictions")
        score = sota_gap.score_rows(z, y, kind)
        row[a], row[a + "_wrong"] = score["err"] * scale, score["wrong"]
        errors[a] = (z.argmax(1) != y).astype(int) if cls else np.abs(z.ravel() - y) * scale
    for a, b in PAIRS:
        d = errors[a] - errors[b]
        row[a + "_vs_" + b + "_helped"] = int(np.sum(d < -1e-9))
        row[a + "_vs_" + b + "_harmed"] = int(np.sum(d > 1e-9))
    for name in ("all", "random", "active"):
        keep = feedback[name] if name != "all" else np.arange(len(answers))
        check = sota_gap.score_rows(feedback["p"][keep], answers[keep], kind)
        row["feedback_" + name] = check["err"] * scale
        row["feedback_" + name + "_wrong"] = check["wrong"]
    return row


def run_one(study, task, seed, root=None):
    cfg = config(task, seed, root)
    key = lambda stage: rf.key(study, task, seed, stage)
    data = audit_final_data.load(task, seed)
    early, later = checked_partition(data, seed)
    split = gap.split_sha(data)
    lazy = {}

    def model():
        if not lazy:
            m = ac_audit.load_reuse(task, seed, method="correct", root=root)
            if m.choice != cfg["choice"] or not torch.equal(data.X_train, m.retriever.base.cases):
                raise ValueError("Mismatched reuse model")
            lazy["reuse"] = m
        return lazy["reuse"]

    def propose(run):
        run.load_resume()
        feedback = rev.propose(model(), data.X_test[early], seed)
        run.save_state("feedback", records.storable(feedback))
        run.log_array("prefix", early)
        run.log_array("future", later)
        run.log_final(dict(requested=len(feedback["active"]), prefix=len(early), future=len(later)))

    p = gap.ensure(key("propose"), dict(cfg, split=split), propose, root)
    feedback = load_feedback(p)
    if not torch.equal(feedback["X"], data.X_test[early]):
        raise ValueError("Different prefix")
    answers = data.y_test[early]

    def revise(run):
        run.load_resume()
        pred = rev.predict(model(), feedback, answers, data.X_test[later])
        run.log_array("verified_prefix", answers.numpy())
        for name, value in pred.items():
            run.log_array(name, value)
        run.log_final(dict(n_future=len(later), n_verified=len(answers)))

    r = gap.ensure(key("revise"), rf.identity(p), revise, root)

    def evaluate(run):
        run.load_resume()
        predictions = oo.required(key("revise"), rf.identity(p), root)
        test = data.y_test[later].numpy()
        out = {a: predictions.array(a) for a in rev.ARMS}
        # Read original test arrays ONLY here to audit split identity and batching drift.
        old = oo.required(rf.key(oo.CENTERED_STUDY, task, seed, "eval"), cfg["correction"], root)
        np.testing.assert_array_equal(old.array("test_target"), data.y_test.numpy())
        oldrow = records.record(old, "row")
        if split != oldrow["split_sha256"]:
            raise ValueError("Different reference split")
        before = old.array("test_correct")
        drift = float(max(abs(before[early] - feedback["p"]).max(), abs(before[later] - out["frozen"]).max()))
        meta = dict(n_train=len(data.X_train), split_sha256=split, choice=cfg["choice"],
                    n_prefix=len(early), budget=len(feedback["random"]), scale=oldrow["scale"], replay_max=drift)
        row = scores(task, seed, out, test, feedback, answers.numpy(), meta)
        run.log_array("target", test)
        run.log_record("row", row)
        run.log_final({k: row[k] for k in rev.ARMS})

    return gap.ensure(key("score"), rf.identity(r), evaluate, root)


def _job(args):
    with threadpool_limits(limits=1):
        run_one(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s) for t in args.tasks or gap.stems() for s in args.seeds]
    if not 1 <= args.workers <= 8:
        parser.error("Use 1-8 workers")
    torch.set_num_threads(1)
    if args.workers == 1:
        list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            list(pool.map(_job, jobs))


if __name__ == "__main__":
    main()
