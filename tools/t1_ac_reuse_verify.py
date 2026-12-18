"""Replay both released reuse rules on new inputs using their frozen run units."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit, ac_audit_reuse, records, sota_gap as sg
from tools import t1_ac_oof as oo, t1_ac_query_control as ctl


def replay(args):
    study, task, seed = args
    with threadpool_limits(limits=1):
        base, data = ac_audit.load_with_data(task, seed)
        row = dict(task=task, seed=seed, n=len(data.X_test))
        source = oo.rf.source_unit(oo.release._entry(task, seed, None), None)
        vote = source.array("test_prediction").astype(np.float64)
        current = ac_audit.predict(base, data.X_test)
        np.testing.assert_allclose(current, vote, rtol=1e-5, atol=1e-5)
        row["vote_max_diff"] = float(np.max(np.abs(current-vote)))
        scale = oo.audit_final_data.scale(data, oo.gap.load_data(task, seed))
        methods = [("correct", study, "eval")]
        if study == oo.OOF_STUDY:
            methods.append(("cross", ctl.STUDY, "test"))
        for method, src, part in methods:
            model = (ac_audit.load_reuse(task, seed, method=method) if study == oo.CENTERED_STUDY else
                     ac_audit_reuse.load(task, seed, method=method, study=study))
            saved = oo.required(oo.rf.key(src, task, seed, part))
            pred = model.predict(data.X_test)
            expected = saved.array("test_" + method)
            row[method+"_choice"] = model.choice
            row[method+"_max_diff"] = float(np.max(np.abs(pred-expected)))
            row[method+"_rows"] = int(np.sum(np.max(np.abs(pred-expected), axis=1)>1.e-5))
            row[method+"_flips"] = (int(np.sum(pred.argmax(1) != expected.argmax(1)))
                                   if data.task_type == "classification" else None)
            # Isolate sensitivity of tree thresholds to floating point changes
            # in the full vote. Only this diagnostic imports the recorded vote.
            probe = model._adapt(model._neighbours(data.X_test), vote)
            row[method+"_fixed_vote_max_diff"] = float(np.max(np.abs(probe-expected)))
            for name, value in (("cpu", pred), ("saved", expected)):
                row[method+"_"+name] = scale*sg.score_rows(value, data.y_test.numpy(), data.task_type)["err"]
        return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, choices=[ctl.OOF_STUDY, oo.CENTERED_STUDY])
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s) for t in oo.gap.stems() for s in sg.EVAL_SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(replay, jobs))
    out = records.RESULTS / "t1" / args.study
    out.mkdir(exist_ok=True, parents=True)
    oo.gap.write_csv(out / "reuse_replay.csv", rows)
    for a in (("correct", "cross") if args.study == oo.OOF_STUDY else ("correct",)):
        print(a, len(rows), max(r[a+"_max_diff"] for r in rows))


if __name__ == "__main__":
    main()
