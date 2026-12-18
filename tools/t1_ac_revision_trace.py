"""Retrospective Revise audit on the frozen AC-Audit fixed reuse model.

Stage 1 locks the proposals and requests. Stage 2 can read prefix outcomes
only. Stage 3 scores on disjoint, later rows. Nothing changes the release.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from model.t1 import ac_audit, ac_case_effects as ce, ac_contrast as cc
from model.t1 import ac_revise_calibration as cal, allcase_fix, audit_ablate
from model.t1 import audit_final_data, insert_clean, records, sota_gap as sg
from tools import t1_ac_revise_calibration as hist, t1_ac_revise as sim, t1_ac_pair_summary as pair
from tools import t1_sota_gap as gap, t1_paper_main_table as paper
from tools.t1_ac_oof import required
from tools.t1_ac_pair_rf import key, identity

ARMS = ("frozen", "pseudo", "verified", "risk", "random", "delta")
PAIRS = [(a, "frozen") for a in ARMS[1:]] + [("verified", "pseudo"), ("risk", "random")]
RULE = dict(version=1, reuse="fixed", budget="floor_10pct_min1", salt=20261218,
            admission="same_prefix_all", init="stored_weighted_bias_glocal",
            priority="one_minus_max_or_top10_mse", methods=list(ARMS))


def requests(p, labels, idx, w, seed):
    """Risk is computed without observing any prefix or evaluation outcome."""
    if p.shape[1] > 1:
        risk = 1.0 - p.max(1)
    else:
        risk = (w * (labels[idx, 0] - p) ** 2).sum(1)
    k = max(1, len(p) // 10)
    rnd = np.random.default_rng([seed, RULE["salt"]])
    return dict(risk=np.sort(np.argsort(-risk, kind="stable")[:k]),
                random=np.sort(rnd.choice(len(p), k, replace=False)))


def stored_proposals(p, checked, selected):
    """Unreviewed rows keep their original hard class or point prediction."""
    y = cal.target(checked, p.shape[1])
    guess = cal.target(p.argmax(1), p.shape[1]) if p.shape[1] > 1 else p.copy()
    bank = dict(pseudo=guess, verified=y)
    for name, keep in selected.items():
        bank[name] = guess.copy()
        bank[name][keep] = y[keep]
    return bank


def combine(votes, query, anchor, weights, names, frozen, cls):
    """Use the same projected function values in every intervention arm."""
    out = dict(frozen=frozen)
    for name, v in votes.items():
        out[name] = ce.mixture(ce.anchored(v, query, anchor, names, cls), weights)
    delta = out["verified"] - out["pseudo"]
    out["delta"] = cc.prob(frozen + delta) if cls else frozen + delta
    return out


@torch.no_grad()
def forecast(model, X, memory, p, checked, selected, frozen):
    """Build a temporary copy. The kernel basis and all fitted functions stay frozen."""
    m = model.retriever
    n = m.base.case_count()
    cls = p.shape[1] > 1
    bank = stored_proposals(p, checked, selected)
    # Retrieval is label independent. Fill temporary slots with proposed answers,
    # then change their vote contributions only for the designated interventions.
    guesses = bank["pseudo"].argmax(1) if cls else bank["pseudo"].ravel()
    temp = insert_clean.with_inserted(m, memory["X"], torch.as_tensor(guesses),
                                     memory["bias"], memory["glocal"])
    enlarged = audit_ablate.AuditFix(m.spec, temp.base).eval()
    train = m.base.cases[:n].numpy().astype(np.float64)
    cases = enlarged.base.cases.numpy()
    estimates = cc.values(model.fitted, train, cases, cls)
    query = cc.values(model.fitted, train, X.numpy(), cls)
    matrix = torch.from_numpy(estimates.reshape(len(cases), -1))
    labels = m.base.labels[:n].double().reshape(n, -1)
    changed = np.any(bank["verified"] != bank["pseudo"], axis=1)
    width = allcase_fix.eval_rows(len(cases), enlarged.base.feature_dim,
                                  fast_distance=m.spec.get("fast_distance", False))
    chunks = []
    for i in range(0, len(X), width):
        sl = slice(i, i + width)
        w = enlarged.retrieve(X[sl])["weights"].double()
        w /= w.sum(1, keepdim=True)
        new = w[:, n:].numpy()
        old_vote = (w[:, :n] @ labels).numpy()
        votes = {arm: old_vote + new @ y for arm, y in bank.items()}
        anchor = (w @ matrix).numpy().reshape(len(w), len(model.fitted), -1)
        z = combine(votes, query[sl], anchor, model.weights, model.fitted, frozen[sl], cls)
        pos, ids = w.topk(min(w.shape[1], 10), dim=1)
        hit = (ids >= n) & (pos > 0)
        fixed_slot = torch.as_tensor(np.r_[np.zeros(n, dtype=bool), changed])
        z.update(new_mass=new.sum(1), top10=hit.any(1).numpy().astype(int),
                 edited_mass=new[:, changed].sum(1),
                 edited_top10=(hit & fixed_slot[ids]).any(1).numpy().astype(int),
                 pre_pseudo=votes["pseudo"], pre_verified=votes["verified"])
        chunks.append(z)
    return {k: np.concatenate([z[k] for z in chunks]) for k in chunks[0]}


def score(task, seed, pred, y, p, checked, selected, scale):
    kind = sg.task_type_of(task)
    cls = kind == "classification"
    row = dict(task=task, task_type=kind, seed=seed, n=len(y), n_prefix=len(p),
               budget=len(selected["risk"]), scale=scale)
    for name, ids in dict(all=np.arange(len(p)), **selected).items():
        s = sg.score_rows(p[ids], checked[ids], kind)
        row[name + "_found"] = s["wrong"]
        row[name + "_review_error"] = s["err"] * scale
    for k in ("new_mass", "edited_mass", "top10", "edited_top10"):
        row[k + "_sum"] = float(pred[k].sum())
    for k in ARMS + ("pre_pseudo", "pre_verified"):
        s = sg.score_rows(pred[k], y, kind)
        row[k], row[k + "_wrong"] = s["err"] * scale, s["wrong"]
    def error(a):
        if cls:
            return (pred[a].argmax(1) != y.ravel()).astype(int)
        return np.abs(pred[a].ravel() - y.ravel()) * scale
    for a, b in PAIRS + [("pre_verified", "pre_pseudo")]:
        diff = error(a) - error(b)
        tag = a + "_vs_" + b
        row[tag + "_fixed"] = int((diff < -1e-9).sum())
        row[tag + "_harmed"] = int((diff > 1e-9).sum())
    return row


def exposure(task, seed, pred, y):
    """Track access, changed answers, and whether pre-adaptation gains survived Reuse."""
    cls = sg.task_type_of(task) == "classification"

    def change(a, b):
        if cls:
            return ((pred[b].argmax(1) != y.ravel()).astype(int)
                    - (pred[a].argmax(1) != y.ravel()).astype(int))
        return np.abs(pred[b].ravel() - y.ravel()) - np.abs(pred[a].ravel() - y.ravel())

    before = change("pre_verified", "pre_pseudo")
    after = change("verified", "pseudo")
    top = pred["edited_top10"].astype(bool)
    got = np.max(np.abs(pred["verified"] - pred["pseudo"]), axis=1) > 1.e-6
    rows = []
    for group, keep in (("in_top10", top), ("outside_top10", ~top)):
        row = dict(task=task, seed=seed, task_type=sg.task_type_of(task), group=group,
                   n=int(keep.sum()), changed=int((keep & got).sum()),
                   mass_sum=float(pred["edited_mass"][keep].sum()))
        row["flips"] = (int(((pred["verified"].argmax(1) != pred["pseudo"].argmax(1)) & keep).sum())
                        if cls else None)
        for arm, x in (("before", before), ("after", after)):
            row[arm + "_help"] = int(((x > 1.e-9) & keep).sum())
            row[arm + "_harm"] = int(((x < -1.e-9) & keep).sum())
        row["both_help"] = int(((before > 1.e-9) & (after > 1.e-9) & keep).sum())
        row["both_harm"] = int(((before < -1.e-9) & (after < -1.e-9) & keep).sum())
        rows.append(row)
    return rows


def execute(job):
    study, task, seed, replay = job
    units, cfg, meta, early, later = hist.sources(task, seed, None)
    memory = sim.load_feedback(units["proposal"])
    fixed = units["fixed"].array("test_fixed")
    p = fixed[early]
    data = audit_final_data.load(task, seed)
    if meta["split_sha256"] != gap.split_sha(data) or not torch.equal(memory["X"], data.X_test[early]):
        raise ValueError("Mismatched split")
    for idx, ref in zip((early, later), sim.checked_partition(data, seed)):
        np.testing.assert_array_equal(idx, ref)
    labels = data.y_train.numpy().reshape(-1, 1)
    selected = requests(p, labels, memory["indices"], memory["weights"], seed)

    def stage(role, config, compute):
        dest = key(study, task, seed, role)
        if not replay:
            gap.ensure(dest, config, compute)
        return required(dest, config)

    def propose(run):
        run.load_resume()
        run.log_array("p", p)
        for k, ids in selected.items():
            run.log_array(k, ids)
        run.log_final(dict(n=len(p), budget=len(selected["risk"])))

    order = stage("propose", dict(protocol=RULE, sources=cfg["sources"]), propose)
    np.testing.assert_array_equal(p, order.array("p"))
    for k, ids in selected.items():
        np.testing.assert_array_equal(ids, order.array(k))

    checked = units["revised"].array("verified_prefix")
    np.testing.assert_array_equal(checked.ravel(), data.y_test[early].numpy().ravel())

    def predict(run):
        run.load_resume()
        model = ac_audit.load_reuse(task, seed, method="fixed")
        if not torch.equal(model.retriever.base.cases, data.X_train):
            raise ValueError("Wrong retriever")
        pred = forecast(model, data.X_test[later], memory, p, checked, selected, fixed[later])
        for k, value in pred.items():
            if len(value) != len(later) or not np.isfinite(value).all():
                raise ValueError("Invalid forecast")
            run.log_array(k, value)
        run.log_final(dict(n=len(later)))

    result = stage("predict", identity(order), predict)
    y = data.y_test[later].numpy()
    np.testing.assert_array_equal(y.ravel(), units["fixed"].array("test_target")[later].ravel())
    keys = ARMS + ("new_mass", "top10", "edited_mass", "edited_top10", "pre_pseudo", "pre_verified")
    pred = {k: result.array(k) for k in keys}
    np.testing.assert_array_equal(fixed[later], pred["frozen"])
    if p.shape[1] > 1:
        for k in ARMS:
            if np.min(pred[k]) < -1e-8 or not np.allclose(pred[k].sum(1), 1., atol=1e-5):
                raise ValueError("Invalid probability")
    row = score(task, seed, pred, y, p, checked, selected, meta["scale"])

    def evaluate(run):
        run.load_resume()
        run.log_record("row", row)
        run.log_final({a: row[a] for a in ARMS})

    final = stage("score", identity(result), evaluate)
    if records.record(final, "row") != row:
        raise ValueError("Score mismatch")
    return row, exposure(task, seed, pred, y)


def report(study, results):
    rows = [row for row, _ in results]
    counts = [r for _, access in results for r in access]
    tasks, cells = {}, {}
    for task in gap.stems():
        g = [r for r in rows if r["task"] == task]
        if sorted(r["seed"] for r in g) != list(sg.EVAL_SEEDS):
            raise ValueError("Missing seed")
        item = dict(task=task, task_type=g[0]["task_type"])
        for a in ARMS:
            by_seed = {r["seed"]: dict(err=r[a], raw=r[a], wrong=r[a + "_wrong"], n=r["n"]) for r in g}
            cells[a, task] = by_seed
            item[a] = mean(r[a] for r in g)
            if item["task_type"] == "classification":
                item[a + "_accuracy_pct"] = 100 * (1 - item[a])
        for k in g[0]:
            if (k in ("n", "budget", "n_prefix") or k.endswith(("_fixed", "_harmed", "_sum", "_found"))):
                item[k] = sum(r[k] or 0 for r in g) if g[0][k] is not None else None
        tasks[task] = item
    out = []
    for scope in ("all", "classification", "regression"):
        names = [t for t, r in tasks.items() if scope == "all" or r["task_type"] == scope]
        out.extend(pair._compare(tasks, cells, scope, names, a, b) for a, b in PAIRS)
    adj = paper.holm({i: r["p"] for i, r in enumerate(out) if np.isfinite(r["p"])})
    for i, r in enumerate(out):
        r.update(p_holm=adj.get(i), holm_family_size=len(adj))
    dest = records.RESULTS / "t1" / study
    dest.mkdir(parents=True, exist_ok=True)
    for name, table in (("seeds", rows), ("tasks", list(tasks.values())), ("summary", out), ("access", counts)):
        gap.write_csv(dest / (name + ".csv"), table)


def job(args):
    with threadpool_limits(limits=1):
        return execute(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", choices=gap.stems())
    parser.add_argument("--seeds", type=int, choices=sg.EVAL_SEEDS, nargs="+")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    records.check_study(args.study)
    if args.summarize and (args.tasks or args.seeds):
        parser.error("Summarize all units together")
    jobs = [(args.study, t, s, args.summarize) for t in (args.tasks or gap.stems())
            for s in (args.seeds or sg.EVAL_SEEDS)]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(job, jobs))
    if args.summarize:
        report(args.study, rows)


if __name__ == "__main__":
    main()
