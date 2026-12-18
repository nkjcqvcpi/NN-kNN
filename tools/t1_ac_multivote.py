"""Average stored full-case AC-Audit votes using split-specific validation evidence.

python -m tools.t1_ac_multivote --study ac_mv_20261217 --workers 4
python -m tools.t1_ac_multivote --study ac_mv_20261217 --workers 4 --summary

The only base learners are those from the uncapped AC-Audit selection pool.
Each weight applies to every query in a split. Predictions remain in the native
training scale. The reporting conversion is applied to regression errors only.
"""
from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

os.environ.setdefault("NNKNN_DEVICE", "cpu")
import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit_release as release, records, sota_gap as sg
from tools import t1_ac_pair_rf as pair, t1_audit_final as runner
from tools.t1_ac_pair_summary import prediction_metrics
from tools import t1_paper_main_table as paper, t1_sota_gap as gap, t1_sota_stage2 as stage

METHODS = ("base", "mean", "top3", "multi", "guard")
SHRINK = .25
PROTOCOL = dict(version=1, pool=runner.STUDY, methods=list(METHODS), primary="multi",
                base="published_selAB", top3="selAB_mean", vote="mean_AB_softmax_paired_loss_rms_se",
                loss="brier_or_mse", shrink_uniform=SHRINK, guard="base_multi_val_error_loss_base_first")
CONTEXT = "ac_pair_20261217"  # split metadata and reference y scale only


def _require(condition, where):
    if not condition:
        raise ValueError(f"Inconsistent AC-Audit votes at {where}")


def reliability(loss):
    """Common temperature from the paired SEs against the mean per-row loss.

    Rows are validation examples, columns are candidates. Centering removes
    example difficulty. The temperature floor is relative to the loss scale.
    """
    loss = np.asarray(loss, dtype=np.float64)
    if loss.ndim != 2 or min(loss.shape) < 2 or not np.isfinite(loss).all():
        raise ValueError("Expected a finite validation loss matrix")
    d = loss - loss.mean(axis=1, keepdims=True)
    se = d.std(axis=0, ddof=1) / math.sqrt(len(d))
    temp = max(float(np.sqrt(np.mean(se**2))), 1e-12 * float(np.max(np.abs(loss))), 1e-30)
    avg = d.mean(axis=0)
    w = np.exp((avg.min()-avg)/temp)
    return w/w.sum(), dict(temperature=temp, mean_loss=loss.mean(axis=0).tolist(), paired_se=se.tolist())


def vote(predictions, weights):
    """Preserve the stored scores exactly when a single model is selected."""
    w = np.asarray(weights, dtype=np.float64)
    _require(w.shape == (len(predictions),) and (w >= 0).all() and
             math.isclose(w.sum(), 1., abs_tol=1e-12), "weights")
    return np.einsum("m,mnc->nc", w, predictions)


def decision(validation, y, kind, seed, arms, published):
    """All tuning depends only on validation predictions, targets and split seed."""
    p = np.asarray(validation, dtype=np.float64)
    m = len(arms)
    y = np.asarray(y).reshape(-1)
    _require(p.ndim == 3 and p.shape[:2] == (m, len(y)) and np.isfinite(p).all()
             and len(set(arms)) == m and m >= 3, "validation")
    target = np.eye(p.shape[2])[y.astype(int)] if kind == "classification" else y[:, None]
    loss = np.square(p - target[None]).sum(axis=2).T
    split = dict(zip(("A", "B"), sg.val_halves(y, kind, seed)))
    scores = {a: {h: sg.score_rows(p[i], y, kind, rows) for h, rows in split.items()}
              for i, a in enumerate(arms)}
    order = stage.eval_ranking(scores, arms)
    _require(len(order) == m and arms[order[0]] == published, "released selection")
    base = np.zeros(m)
    base[order[0]] = 1.
    top = np.zeros(m)
    top[order[:3]] = 1./3
    uniform = np.full(m, 1./m)
    halves = {}
    for h, rows in split.items():
        w, details = reliability(loss[rows])
        halves[h] = dict(details, weights=w.tolist(), n=len(rows))
    raw = np.mean([r["weights"] for r in halves.values()], axis=0)
    multi = SHRINK*uniform + (1.-SHRINK)*raw
    weights = dict(base=base, mean=uniform, top3=top, multi=multi)
    val = {a: sg.score_rows(vote(p, w), y, kind) for a, w in weights.items()}
    guard = min(("base", "multi"), key=lambda a: (val[a]["err"], val[a]["loss"]))
    weights["guard"] = weights[guard]
    return dict(arms=list(arms), order=[arms[i] for i in order], halves=halves, guard=guard,
                weights={a: w.tolist() for a, w in weights.items()}, scores=scores)


def key(study, task, seed):
    return records.key(study, task, "eval", f"s{seed}")


def pool(task, seed, root):
    entry = release._entry(task, seed, None)
    context = pair.load_context(CONTEXT, entry, root)
    meta = records.record(context, "row")
    scale = float(meta["scale"])
    _require(math.isfinite(scale) and scale > 0 and (scale == 1. or
             (task in stage.binding_tasks() and sg.task_type_of(task) == "regression")), "scale")
    expected = stage.FULL_TRAIN_ROWS.get(task, {}).get(seed)
    _require(expected is None or expected == meta["n_train"], "full training size")
    units, sources = {}, {}
    for arm, params in runner.plan(task, seed).items():
        src = runner.unit_key(runner.STUDY, task, seed, arm)
        unit = tracking.load_unit(src, config=None, root=root)
        _require(unit is not None and unit.info.run_id == src.run_id and unit.info.result_digest
                 and "model" in unit.states(), src.run_id)
        row, cfg = records.record(unit, "row"), unit.config
        for record in (cfg, row):
            _require((record["task"], record["seed"], record["family"], record["split_sha256"],
                      record["early_stop_rows"]) == (task, seed, runner.ac.FAMILY, meta["split_sha256"], "A"),
                     src.run_id)
        _require(row["n_train"] == meta["n_train"] and not row.get("diverged")
                 and row["candidate_id"] == src.unit[-2], src.run_id)
        if arm == "anchor" and task not in stage.binding_tasks():
            _require(src == runner.source_key(task, seed), src.run_id)
        else:
            _require(cfg["arm"] == row["arm"] == arm and cfg["parameters"] == params, src.run_id)
        units[arm] = unit
        sources[arm] = dict(source=src.run_id, digest=unit.info.result_digest)
    _require(sources[entry["arm"]] == dict(source=entry["source"], digest=entry["result_digest"]),
             entry["source"])
    config = dict(task=task, seed=seed, protocol=PROTOCOL, release=entry, arms=list(units),
                  sources=sources, split_sha256=meta["split_sha256"], scale=scale, n_train=meta["n_train"])
    return config, units


def arrays(units, part, kind):
    raw = list(units.values())
    y = raw[0].array(part + "_target")
    p = np.stack([u.array(part + "_prediction") for u in raw])
    _require(all(np.array_equal(y, u.array(part + "_target")) for u in raw)
             and np.isfinite(y).all() and np.isfinite(p).all() and p.ndim == 3 and p.shape[1] == len(y), part)
    if kind == "classification":
        _require(p.min() >= 0 and np.allclose(p.sum(axis=2), 1., atol=1e-5), part)
    else:
        _require(p.shape[2] == 1, part)
    return p, y


def evaluate(config, units):
    kind = sg.task_type_of(config["task"])
    validation, yv = arrays(units, "validation", kind)
    select = decision(validation, yv, kind, config["seed"], config["arms"], config["release"]["arm"])
    test, yt = arrays(units, "test", kind)
    outputs = dict(validation_target=yv, test_target=yt)
    scores = {}
    for name, w in select["weights"].items():
        v = outputs["validation_" + name] = vote(validation, w)
        t = outputs["test_" + name] = vote(test, w)
        sv, st = sg.score_rows(v, yv, kind), sg.score_rows(t, yt, kind)
        scores[name] = dict(test_error=st["err"] * config["scale"], test_error_native=st["err"],
                            val_error=sv["err"] * config["scale"], wrong=st["wrong"], n=st["n"])
    row = {k: config[k] for k in ("task", "seed", "split_sha256", "scale", "n_train")}
    row.update(n=len(yt), guard_choice=select["guard"], base_arm=select["order"][0],
               size=len(units), effective_models=1./sum(x*x for x in select["weights"]["multi"]), **scores)
    return select, outputs, row


def run_seed(study, task, seed, root=None):
    cfg, units = pool(task, seed, root)

    def compute(run):
        run.load_resume()
        select, outputs, row = evaluate(cfg, units)
        run.save_state("vote", records.storable(dict(sources=cfg["sources"], arms=cfg["arms"],
                                                    weights=select["weights"])))
        run.log_record("selection", select)
        for name, values in outputs.items():
            run.log_array(name, values)
        run.log_record("row", row)
        run.log_final({a: row[a]["test_error"] for a in METHODS})
    return gap.ensure(key(study, task, seed), cfg, compute, root).info.run_id


def read_seed(study, task, seed, root=None):
    cfg, units = pool(task, seed, root)
    unit = tracking.load_unit(key(study, task, seed), config=cfg, root=root)
    if unit is None:
        raise FileNotFoundError(key(study, task, seed).run_id)
    select, outputs, row = evaluate(cfg, units)
    state = unit.load_state("vote")
    _require(state["sources"] == cfg["sources"] and state["arms"] == cfg["arms"], "vote sources")
    stored = records.record(unit, "selection")
    _require(stored["order"] == select["order"] and stored["guard"] == select["guard"], "selection")
    for name, expected in outputs.items():
        np.testing.assert_allclose(unit.array(name), expected, atol=1e-12, rtol=1e-10)
    for arm in METHODS:
        np.testing.assert_allclose(state["weights"][arm], select["weights"][arm], atol=1e-12)
        np.testing.assert_allclose(stored["weights"][arm], select["weights"][arm], atol=1e-12)
        saved = records.record(unit, "row")[arm]
        np.testing.assert_allclose(saved["test_error"], row[arm]["test_error"], atol=1e-12, rtol=1e-10)
        _require(saved["wrong"] == row[arm]["wrong"], "error count")
    return dict(row, selection=select)


def summarize(study, rows, tasks, seeds):
    cells, details, weights = {}, [], []
    for r in rows:
        task, seed = r["task"], r["seed"]
        detail = {k: v for k, v in r.items() if k not in (*METHODS, "selection")}
        for a in METHODS:
            x = r[a]
            cells.setdefault((a, task), {})[seed] = dict(x, err=x["test_error"], raw=x["test_error"])
            detail[a] = x["test_error"]
            detail["val_" + a] = x["val_error"]
        details.append(detail)
        sel = r["selection"]
        for i, arm in enumerate(sel["arms"]):
            weights.append(dict(task=task, seed=seed, arm=arm, rank=sel["order"].index(arm)+1,
                                **{a: sel["weights"][a][i] for a in METHODS}))
    meta = {t: dict(task_type=sg.task_type_of(t)) for t in tasks}
    avg = {t: {a: mean(cells[a, t][s]["err"] for s in seeds) for a in METHODS} for t in tasks}
    per = [dict(task=t, task_type=meta[t]["task_type"], **avg[t]) for t in tasks]
    cls = [t for t in tasks if meta[t]["task_type"] == "classification"]
    reg = [t for t in tasks if t not in cls]
    scopes = dict(all=tasks, no_zebra=[t for t in tasks if t not in stage.ZEBRA_TASKS],
                  classification=cls, cls_no_zebra=[t for t in cls if t not in stage.ZEBRA_TASKS], regression=reg)
    summary = []
    for scope, group in scopes.items():
        if not group:
            continue
        for a in METHODS:
            ref = "base" if a != "base" else None
            line = dict(scope=scope, method=a, reference=ref,
                        **prediction_metrics(meta, cells, group, a, ref, seeds))
            if ref:
                pairwise = paper.compare(cells, meta, a, ref, group, seeds)
                line.update({k: pairwise[k] for k in ("wtl", "p")})
            summary.append(line)
    adjusted = paper.holm({r["method"]: r["p"] for r in summary
                           if r["scope"] == "all" and math.isfinite(r.get("p", math.nan))})
    for r in summary:
        if r["scope"] == "all":
            r["p_holm"] = adjusted.get(r["method"])
    folder = records.RESULTS / "t1" / study
    folder.mkdir(exist_ok=True, parents=True)
    for name, values in (("summary", summary), ("tasks", per), ("seeds", details), ("weights", weights)):
        gap.write_csv(folder / f"{name}.csv", values)
    for row in summary:
        print(row)


def _job(args):
    study, task, seed, summary = args
    return (read_seed if summary else run_seed)(study, task, seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", required=True)
    ap.add_argument("--tasks", nargs="+", choices=gap.stems(), default=gap.stems())
    ap.add_argument("--seeds", nargs="+", type=int, choices=sg.EVAL_SEEDS, default=sg.EVAL_SEEDS)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s, args.summary) for t in args.tasks for s in args.seeds]
    if len(jobs) != len(set(jobs)) or not 1 <= args.workers <= 4:
        ap.error("Use unique splits and one to four workers")
    torch.set_num_threads(1)
    if args.workers == 1:
        out = list(map(_job, jobs))
    else:
        with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            out = list(pool.map(_job, jobs))
    if args.summary:
        summarize(args.study, out, args.tasks, args.seeds)
    print(f"Completed {len(out)} splits")


if __name__ == "__main__":
    main()
