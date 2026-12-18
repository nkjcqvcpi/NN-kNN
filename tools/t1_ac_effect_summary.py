"""Read complete, matched AC-Audit case-effect runs. No model fitting."""

from __future__ import annotations

import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

import numpy as np
import torch

from model.common import tracking
from model.t1 import records, sota_gap as sg
from tools import t1_ac_case_effects as driver, t1_ac_pair_summary as pair
from tools import t1_sota_gap as gap, t1_sota_stage2 as stage, t1_paper_main_table as paper
from tools.t1_ac_oof import required
from tools.t1_ac_pair_rf import key, identity

BASE = ("base", "correct", "multi", "neural")
NATIVE = ("anchor", "fixed", "joint", "raw", "blend", "permuted")
EXTRA = ("anchor", "fixed", "joint", "raw", "blend", "prior", "mixed", "guided")
CONTROLS = ("same", "same_anchor", "same_joint", "reweight", "no_trees", "perm_effect", "perm_fixed")
EXTERNAL = tuple(pair.EXTERNAL)
METHODS = BASE + NATIVE + CONTROLS + tuple("ext_" + s for s in EXTRA) + EXTERNAL


def intervals(tasks, repeats=20000):
    """Resample paired task means, keeping all three seeds together."""
    rows = []
    for scope in ("cls14", "cls12", "reg15"):
        cls = scope != "reg15"
        group = [
            t
            for t in tasks
            if cls == (t["task_type"] == "classification")
            and (scope != "cls12" or t["task"] not in stage.ZEBRA_TASKS)
        ]
        draw = np.random.default_rng(20261217).integers(len(group), size=(repeats, len(group)))
        for arm, ref in (
            ("fixed", "base"),
            ("fixed", "correct"),
            ("fixed", "same"),
            ("fixed", "tabm_top5"),
            ("fixed", "tabpfn8"),
            ("ext_mixed", "tabpfn8"),
            ("ext_mixed", "ext_prior"),
        ):
            deltas = np.array([t[arm] - t[ref] for t in group]) * (-100.0 if cls else 1.0)
            lo, hi = np.quantile(deltas[draw].mean(axis=1), [0.025, 0.975])
            rows.append(
                dict(
                    scope=scope,
                    arm=arm,
                    reference=ref,
                    n_tasks=len(group),
                    metric="accuracy_pp" if cls else "rmse",
                    estimate=deltas.mean(),
                    lower95=lo,
                    upper95=hi,
                    repeats=repeats,
                )
            )
    return rows


def seed_row(args):
    study, t, s = args
    u, h, c, d = (
        required(key(a, t, s, role))
        for a, role in (
            (driver.PLAIN, "eval"),
            (driver.HYBRID, "eval"),
            (study, "controls"),
            (study, "replay"),
        )
    )
    if (
        c.config["plain"] != identity(u)
        or c.config["hybrid"] != identity(h)
        or d.config["model"] != identity(u)
    ):
        raise ValueError("Incorrect check source")
    for unit in (u, h, c, d):
        errors = tracking.verify_run(unit.info.path)
        if errors:
            raise ValueError(f"{unit.info.run_id}: {errors}")
    m = records.record(u, "meta")
    y = u.array("test_target")
    np.testing.assert_array_equal(y, h.array("test_target"))
    scale = m["scale"]
    kind = sg.task_type_of(t)
    row = dict(task=t, task_type=kind, seed=s, n=len(y), scale=scale, split_sha256=m["split_sha256"])
    row.update(records.record(d, "replay"))
    fixed = u.array("test_fixed")
    err = lambda a: (
        (a.argmax(1) != y.reshape(-1)) if kind == "classification" else np.abs(a.ravel() - y.ravel())
    )
    for name in METHODS:
        unit, k = (
            (c, name)
            if name in CONTROLS
            else (h, name[4:])
            if name.startswith("ext_")
            else (h, name)
            if name in EXTERNAL
            else (u, name)
        )
        if k.startswith("mnca") and t == "classification__tabarena_363702":
            row[name] = row[name + "_wrong"] = None
            continue
        p = unit.array("test_" + k)
        sc = sg.score_rows(p, y, kind)
        np.testing.assert_allclose(
            sc["err"], records.record(unit, "scores")[k]["err"], atol=1.0e-10, rtol=1.0e-10
        )
        row[name], row[name + "_wrong"] = sc["err"] * scale, sc["wrong"]
        if name in ("base", "correct", "same", "raw", "tabm_top5", "tabpfn8"):
            diff = err(fixed).astype(float) - err(p).astype(float)
            row["fixed_helped_vs_" + name] = int((diff < -1.0e-9).sum())
            row["fixed_harmed_vs_" + name] = int((diff > 1.0e-9).sum())
    for a in ("anchor", "fixed", "joint"):
        for k, v in records.record(u, "weights")[a].items():
            row[a + "_w_" + k] = v
    return row


def aggregate(rows):
    tasks, cells = {}, {}
    for t in gap.stems():
        group = [r for r in rows if r["task"] == t]
        if sorted(r["seed"] for r in group) != list(sg.EVAL_SEEDS):
            raise ValueError("Missing or duplicate split")
        kind = sg.task_type_of(t)
        cls = kind == "classification"
        record = dict(task=t, task_type=kind, n=sum(r["n"] for r in group))
        for k in METHODS:
            sub = {
                r["seed"]: dict(err=r[k], raw=r[k], wrong=r[k + "_wrong"], n=r["n"])
                for r in group
                if r[k] is not None
            }
            if sub:
                if len(sub) != 3:
                    raise ValueError(f"Partial task {t} {k}")
                cells[k, t] = sub
                record[k] = mean(e["err"] for e in sub.values())
                if cls:
                    record[k + "_accuracy_pct"] = 100.0 * (1.0 - record[k])
                    record[k + "_wrong"] = sum(e["wrong"] for e in sub.values())
        tasks[t] = record
    cls = [t for t in tasks if tasks[t]["task_type"] == "classification"]
    scopes = dict(
        all=list(tasks),
        no_zebra=[t for t in tasks if t not in stage.ZEBRA_TASKS],
        cls14=cls,
        cls12=[t for t in cls if t not in stage.ZEBRA_TASKS],
        reg15=[t for t in tasks if t not in cls],
        cap5=list(stage.binding_tasks()),
    )
    comparisons = [(a, "base") for a in METHODS if a != "base"]
    comparisons += [
        (a, b)
        for a in ("fixed", "joint", "anchor", "ext_fixed", "ext_joint", "ext_mixed", "base")
        for b in EXTERNAL
    ]
    comparisons += [
        (a, b)
        for a in ("fixed", "joint", "anchor")
        for b in ("correct", "neural", "multi", "raw", "blend", "same", "no_trees")
    ]
    comparisons += [
        ("fixed", "perm_fixed"),
        ("fixed", "perm_effect"),
        ("anchor", "same_anchor"),
        ("joint", "same_joint"),
        ("joint", "reweight"),
        ("joint", "fixed"),
        ("anchor", "fixed"),
        ("ext_mixed", "ext_prior"),
        ("ext_mixed", "fixed"),
        ("ext_guided", "ext_prior"),
    ]
    out = []
    for scope, group in scopes.items():
        block = [pair._compare(tasks, cells, scope, group, a, b) for a, b in comparisons]

        def adjust(sub, field):
            adj = paper.holm({(r["arm"], r["reference"]): r["p"] for r in sub if math.isfinite(r["p"])})
            for r in sub:
                r[field] = adj.get((r["arm"], r["reference"]))
                r[field + "_n"] = len(adj)

        adjust(block, "holm_all")
        adjust([r for r in block if r["reference"] == "base" and r["arm"] not in EXTERNAL], "holm_base")
        for a in set(r["arm"] for r in block):
            adjust([r for r in block if r["arm"] == a and r["reference"] in EXTERNAL], "p_holm")
        for r in block:
            r.pop("holm_family_size", None)
            r.pop("holm_29_family_size", None)
            r.pop("p_holm_29", None)
        out.extend(block)
    return list(tasks.values()), out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    records.check_study(args.study)
    jobs = [(args.study, t, s) for t in gap.stems() for s in sg.EVAL_SEEDS]
    with ProcessPoolExecutor(args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = list(pool.map(seed_row, jobs))
    tasks, summary = aggregate(rows)
    out = records.RESULTS / "t1" / args.study
    out.mkdir(parents=True, exist_ok=True)
    for k, v in (("seeds", rows), ("tasks", tasks), ("summary", summary), ("intervals", intervals(tasks))):
        gap.write_csv(out / (k + ".csv"), v)
    print("Verified", len(rows), len(tasks), out)


if __name__ == "__main__":
    main()
