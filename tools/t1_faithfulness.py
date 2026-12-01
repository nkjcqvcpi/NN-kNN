"""F1: explanation faithfulness of the recorded p1 F units by case deletion (no model is trained).

    python tools/t1_faithfulness.py dump [--arms allcaseF maskedF] [--seeds 50 51 52] [--tasks iris ...]
                                         [--max-queries 2000] [--workers 1] [--out results/t1/faithfulness_20261130]
    python tools/t1_faithfulness.py summarize [--out results/t1/faithfulness_20261130]

Exploratory, our choice, not a PI decision (see configs/t1/faithfulness_20261130/DECLARATION.md).

``dump`` reads only run units under the run root (``$NNKNN_RUNS``, default NN-KNN/runs) of study
``handoff_allcaseF_r760``, experiments ``<arm>_20261126``, and the p1 configs
``configs/t1/handoff_20261126/p1-allcase/<arm>/<task_type>__<name>.yaml`` (splits and datasets only). Per arm, task and
seed it rebuilds the data split with ``make_splits`` and two retrieval models:

* ``core``: the trained core, ``_core__tuned`` named state ``objects``;
* ``F``: the retrieval after joint training, ``tuned__F`` named state ``checkpoint`` (``model_state`` loaded into
  ``build_model`` with ``bias_init`` manual); for diabets the declared F is the frozen-core reuse arm
  ``tuned__aggregate_regression_combined``, whose retrieval is the core's.

Checks before scoring (else an error line and no numbers): the activation engine reproduces ``model.retrieve`` (its
own check, 1e-4), and its full-memory prediction on the WHOLE test split reproduces the unit row's recorded
pre-adaptation metric (``tuned__retrieval_only`` for the core, the F unit for F): accuracy to 1e-6, standardized RMSE
to 1e-5 (our choice: the row is a float32 value); and the rebuilt split equals the row unit's recorded manifest
``task.split_indices`` (``split_check``). Each F line carries ``F_equals_core`` (the F state dict equals the core's,
or the reuse arm): such F rows repeat the core rows. Scoring then uses at most ``--max-queries`` test rows (a seeded
subset when larger: ``default_rng([seed, 20261130])``, declared). Metrics: ``model.t1.faithfulness``.

Large all-case units have multi-GB event files (all retrieval events). Their row and checkpoint records are read by
``light_records``, one streaming pass that decodes (and CRC-checks) only the frames holding the wanted records (frames
above ``SCAN_CHUNK`` are searched in chunks and dropped on a miss, so memory stays bounded); a
unit counts only when its last session ends with ``_run/complete`` (the full digest check of ``load_run`` is not
repeated for those files; the checkpoint's SHA-256 is).

Output: ``<out>/units/<arm>__<task>.jsonl``, one line per (seed, model), appended, carrying
``max_queries``, ``n_random`` and the code commit; a rerun skips lines already ``ok`` with the same ``max_queries`` and
``n_random`` (resume = reuse; ``summarize`` keeps the last line per (arm, task, seed, model)). ``summarize`` reads those lines and writes ``units.csv``, ``per_task.csv`` and ``tables.md``.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
os.environ.setdefault("NNKNN_DEVICE", "cpu")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one thread per job, numpy BLAS too
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

STUDY = "handoff_allcaseF_r760"
ARMS = ("allcaseF", "maskedF")
SEEDS = (50, 51, 52)
CONFIG_DIR = REPO / "configs" / "t1" / "handoff_20261126" / "p1-allcase"
OUT = REPO / "results" / "t1" / "faithfulness_20261130"
REUSE_IS_F = {"diabets": "tuned__aggregate_regression_combined"}
QUERY_SALT = 20261130
ACC_TOL, RMSE_TOL = 1e-6, 1e-5
LIGHT_ABOVE = 64 << 20  # event files above this size are read with light_records
SCAN_CHUNK = 16 << 20  # frames above this size are searched in chunks of this size (bounded memory)
EMBARGO = ("sel_fresh", "held_out")


# --------------------------------------------------------------------------- reading units


def _tfrecords(path: Path, needles):
    """Payloads of the TFRecord frames of an event file that contain one of ``needles`` (bytes). Frame: u64 length,
    u32 masked CRC of the length, payload, u32 masked CRC of the payload. Only the frames returned are CRC-checked
    (TensorBoard's pure-Python loader checks every frame and reads about 3 MB/s); a torn tail ends the file."""
    import struct
    from model.common import tracking
    width = max(len(nd) for nd in needles)
    with open(path, "rb", buffering=1 << 20) as fh:
        while True:
            head = fh.read(12)
            if len(head) < 12:
                return
            (length,) = struct.unpack("<Q", head[:8])
            if tracking._tb.masked_crc32c(head[:8]) != struct.unpack("<I", head[8:])[0]:
                return  # torn or zeroed tail
            if length > SCAN_CHUNK:  # big frame (an array of events): search it in chunks, keep it only on a hit
                start, left, carry, hit = fh.tell(), length, b"", False
                while left and not hit:
                    buf = fh.read(min(SCAN_CHUNK, left))
                    if not buf:
                        return
                    left -= len(buf)
                    blob = carry + buf
                    hit = any(nd in blob for nd in needles)
                    carry = blob[-width:]
                if not hit:
                    if len(fh.read(4)) < 4:
                        return
                    continue
                fh.seek(start)
            data = fh.read(length)
            tail = fh.read(4)
            if len(data) < length or len(tail) < 4:
                return
            if any(nd in data for nd in needles):
                if tracking._tb.masked_crc32c(data) != struct.unpack("<I", tail)[0]:
                    raise ValueError(f"{path.name}: payload CRC mismatch")
                yield data


def light_records(unit: Path, names):
    """{name: value} of the last json records ``rec/<name>`` in a unit, plus ``_status`` (complete | failed |
    incomplete), from one streaming pass over its event files that decodes only those records."""
    from model.common import tracking
    tags = {f"rec/{n}" for n in names} | {"_run/complete", "_run/failed"}
    needles = [t.encode() for t in tags]
    out, status = {}, "incomplete"
    files = sorted(p for p in unit.iterdir() if p.is_file() and "tfevents" in p.name)
    for f in files:
        status = "incomplete"  # each session must end with its own terminal record
        for raw in _tfrecords(f, needles):
            ev = tracking._tb.event_pb2.Event.FromString(raw)
            for v in ev.summary.value if ev.HasField("summary") else ():
                if v.tag not in tags:
                    continue
                rec = tracking._decode(v, ev.step)
                if v.tag.startswith("_run/"):
                    status = v.tag[5:]
                else:
                    out[v.tag[4:]] = rec.value
    out["_status"] = status
    return out


def unit_records(unit: Path, names):
    """Row/state records of a unit: ``load_run`` for ordinary units, ``light_records`` for huge ones."""
    from model.common.tracking import load_run
    from model.t1.records import unordered
    size = sum(p.stat().st_size for p in unit.iterdir() if p.is_file() and "tfevents" in p.name)
    if size <= LIGHT_ABOVE:
        d = load_run(unit, arrays=False)
        got = {n: d._single[n] for n in names if n in d._single}
        if "row" in got:
            got["row"] = unordered(got["row"])
        return {**got, "_status": d.info.status}
    rec = light_records(unit, names)
    return {k: (unordered(v) if k == "row" else v) for k, v in rec.items()}


def load_named_state(unit: Path, rec: dict, name: str):
    from model.common import tracking
    f = rec[f"state/{name}"]["file"]
    return tracking._load_torch(unit / f["relpath"], f["sha256"], f["bytes"], "cpu")


# --------------------------------------------------------------------------- tasks


def task_of(folder: str, arm: str):
    """(task_type, dataset name, config path) of a unit folder name."""
    if folder.startswith("regression__"):
        name = folder.removeprefix("regression__")
        return "regression", name, CONFIG_DIR / arm / f"regression__{name}.yaml"
    for tt in ("classification", "regression"):
        p = CONFIG_DIR / arm / f"{tt}__{folder}.yaml"
        if p.is_file():
            return tt, folder, p
    raise FileNotFoundError(f"no p1 config for {arm}/{folder}")


def list_tasks(root: Path, arm: str):
    base = root / "t1" / STUDY / f"{arm}_20261126"
    return sorted(p.name for p in base.iterdir() if p.is_dir() and not any(w in p.name for w in EMBARGO))


def data_for(cfg, seed):
    from model.t1.data import make_splits
    ds, sp = cfg["datasets"][0], cfg["splits"]
    return make_splits(ds["name"], ds["task_type"], seed, test_frac=sp["test_frac"], val_frac=sp["val_frac"],
                       maint_frac=sp.get("maint_frac", 0.0), reg_cohort_bins=sp.get("reg_cohort_bins", 5),
                       max_train=ds.get("max_train", sp.get("max_train")), synthetic=ds.get("synthetic"),
                       **{k: sp[k] for k in ("split_mode", "shift_quantile") if k in sp})


# --------------------------------------------------------------------------- one unit


def engine_metric(model, data, chunk=2000):
    """Recomputed pre-adaptation metric of the full test split from activation engines (chunked)."""
    from model.t1.baselines import ActivationEngine
    preds, worst = [], 0.0
    for s in range(0, len(data.y_test), chunk):
        eng = ActivationEngine(model, data.X_test[s:s + chunk], data.y_test[s:s + chunk])
        preds.append(eng.predict(np.ones(eng.n, dtype=bool)))
        worst = max(worst, eng.check_max_abs_diff)
    P = np.concatenate(preds)
    y = data.y_test.detach().cpu().numpy()
    if model.task_type == "classification":
        return float((P.argmax(1) == y.astype(int)).mean()), worst
    return float(np.sqrt(np.mean((P[:, 0] - y.astype(float).reshape(-1)) ** 2))), worst


def score_model(model, data, seed, max_queries, n_random, row_metric):
    import torch
    from model.t1.baselines import ActivationEngine
    from model.t1.faithfulness import euclidean_distances, unit_faithfulness
    model.eval()
    n = model.case_count()
    if n != len(data.y_train) or not torch.equal(model.active_case_ids().cpu(), torch.arange(n)):
        raise ValueError("expected the full-memory model whose slots equal the training rows")
    cls = model.task_type == "classification"
    got, check = engine_metric(model, data)
    tol = ACC_TOL if cls else RMSE_TOL
    info = {"row_metric": row_metric, "engine_metric": got, "row_check_diff": abs(got - row_metric),
            "engine_check_full": check, "n_test_total": int(len(data.y_test)), "n_train": int(n)}
    if not abs(got - row_metric) <= tol:
        raise AssertionError(f"engine metric {got!r} does not reproduce the recorded {row_metric!r} (tol {tol})")
    nt = len(data.y_test)
    rows = np.arange(nt)
    if nt > max_queries:
        rows = np.sort(np.random.default_rng([seed, QUERY_SALT]).choice(nt, max_queries, replace=False))
    info["query_subset"] = bool(nt > max_queries)
    rt = torch.as_tensor(rows)
    eng = ActivationEngine(model, data.X_test[rt], data.y_test[rt])
    tau = max(float(model.tau), 1e-8)
    mode = model.config.get("case_score_mode", "bias_minus_distance")
    b = 0.0 if mode == "neg_distance" else model.biases[:n].detach().double().cpu().numpy()[None, :]
    learned = b - tau * eng.Z
    cases = model.cases[:n].detach().double().cpu().numpy()
    euclid = euclidean_distances(data.X_test[rt].detach().double().cpu().numpy(), cases)
    info.update(unit_faithfulness(eng, learned_dist=learned, euclid_dist=euclid, n_random=n_random, seed=seed))
    return info


def f_model(core, cc, ck, num_classes):
    from model.common.core import CoreConfig, build_model
    desc = ck.get("model_description", {}).get("core")
    cc_load = dataclasses.replace(CoreConfig(**desc) if desc else cc, bias_init="manual")
    st = ck["model_state"]
    labels = st["labels"]
    targets = labels.argmax(1) if core.task_type == "classification" else labels.flatten()
    m = build_model(st["cases"], targets, cc_load, num_classes)
    m.load_state_dict(st, strict=True)
    return m.eval().requires_grad_(False)


def code_commit():
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30).stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def split_check(data, manifest):
    """'equal' when the rebuilt split equals the unit's recorded ``task.split_indices``; raises when they differ;
    'not_recorded' when the manifest has none."""
    from model.t1.records import unordered
    rec = (unordered(manifest).get("task") or {}).get("split_indices") if manifest is not None else None
    if not rec:
        return "not_recorded"
    mine = data.meta.get("split_indices") or {}
    for k, v in rec.items():
        if list(map(int, v)) != list(map(int, mine.get(k, []))):
            raise AssertionError(f"rebuilt split '{k}' differs from the unit's recorded split_indices")
    return "equal"


def same_state(model, state):
    """True when ``state`` (a state dict) equals ``model``'s parameters and buffers exactly."""
    import torch
    own = model.state_dict()
    return set(own) == set(state) and all(
        own[k].shape == state[k].shape and torch.equal(own[k].cpu(), state[k].cpu()) for k in own)


def run_job(job):
    """All (seed, model) lines of one (arm, task); returns the number of new lines."""
    import torch
    from model.common.tracking import load_run
    from model.t1 import records
    import t1_run
    torch.set_num_threads(1)
    root, arm, folder, seeds, max_queries, n_random, out = job
    tt, name, cfg_path = task_of(folder, arm)
    cfg = t1_run.load_config(cfg_path)
    dest = Path(out) / "units" / f"{arm}__{folder}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    settings = {"max_queries": int(max_queries), "n_random": int(n_random)}
    done = set()
    if dest.is_file():
        for line in dest.read_text().splitlines():
            x = json.loads(line)
            # resume = reuse, but only lines made with the same settings
            if x.get("status") == "ok" and all(x.get(k) == v for k, v in settings.items()):
                done.add((x["seed"], x["model"]))
    commit = code_commit()
    base = Path(root) / "t1" / STUDY / f"{arm}_20261126" / folder
    new = 0
    metric = "test_accuracy_pre" if tt == "classification" else "test_rmse_pre"
    for seed in seeds:
        if all((seed, m) in done for m in ("core", "F")):
            continue
        t0 = time.time()
        try:
            data = data_for(cfg, seed)
        except Exception as exc:  # noqa: BLE001
            lines = [{"model": m, "status": "error", "error": f"data: {exc!r}"} for m in ("core", "F")]
            data = None
        if data is not None:
            lines = []
            obj = records.unpack(load_run(base / "_core__tuned" / f"s{seed}", arrays=False).load_state("objects"))
            core, cc = obj["model"], obj["cc"]
            if core.task_type == "classification":
                assert np.array_equal(core.labels[:core.case_count()].argmax(1).cpu().numpy(), data.y_train.cpu().numpy())
            f_unit = REUSE_IS_F.get(folder, "tuned__F")
            for mname, row_unit in (("core", "tuned__retrieval_only"), ("F", f_unit)):
                if (seed, mname) in done:
                    continue
                t1 = time.time()
                line = {"model": mname, "row_unit": row_unit, **settings, "commit": commit}
                try:
                    unit = base / row_unit / f"s{seed}"
                    rec = unit_records(unit, ["row", "manifest", "state/checkpoint"])
                    if rec["_status"] != "complete":
                        raise RuntimeError(f"{unit} is {rec['_status']}")
                    line["split_check"] = split_check(data, rec.get("manifest"))
                    row_metric = float(rec["row"][metric])
                    if mname == "core":
                        model, same = core, True
                    elif f_unit != "tuned__F":
                        model, same = core, True  # the reuse arm keeps the core's retrieval frozen
                    else:
                        ck = load_named_state(unit, rec, "checkpoint")
                        model = f_model(core, cc, ck, data.num_classes)
                        same = same_state(core, ck["model_state"])
                    line["F_equals_core"] = bool(same) if mname == "F" else None
                    line.update(status="ok", **score_model(model, data, seed, max_queries, n_random, row_metric))
                except Exception as exc:  # noqa: BLE001
                    line.update(status="error", error=repr(exc)[:500])
                line["seconds"] = round(time.time() - t1, 2)
                lines.append(line)
        with dest.open("a") as fh:
            for line in lines:
                fh.write(json.dumps({"arm": arm, "task": folder, "task_type": tt, "dataset": name, "seed": seed,
                                     "study": STUDY, **line}, default=float) + "\n")
                new += 1
        print(f"{arm} {folder} s{seed}: {[(l['model'], l['status']) for l in lines]} {time.time() - t0:.1f}s",
              flush=True)
    return new


def cmd_dump(a):
    from model.common.tracking import runs_root
    root = Path(a.root) if a.root else runs_root()
    jobs = []
    for arm in a.arms:
        tasks = list_tasks(root, arm)
        if a.tasks:
            tasks = [t for t in tasks if t in set(a.tasks)]
        jobs += [(str(root), arm, t, tuple(a.seeds), a.max_queries, a.n_random, str(a.out)) for t in tasks]
    print(f"{len(jobs)} (arm, task) jobs, run root {root}", flush=True)
    if a.workers <= 1:
        for j in jobs:
            run_job(j)
    else:
        with Pool(a.workers) as pool:
            for _ in pool.imap_unordered(run_job, jobs):
                pass


# --------------------------------------------------------------------------- summarize

TIE = 0.005  # |mean task difference| at or below this is a tie (our choice, as the revise summaries)
COMPARATORS = ("learned_dist", "euclid", "random")


def _fmt(x, nd=3):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def cmd_summarize(a):
    import pandas as pd
    out = Path(a.out)
    lines = []
    for p in sorted((out / "units").glob("*.jsonl")):
        lines += [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    if not lines:
        raise SystemExit(f"no dump lines under {out / 'units'}")
    df = pd.DataFrame(lines)
    # the last line of a (arm, task, seed, model) wins (a rerun appends)
    df = df.drop_duplicates(["arm", "task", "seed", "model"], keep="last")
    df.sort_values(["arm", "task_type", "task", "model", "seed"]).to_csv(out / "units.csv", index=False)
    ok = df[df.status == "ok"].copy()
    num = [c for c in ok.columns if c not in ("arm", "task", "task_type", "dataset", "seed", "study", "model",
                                             "row_unit", "status", "error") and pd.api.types.is_numeric_dtype(ok[c])]
    g = ok.groupby(["arm", "task_type", "task", "model"])
    per = g[num].mean().add_suffix("")
    per["n_seeds"] = g.size()
    per.reset_index().to_csv(out / "per_task.csv", index=False)
    md = ["# F1 explanation faithfulness (deletion test) on the recorded p1 units", "",
          "Exploratory, our choice, not a PI decision. Generated by `tools/t1_faithfulness.py summarize` from the dump "
          "lines in `units/` (read from runs/ only). No model was trained.", "",
          f"Units: {len(df)} lines, {int((df.status == 'ok').sum())} ok, {int((df.status != 'ok').sum())} error.", ""]
    if (df.status != "ok").any():
        md += ["## Error lines", "", "| arm | task | seed | model | error |", "|---|---|---|---|---|"]
        for _, r in df[df.status != "ok"].iterrows():
            md.append(f"| {r.arm} | {r.task} | {r.seed} | {r.model} | {str(r.get('error'))[:160]} |")
        md.append("")
    md += ["## Checks", "",
           f"Max |engine metric - recorded row metric| over ok lines: {ok.row_check_diff.max() if len(ok) else float('nan'):.2e}"
           f" (the line is an error above {ACC_TOL:g} accuracy / {RMSE_TOL:g} RMSE). "
           f"Max engine self-check: {ok.engine_check_full.max() if len(ok) else float('nan'):.2e}. "
           f"Max |deletion-base prediction - engine prediction|: {ok.deletion_base_max_abs_diff.max() if len(ok) else float('nan'):.2e}.",
           ""]
    if "split_check" in ok:
        md += [f"Rebuilt split vs the unit's recorded `task.split_indices` (ok lines): "
               f"{ok.split_check.value_counts(dropna=False).to_dict()} (a differing split is an error line).", ""]
    for c in ("max_queries", "n_random", "commit"):
        if c in ok:
            md.append(f"Setting `{c}` over ok lines: {sorted(map(str, ok[c].dropna().unique()))}.")
    fl = ok[ok.model == "F"]
    if "F_equals_core" in fl and len(fl):
        same = fl[fl.F_equals_core == True]  # noqa: E712
        md += ["", f"F units whose retrieval equals the core exactly (state dicts equal, or the declared reuse arm): "
               f"{len(same)} of {len(fl)} ok F lines; their F rows repeat the core rows and are not separate evidence: "
               + (", ".join(f"{r.arm}/{r.task}/s{r.seed}" for _, r in same.iterrows()) or "none") + "."]
    md.append("")
    # act minus comparator, per task (3-seed mean), then mean +- sd over seeds of the per-seed task means, W/T/L
    for tt in ("classification", "regression"):
        unit = "drop of p(predicted class)" if tt == "classification" else "|delta yhat| (standardized target)"
        md += [f"## {tt}: comprehensiveness and sufficiency, act minus comparator", "",
               f"Comprehensiveness: {unit} after removing the top-m cases (higher = the ranking found what the prediction "
               "depends on). Sufficiency: the same change when only the top-m cases are kept (lower = better). "
               "d = act - comparator; mean +- sd over seeds of the mean over tasks; W/T/L over tasks of the 3-seed mean d "
               f"(act better: comprehensiveness d > {TIE}, sufficiency d < -{TIE}; tie within {TIE}). Only tasks with "
               f"at least {a.min_seeds} ok seeds enter.", ""]
        md += ["| arm | model | metric | comparator | act mean | comparator mean | d mean +- sd(seeds) | W/T/L | tasks |",
               "|---|---|---|---|---|---|---|---|---|"]
        sub = ok[ok.task_type == tt]
        for arm in ARMS:
            for model in ("core", "F"):
                s = sub[(sub.arm == arm) & (sub.model == model)]
                full = s.groupby("task").seed.nunique()
                tasks = sorted(full[full >= a.min_seeds].index)
                s = s[s.task.isin(tasks)]
                if not tasks:
                    continue
                for metric in ("aopc_comp", "aopc_comp_lek", "comp_m1", "comp_m5", "comp_m10", "aopc_suff",
                               "aopc_suff_lek", "suff_m5"):
                    better_high = metric.startswith(("aopc_comp", "comp"))
                    for comp in COMPARATORS:
                        ca, cb = f"act_{metric}", f"{comp}_{metric}"
                        if ca not in s or cb not in s:
                            continue
                        d = s[ca] - s[cb]
                        by_seed = d.groupby(s.seed).mean()
                        by_task = d.groupby(s.task).mean()
                        w = int((by_task > TIE).sum() if better_high else (by_task < -TIE).sum())
                        lo = int((by_task < -TIE).sum() if better_high else (by_task > TIE).sum())
                        t = len(by_task) - w - lo
                        md.append(f"| {arm} | {model} | {metric} | {comp} | {_fmt(s[ca].mean())} | {_fmt(s[cb].mean())} | "
                                  f"{_fmt(by_seed.mean())} +- {_fmt(by_seed.std(ddof=1) if len(by_seed) > 1 else float('nan'))} | "
                                  f"{w}/{t}/{lo} | {len(tasks)} |")
        md.append("")
    md += ["## Per task: AOPC (comprehensiveness), explanation size, twin agreement", "",
           "3-seed means. AOPC columns: act / learned_dist / euclid / random. Size: cases holding 50% / 90% of the "
           "activation mass (median over queries). Twin: hard top-m vote agreement with the model's argmax "
           "(classification) or mean |top-m mean - yhat| (regression), m = 1 / 5 / k.", "",
           "| arm | task | model | AOPC act / ldist / euclid / random | flip m5 act / random | size 50% / 90% | twin m1 / m5 / k | n queries | seeds |",
           "|---|---|---|---|---|---|---|---|---|"]
    pt = per.reset_index()
    for _, r in pt.sort_values(["arm", "task_type", "task", "model"]).iterrows():
        cls = r.task_type == "classification"
        tw = "twin_agree" if cls else "twin_absdiff"
        flip = f"{_fmt(r.get('act_flip_m5'))} / {_fmt(r.get('random_flip_m5'))}" if cls else "-"
        md.append(f"| {r.arm} | {r.task} | {r.model} | {_fmt(r.get('act_aopc_comp'))} / {_fmt(r.get('learned_dist_aopc_comp'))} / "
                  f"{_fmt(r.get('euclid_aopc_comp'))} / {_fmt(r.get('random_aopc_comp'))} | {flip} | "
                  f"{_fmt(r.get('mass50_median'), 1)} / {_fmt(r.get('mass90_median'), 1)} | "
                  f"{_fmt(r.get(f'{tw}_m1'))} / {_fmt(r.get(f'{tw}_m5'))} / {_fmt(r.get(f'{tw}_mk'))} | "
                  f"{int(r.n_queries)} | {int(r.n_seeds)} |")
    (out / "tables.md").write_text("\n".join(md) + "\n")
    print(f"wrote {out / 'units.csv'}, {out / 'per_task.csv'}, {out / 'tables.md'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump")
    d.add_argument("--root", default=None, help="run root (default $NNKNN_RUNS or NN-KNN/runs)")
    d.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
    d.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    d.add_argument("--tasks", nargs="+", default=None, help="unit folder names (e.g. iris regression__wine)")
    d.add_argument("--max-queries", type=int, default=2000)
    d.add_argument("--n-random", type=int, default=10)
    d.add_argument("--workers", type=int, default=1)
    d.add_argument("--out", type=Path, default=OUT)
    s = sub.add_parser("summarize")
    s.add_argument("--out", type=Path, default=OUT)
    s.add_argument("--min-seeds", type=int, default=len(SEEDS), help="seeds a task needs to enter the pairing tables")
    a = ap.parse_args()
    cmd_dump(a) if a.cmd == "dump" else cmd_summarize(a)


if __name__ == "__main__":
    main()
