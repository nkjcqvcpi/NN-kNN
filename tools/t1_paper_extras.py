"""Three read-only analyses on RECORDED all-case T1 units (nothing is trained): ``insert``, ``timing``, ``zebra``.

    python tools/t1_paper_extras.py insert --tasks iris --seeds 50          # one job = one (task, seed)
    python tools/t1_paper_extras.py insert2 --tasks iris --seeds 50         # insert with the fixed-fraction removal
    python tools/t1_paper_extras.py timing --tasks iris --seeds 50 [--repeats 7]
    python tools/t1_paper_extras.py zebra  --tasks zebra --seeds 50
    python tools/t1_paper_extras.py report --part insert|insert2|timing|zebra|all   # after the jobs

Exploratory, our choice, not a PI decision (configs/t1/paper_extras_20261206/DECLARATION.md). Units: study
``handoff_allcaseF_r760``, arms ``allcaseF`` (primary) and ``maskedF`` (secondary), models ``core`` and ``F``, loaded,
checked and skipped exactly as ``tools/t1_audit_probe.py`` does (its ``p1_units`` loader, which uses the
``tools/t1_faithfulness.py`` helpers): the rebuilt split must equal the recorded ``task.split_indices``, the stored
cases must equal the rebuilt training rows and ``core.evaluate`` must reproduce the recorded test metric (accuracy to
1e-6, standardized RMSE to 1e-5), else the line is ``skipped`` with no numbers.

* ``insert``: test error (and NLL, classification) with (a) the recorded case base, (b) the case base plus the
  validation rows inserted as new cases, no retraining (rules ``mean`` and ``nearest`` for the new cases' bias and
  glocal mixing row), (c) the case base with m = min(n_val, n - 1) random training cases removed (5 seeded
  repeats; the recorded rule, kept so that the recorded lines keep their meaning).
* ``insert2``: the same measurements with the fixed-fraction removal control (c) m = min(floor(f n), n // 3),
  f = ``--remove-fraction`` (default 1/3); lines record n_cases, n_inserted, n_removed and both ratios; output
  ``insert2/`` (new files: the recorded ``insert/`` lines are never touched).
* ``timing``: per-query latency (single query, batch of 256) and peak memory of retrieval against the number of
  stored cases (10/25/50/100% seeded subsamples), explanation size (cases holding 50%/90% of the retrieval mass),
  and the added per-query cost of the recorded pair random-forest adapter (study ``handoff_pairrf_r760``) where its
  units are in the run root. Case-based CDH is left out (see the declaration). Nothing is written under runs/.
* ``zebra``: recorded training curves, best epoch, predicted-class distributions (train LOO / val / test), learned
  parameter statistics and collapse shares of the zebra units, for the collapse diagnosis.

Task names: the bare unit folder (``iris``, ``regression__wine``, ``tabarena_363614``) or the config form
(``classification__iris``, ``regression__yacht``); a bare name shared by both task types (``wine``) is the
classification task, as the unit folders name it. A name that matches no p1 task stops the run with an error.
Output: ``results/t1/paper_extras_20261206/<part>/units/<task folder>__s<seed>.jsonl`` (one line per unit or row);
a job whose file holds this ``TOOL_VERSION`` with no error/missing line and every requested (arm, model) pair is
skipped (``--force`` reruns it; lines of other pairs already in the file are kept). ``timing --redo-pairrf`` reruns done
jobs whose pair-RF row is not ok (once pair-RF units have arrived).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import resource
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

import t1_audit_probe as ap  # noqa: E402  (sets NNKNN_DEVICE=cpu and one BLAS thread before torch loads)

import numpy as np  # noqa: E402
import torch  # noqa: E402

TOOL_VERSION = 2  # 2: nearest rule averages over the tied-at-minimum set; tie diagnostics; job identity by (arm, model)
STATUS = "exploratory, our choice, not a PI decision"
OUT = REPO / "results" / "t1" / "paper_extras_20261206"
STUDY = ap.P1_STUDY
ARMS = ap.P1_ARMS
SEEDS = ap.SEEDS
MODELS = ("core", "F")
CONFIG_DIR = REPO / "configs" / "t1" / "handoff_20261126" / "p1-allcase"
EMBARGO = ap.EMBARGO
INSERT_SALT = 20261206
REMOVE_REPEATS = 5
REMOVE_FRACTION = 1 / 3  # insert2: removal control share of the case base (capped at n // 3)
RULES = ("mean", "nearest")
IDENTITY_TOL = 1e-5  # enlarged model with the new cases masked out vs the recorded model (probabilities / predictions)
REG_TIE = 1e-9
TIE_TOL = 1e-12  # nearest rule: stored cases with distance <= the row minimum + this are tied
TIMING_TASKS = ("iris", "yacht", "digits", "abalone", "tabarena_363681", "tabarena_363705", "tabarena_363631")
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
TIMING_SALT = 20261207
SINGLE_QUERIES = 32
BATCH = 256
PAIRRF_STUDY = "handoff_pairrf_r760"
ZEBRA_TASKS = ("zebra", "zebra_special")
FAIL_ERR = 0.10  # zebra: a unit whose recorded test error is above this is called failing (our choice)
DEGENERATE_SHARE = 0.95  # zebra: a stream whose most predicted class holds at least this share is called degenerate
PARTS = ("insert", "insert2", "timing", "zebra")
# insert: recorded lines (removal m = min(n_val, n - 1)); insert2: fixed-fraction removal control
INSERT_PARTS = ("insert", "insert2")


class Skip(Exception):
    """The unit does not reproduce its record: a ``skipped`` line without numbers."""


# --------------------------------------------------------------------------- tasks


def task_stems() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "allcaseF").glob("*.yaml"))


def resolve_task(arg: str) -> dict:
    """{stem, task_type, name, folder} of a task given as unit folder or config stem; SystemExit when unknown."""
    if any(w in arg for w in EMBARGO):
        raise SystemExit(f"refused task name {arg!r}")
    stems = task_stems()
    if arg in stems:
        stem = arg
    else:
        hits = [s for s in stems if s.split("__", 1)[1] == arg]
        if not hits:
            raise SystemExit(f"unknown task {arg!r}: it matches none of the {len(stems)} p1 tasks "
                             f"({', '.join(s.split('__', 1)[1] for s in stems)}; prefixed forms accepted)")
        stem = hits[0] if len(hits) == 1 else next(s for s in hits if s.startswith("classification__"))
    tt, name = stem.split("__", 1)
    clash = any(s != stem and s.split("__", 1)[1] == name for s in stems)
    folder = f"regression__{name}" if tt == "regression" and clash else name
    return {"stem": stem, "task_type": tt, "name": name, "folder": folder}


def resolve_tasks(args) -> list[dict]:
    out = [resolve_task(a) for a in args]
    if not out:
        raise SystemExit("no task given")
    return out


# --------------------------------------------------------------------------- recorded units


def arm_units(root: Path, task: dict, seed: int, arm: str, mem: int):
    """{model: (meta, loader)} of one arm via ``t1_audit_probe.p1_units``; None when the arm's task folder is absent.
    Raises when the folder exists but the loader yields nothing (unknown task: the probe skipped it silently)."""
    base = root / "t1" / STUDY / f"{arm}_20261126" / task["folder"]
    if not base.is_dir():
        return None
    out = {meta["model"]: (meta, load) for meta, load in ap.p1_units(root, STUDY, task["folder"], seed, [arm], mem)}
    if set(out) != set(MODELS):
        raise RuntimeError(f"{arm}/{task['folder']} s{seed}: the p1 loader yielded {sorted(out)}")
    return out


def verify(model, data, recorded: dict, mem: int) -> dict:
    """The probe's checks before measuring; raises Skip when the recorded test metric is not reproduced."""
    n = model.case_count()
    model.eval()
    if n != len(data.y_train) or not torch.equal(model.active_case_ids().cpu(), torch.arange(n)):
        raise ValueError("expected the full-memory model whose slots equal the training rows")
    if n != model.case_capacity():
        raise ValueError("expected case capacity == active cases")
    if not torch.equal(model.cases[:n].cpu().float(), data.X_train.cpu().float()):
        raise ValueError("stored cases differ from the rebuilt training rows")
    got, _ = ap.eval_metric(model, data.X_test, data.y_test, mem)
    ok, diff = ap.check_reproduction(got, recorded["metric"], model.task_type == "classification")
    info = {"recorded_metric": float(recorded["metric"]), "rebuilt_metric": float(got), "repro_diff": diff}
    if not ok:
        raise Skip(f"test metric {got!r} does not reproduce the recorded {recorded['metric']!r}")
    return info


def _batch(model, mem: int) -> int:
    return ap.batch_rows(model.case_count(), ap._feat_dim(model), mem)


def score(model, X, y, mem: int, case_mask=None) -> dict:
    """``core.evaluate`` (pre-adaptation retrieval, the code of the recorded rows). err = wrong / n (classification),
    standardized RMSE (regression); ``out`` = class probabilities or predictions per query."""
    from model.common.core import evaluate
    e = evaluate(model, X, y, batch_size=_batch(model, mem), case_mask=case_mask)
    if model.task_type == "classification":
        wrong = int((e["pred_pre"].view(-1) != y.cpu().long().view(-1)).sum())
        return {"err": wrong / len(y), "nll": float(e["loss_pre"]), "wrong": wrong, "out": e["prob_pre"].double()}
    return {"err": float(e["rmse_pre"]), "out": e["pred_pre"].double()}


# --------------------------------------------------------------------------- insert


@torch.no_grad()
def nearest_stored(model, X, mem: int) -> tuple[list[torch.Tensor], torch.Tensor]:
    """(tied set, minimum distance) per row of X under the model's learned distance (the ``retrieve`` distances,
    eval mode, no exclusion): the tied set holds every stored-case index whose distance is <= the row minimum +
    ``TIE_TOL``. Ties are common: the distance is sqrt(relu(sum W (x - c)^2)), so negative effective weights clamp
    many distances to exactly 0, and a first-index rule would then depend on the order of the training rows."""
    model.eval()
    sets, dist = [], []
    for s in range(0, len(X), _batch(model, mem)):
        r = model.retrieve(X[s:s + _batch(model, mem)], exclude_identical=False)
        d = r["distances"]
        dmin = d.min(1).values
        tied = d <= dmin[:, None] + TIE_TOL
        ci = r["case_indices"]
        sets += [ci[row.nonzero().view(-1)] for row in tied]
        dist.append(dmin)
    return sets, (torch.cat(dist) if dist else torch.empty(0))


@torch.no_grad()
def new_case_params(model, X_new, y_new, rule: str, mem: int) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """(bias [k], glocal row [k, S], info) of new cases. ``mean``: mean bias and mean glocal row of the stored cases
    of the same class (classification; all cases when the class has none, counted) or of all cases (regression).
    ``nearest``: the mean bias and mean glocal row of the stored cases tied at the minimum learned distance (equal to
    copying the nearest case when it is unique; order-independent otherwise), with tie diagnostics."""
    n = model.case_count()
    b = model.biases[:n].detach()
    G = model.glocal_weights[:n].detach()
    k = len(X_new)
    cls = model.task_type == "classification"
    info: dict = {}
    if rule == "mean":
        if cls:
            stored = model.labels[:n].argmax(1)
            yk = y_new.long().view(-1)
            bias, g, fb = torch.empty(k, dtype=b.dtype), torch.empty(k, G.shape[1], dtype=G.dtype), 0
            for c in yk.unique():
                tgt, sel = yk == c, stored == c
                if sel.any():
                    bias[tgt], g[tgt] = b[sel].mean(), G[sel].mean(0)
                else:
                    bias[tgt], g[tgt] = b.mean(), G.mean(0)
                    fb += int(tgt.sum())
            info["fallback_cases"] = fb
        else:
            bias, g = b.mean().expand(k).clone(), G.mean(0).expand(k, -1).clone()
    elif rule == "nearest":
        sets, dist = nearest_stored(model, X_new, mem)
        bias = torch.stack([b[t].mean() for t in sets]) if k else torch.empty(0, dtype=b.dtype)
        g = torch.stack([G[t].mean(0) for t in sets]) if k else torch.empty(0, G.shape[1], dtype=G.dtype)
        sizes = np.array([len(t) for t in sets])
        nan = float("nan")
        info["dist_median"] = float(dist.double().median()) if k else nan
        info["tied_row_share"] = float((sizes > 1).mean()) if k else nan
        info["zero_dist_row_share"] = float((dist == 0).double().mean()) if k else nan
        info["max_ties"] = int(sizes.max()) if k else 0
        info["mean_ties"] = float(sizes.mean()) if k else nan
        info["distinct_sources"] = int(torch.cat(sets).unique().numel()) if k else 0
        info["distinct_source_sets"] = len({tuple(sorted(t.tolist())) for t in sets})
        if cls:
            stored = model.labels[:n].argmax(1)
            yk = y_new.long().view(-1)
            info["same_label_share"] = float(np.mean([float((stored[t] == yk[j]).double().mean())
                                                              for j, t in enumerate(sets)])) if k else nan
    else:
        raise ValueError(rule)
    return bias, g, info


@torch.no_grad()
def with_inserted_cases(model, X_new, y_new, bias, glocal):
    """A copy of ``model`` whose case base holds its cases plus the new rows (appended slots, new stable ids), with
    the given biases and glocal rows; every learned parameter is unchanged and nothing is trained."""
    import torch.nn as nn
    n = model.case_count()
    if n != model.case_capacity():
        raise ValueError("expected a full case buffer")
    k = len(X_new)
    m = copy.deepcopy(model)
    if model.task_type == "classification":
        lab = torch.nn.functional.one_hot(y_new.long().view(-1), num_classes=model.labels.shape[1])
    else:
        lab = y_new.view(-1, 1)
    m._buffers["cases"] = torch.cat([model.cases, X_new.to(model.cases.dtype)])
    m._buffers["labels"] = torch.cat([model.labels, lab.to(model.labels.dtype)])
    m.biases = nn.Parameter(torch.cat([model.biases.detach(), bias.to(model.biases.dtype)]), requires_grad=False)
    m.negative_weights = nn.Parameter(torch.cat([model.negative_weights.detach(),
                                                 torch.ones(k, dtype=model.negative_weights.dtype)]),
                                      requires_grad=False)
    m.glocal_weights = nn.Parameter(torch.cat([model.glocal_weights.detach(), glocal.to(model.glocal_weights.dtype)]),
                                    requires_grad=False)
    nxt = int(model.next_case_id.item())
    m._buffers["case_ids"] = torch.cat([model.case_ids, torch.arange(nxt, nxt + k, dtype=model.case_ids.dtype)])
    m.next_case_id.fill_(nxt + k)
    m.set_active_case_count(n + k)
    m._invalidate_case_cache()
    return m.eval()


def removal_masks(n: int, m: int, seed: int, repeats: int = REMOVE_REPEATS) -> list[np.ndarray]:
    """Case masks with ``m`` training cases removed, ``default_rng([seed, INSERT_SALT, repeat])``."""
    out = []
    for r in range(repeats):
        drop = np.random.default_rng([seed, INSERT_SALT, r]).choice(n, m, replace=False)
        mask = np.ones(n, dtype=bool)
        mask[drop] = False
        out.append(mask)
    return out


def removal_count(n: int, fraction: float = REMOVE_FRACTION) -> int:
    """insert2's removal control: floor(fraction * n) cases, never more than n // 3 (so at least two thirds stay)."""
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError(f"remove fraction must lie in [0, 1], got {fraction!r}")
    return int(min(math.floor(float(fraction) * n + 1e-9), n // 3))


def size_fields(n: int, k: int, m: int) -> dict:
    """Case base size, inserted and removed counts, the two ratios and the flag of a validation set that is not
    smaller than the case base (such units are kept out of the main pooled rows of the report)."""
    return {"n_cases": n, "n_inserted": k, "n_removed": m, "insert_ratio": k / n if n else float("nan"),
            "remove_ratio": m / n if n else float("nan"), "val_not_smaller": bool(k >= n)}


def _metrics(prefix: str, s: dict) -> dict:
    return {f"{prefix}_{k}": v for k, v in s.items() if k != "out"}


def insert_measure(model, data, seed: int, mem: int, remove_fraction: float | None = None) -> dict:
    """(a) recorded case base, (b) + validation rows per rule, (c) random removal, on test. ``remove_fraction``
    None is the recorded ``insert`` rule (m = min(n_val, n - 1), the meaning of the recorded lines); a number is
    ``insert2``'s rule (``removal_count``)."""
    cls = model.task_type == "classification"
    n, k = model.case_count(), len(data.y_val)
    Xt, yt = data.X_test, data.y_test
    a = score(model, Xt, yt, mem)
    line = {"n_cases": n, "n_inserted": k, **_metrics("a", a)}
    for rule in RULES:
        bias, g, info = new_case_params(model, data.X_val, data.y_val, rule, mem)
        mb = with_inserted_cases(model, data.X_val, data.y_val, bias, g)
        sb = score(mb, Xt, yt, mem)
        keep = torch.cat([torch.ones(n, dtype=torch.bool), torch.zeros(k, dtype=torch.bool)])
        ident = float((score(mb, Xt, yt, mem, case_mask=keep)["out"] - a["out"]).abs().max())
        if ident > IDENTITY_TOL:
            raise AssertionError(f"enlarged model without its new cases differs from the recorded one by {ident:.3g}")
        line.update({**_metrics(f"b_{rule}", sb), **{f"b_{rule}_{x}": v for x, v in info.items()},
                     f"b_{rule}_identity_diff": ident,
                     f"b_{rule}_changed_queries": int((sb["out"].argmax(1) != a["out"].argmax(1)).sum()) if cls else
                     int(((sb["out"] - a["out"]).abs() > 1e-9).sum())})
        del mb
    if remove_fraction is None:
        m = min(k, n - 1)
        line["removal_rule"] = "min(n_val, n - 1)"
    else:
        m = removal_count(n, remove_fraction)
        line.update(removal_rule="fraction", remove_fraction=float(remove_fraction))
    reps = [score(model, Xt, yt, mem, case_mask=torch.from_numpy(mask)) for mask in removal_masks(n, m, seed)]
    line.update(size_fields(n, k, m))
    line["c_err_reps"] = [r["err"] for r in reps]
    line["c_err"] = float(np.mean(line["c_err_reps"]))
    if cls:
        line["c_nll_reps"] = [r["nll"] for r in reps]
        line["c_nll"] = float(np.mean(line["c_nll_reps"]))
        line["c_wrong"] = float(np.mean([r["wrong"] for r in reps]))
    return line


# --------------------------------------------------------------------------- jobs (shared)


def job_path(out: Path, part: str, task: dict, seed: int) -> Path:
    return out / part / "units" / f"{task['folder']}__s{seed}.jsonl"


def read_lines(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.is_file() else []


def job_done(path: Path, pairs=None, redo_pairrf: bool = False, match: dict | None = None) -> bool:
    """Every line carries this TOOL_VERSION with status ok/skipped, and the file holds every requested (arm, model)
    pair (``pairs``; None = no pair requirement). ``redo_pairrf``: a timing line whose pair-RF row is not ``ok``
    counts as not done (rerun once pair-RF units have arrived). ``match``: every ok line must carry these values
    (insert2: the removal fraction)."""
    lines = read_lines(path)
    if not lines or not all(x.get("tool_version") == TOOL_VERSION and x.get("status") in ("ok", "skipped")
                            for x in lines):
        return False
    if match and any(x.get(k) != v for x in lines if x.get("status") == "ok" for k, v in match.items()):
        return False
    if pairs is not None and not set(pairs) <= {(x.get("arm"), x.get("model")) for x in lines}:
        return False
    if redo_pairrf and any(r.get("kind") == "pair_rf" and r.get("pairrf_status") != "ok"
                           for x in lines if x.get("status") == "ok" for r in x.get("rows", [])):
        return False
    return True


def merge_lines(path: Path, new: list[dict]) -> list[dict]:
    """``new`` plus the current-version lines already in ``path`` for (arm, model) pairs that ``new`` does not
    hold, so a run with fewer arms or models never drops the other pairs' lines."""
    got = {(x["arm"], x["model"]) for x in new}
    old = [x for x in read_lines(path) if x.get("tool_version") == TOOL_VERSION and (x.get("arm"), x.get("model"))
           not in got]
    return old + new


def write_lines(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(x, default=float) + "\n" for x in lines))
    tmp.replace(path)


def code_commit() -> str:
    return ap.code_commit()


def unit_lines(root, task, seed, arms, mem, measure, part, models=MODELS):
    """One line per (arm, model): loader, checks, then ``measure(model, data, meta, bias_init, recorded)``."""
    commit = code_commit()
    lines = []
    for arm in arms:
        units = arm_units(root, task, seed, arm, mem)
        for mname in models:
            line = {"part": part, "study": STUDY, "arm": arm, "model": mname, "task": task["folder"],
                    "task_type": task["task_type"], "seed": seed, "tool_version": TOOL_VERSION, "commit": commit,
                    "status_label": STATUS}
            t0 = time.time()
            if units is None:
                line.update(status="missing", reason="unit folder not in the run root")
                lines.append(line)
                continue
            meta, load = units[mname]
            try:
                model, data, _, bias_init, recorded, info = load()
                line.update(info, row_unit=meta["row_unit"], n_train=int(len(data.y_train)),
                            n_val=int(len(data.y_val)), n_test=int(len(data.y_test)))
                line.update(verify(model, data, recorded, mem))
                line.update(measure(model, data, meta, bias_init, recorded))
                line["status"] = "ok"
            except Skip as exc:
                line.update(status="skipped", reason=str(exc))
            except Exception as exc:  # noqa: BLE001
                line.update(status="error", error=repr(exc)[:500])
            line["seconds"] = round(time.time() - t0, 2)
            line["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
            print(f"{part} {arm} {task['folder']} s{seed} {mname}: {line['status']} {line['seconds']}s "
                  f"rss {line['peak_rss_mb']} MB", flush=True)
            lines.append(line)
    return lines


def insert_job(root, task, seed, arms, out, mem, part: str = "insert", remove_fraction: float | None = None):
    """``insert`` (recorded rule, ``remove_fraction`` None) or ``insert2`` (fixed-fraction removal control)."""
    if (part == "insert") != (remove_fraction is None):
        raise ValueError("part insert uses the recorded removal rule; insert2 needs a removal fraction")

    def measure(model, data, meta, bias_init, recorded):
        return insert_measure(model, data, seed, mem, remove_fraction=remove_fraction)
    return unit_lines(root, task, seed, arms, mem, measure, part)


# --------------------------------------------------------------------------- timing


def _status_kb(field: str) -> int | None:
    try:
        for ln in Path("/proc/self/status").read_text().splitlines():
            if ln.startswith(field + ":"):
                return int(ln.split()[1])
    except OSError:
        return None
    return None


def peak_delta_mb(fn) -> float | None:
    """Resident-memory peak of ``fn()`` above the resident size before it (Linux: VmHWM reset through
    /proc/self/clear_refs); None where the peak cannot be reset."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        return None
    before = _status_kb("VmRSS")
    fn()
    hwm = _status_kb("VmHWM")
    if before is None or hwm is None:
        return None
    return max(0.0, (hwm - before) / 1024)


@torch.no_grad()
def predict(model, X, chunk: int):
    """Retrieval prediction as ``core.evaluate`` computes it (probabilities / values), in chunks of ``chunk``."""
    outs = []
    for s in range(0, len(X), chunk):
        r = model.retrieve(X[s:s + chunk], exclude_identical=False)
        f = r["weights"] @ model.labels[r["case_indices"]].float()
        if model.task_type == "classification":
            f = f / f.sum(1, keepdim=True).clamp_min(1e-12)
        outs.append(f)
    return torch.cat(outs)


def time_calls(fn, inputs, repeats: int, warmup: int) -> list[float]:
    """Seconds of each call ``fn(x)`` for x in inputs, ``repeats`` passes after ``warmup`` untimed passes; returns
    the per-pass medians."""
    for _ in range(warmup):
        for x in inputs:
            fn(x)
    meds = []
    for _ in range(repeats):
        ts = []
        for x in inputs:
            t0 = time.perf_counter()
            fn(x)
            ts.append(time.perf_counter() - t0)
        meds.append(float(np.median(ts)))
    return meds


def query_sets(X, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """(single-query rows [SINGLE_QUERIES], a batch of BATCH rows) from X, seeded; rows repeat when X is smaller."""
    perm = np.random.default_rng([seed, TIMING_SALT]).permutation(len(X))
    single = torch.as_tensor(perm[:SINGLE_QUERIES])
    batch = torch.as_tensor(np.resize(perm, BATCH))
    return X[single], X[batch]


@torch.no_grad()
def explanation_size(model, X, mem: int) -> dict:
    """Cases needed to hold 50% / 90% of each query's retrieval mass (weights sorted, smallest count reaching it)."""
    c50, c90 = [], []
    for s in range(0, len(X), _batch(model, mem)):
        w = model.retrieve(X[s:s + _batch(model, mem)], exclude_identical=False)["weights"].double()
        ws = w.sort(1, descending=True).values
        cum = ws.cumsum(1) / ws.sum(1, keepdim=True)
        for thr, acc in ((0.5, c50), (0.9, c90)):
            acc.append(((cum < thr - 1e-12).sum(1) + 1).clamp_max(w.shape[1]))
    c50, c90 = torch.cat(c50).double().numpy(), torch.cat(c90).double().numpy()
    return {"mass50_median": float(np.median(c50)), "mass50_mean": float(c50.mean()),
            "mass90_median": float(np.median(c90)), "mass90_mean": float(c90.mean()),
            "mass90_p90": float(np.quantile(c90, 0.9))}


def subsample(model, fraction: float, seed: int):
    """A copy whose case base is a seeded subsample of ``ceil(fraction n)`` stored cases (at least 2)."""
    n = model.case_count()
    k = max(2, min(n, math.ceil(fraction * n)))
    if k == n:
        return copy.deepcopy(model).eval()
    keep = np.sort(np.random.default_rng([seed, TIMING_SALT, int(round(fraction * 100))]).choice(n, k, replace=False))
    m = copy.deepcopy(model)
    m.compact_cases(torch.as_tensor(keep))
    return m.eval()


def timing_row(model, X, seed: int, repeats: int, warmup: int, mem: int) -> dict:
    n, D = model.case_count(), ap._feat_dim(model)
    chunk = min(BATCH, _batch(model, mem))
    xs, xb = query_sets(X, seed)
    singles = time_calls(lambda x: predict(model, x, chunk), [xs[i:i + 1] for i in range(len(xs))], repeats, warmup)
    batches = time_calls(lambda x: predict(model, x, chunk), [xb], repeats, warmup)
    row = {"n_cases": n, "feat_dim": D, "batch_chunk": chunk, "n_single_queries": len(xs),
           "single_ms_median": 1e3 * float(np.median(singles)), "single_ms_min": 1e3 * float(np.min(singles)),
           "batch256_ms_median": 1e3 * float(np.median(batches)),
           "batch256_per_query_us": 1e6 * float(np.median(batches)) / BATCH,
           "single_peak_mb": peak_delta_mb(lambda: predict(model, xs[:1], chunk)),
           "batch256_peak_mb": peak_delta_mb(lambda: predict(model, xb, chunk)),
           "batch_tensor_mb_estimate": 3 * 4 * chunk * n * D / 2 ** 20}
    row.update(explanation_size(model, X, mem))
    return row


def adapter_part(r, labels_all, context) -> dict:
    """The pair-RF prediction inputs of ``allcase_pair_adapter.build_context`` from one retrieval output."""
    K = int(context["K"])
    w = r["weights"]
    labels = labels_all[r["case_indices"]]
    p0_all = w @ labels
    if context["task_type"] == "classification":
        p0_all = p0_all / p0_all.sum(1, keepdim=True).clamp_min(1e-12)
    wk, ik = w.topk(K, dim=1)
    idx = r["case_indices"][ik].cpu().numpy()
    w_raw = wk.double().cpu().numpy()
    weights = w_raw / w_raw.sum(1, keepdims=True)
    qz = ((r["query_features"].cpu().numpy() - context["feature_mean"]) / context["feature_std"]).astype(np.float32)
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    return {"query_z": qz, "indices": idx, "w_raw": w_raw, "total": w.double().sum(1).cpu().numpy(),
            "p0_all": p0_all.double().cpu().numpy(), "weights": weights,
            "p0": (weights[..., None] * targets[idx]).sum(1)}


def adapter_step(forest, context, mode: str, r, labels_all):
    from model.t1 import allcase_pair_adapter as adapter
    return adapter.predict_modes(forest, context, adapter_part(r, labels_all, context))[mode]


def pairrf_sources(root: Path, task: dict, seed: int, arm_model: str, study: str):
    """(forest, context, mode, recorded test predictions, info) of the recorded pair-RF unit of this (task, seed);
    None when its units are not in the run root."""
    import t1_allcase_pair_rf as pr
    from model.t1 import records
    parm = "core" if arm_model == "core" or task["stem"] in pr.NO_F else "F"
    ctx = pr.try_unit(pr.ukey(study, task["stem"], f"ctx_{parm}", seed), root)
    ev = pr.try_unit(pr.ukey(study, task["stem"], f"{parm}_eval", seed), root)
    if ctx is None or ev is None:
        return None
    row = records.record(ev, "row")
    cand = pr.try_unit(pr.ukey(study, task["stem"], f"{parm}_{row['selected_candidate']}", seed), root)
    if cand is None:
        return None
    forest = records.unpack(cand.load_state("model"))
    context = pr.numpy_state(ctx.load_state("context"))
    recorded = pr.numpy_state(ev.load_state("test_predictions"))
    return forest, context, row["selected_mode"], recorded, {"pairrf_arm": parm, "pairrf_unit": ev.info.run_id,
                                                             "pairrf_candidate": row["selected_candidate"]}


@torch.no_grad()
def pairrf_row(model, data, src, seed: int, repeats: int, warmup: int, mem: int) -> dict:
    """Added per-query cost of the pair-RF adapter on the K anchors (retrieval output given, not timed), with a
    check that it reproduces the recorded test predictions of the selected unit on the timed rows."""
    forest, context, mode, recorded, info = src
    labels_all = model.labels.float()
    chunk = min(BATCH, _batch(model, mem))
    xs, xb = query_sets(data.X_test, seed)
    rs = [model.retrieve(xs[i:i + 1], exclude_identical=False) for i in range(len(xs))]
    rb = model.retrieve(xb[:chunk], exclude_identical=False)
    first = data.X_test[:chunk]
    got = adapter_step(forest, context, mode, model.retrieve(first, exclude_identical=False), labels_all)
    diff = float(np.abs(np.asarray(got) - np.asarray(recorded["final"])[:len(first)]).max())
    singles = time_calls(lambda r: adapter_step(forest, context, mode, r, labels_all), rs, repeats, warmup)
    batches = time_calls(lambda r: adapter_step(forest, context, mode, r, labels_all), [rb], repeats, warmup)
    return {**info, "pairrf_mode": mode, "K": int(context["K"]), "n_cases": model.case_count(),
            "pairrf_test_pred_max_abs_diff": diff, "batch_rows": int(len(xb[:chunk])),
            "single_ms_median": 1e3 * float(np.median(singles)),
            "batch_per_query_us": 1e6 * float(np.median(batches)) / len(xb[:chunk])}


def timing_job(root, task, seed, out, mem, repeats, warmup, models, pairrf_study):
    torch.set_num_threads(1)

    def measure(model, data, meta, bias_init, recorded):
        rows = []
        for f in FRACTIONS:
            sub = subsample(model, f, seed)
            rows.append({"kind": "retrieval", "fraction": f, "loadavg_1m": os.getloadavg()[0],
                         **timing_row(sub, data.X_test, seed, repeats, warmup, mem)})
            del sub
        pr_row = {"kind": "pair_rf", "fraction": 1.0, "loadavg_1m": os.getloadavg()[0]}
        try:
            src = pairrf_sources(root, task, seed, meta["model"], pairrf_study)
        except Exception as exc:  # noqa: BLE001
            src, pr_row["pairrf_error"] = None, repr(exc)[:300]
        if src is None:
            pr_row["pairrf_status"] = "missing" if "pairrf_error" not in pr_row else "error"
        else:
            try:
                pr_row.update(pairrf_status="ok", **pairrf_row(model, data, src, seed, repeats, warmup, mem))
            except Exception as exc:  # noqa: BLE001  (keeps the retrieval rows of this line)
                pr_row.update(pairrf_status="error", pairrf_error=repr(exc)[:300])
        rows.append(pr_row)
        return {"rows": rows, "repeats": repeats, "warmup": warmup, "torch_threads": torch.get_num_threads(),
                "cbcdh": "not measured (declared)"}
    return unit_lines(root, task, seed, ["allcaseF"], mem, measure, "timing", models=models)


# --------------------------------------------------------------------------- zebra


def core_best_epoch(history: list[dict]) -> tuple[int, float]:
    """The best epoch ``core.train_retrieval`` keeps: first strict (1e-9) minimum of the validation loss, restarted
    after a checkpoint that changed the state (then the post-checkpoint validation loss counts)."""
    best, ep = math.inf, -1
    for rec in history:
        v = rec["val_loss"]
        if rec.get("checkpoint_state_changed"):
            best, ep = math.inf, -1
            v = rec.get("val_loss_after_checkpoint", v)
        if v < best - 1e-9:
            best, ep = v, int(rec["epoch"])
    return ep, best


def history_summary(core_hist: list[dict], sync_hist: list[dict] | None, row: dict | None,
                    tr_best: int | None) -> dict:
    """Curves and selection of one unit: core (all models), sync stage (F)."""
    be, bv = core_best_epoch(core_hist)
    by = {int(r["epoch"]): r for r in core_hist}
    o = {"core_epochs_run": len(core_hist), "core_best_epoch": be, "core_best_epoch_recorded": tr_best,
         "core_best_val_loss": bv, "core_val_metric_epoch1": float(core_hist[0]["val_metric"]) if core_hist else None,
         "core_val_metric_best": float(by[be]["val_metric"]) if be in by else None,
         "core_val_metric_max": max(float(r["val_metric"]) for r in core_hist) if core_hist else None,
         "core_curve": [[int(r["epoch"]), float(r["train_loss"]), float(r["val_loss"]), float(r["val_metric"])]
                        for r in core_hist]}
    o["core_best_early"] = bool(be >= 0 and be <= max(1, 0.1 * len(core_hist)))
    # defined only for a best epoch above 1 (at epoch 1 it would compare epoch 1 with itself)
    o["core_best_no_val_gain"] = (bool(o["core_val_metric_best"] <= o["core_val_metric_epoch1"])
                                  if be > 1 and o["core_val_metric_best"] is not None else None)
    o["core_run_val_gain"] = (o["core_val_metric_max"] - o["core_val_metric_epoch1"]) if core_hist else None
    if sync_hist is not None:
        sb = int(row["sync_best_epoch"]) if row and row.get("sync_best_epoch") is not None else None
        sy = {int(r["epoch"]): r for r in sync_hist}
        o.update(sync_epochs_run=len(sync_hist), sync_best_epoch=sb,
                 sync_best_val_L_post=row.get("best_val_L_post") if row else None,
                 sync_val_err_pre_epoch0=row.get("sync_val_err_pre_epoch0") if row else None,
                 sync_val_err_pre_best=float(sy[sb]["val_err_pre"]) if sb in sy else None,
                 sync_val_err_pre_min=min(float(r["val_err_pre"]) for r in sync_hist) if sync_hist else None,
                 sync_phases={p: sum(r.get("phase") == p for r in sync_hist)
                              for p in sorted({str(r.get("phase")) for r in sync_hist})},
                 sync_curve=[[int(r["epoch"]), str(r.get("phase")), float(r["L_pre"]), float(r["val_L_pre"]),
                              float(r["val_L_post"]), float(r["val_err_pre"]), float(r["val_err_post"])]
                             for r in sync_hist])
        o["sync_best_early"] = bool(sb is not None and sb <= max(1, 0.1 * len(sync_hist)))
    return o


@torch.no_grad()
def predicted_classes(model, X, qids, mem: int) -> np.ndarray:
    preds = []
    for s in range(0, len(X), _batch(model, mem)):
        q = None if qids is None else qids[s:s + _batch(model, mem)]
        r = model.retrieve(X[s:s + _batch(model, mem)], exclude_identical=False, query_case_ids=q)
        preds.append((r["weights"] @ model.labels[r["case_indices"]].float()).argmax(1))
    return torch.cat(preds).cpu().numpy()


def distribution(a: np.ndarray, C: int) -> list[int]:
    return np.bincount(np.asarray(a, dtype=np.int64), minlength=C).tolist()


def zebra_measure(model, data, bias_init, mem: int) -> dict:
    """Predicted vs true class distributions, learned-parameter statistics and the probe's collapse shares."""
    n = model.case_count()
    C = int(model.labels.shape[1])
    streams = {"train": (model.cases[:n], data.y_train, model.active_case_ids()), "val": (data.X_val, data.y_val, None),
               "test": (data.X_test, data.y_test, None)}
    o: dict = {"n_classes": C}
    for s, (X, y, q) in streams.items():
        p = predicted_classes(model, X, q, mem)
        yt = y.cpu().numpy().astype(np.int64)
        o[f"{s}_pred_dist"], o[f"{s}_true_dist"] = distribution(p, C), distribution(yt, C)
        o[f"{s}_err"] = float((p != yt).mean())
        o[f"{s}_pred_major_share"] = max(o[f"{s}_pred_dist"]) / len(p)
        o[f"{s}_true_major_share"] = max(o[f"{s}_true_dist"]) / len(yt)
        o[f"{s}_degenerate"] = bool(o[f"{s}_pred_major_share"] >= DEGENERATE_SHARE)
    pr = ap.probe_model(model, streams, bias_init=bias_init, mem_bytes=mem)
    for k in ("tau", "top_k", "masked", "m3_S", "m3_D", "m3_w_neg_entry_share", "m3_cases_any_neg_share",
              "m3_w_min_over_mean", "m3_G_neg_share", "m3_F_neg_share", "test_m3_top1_collapsed_share",
              "train_m3_top1_collapsed_share", "test_m3_collapsed_share", "test_pairs_dup", "test_neff_median",
              "train_neff_median", "m4_unexposed_share"):
        o[k] = pr.get(k)
    b = model.biases[:n].detach().double().cpu().numpy()
    stored = model.labels[:n].argmax(1).cpu().numpy()
    o.update(bias_init=None if bias_init is None else float(bias_init), bias_mean=float(b.mean()),
             bias_std=float(b.std()), bias_min=float(b.min()), bias_q50=float(np.median(b)), bias_max=float(b.max()),
             bias_mean_by_class=[float(b[stored == c].mean()) if (stored == c).any() else None for c in range(C)])
    W = ap.effective_feature_weights(model).double().cpu().numpy()
    o["W_feature_mean"] = W.mean(0).tolist()
    o["W_feature_neg_share"] = (W < 0).mean(0).tolist()
    return o


def zebra_job(root, task, seed, arms, out, mem):
    from model.common.tracking import load_run
    from model.t1 import records
    import t1_faithfulness as tf

    def measure_for(arm):
        def measure(model, data, meta, bias_init, recorded):
            base = root / "t1" / STUDY / f"{arm}_20261126" / task["folder"]
            core_unit = load_run(base / "_core__tuned" / f"s{seed}", arrays=False)
            hist = records.unordered(core_unit.record("history"))
            tr = records.unpack(core_unit.load_state("objects")).get("tr")
            sync, row = None, None
            if meta["model"] == "F":
                rec = tf.unit_records(base / meta["row_unit"] / f"s{seed}", ["row", "history"])
                row = rec.get("row")
                h = records.unordered(rec["history"]) if "history" in rec else {}
                sync = h.get("sync")
            o = history_summary(hist["core"], sync, row, None if tr is None else int(tr.best_epoch))
            o["recorded_test_err"] = 1.0 - float(recorded["metric"])  # pre-adaptation (test_accuracy_pre) for F
            o["failing"] = bool(o["recorded_test_err"] > FAIL_ERR)
            if row is not None:
                o["tau_task"] = row.get("tau_task")
                post = row.get("test_accuracy_post")
                o["recorded_test_err_post"] = None if post is None else 1.0 - float(post)
            o.update(zebra_measure(model, data, bias_init, mem))
            return o
        return measure
    lines = []
    for arm in arms:
        lines += unit_lines(root, task, seed, [arm], mem, measure_for(arm), "zebra")
    return lines


# --------------------------------------------------------------------------- dump commands


def run_root(a) -> Path:
    from model.common.tracking import runs_root
    return Path(a.root) if a.root else runs_root()


def cmd_job(a):
    root, mem, out = run_root(a), int(a.mem_mb) << 20, Path(a.out)
    tasks = resolve_tasks(a.tasks or {"insert": [], "insert2": [], "timing": list(TIMING_TASKS),
                                      "zebra": list(ZEBRA_TASKS)}[a.cmd]
                          or ap.list_tasks(root, STUDY, ["allcaseF"]))
    fraction = getattr(a, "remove_fraction", None) if a.cmd == "insert2" else None
    if a.cmd == "insert2":
        removal_count(3, fraction)  # range check before any job
        if abs(fraction - REMOVE_FRACTION) > 1e-12 and Path(a.out) == OUT:
            raise SystemExit("insert2 with a non-default --remove-fraction needs its own --out (one fraction per "
                             "output tree)")
    torch.set_num_threads(1)
    for task in tasks:
        if task["task_type"] != "classification" and a.cmd == "zebra":
            raise SystemExit(f"zebra takes classification tasks, not {task['stem']}")
        for seed in a.seeds:
            dest = job_path(out, a.cmd, task, int(seed))
            pairs = ([("allcaseF", m) for m in a.models] if a.cmd == "timing" else
                     [(arm, m) for arm in a.arms for m in MODELS])
            match = {"remove_fraction": float(fraction)} if a.cmd == "insert2" else None
            if not a.force and job_done(dest, pairs, redo_pairrf=a.cmd == "timing" and a.redo_pairrf, match=match):
                print(f"[done] {dest}", flush=True)
                continue
            if a.cmd in INSERT_PARTS:
                lines = insert_job(root, task, int(seed), a.arms, out, mem, part=a.cmd, remove_fraction=fraction)
            elif a.cmd == "timing":
                lines = timing_job(root, task, int(seed), out, mem, a.repeats, a.warmup, tuple(a.models),
                                   a.pairrf_study)
            else:
                lines = zebra_job(root, task, int(seed), a.arms, out, mem)
            write_lines(dest, merge_lines(dest, lines))
            print(f"wrote {dest}", flush=True)


# --------------------------------------------------------------------------- reports


def load_lines(out: Path, part: str):
    import pandas as pd
    files = sorted((out / part / "units").glob("*.jsonl"))
    lines = [json.loads(x) for p in files for x in p.read_text().splitlines() if x.strip()]
    if not lines:
        raise SystemExit(f"no {part} lines under {out / part / 'units'}")
    return pd.DataFrame(lines)


def _f(x, nd=4):
    return ap._f(x, nd)


def _md(df, cols, nd=4):
    return ap._md(df, cols, nd)


def _i(x):
    try:
        return str(int(x)) if x is not None and not (isinstance(x, float) and math.isnan(x)) else "-"
    except (TypeError, ValueError):
        return str(x)


def gmr(pairs) -> tuple[float, int, int]:
    """Geometric mean of b / a over pairs with both > 0; (value, pairs used, pairs dropped)."""
    logs = [math.log(b / a) for a, b in pairs if a > 0 and b > 0]
    return (math.exp(sum(logs) / len(logs)) if logs else float("nan")), len(logs), len(pairs) - len(logs)


def wilcoxon(d) -> tuple[float, int]:
    """(two-sided p, n nonzero) of the signed-rank test (zero_method wilcox); NaN when fewer than 2 nonzero."""
    from scipy import stats
    d = np.asarray(d, float)
    nz = int(np.count_nonzero(d))
    if nz < 2:
        return float("nan"), nz
    return float(stats.wilcoxon(d, alternative="two-sided", zero_method="wilcox").pvalue), nz


def wtl(d, ties) -> dict:
    """W = b better (d < 0), L = worse; ``ties`` marks exact ties (bool array)."""
    d, ties = np.asarray(d, float), np.asarray(ties, bool)
    w = int(((d < 0) & ~ties).sum())
    lo = int(((d > 0) & ~ties).sum())
    return {"W": w, "T": len(d) - w - lo, "L": lo}


def insert_compare(ok, arm, model, tt, col_b, col_a="a_err", wrong_b=None, wrong_a="a_wrong", min_seeds=len(SEEDS)):
    """Pooled comparison of column b against a over tasks with every seed ok (3-seed means), plus W/T/L over units."""
    s = ok[(ok.arm == arm) & (ok.model == model) & (ok.task_type == tt)]
    full = s.groupby("task").seed.nunique()
    s = s[s.task.isin(full[full >= min_seeds].index)]
    if not len(s):
        return None
    cls = tt == "classification"
    g = s.groupby("task")
    ea, eb = g[col_a].mean(), g[col_b].mean()
    d = eb - ea
    if cls and wrong_b is not None:
        ties_t = (g[wrong_b].sum() == g[wrong_a].sum()).values
        ties_u = (s[wrong_b] == s[wrong_a]).values
    else:
        ties_t, ties_u = (d.abs() <= REG_TIE).values, ((s[col_b] - s[col_a]).abs() <= REG_TIE).values
    gm, used, dropped = gmr(list(zip(ea.values, eb.values)))
    p, nz = wilcoxon(d.values)
    out = {"arm": arm, "model": model, "task_type": tt, "b": col_b, "tasks": len(ea), "units": len(s),
           "a_mean": float(ea.mean()), "b_mean": float(eb.mean()), "d_mean": float(d.mean()),
           **{f"task_{k}": v for k, v in wtl(d.values, ties_t).items()},
           **{f"unit_{k}": v for k, v in wtl((s[col_b] - s[col_a]).values, ties_u).items()},
           "gmr": gm, "gmr_tasks": used, "gmr_dropped": dropped, "wilcoxon_p": p, "wilcoxon_n": nz}
    return out


def holm_adjust(p: dict) -> dict:
    """Holm step-down adjusted p values over the finite entries of ``p`` (NaN entries stay NaN)."""
    keys = sorted((k for k, v in p.items() if isinstance(v, float) and math.isfinite(v)), key=lambda k: (p[k], str(k)))
    out, run = {k: float("nan") for k in p}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (len(keys) - i) * p[k]))
        out[k] = run
    return out


def flag_large_val(ok):
    """Per line: True when its task has a unit whose inserted (validation) set is not smaller than its case base
    (n_inserted >= n_cases); False everywhere when the lines carry no sizes."""
    import pandas as pd
    if not len(ok) or "n_cases" not in ok or "n_inserted" not in ok:
        return pd.Series(False, index=ok.index)
    unit = (pd.to_numeric(ok.n_inserted, errors="coerce") >= pd.to_numeric(ok.n_cases, errors="coerce")).fillna(False)
    bad = set(ok.loc[unit, "task"])
    return ok.task.isin(bad)


REMOVAL_TEXT = {
    "insert": "(c) m = min(n_val, n - 1) random training cases removed (the recorded rule: on capped transfer tasks "
              "whose validation set is larger than the case base this leaves very few cases; read `remove_ratio`)",
    "insert2": "(c) m = min(floor(f n), n // 3) random training cases removed (f = `remove_fraction`, default 1/3), "
               "a fixed share of the case base independent of the validation size",
}


def report_insert(out: Path, min_seeds: int = len(SEEDS), part: str = "insert"):
    import pandas as pd
    if part not in INSERT_PARTS:
        raise ValueError(part)
    df = load_lines(out, part).drop_duplicates(["arm", "task", "seed", "model"], keep="last")
    d = out / part
    df.drop(columns=[c for c in ("c_err_reps", "c_nll_reps") if c in df]).sort_values(
        ["arm", "model", "task_type", "task", "seed"]).to_csv(d / "units.csv", index=False)
    ok = df[df.status == "ok"].copy()
    if len(ok) and {"n_cases", "n_inserted", "n_removed"} <= set(ok):
        for c in ("n_cases", "n_inserted", "n_removed"):
            ok[c] = pd.to_numeric(ok[c], errors="coerce")
        ok["insert_ratio"] = ok.n_inserted / ok.n_cases
        ok["remove_ratio"] = ok.n_removed / ok.n_cases
    ok["large_val_task"] = flag_large_val(ok)
    md = [f"# Insert ({part}): adding solved cases without retraining (recorded all-case units)", "",
          f"Status: {STATUS}. Generated by `tools/t1_paper_extras.py report --part {part}` from `units/` (read from "
          "runs/ only; nothing trained). Definitions: `configs/t1/paper_extras_20261206/DECLARATION.md`.", "",
          "(a) recorded case base; (b) + the validation rows as new cases (rule `mean` or `nearest` for their bias and "
          f"glocal row); {REMOVAL_TEXT[part]}; 5 seeded repeats, mean. Error = 1 - accuracy or standardized RMSE on "
          "the "
          "test split; NLL = the recorded loss (class-mass NLL). No reference with retraining exists in this tool. "
          "The inserted count is the validation size, NOT a fixed share of the case base: see the size table "
          "(`insert_ratio` = n_inserted / n_cases ranges from about 0.3 on uncapped tasks to above 1 on capped "
          "transfer tasks).", "",
          "Caveat: the validation rows steered early stopping and checkpoint selection of the recorded models, so (b) "
          "is optimistic for the model's fit to those rows; their labels were never cases before. The clean version "
          "(train on 70% of the training rows, insert the other 30%) is study insert_clean_20261207_r760 "
          "(`tools/t1_insert_clean.py`).", ""]
    comp = df.groupby(["arm", "model", "status"]).size().unstack(fill_value=0).reset_index()
    md += ["## Completeness", ""] + _md(comp, list(comp.columns), 0) + [""]
    bad = df[df.status != "ok"]
    for _, r in bad.iterrows():
        md.append(f"- {r.arm} {r.task} s{r.seed} {r.model}: {r.status} {str(r.get('reason') or r.get('error'))[:200]}")
    if len(ok):
        md += ["", f"Checks: max |rebuilt - recorded test metric| {ok.repro_diff.max():.2e}; max |enlarged model with "
               f"new cases masked - recorded model| mean rule {ok.b_mean_identity_diff.max():.2e}, nearest rule "
               f"{ok.b_nearest_identity_diff.max():.2e}.", ""]
    if len(ok) and "insert_ratio" in ok:
        g = ok.groupby(["task_type", "task"])
        sizes = g[["n_cases", "n_inserted", "n_removed", "insert_ratio", "remove_ratio"]].mean()
        sizes["large_val"] = g["large_val_task"].any()
        sizes = sizes.reset_index().sort_values(["task_type", "task"])
        sizes.to_csv(d / "sizes.csv", index=False)
        flagged = sorted(set(ok.loc[ok.large_val_task, "task"]))
        md += ["## Sizes: inserted and removed counts per task", "",
               "Means over the ok lines of the task (every arm, model, seed). `large_val` = the validation set is not "
               "smaller than the case base (n_inserted >= n_cases); such tasks are left out of the main pooled rows "
               "(scope `val<cases`) and enter only the second pooled row (scope `all`).", ""]
        md += _md(sizes, list(sizes.columns), 3)
        md += ["", "Flagged (validation set not smaller than the case base): " + (", ".join(flagged) or "none") + ".",
               ""]
    rows = []
    for scope, sub in (("val<cases", ok[~ok.large_val_task]), ("all", ok)):
        for arm in ARMS:
            for model in MODELS:
                for tt in ("classification", "regression"):
                    fam = []
                    for rule in RULES:
                        fam.append(insert_compare(sub, arm, model, tt, f"b_{rule}_err", wrong_b=f"b_{rule}_wrong",
                                                  min_seeds=min_seeds))
                    fam.append(insert_compare(sub, arm, model, tt, "c_err", wrong_b="c_wrong", min_seeds=min_seeds))
                    fam = [r for r in fam if r]
                    adj = holm_adjust({i: r["wilcoxon_p"] for i, r in enumerate(fam)})
                    for i, r in enumerate(fam):
                        rows.append({"scope": scope, **r, "p_holm": adj[i], "holm_family": len(fam)})
    pool = pd.DataFrame(rows)
    pool.to_csv(d / "pooled.csv", index=False)
    tie_cols = ["b_nearest_tied_row_share", "b_nearest_zero_dist_row_share", "b_nearest_mean_ties",
                "b_nearest_max_ties", "b_nearest_distinct_sources", "b_nearest_distinct_source_sets", "n_inserted"]
    if len(ok) and all(c in ok for c in tie_cols):
        g = ok.groupby(["arm", "model", "task_type"])
        ties = g[tie_cols[:3]].mean().join(g["b_nearest_max_ties"].max())
        ties["units_with_ties"] = g["b_nearest_tied_row_share"].apply(lambda x: int((x > 0).sum()))
        ties["units"] = g.size()
        ties = ties.reset_index()
        md += ["## Nearest rule: ties at the minimum distance", "",
               "The learned distance is sqrt(relu(sum W (x - c)^2)); with negative effective weights many distances are "
               "exactly 0, so a new row is often tied with several stored cases. The `nearest` rule takes the mean bias "
               "and mean glocal row over the tied set (distance <= minimum + 1e-12), not the lowest-index case. Means "
               "over ok units (shares per unit, then averaged); max ties = maximum over units. Per unit: `units.csv`.",
               ""] + _md(ties, list(ties.columns), 3) + [""]
    num = [c for c in ok.columns if c.endswith(("_err", "_nll", "_wrong", "_tied_row_share", "_zero_dist_row_share",
                                                "_ratio")) and pd.api.types.is_numeric_dtype(ok[c])]
    per = ok.groupby(["arm", "model", "task_type", "task"])[num].mean()
    per["n_seeds"] = ok.groupby(["arm", "model", "task_type", "task"]).size()
    per["large_val"] = ok.groupby(["arm", "model", "task_type", "task"]).large_val_task.any()
    per = per.reset_index()
    per.to_csv(d / "per_task.csv", index=False)
    for arm, title in (("allcaseF", "Primary: all-case arm"), ("maskedF", "Secondary: masked arm")):
        pa = pool[pool.arm == arm] if len(pool) else pool
        md += [f"## {title} ({arm})", "", f"Pooled over tasks with {min_seeds} ok seeds (seed mean per task). d = b - a "
               "(negative = better). W/T/L: b better / tie / worse; classification ties exact on wrong counts "
               "(per task: summed over seeds), regression |d| <= 1e-9. GMR = geometric mean over tasks of "
               "error_b / error_a (tasks with a zero error dropped). Wilcoxon: two-sided signed rank on the task "
               "means; Holm over the three comparisons (b_mean, b_nearest, c) of each scope x model x task type. "
               "Scope `val<cases` (main) leaves out the flagged tasks; scope `all` includes them.", ""]
        if len(pa):
            md += _md(pa, ["scope", "model", "task_type", "b", "tasks", "a_mean", "b_mean", "d_mean", "task_W",
                           "task_T", "task_L", "unit_W", "unit_T", "unit_L", "gmr", "gmr_dropped", "wilcoxon_p",
                           "p_holm"])
        pt = per[per.arm == arm]
        if len(pt):
            md += ["", "Per task (3-seed means; `large_val` flagged tasks are outside the main pooled rows):", ""]
            md += _md(pt.sort_values(["model", "task_type", "task"]),
                      [c for c in ["model", "task", "large_val", "insert_ratio", "remove_ratio", "a_err", "b_mean_err",
                                   "b_nearest_err", "c_err", "a_nll", "b_mean_nll", "b_nearest_nll", "c_nll",
                                   "b_nearest_tied_row_share", "b_nearest_zero_dist_row_share", "n_seeds"] if c in pt])
        md.append("")
    (d / "report.md").write_text("\n".join(md) + "\n")
    print(f"wrote {d / 'report.md'}")


def report_timing(out: Path):
    import pandas as pd
    df = load_lines(out, "timing").drop_duplicates(["arm", "task", "seed", "model"], keep="last")
    d = out / "timing"
    rows = []
    for _, ln in df[df.status == "ok"].iterrows():
        for r in ln["rows"]:
            rows.append({"task": ln.task, "task_type": ln.task_type, "seed": ln.seed, "model": ln.model,
                         "repeats": ln.repeats, **r})
    flat = pd.DataFrame(rows)
    flat.to_csv(d / "rows.csv", index=False)
    md = ["# Timing and explanation size of the all-case model (recorded units)", "",
          f"Status: {STATUS}. Generated by `tools/t1_paper_extras.py report --part timing`. Single thread; warm-up "
          "then the median of repeated passes; `loadavg_1m` is the host's 1-minute load average when the row was "
          "measured. Peak memory = resident peak above the resident size before the call (Linux VmHWM reset). "
          "Case-based CDH was not timed (declaration). Model F rows time the retrieval only (retrieve + weights @ "
          "labels, the pre-adaptation prediction); F's own post-adaptation stage is not timed. Single queries: the "
          "first min(32, n_test) rows of a seeded permutation of the test split (`n_single_queries`).", ""]
    bad = df[df.status != "ok"]
    for _, r in bad.iterrows():
        md.append(f"- {r.task} s{r.seed} {r.model}: {r.status} {str(r.get('reason') or r.get('error'))[:200]}")
    if len(flat):
        ret = flat[flat.kind == "retrieval"]
        g = ret.groupby(["task", "model", "fraction"])
        tab = g[["n_cases", "feat_dim", "n_single_queries", "single_ms_median", "batch256_per_query_us", "batch256_peak_mb",
                 "batch_tensor_mb_estimate",
                 "mass50_median", "mass90_median", "loadavg_1m"]].mean()
        tab["n_seeds"] = g.size()
        tab = tab.reset_index()
        tab.to_csv(d / "per_task.csv", index=False)
        md += ["## Retrieval against the number of stored cases", "", "Means over seeds.", ""]
        md += _md(tab, list(tab.columns), 3)
        pr = flat[flat.kind == "pair_rf"]
        md += ["", "## Pair random-forest adapter, added cost per query (K anchors, retrieval not included)", ""]
        if len(pr) and "single_ms_median" in pr:
            md += _md(pr, [c for c in ["task", "seed", "model", "pairrf_status", "pairrf_arm", "pairrf_mode", "K",
                                       "single_ms_median", "batch_per_query_us", "pairrf_test_pred_max_abs_diff",
                                       "loadavg_1m"] if c in pr], 4)
        else:
            md += ["No pair-RF unit found in the run root for the timed (task, seed)s: " +
                   ", ".join(f"{r.task} s{r.seed} ({r.get('pairrf_status')})" for _, r in pr.iterrows())]
    (d / "report.md").write_text("\n".join(md) + "\n")
    print(f"wrote {d / 'report.md'}")


def report_zebra(out: Path):
    import pandas as pd
    df = load_lines(out, "zebra").drop_duplicates(["arm", "task", "seed", "model"], keep="last")
    d = out / "zebra"
    keep = [c for c in df.columns if not c.endswith("_curve")]
    df[keep].sort_values(["task", "seed", "arm", "model"]).to_csv(d / "units.csv", index=False)
    curves = []
    for _, r in df[df.status == "ok"].iterrows():
        for e in r["core_curve"]:
            curves.append({"task": r.task, "seed": r.seed, "arm": r.arm, "model": r.model, "stage": "core",
                           "epoch": e[0], "train_loss": e[1], "val_loss": e[2], "val_metric": e[3]})
        for e in (r.get("sync_curve") if isinstance(r.get("sync_curve"), list) else []):
            curves.append({"task": r.task, "seed": r.seed, "arm": r.arm, "model": r.model, "stage": "sync",
                           "epoch": e[0], "phase": e[1], "L_pre": e[2], "val_L_pre": e[3], "val_L_post": e[4],
                           "val_err_pre": e[5], "val_err_post": e[6]})
    pd.DataFrame(curves).to_csv(d / "curves.csv", index=False)
    md = ["# Zebra collapse diagnosis (recorded units)", "",
          f"Status: {STATUS}. Generated by `tools/t1_paper_extras.py report --part zebra`. Per-epoch curves: "
          "`curves.csv`. failing = recorded test error > 0.10; degenerate = the most predicted class holds >= 95% of "
          "a stream; early = best epoch within the first 10% of the epochs run (our choices).", ""]
    for _, r in df[df.status != "ok"].iterrows():
        md.append(f"- {r.arm} {r.task} s{r.seed} {r.model}: {r.status} {str(r.get('reason') or r.get('error'))[:200]}")
    ok = df[df.status == "ok"].copy()
    if len(ok):
        mis = ok[ok.core_best_epoch != ok.core_best_epoch_recorded]
        md += [f"Check: core best epoch recomputed from the recorded history equals the recorded TrainResult.best_epoch "
               f"in {len(ok) - len(mis)} of {len(ok)} ok lines"
               + ("" if not len(mis) else ": differs in " + ", ".join(f"{r.arm}/{r.task}/s{r.seed}/{r.model}"
                                                                     for _, r in mis.iterrows())) + ".", ""]
    reading = []
    for (task, seed), s in ok.groupby(["task", "seed"]):
        md += [f"## {task} seed {seed}", "", "test err = recorded pre-adaptation test error (F: 1 - test_accuracy_pre, "
               "the basis of `failing`); post = F's recorded post-adaptation test error (1 - test_accuracy_post).", "",
               "| arm | model | test err | post | val err (best) | core best / run | "
               "sync best / run | pred dist train / val / test | true test | top1 collapsed (test) | W neg share | "
               "bias mean (sd) / init | tau / top_k |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in s.sort_values(["arm", "model"]).iterrows():
            sync = f"{_i(r.get('sync_best_epoch'))} / {_i(r.get('sync_epochs_run'))}" if r.model == "F" else "-"
            vb = r.get("sync_val_err_pre_best") if r.model == "F" else (
                1 - r.core_val_metric_best if r.core_val_metric_best is not None else None)
            post = r.get("recorded_test_err_post") if r.model == "F" else None
            md.append(f"| {r.arm} | {r.model} | {_f(r.recorded_test_err, 3)} | {_f(post, 3)} | {_f(vb, 3)} | "
                      f"{r.core_best_epoch} / {r.core_epochs_run} | {sync} | {r.train_pred_dist} / {r.val_pred_dist} / "
                      f"{r.test_pred_dist} | {r.test_true_dist} | {_f(r.test_m3_top1_collapsed_share, 3)} | "
                      f"{_f(r.m3_w_neg_entry_share, 3)} | {_f(r.bias_mean, 3)} ({_f(r.bias_std, 3)}) / "
                      f"{_f(r.bias_init, 3)} | {_f(r.tau, 3)} / {r.top_k} |")
            if r.failing:
                flags = [f"test predictions {r.test_pred_dist} vs true {r.test_true_dist}"]
                flags.append("degenerate on " + (", ".join(x for x in ("train", "val", "test") if r[f"{x}_degenerate"])
                                                 or "no stream"))
                gain = r.get("core_run_val_gain")
                flags.append(f"core best epoch {r.core_best_epoch} of {r.core_epochs_run}"
                             + (" (early)" if r.core_best_early else "")
                             + (" with no validation gain over epoch 1" if r.core_best_no_val_gain == True else "")  # noqa: E712
                             + ("" if gain is None or (isinstance(gain, float) and math.isnan(gain)) else
                                f"; max validation accuracy over the run minus epoch 1: {_f(gain, 3)}"))
                if r.model == "F":
                    flags.append(f"sync best epoch {_i(r.get('sync_best_epoch'))} of {_i(r.get('sync_epochs_run'))}"
                                 + (" (early)" if r.get("sync_best_early") else ""))
                flags.append(f"top-1 collapsed on {_f(r.test_m3_top1_collapsed_share, 3)} of test queries")
                reading.append(f"- {task} s{seed} {r.arm} {r.model} fails (pre-adaptation test error "
                               f"{_f(r.recorded_test_err, 3)}): "
                               + "; ".join(flags) + ".")
        md.append("")
    md += ["## Reading (numbers only)", ""] + (reading or ["- No unit has a recorded test error above 0.10."])
    ff = ok[ok.arm == "allcaseF"]
    if len(ff):
        fail, good = ff[ff.failing], ff[~ff.failing]
        for name, part in (("failing", fail), ("non-failing", good)):
            if len(part):
                nvg = part.core_best_no_val_gain
                defined = int(nvg.notna().sum())
                never = (int((pd.to_numeric(part.core_run_val_gain, errors="coerce") <= 0).sum())
                         if "core_run_val_gain" in part else 0)
                md.append(f"- all-case {name} units ({len(part)}): core best epoch early in "
                          f"{int(part.core_best_early.sum())}; among the {defined} with a core best epoch above 1, no "
                          f"validation gain at the best epoch over epoch 1 in {int((nvg == True).sum())}; "  # noqa: E712
                          f"validation accuracy never above epoch 1 during the run in {never}; a degenerate test "
                          f"stream in {int(part.test_degenerate.sum())}.")
    (d / "report.md").write_text("\n".join(md) + "\n")
    print(f"wrote {d / 'report.md'}")


def cmd_report(a):
    out = Path(a.out)
    for part in (PARTS if a.part == "all" else (a.part,)):
        if a.part == "all" and not (out / part / "units").is_dir():
            print(f"[skip] {part}: no units under {out / part}", flush=True)
            continue
        if part in INSERT_PARTS:
            report_insert(out, a.min_seeds, part)
        else:
            {"timing": report_timing, "zebra": report_zebra}[part](out)


def main(argv=None) -> None:
    ap_ = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap_.add_subparsers(dest="cmd", required=True)
    for name in PARTS:
        p = sub.add_parser(name)
        p.add_argument("--root", default=None, help="run root (default $NNKNN_RUNS or NN-KNN/runs)")
        p.add_argument("--tasks", nargs="+", default=None, help="unit folder names or config stems")
        p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
        p.add_argument("--mem-mb", type=int, default=1024, help="budget for the [B, n, D] temporaries of a batch")
        p.add_argument("--out", type=Path, default=OUT)
        p.add_argument("--force", action="store_true", help="rerun a job whose lines are complete")
        if name == "insert2":
            p.add_argument("--remove-fraction", type=float, default=REMOVE_FRACTION,
                           help="removal control: floor(f n) cases, capped at n // 3 (default 1/3)")
        if name != "timing":
            p.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS)
        else:
            p.add_argument("--repeats", type=int, default=7)
            p.add_argument("--warmup", type=int, default=2)
            p.add_argument("--models", nargs="+", default=["F"], choices=MODELS)
            p.add_argument("--pairrf-study", default=PAIRRF_STUDY)
            p.add_argument("--redo-pairrf", action="store_true",
                           help="rerun done jobs whose pair-RF row is missing/error (after pair-RF units arrived)")
    r = sub.add_parser("report")
    r.add_argument("--part", default="all", choices=("all",) + PARTS)
    r.add_argument("--out", type=Path, default=OUT)
    r.add_argument("--min-seeds", type=int, default=len(SEEDS), help="ok seeds a task needs to enter the insert pooling")
    a = ap_.parse_args(argv)
    cmd_report(a) if a.cmd == "report" else cmd_job(a)


if __name__ == "__main__":
    main()
