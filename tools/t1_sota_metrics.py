"""Secondary metrics of the Stage 2 comparison of sota_gap_20261213_r760 (DECLARATION section 18, round 8).

Exploratory, our choice of definitions under the owner's decision of 2026-12-15, not a PI decision. The primary metrics
(classification error, regression RMSE, GMR and W/T/L of ``tools/t1_sota_stage2.summarize``) are unchanged; this tool
never writes a recorded unit, never refits anything and imports the Stage 2 code read-only.

Subcommands:

``inspect``    what each Stage 2 line has recorded (probabilities / predictions / weights), read from one unit per arm;
``retrieval``  forward passes of the recorded weights (eval mode, no training) of the pick-1 configuration and the
               top-5 members of ``be_eval`` / ``mnca_eval`` (and ``_full``), or the plain Euclidean ``knn`` reference,
               on the test queries against the training cases; per-query retrieval metrics are written to NEW units
               ``runs/t1/<study>/s2m/<task>/<arm>/s<seed>``;
``summarize``  prediction metrics from the recorded test predictions and retrieval metrics from the s2m units;
               writes results/t1/<study>/stage2/metrics_per_task.csv, metrics_comparisons.csv, metrics_missing.csv
               and metrics.md (descriptive rows only, no decision rule).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model.common import tracking  # noqa: E402
from model.t1 import records  # noqa: E402
from model.t1 import sota_gap as sg  # noqa: E402

DECLARATION_R8 = "configs/t1/sota_gap_20261213/DECLARATION.md#18"
PROTOCOL_R8 = dict(version=1, declaration=DECLARATION_R8, status="exploratory_our_choice_not_a_PI_decision")
STAGE = "s2m"
KS = (1, 5, 10)
REL_TOL = 0.25          # regression: relevant when |y_i - y_q| <= 0.25 train-standardised units
CLIP = 1e-7             # log-loss clipping
TIE = 1e-9
TOP_SAVE = 10           # top-K case indices and weights kept per query and line
MAX_PRED_DIFF = 1e-2    # recomputed label average vs recorded test prediction: above this the unit stops
PROXY_NOTE = ("proxy relevance: classification same label, regression |y_i - y_q| <= 0.25 train-standardised units "
              "(graded gain max(0, 1 - |y_i - y_q|)); a case with the same label is not the same as a useful case")
RECALL_NOTE = ("Recall@K divides by the number of relevant training cases: small by construction when many cases are "
               "relevant (a frequent class, a dense target region)")

CAPPED_PRED = ("be_eval_top5", "be_eval_pick1", "tabpfn8", "catboost_eval_top5", "catboost_eval_pick1",
               "tabm_eval_top5", "tabm_eval_pick1", "mnca_eval_top5", "mnca_eval_pick1")
RET_ARMS = {"be_eval": "nnknn_be", "mnca_eval": "modernnca_q", "knn": "euclidean",
            "be_eval_full": "nnknn_be", "mnca_eval_full": "modernnca_q", "knn_full": "euclidean"}
NO_RETRIEVAL = ("tabpfn8", "catboost_eval", "tabm_eval")

CLS_METRICS = ("accuracy", "em", "auc", "one_minus_auc", "logloss")
REG_METRICS = ("rmse", "mae", "r2", "one_minus_r2")
RET_METRICS = tuple(f"{m}@{k}" for m in ("precision", "hits", "recall", "ndcg") for k in KS) + ("mrr",)
ERROR_LIKE = ("logloss", "one_minus_auc", "mae", "one_minus_r2", "rmse")


def full(name: str) -> str:
    """The cap-off counterpart of a capped line name."""
    if name == "tabpfn8":
        return "tabpfn8_full"
    for suffix in ("_top5", "_pick1"):
        if name.endswith(suffix):
            return name[: -len(suffix)] + "_full" + suffix
    return name + "_full"


FULL_PRED = tuple(full(x) for x in CAPPED_PRED)


def s2():
    from tools import t1_sota_stage2 as m
    return m


def tsg():
    from tools import t1_sota_gap as m
    return m


# ============================================================================ prediction metrics


def auc_binary(score, positive) -> float:
    """Mann-Whitney AUC of ``score`` for the boolean ``positive`` (ties 1/2); nan without both classes."""
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(score, kind="stable")
    s = score[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):   # average ranks over ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty_like(ranks)
    r[order] = ranks
    return float((r[positive].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auc_ovr_macro(p, y) -> tuple[float, int]:
    """(AUC, classes used): binary the AUC of column 1; multiclass the one-vs-rest macro mean over the classes with at
    least one positive and one negative test row."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y).astype(np.int64).reshape(-1)
    if p.shape[1] == 2:
        a = auc_binary(p[:, 1], y == 1)
        return a, (0 if math.isnan(a) else 2)
    vals = [auc_binary(p[:, c], y == c) for c in range(p.shape[1])]
    vals = [v for v in vals if not math.isnan(v)]
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def log_loss(p, y, clip=CLIP) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), clip, None)
    p = p / p.sum(1, keepdims=True)
    y = np.asarray(y).astype(np.int64).reshape(-1)
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def prediction_metrics(pred, y, task_type: str) -> dict:
    """Section 18.2 for one (line, task, seed)."""
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y)
    n = len(y)
    if task_type == "classification":
        p = pred.reshape(n, -1)
        yt = y.reshape(-1).astype(np.int64)
        acc = float((p.argmax(1) == yt).mean())
        auc, used = auc_ovr_macro(p, yt)
        return dict(accuracy=acc, em=acc, auc=auc, one_minus_auc=1.0 - auc, logloss=log_loss(p, yt), n=n,
                    auc_classes=used, classes=int(p.shape[1]))
    d = pred.reshape(n) - y.reshape(n).astype(np.float64)
    yy = y.reshape(n).astype(np.float64)
    sst = float(((yy - yy.mean()) ** 2).sum())
    sse = float((d ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    return dict(rmse=float(np.sqrt(np.mean(d ** 2))), mae=float(np.mean(np.abs(d))), r2=r2,
                one_minus_r2=(sse / sst if sst > 0 else float("nan")), n=n)


# ============================================================================ retrieval metrics


def relevance(y_query, y_cases, task_type: str) -> tuple[np.ndarray, np.ndarray]:
    """(relevant [B, N] bool, gain [B, N]) of section 18.3."""
    yq = np.asarray(y_query).reshape(-1)
    yc = np.asarray(y_cases).reshape(-1)
    if task_type == "classification":
        rel = yq.astype(np.int64)[:, None] == yc.astype(np.int64)[None, :]
        return rel, rel.astype(np.float64)
    diff = np.abs(yq.astype(np.float64)[:, None] - yc.astype(np.float64)[None, :])
    return diff <= REL_TOL + 1e-12, np.maximum(0.0, 1.0 - diff)


def rank_order(scores) -> np.ndarray:
    """Cases by descending score, ties by the lower case index."""
    return np.argsort(-np.asarray(scores, dtype=np.float64), axis=1, kind="stable")


def rank_metrics(scores, rel, gain, ks=KS) -> dict:
    """Per-query arrays of section 18.3 for the ranking ``scores`` [B, N] (higher first)."""
    order = rank_order(scores)
    rs = np.take_along_axis(np.asarray(rel, dtype=bool), order, 1)
    gs = np.take_along_axis(np.asarray(gain, dtype=np.float64), order, 1)
    n_rel = rs.sum(1).astype(np.float64)
    has = n_rel > 0
    first = rs.argmax(1)
    out = dict(mrr=np.where(has, 1.0 / (first + 1.0), 0.0))
    ideal = -np.sort(-np.asarray(gain, dtype=np.float64), axis=1)
    disc = 1.0 / np.log2(np.arange(2, rs.shape[1] + 2))
    for k in ks:
        kk = min(int(k), rs.shape[1])
        hit = rs[:, :kk].sum(1).astype(np.float64)
        out[f"precision@{k}"] = hit / k
        out[f"hits@{k}"] = (hit > 0).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[f"recall@{k}"] = np.where(has, hit / np.where(has, n_rel, 1.0), np.nan)
            dcg = (gs[:, :kk] * disc[:kk]).sum(1)
            idcg = (ideal[:, :kk] * disc[:kk]).sum(1)
            out[f"ndcg@{k}"] = np.where(idcg > 0, dcg / np.where(idcg > 0, idcg, 1.0), np.nan)
    return out


def mean_metrics(per_query: dict) -> dict:
    """Means over the queries (undefined queries left out) and the counts of undefined queries."""
    out = {}
    for k, v in per_query.items():
        v = np.asarray(v, dtype=np.float64)
        ok = np.isfinite(v)
        out[k] = float(v[ok].mean()) if ok.any() else float("nan")
        if not ok.all():
            out[f"{k}__undefined"] = int((~ok).sum())
    out["queries"] = int(len(next(iter(per_query.values())))) if per_query else 0
    return out


# ============================================================================ log weights of the recorded models


@torch.no_grad()
def be_log_weights(model, X: torch.Tensor) -> torch.Tensor:
    """[B, N] ln of the mean attention over the members (``WideCBR2.retrieve_in``'s weights) in the log domain."""
    from model.t1 import nnknn_wide2 as w2
    model.eval()
    Xin = model.prep(X)
    q = model.encoder(Xin)
    c = model.case_embeddings()
    d = w2.pairwise_distances(q, c)
    s = (model.biases[None, None, :] - d) / model.temperature()
    return (torch.logsumexp(torch.log_softmax(s.double(), dim=-1), dim=0) - math.log(s.shape[0])).cpu()


@torch.no_grad()
def mnca_log_weights(model, X: torch.Tensor, cache: dict | None = None) -> torch.Tensor:
    """[B, N] ln of ModernNCA's neighbour weights softmax(-||e(q) - e(i)|| / T) over the training cases (its
    evaluation step on the quantile-transformed rows)."""
    base = model.net            # ModernNCABaseline: the network and its candidate (training) rows
    base.eval()
    net = base.net
    dev = base.candidate_x.device
    if cache is not None and "cases" in cache:
        cases = cache["cases"]
    else:
        cases = net.encode(base.candidate_x)
        if cache is not None:
            cache["cases"] = cases
    q = net.encode(model.pre.transform(X.detach().cpu().float()).to(dev))
    dist = torch.cdist(q, cases, p=2) / net.T
    return torch.log_softmax(-dist.double(), dim=-1).cpu()


def knn_scores(Xq: torch.Tensor, Xc: torch.Tensor) -> torch.Tensor:
    """[B, N] minus the Euclidean distance on the make_splits inputs (no learning)."""
    return -torch.cdist(Xq.double(), Xc.double(), p=2)


def mix_log(logs: list[torch.Tensor]) -> torch.Tensor:
    """ln of the mean of the weights exp(logs[i]) (top-5: the mean over the configurations)."""
    return torch.logsumexp(torch.stack(logs), 0) - math.log(len(logs))


# ============================================================================ retrieval units


def ret_key(study, arm, stem, seed):
    return records.key(study, STAGE, stem, arm, f"s{int(seed)}")


def base_arm(arm: str) -> str:
    return arm[: -len("_full")] if arm.endswith("_full") else arm


def is_full_arm(arm: str) -> bool:
    return arm.endswith("_full")


def ret_tasks(arm: str) -> tuple:
    if arm.startswith("knn"):
        return s2().binding_tasks() if is_full_arm(arm) else tuple(tsg().stems())
    return s2().arm_tasks(arm)


def ret_data(arm, stem, seed):
    return s2().load_full(stem, seed) if is_full_arm(arm) else tsg().load_data(stem, seed)


def load_model(arm, unit):
    if RET_ARMS[arm] == "nnknn_be":
        from model.t1 import nnknn_wide2 as w2
        return w2.from_state(unit.load_state("model"))
    import io
    import joblib
    st = unit.load_state("model")
    return joblib.load(io.BytesIO(np.asarray(st["bytes"].numpy() if hasattr(st["bytes"], "numpy") else st["bytes"],
                                             dtype=np.uint8).tobytes()))


def selected_members(study, arm, stem, seed, root=None) -> tuple[dict | None, dict | None]:
    """({line: members}, view) by the Stage 2 selection code; (None, missing) when a unit is missing."""
    m = s2()
    view, miss = m.load_eval_seed(study, arm, stem, seed, root)
    if view is None:
        return None, miss
    task = sg.task_type_of(stem)
    cells = m.select_cells(view, task, arm)
    return {line: list(v["members"]) for line, v in cells.items()}, view


def run_retrieval_unit(study, arm, stem, seed, device="cpu", root=None, chunk=256):
    """One s2m unit (``arm`` in RET_ARMS, one task and evaluation seed). Returns the unit, or a missing dict."""
    m, t = s2(), tsg()
    task = sg.task_type_of(stem)
    data = ret_data(arm, stem, seed)
    Xq, Xc = data.X_test.float(), data.X_train.float()
    y_train, y_test = data.y_train.numpy(), data.y_test.numpy()
    config = dict(kind="t1_sota_metrics_retrieval", protocol=PROTOCOL_R8, arm=arm, task=stem, seed=int(seed),
                  ks=list(KS), relevance=PROXY_NOTE, rel_tol=REL_TOL, ties="lower training-row index",
                  mrr_list="all training cases", split_sha256=t.split_sha(data), n_train=int(len(y_train)),
                  n_test=int(len(y_test)), top_saved=TOP_SAVE)
    models, sources = {}, {}
    if arm.startswith("knn"):
        lines = {arm: None}
        config.update(ranking="ascending Euclidean distance on make_splits' X (no learning)", lines=[arm])
    else:
        members, view = selected_members(study, arm, stem, seed, root)
        if members is None:   # view is the missing dict here
            return dict(view, kind=arm, reason="Stage 2 units missing")
        if view["split"]["grid"] != config["split_sha256"] or int(view["split"]["n"]) != len(y_test):
            raise ValueError(f"{arm} {stem} s{seed}: the units' split differs from the loaded split")
        lines = members
        for cid in dict.fromkeys(c for v in members.values() for c in v):
            u = tracking.load_unit(m.unit_key(study, arm, stem, cid, seed), config=None, root=root, arrays=True)
            models[cid] = (load_model(arm, u), np.asarray(u.array("test_prediction"), dtype=np.float64))
            sources[cid] = t.identity(u)
        config.update(ranking=("mean attention over the members (log domain); top5: mean over the 5 configurations"
                               if RET_ARMS[arm] == "nnknn_be" else
                               "ModernNCA neighbour weights softmax(-d/T); top5: mean over the 5 configurations"),
                      lines={k: v for k, v in members.items()}, sources=sources)
    if is_full_arm(arm):
        config["uncapped"] = m.full_record(stem, seed, data)

    def compute(run):
        started = time.perf_counter()
        dev = torch.device(device)
        for cid, (model, _) in models.items():
            if hasattr(model, "to") and RET_ARMS[arm] == "nnknn_be":
                model.to(dev)
            elif RET_ARMS[arm] == "modernnca_q":
                model.net.to(dev)
                model.net.eval()
        if RET_ARMS[arm] == "nnknn_be":
            step = max(1, min(chunk, min(mo.eval_rows() for mo, _ in models.values())))
        else:
            step = chunk
        caches = {cid: {} for cid in models}
        per = {line: {} for line in lines}
        tops = {line: ([], []) for line in lines}
        recon = {cid: [] for cid in models}
        for s in range(0, Xq.shape[0], step):
            xb = Xq[s:s + step]
            rel, gain = relevance(y_test[s:s + step], y_train, task)
            if arm.startswith("knn"):
                scored = {arm: knn_scores(xb, Xc)}
            else:
                logs = {}
                for cid, (model, _) in models.items():
                    if RET_ARMS[arm] == "nnknn_be":
                        logs[cid] = be_log_weights(model, xb.to(dev))
                        labels = model.labels.double().cpu()
                    else:
                        logs[cid] = mnca_log_weights(model, xb, caches[cid])
                        cy = model.net.candidate_y.cpu()
                        labels = (torch.nn.functional.one_hot(cy.long(), model.net.net.d_out).double()
                                  if model.net.net.d_out > 1 else cy.double().view(-1, 1))
                    recon[cid].append((logs[cid].exp() @ labels).numpy())
                scored = {line: (logs[mem[0]] if len(mem) == 1 else mix_log([logs[c] for c in mem]))
                          for line, mem in lines.items()}
            for line, sc in scored.items():
                sc = sc.numpy()
                for k, v in rank_metrics(sc, rel, gain).items():
                    per[line].setdefault(k, []).append(v)
                order = rank_order(sc)[:, :TOP_SAVE]
                tops[line][0].append(order)
                w = np.take_along_axis(sc, order, 1)
                tops[line][1].append(w if arm.startswith("knn") else np.exp(w))
        diffs = {}
        for cid, (_, recorded) in models.items():
            got = np.concatenate(recon[cid]).reshape(recorded.shape)
            diffs[cid] = float(np.max(np.abs(got - recorded))) if got.size else 0.0
            if not diffs[cid] <= MAX_PRED_DIFF:
                raise ValueError(f"{arm} {stem} s{seed} {cid}: label average of the recomputed weights differs from "
                                 f"the recorded test prediction by {diffs[cid]:.3g} (> {MAX_PRED_DIFF}): not the "
                                 "recorded model")
        summary = {}
        for line in lines:
            arrays = {k: np.concatenate(v) for k, v in per[line].items()}
            for k, v in arrays.items():
                run.log_array(f"{line}__{k.replace('@', '_at_')}", v)
            run.log_array(f"{line}__top_index", np.concatenate(tops[line][0]).astype(np.int64))
            run.log_array(f"{line}__top_value", np.concatenate(tops[line][1]))
            summary[line] = mean_metrics(arrays)
        run.log_record("metrics", records.jsonable(summary))
        run.log_record("row", records.jsonable(dict(
            arm=arm, task=stem, seed=int(seed), lines=list(lines), n_train=len(y_train), n_test=len(y_test),
            max_abs_prediction_difference=diffs, seconds=time.perf_counter() - started, device=str(device),
            members={k: v for k, v in lines.items()} if not arm.startswith("knn") else None)))
        run.log_final(records.numeric(dict(seconds=time.perf_counter() - started)))
    return t.ensure(ret_key(study, arm, stem, seed), config, compute, root)


def cmd_retrieval(a) -> int:
    arm = a.arm
    t = tsg()
    records.check_study(a.study, a.root)
    torch.set_num_threads(a.threads)
    tasks = list(dict.fromkeys(t.resolve_task(x) for x in a.tasks)) if a.tasks else list(ret_tasks(arm))
    bad = [x for x in tasks if x not in ret_tasks(arm)]
    if bad:
        raise SystemExit(f"{arm}: not applicable to {bad} (its tasks: {', '.join(ret_tasks(arm))})")
    seeds = [int(s) for s in a.seeds] if a.seeds else list(sg.EVAL_SEEDS)
    if any(s not in sg.EVAL_SEEDS for s in seeds):
        raise SystemExit(f"evaluation seeds {sg.EVAL_SEEDS} only")
    device = a.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: no GPU visible")
    records.check_unit_paths(a.study, [(STAGE, x, arm, f"s{s}") for x in tasks for s in seeds], a.root)
    failed, missing = [], []
    for stem in tasks:
        for s in seeds:
            try:
                got = run_retrieval_unit(a.study, arm, stem, s, device, a.root, a.chunk)
                if isinstance(got, dict):
                    missing.append(f"{stem} s{s}: {got.get('reason')} ({got.get('unit')})")
            except Exception as exc:  # noqa: BLE001
                import traceback
                traceback.print_exc()
                failed.append(f"{stem} s{s}: {type(exc).__name__}: {exc}")
    for x in missing:
        print(f"[missing] {x}", file=sys.stderr, flush=True)
    for x in failed:
        print(f"[failed] {x}", file=sys.stderr, flush=True)
    return 1 if failed else (2 if missing else 0)


# ============================================================================ readers


def line_source(line: str) -> tuple[str, str]:
    """(kind, Stage 2 arm) of a prediction line: ("pfn", "tabpfn8"/"tabpfn8_full") or ("eval", arm)."""
    if line in ("tabpfn8", "tabpfn8_full"):
        return "pfn", line
    for suffix in ("_top5", "_pick1"):
        if line.endswith(suffix):
            return "eval", line[: -len(suffix)]
    raise ValueError(line)


def read_pfn(study, line, stem, seed, root=None) -> tuple[dict | None, str | None]:
    """(dict(pred, y, split, n), None) of a recorded TabPFN unit, or (None, reason)."""
    t, m = tsg(), s2()
    key = t.ukey(study, "s0_7", stem, "pfn8", seed) if line == "tabpfn8" else m.pfn_full_key(study, stem, seed)
    u = t.try_unit(key, root)
    if u is None:
        return None, "no complete TabPFN unit"
    st = u.load_state("predictions")
    row = records.record(u, "row")
    pred = st.get("test") if isinstance(st, dict) else None
    if pred is None:
        return None, "TabPFN unit without test predictions"
    pred = t.numpy_state(pred)
    y = t.numpy_state(st["y_test"])
    return dict(pred=np.asarray(pred, dtype=np.float64), y=np.asarray(y), split=row.get("split_sha256"),
                n=int(row["n_test"])), None


def eval_views(study, arm, stem, seed, root=None, cache=None):
    """(view, missing) of a Stage 2 arm, memoised per (arm, task, seed) inside one summary."""
    k = (arm, stem, int(seed))
    if cache is not None and k in cache:
        return cache[k]
    got = s2().load_eval_seed(study, arm, stem, seed, root)
    if cache is not None:
        cache[k] = got
    return got


def read_line(study, line, stem, seed, root=None, cache=None) -> tuple[dict | None, str | None]:
    """(dict(pred, y, split, n, members), None) of a prediction line, or (None, reason)."""
    kind, arm = line_source(line)
    if kind == "pfn":
        return read_pfn(study, line, stem, seed, root)
    m = s2()
    if stem not in m.arm_tasks(arm):
        return None, f"not applicable: {arm} does not run {stem}"
    view, miss = eval_views(study, arm, stem, seed, root, cache)
    if view is None:
        return None, f"Stage 2 units missing ({miss.get('unit')}){': ' + miss['reason'] if miss.get('reason') else ''}"
    cells = m.select_cells(view, sg.task_type_of(stem), arm)
    members = cells[line]["members"]
    if not members or any(view["preds"].get(c) is None for c in members):
        return None, "a kept member has no finite test prediction (the primary cell is inf)"
    pred = np.mean([view["preds"][c] for c in members], axis=0)
    return dict(pred=pred, y=np.asarray(view["y"]), split=view["split"]["grid"], n=int(view["split"]["n"]),
                members=members), None


def read_retrieval(study, line, stem, seed, root=None) -> tuple[dict | None, str | None]:
    arm = ret_arm_of(line)
    u = tsg().try_unit(ret_key(study, arm, stem, seed), root)
    if u is None:
        return None, f"no s2m unit (run: retrieval --arm {arm})"
    met = records.record(u, "metrics")
    if line not in met:
        return None, "line not in the s2m unit"
    return dict(met[line], split=u.config.get("split_sha256"), n=int(u.config.get("n_test"))), None


def ret_arm_of(line: str) -> str:
    if line.startswith("knn"):
        return line
    return line_source(line)[1]


# ============================================================================ comparisons


def compare_metric(cells, a, b, tasks, metric, seeds=sg.EVAL_SEEDS) -> dict | None:
    """W/T/L and the aggregate of ``metric`` (section 18.4) for A vs B over ``tasks`` with all seeds on both sides."""
    have = [t for t in tasks if all(s in cells.get((a, t), {}) and s in cells.get((b, t), {}) for s in seeds)
            and all(_finite(cells[(x, t)][s].get(metric)) for x in (a, b) for s in seeds)]
    if not have:
        return None
    if metric in ERROR_LIKE:
        from tools.t1_pair_gate import compare
        sub = {(x, t): {s: dict(test_error=float(cells[(x, t)][s][metric]), n=1, wrong=None) for s in seeds}
               for x in (a, b) for t in have}
        c = compare(sub, lambda _t: "regression", a, b, have, tuple(seeds))
        finite = sum(math.isfinite(r["log_ratio"]) for r in c["per_task"])
        return dict(tasks=len(have), wtl=c["wtl"], aggregate="GMR (A/B)", value=c["gmr"], finite=finite)
    w = ti = lo = 0
    diffs = []
    for t in have:
        d = float(np.mean([cells[(a, t)][s][metric] for s in seeds]) - np.mean([cells[(b, t)][s][metric]
                                                                                for s in seeds]))
        diffs.append(d)
        if abs(d) <= TIE:
            ti += 1
        elif d > 0:
            w += 1
        else:
            lo += 1
    return dict(tasks=len(have), wtl=f"{w}/{ti}/{lo}", aggregate="mean difference (A - B)",
                value=float(np.mean(diffs)), finite=len(have))


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def pred_pairs(block: str) -> list[tuple[str, str]]:
    f = (lambda x: x) if block == "capped" else full
    out = [(f("be_eval_top5"), f(b)) for b in ("tabpfn8", "catboost_eval_top5", "tabm_eval_top5", "mnca_eval_top5")]
    out += [(f("be_eval_pick1"), f(b)) for b in ("tabpfn8", "catboost_eval_pick1", "tabm_eval_pick1",
                                                 "mnca_eval_pick1")]
    return out


def ret_pairs(block: str) -> list[tuple[str, str]]:
    f = (lambda x: x) if block == "capped" else full
    return [(f("be_eval_top5"), f("mnca_eval_top5")), (f("be_eval_top5"), f("knn")),
            (f("be_eval_pick1"), f("mnca_eval_pick1")), (f("be_eval_pick1"), f("knn"))]


def ret_lines(block: str) -> tuple:
    base = ("be_eval_top5", "be_eval_pick1", "mnca_eval_top5", "mnca_eval_pick1", "knn")
    return base if block == "capped" else tuple(full(x) for x in base)


def metric_scopes(metric: str, tasks) -> dict:
    cls = [t for t in tasks if sg.task_type_of(t) == "classification"]
    reg = [t for t in tasks if sg.task_type_of(t) == "regression"]
    if metric in CLS_METRICS:
        return {"classification": cls}
    if metric in REG_METRICS:
        return {"regression": reg}
    return {"all": list(tasks), "classification": cls, "regression": reg}


# ============================================================================ summary


def summarize(study, out_dir=None, root=None, tasks=None) -> int:
    """Section 18.4. Reads runs/ only; writes the four metrics files under results/t1/<study>/stage2/."""
    m, t = s2(), tsg()
    out_dir = Path(out_dir) if out_dir else records.RESULTS / "t1" / study / m.STAGE2_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = list(tasks) if tasks else list(t.stems())
    blocks = {"capped": (tasks, CAPPED_PRED, ret_lines("capped")),
              "cap off": ([x for x in tasks if x in m.binding_tasks()], FULL_PRED, ret_lines("cap off"))}
    cells, missing, per_task, comps = {}, [], [], []
    cache: dict = {}
    for block, (tl, plines, rlines) in blocks.items():
        bc = {}
        for stem in tl:
            task = sg.task_type_of(stem)
            for s in sg.EVAL_SEEDS:
                ref = None
                for line in plines:
                    got, why = read_line(study, line, stem, s, root, cache)
                    if got is None:
                        missing.append(dict(block=block, line=line, task=stem, seed=s, kind="prediction", reason=why))
                        continue
                    key = (got["split"], int(got["n"]))
                    if ref is None:
                        ref = (key, got["y"], line)
                    elif key != ref[0] or not np.allclose(np.asarray(got["y"], dtype=np.float64).reshape(-1),
                                                          np.asarray(ref[1], dtype=np.float64).reshape(-1)):
                        raise ValueError(f"{line} {stem} s{s}: split / test target differs from {ref[2]}'s")
                    bc.setdefault((line, stem), {})[s] = prediction_metrics(got["pred"], got["y"], task)
                for line in rlines:
                    got, why = read_retrieval(study, line, stem, s, root)
                    if got is None:
                        missing.append(dict(block=block, line=line, task=stem, seed=s, kind="retrieval", reason=why))
                        continue
                    if ref is not None and (got["split"], got["n"]) != ref[0]:
                        raise ValueError(f"{line} {stem} s{s}: retrieval unit split differs from {ref[2]}'s")
                    cur = bc.setdefault((line, stem), {}).setdefault(s, {})
                    cur.update({k: v for k, v in got.items() if k in RET_METRICS or k.endswith("__undefined")})
        for line in plines:
            if base_arm(line_source(line)[1]) in NO_RETRIEVAL:
                missing.append(dict(block=block, line=line, task="*", seed="*", kind="retrieval",
                                    reason="not applicable: no retrieval step (no proxy invented)"))
        for (line, stem), by in sorted(bc.items()):
            if not all(s in by for s in sg.EVAL_SEEDS):
                continue   # its missing seeds are listed above
            keys = [k for k in by[sg.EVAL_SEEDS[0]] if k in CLS_METRICS + REG_METRICS + RET_METRICS]
            row = dict(block=block, line=line, task=stem, task_type=sg.task_type_of(stem))
            for k in keys:
                vals = [by[s].get(k) for s in sg.EVAL_SEEDS]
                row[k] = float(np.mean(vals)) if all(_finite(v) for v in vals) else None
                if row[k] is None:
                    missing.append(dict(block=block, line=line, task=stem, seed="+".join(
                        str(s) for s, v in zip(sg.EVAL_SEEDS, vals) if not _finite(v)), kind=k,
                        reason="undefined on these seeds (e.g. AUC without both classes, R^2 with a constant "
                               "target): the task is left out of this metric's comparisons"))
            per_task.append(row)
        for metric in CLS_METRICS + REG_METRICS + RET_METRICS:
            if metric == "em":
                continue   # identical to accuracy (single-label classification)
            pairs = ret_pairs(block) if metric in RET_METRICS else pred_pairs(block)
            for a, b in pairs:
                for scope, st in metric_scopes(metric, tl).items():
                    c = compare_metric(bc, a, b, st, metric)
                    comps.append(dict(block=block, metric=metric, kind="error-like" if metric in ERROR_LIKE
                                      else "bounded score", A=a, B=b, scope=scope, tasks=c["tasks"] if c else 0,
                                      wtl=c["wtl"] if c else "-", aggregate=(c["aggregate"] if c else
                                      ("GMR (A/B)" if metric in ERROR_LIKE else "mean difference (A - B)")),
                                      value=c["value"] if c else None, finite_tasks=c["finite"] if c else 0))
        cells[block] = bc
    t.write_csv(out_dir / "metrics_per_task.csv", per_task)
    t.write_csv(out_dir / "metrics_comparisons.csv", comps)
    t.write_csv(out_dir / "metrics_missing.csv", missing or [dict(block="", line="", task="", seed="", kind="",
                                                                    reason="nothing missing")])
    (out_dir / "metrics.md").write_text("\n".join(summary_md(study, comps, missing)) + "\n")
    print(f"wrote {out_dir}/metrics*", file=sys.stderr)
    return 0


def summary_md(study, comps, missing) -> list[str]:
    fmt = tsg()._f
    md = [f"# {study}: Stage 2 secondary metrics (DECLARATION section 18)", "",
          "Status: exploratory, the owner's decision of 2026-12-15 to add these as secondary metrics; definitions our "
          "choice. The primary metrics (classification error, regression RMSE, GMR, W/T/L) are in summary.md and "
          "unchanged. Every row here is descriptive: no decision rule, no claim of a win. 3 evaluation seeds (50, 51, "
          "52), test rows; capped and cap-off (`_full`, the binding tasks only, own target scale) kept apart.", "",
          "- Prediction metrics come from the recorded test predictions (top-5 = mean of the members' probabilities "
          "or predictions, members as in summary.md). EM equals accuracy for single-label classification. Log-loss "
          "clips probabilities at 1e-7 and renormalises. AUC: binary, or one-vs-rest macro over the classes present "
          "in the test rows. Regression on the train-standardised target.",
          f"- Retrieval metrics use a {PROXY_NOTE}. MRR ranks all training cases (list length = number of training "
          f"cases; 0 when none is relevant). {RECALL_NOTE}. nDCG's ideal ranking is over all training cases. "
          "Not applicable (no retrieval step): TabPFN v2, CatBoost, TabM.",
          "- Error-like (log-loss, MAE, 1 - AUC, 1 - R^2, RMSE): W/T/L and GMR (A/B, < 1 means A lower); bounded "
          "scores: W/T/L (higher is better) and the mean difference A - B over tasks.", ""]
    for block in ("capped", "cap off"):
        md += [f"## {block}", "", "| metric | A | vs B | scope | tasks | W/T/L | aggregate | value | finite |",
               "|---|---|---|---|---:|---|---|---:|---:|"]
        md += [f"| {c['metric']} | {c['A']} | {c['B']} | {c['scope']} | {c['tasks']} | {c['wtl']} | {c['aggregate']} "
               f"| {fmt(c['value'])} | {c['finite_tasks']} |" for c in comps if c["block"] == block]
        md.append("")
    by = {}
    for x in missing:
        by.setdefault((x["block"], x["line"], x["kind"], x["reason"]), 0)
        by[(x["block"], x["line"], x["kind"], x["reason"])] += 1
    md += ["## Missing and not applicable (metrics_missing.csv)", "", "| block | line | kind | reason | cells |",
           "|---|---|---|---|---:|"]
    md += [f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {n} |" for k, n in sorted(by.items())]
    return md


# ============================================================================ inspect


INSPECT_ARMS = ("be_eval", "catboost_eval", "tabm_eval", "mnca_eval", "be_eval_full", "catboost_eval_full",
                "tabm_eval_full", "mnca_eval_full")


def inspect_rows(study, stem=None, seed=50, root=None, full_stem=None) -> list[dict]:
    """One row per Stage 2 arm (and TabPFN): what its first unit of (task, seed) records."""
    m, t = s2(), tsg()
    stem = stem or "classification__iris"
    full_stem = full_stem or m.binding_tasks()[0]
    rows = []
    for arm in INSPECT_ARMS:
        task = full_stem if m.is_full(arm) else stem
        cid = m.declared(arm)[0][0]
        u = t.try_unit(m.unit_key(study, arm, task, cid, seed), root)
        row = dict(arm=arm, task=task, seed=seed, unit=cid)
        if u is None:
            rows.append(dict(row, recorded="no complete unit"))
            continue
        try:
            p = np.asarray(tracking.load_unit(m.unit_key(study, arm, task, cid, seed), config=None, root=root,
                                              arrays=True).array("test_prediction"))
            shape = list(p.shape)
        except KeyError:
            shape = None
        states = list(u.states())
        cls = sg.task_type_of(task) == "classification"
        retr = RET_ARMS.get(arm) in ("nnknn_be", "modernnca_q")
        rows.append(dict(row, test_prediction=shape,
                         probabilities=bool(cls and shape and len(shape) == 2 and shape[1] > 1),
                         weights=("model" in states), states=states,
                         prediction_metrics="computable now from the recorded test predictions" if shape else
                         "not available: no test prediction recorded",
                         retrieval_metrics=("forward pass of the recorded weights (retrieval --arm " + arm + ")"
                                            if retr and "model" in states else
                                            "not applicable: no retrieval step")))
    for line in ("tabpfn8", "tabpfn8_full"):
        task = full_stem if line.endswith("_full") else stem
        got, why = read_pfn(study, line, task, seed, root)
        rows.append(dict(arm=line, task=task, seed=seed, unit="pfn8",
                         test_prediction=None if got is None else list(np.shape(got["pred"])),
                         probabilities=bool(got is not None and sg.task_type_of(task) == "classification"),
                         weights=False, states=["predictions"] if got is not None else [],
                         prediction_metrics=("computable now from the recorded test predictions" if got is not None
                                             else f"not available: {why}"),
                         retrieval_metrics="not applicable: no retrieval step"))
    rows.append(dict(arm="knn", task="*", seed="*", unit="-", test_prediction=None, probabilities=False,
                     weights=False, states=[], prediction_metrics="not a prediction line (retrieval reference)",
                     retrieval_metrics="computed from make_splits' inputs (retrieval --arm knn / knn_full)"))
    return rows


def cmd_inspect(a) -> int:
    rows = inspect_rows(a.study, a.task and tsg().resolve_task(a.task), a.seed, a.root,
                        a.full_task and tsg().resolve_task(a.full_task))
    print("| arm | task | test_prediction | probabilities | weights | prediction metrics | retrieval metrics |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arm']} | {r['task']} | {r.get('test_prediction', r.get('recorded'))} | "
              f"{r.get('probabilities', '-')} | {r.get('weights', '-')} | {r.get('prediction_metrics', '-')} | "
              f"{r.get('retrieval_metrics', '-')} |")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="what each Stage 2 line has recorded (reads one unit per arm)")
    i.add_argument("--study", default=sg.STUDY)
    i.add_argument("--task", default=None, help="capped task (default classification__iris)")
    i.add_argument("--full-task", default=None, help="binding task for the _full arms (default the first)")
    i.add_argument("--seed", type=int, default=50)
    i.add_argument("--root", default=None)
    r = sub.add_parser("retrieval", help="forward passes of the recorded weights; writes s2m units")
    r.add_argument("--arm", required=True, choices=tuple(RET_ARMS))
    r.add_argument("--study", required=True)
    r.add_argument("--tasks", nargs="+", default=None)
    r.add_argument("--seeds", nargs="+", type=int, default=None)
    r.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--chunk", type=int, default=256, help="test queries per step (be: at most its eval_rows)")
    r.add_argument("--root", default=None)
    s = sub.add_parser("summarize")
    s.add_argument("--study", required=True)
    s.add_argument("--tasks", nargs="+", default=None)
    s.add_argument("--out", default=None, help="default results/t1/<study>/stage2")
    s.add_argument("--root", default=None)
    a = p.parse_args(argv)
    if a.cmd == "inspect":
        return cmd_inspect(a)
    if a.cmd == "retrieval":
        return cmd_retrieval(a)
    records.check_study(a.study, a.root)
    return summarize(a.study, a.out, a.root, [tsg().resolve_task(x) for x in a.tasks] if a.tasks else None)


if __name__ == "__main__":
    raise SystemExit(main())
