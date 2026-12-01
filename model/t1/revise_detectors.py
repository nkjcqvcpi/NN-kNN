"""Mislabel detectors used as REVISE flaggers, detection metrics and the drop repair (study ``revnoise_20261130``).

Exploratory, our choice, not a PI decision. Nothing here edits ``model/t1/revise.py``: the four existing flaggers
(``provenance_only``, ``bias_only``, ``random``, ``oracle``) keep exactly the keys of ``revise.flag_ranking`` (checked by
``tests/test_t1_revise_noise.py`` against that function), and the new ones are added beside them.

Every flagger is a *key* per active training case; the ranking is ``np.lexsort((case_ids, key))``, lowest key = most
suspicious first, the same rule as ``revise.flag_ranking``.

Detectors (all computed on the trained core, no retraining):

* ``provenance_only``: Q where evidenced, else 0.5 (``revise.flag_ranking``).
* ``bias_only``: B, the within-cohort percentile of the learned case bias (``revise.flag_ranking``).
* ``random``: ``np.random.default_rng(seed).random(n)`` (what ``flagging_ablation`` draws; only ``random`` uses that rng).
* ``oracle``: 0 for corrupted rows, 1 otherwise (upper reference; uses the truth).
* ``self_confidence``: the core's train-LOO probability of the case's own (possibly noisy) label, each training case
  queried against all other cases (``ActivationEngine`` with ``query_case_ids``: its own slot excluded).
* ``knn_shapley``: KNN-Shapley (Jia et al. 2019, closed form, ``baselines.knn_shapley``) over the core's learned
  retrieval scores, K = the core's top_k, reference queries = the training cases leave-one-out with their noisy labels.
* ``knn_shapley_raw``: the same on raw Euclidean distance in model input space (``data.X_train``), K = 5 (our choice,
  the common Jia et al. setting), self excluded. Distances are exact and rounded to 1e-12 (``neg_distances``), so
  tied distances are ordered by case id.
* ``loo_value``: leave-one-out value L(S without c) - L(S) of the core's retrieval prediction, nll, averaged over the
  train-LOO reference queries (``ActivationEngine.removal_values``); a harmful case has a negative value.

Reference set (declared): the primary detectors above use the *noisy training set by leave-one-out*; no detector uses
a clean label. The ``*_valref`` variants use the clean *validation* rows as reference queries instead (Jia et al.'s
original setting; they see clean validation labels, which the core's early stopping also sees):
``knn_shapley_valref``, ``knn_shapley_raw_valref``, ``loo_value_valref``.

Drop repair (no reviewer, no retraining): the top-b flagged cases are masked out of the core's memory and the test rows
are predicted by the same retrieval (engine on the test rows, ``predict(mask)``) = ``test_M1drop_*``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from .baselines import ActivationEngine, knn_shapley
from .revise import InterventionLog, evaluate_m0_m1_m2, influenced_by

EXISTING = ("provenance_only", "bias_only", "random", "oracle")
PRIMARY = ("self_confidence", "knn_shapley", "knn_shapley_raw", "loo_value")
VALREF = ("knn_shapley_valref", "knn_shapley_raw_valref", "loo_value_valref")
ALL_DETECTORS = EXISTING + PRIMARY + VALREF
RAW_K = 5
DISTANCE_DECIMALS = 12
# The detector settings a revnoise config must state in ``revise.detectors`` (part of every unit's config identity, so a
# change here cannot silently reuse finished units): K of knn_shapley_raw, K of knn_shapley (the core's top_k), the raw
# distance and the tie rule. Bump spec_version whenever a detector's computation changes.
DETECTOR_SPEC = {"spec_version": 1, "raw_k": RAW_K, "learned_k": "core_top_k",
                 "distance": f"euclidean_exact_round{DISTANCE_DECIMALS}", "ties": "case_id"}


def neg_distances(Xq: torch.Tensor, Xc: torch.Tensor, exclude_self: bool, chunk: int = 128,
                  decimals: int = DISTANCE_DECIMALS) -> np.ndarray:
    """-||x_q - x_c|| (float64) [queries, cases]; the diagonal is -inf when ``exclude_self`` (queries = cases).

    Exact pairwise differences (``torch.cdist`` with ``compute_mode='donot_use_mm_for_euclid_dist'``, not the matmul
    expansion, whose ~1e-15 rounding noise would order exactly tied distances instead of the case id), then rounded to
    ``decimals`` places, so equal distances are equal bit for bit on every host and ties fall back to the case id.
    """
    Xq = Xq.detach().cpu().double()
    Xc = Xc.detach().cpu().double()
    out = np.empty((Xq.shape[0], Xc.shape[0]))
    for s in range(0, Xq.shape[0], chunk):
        d = torch.cdist(Xq[s:s + chunk], Xc, compute_mode="donot_use_mm_for_euclid_dist").numpy()
        out[s:s + chunk] = -np.round(d, decimals)
    if exclude_self:
        if Xq.shape[0] != Xc.shape[0]:
            raise ValueError("exclude_self needs queries equal to cases")
        np.fill_diagonal(out, -np.inf)
    return out


def existing_key(method: str, scores, rng: np.random.Generator, truth: np.ndarray | None) -> np.ndarray:
    """The key ``revise.flag_ranking`` sorts for the four existing methods (same expressions)."""
    n = len(scores.case_ids)
    if method == "provenance_only":
        return np.where(scores.evidenced, scores.Q, 0.5)
    if method == "bias_only":
        return scores.B
    if method == "random":
        return rng.random(n)
    if method == "oracle":
        if truth is None:
            raise ValueError("oracle flagging needs ground truth")
        return np.where(truth, 0.0, 1.0)
    raise ValueError(method)


def detector_keys(model, data, scores, seed: int, truth: np.ndarray, methods=ALL_DETECTORS,
                  raw_k: int = RAW_K) -> tuple[dict, dict]:
    """``({method: key}, info)`` for the trained full-memory core; lowest key = most suspicious.

    ``raw_k`` is K of the raw-distance KNN-Shapley detectors (``revise.detectors.raw_k`` in a revnoise config)."""
    n = model.case_count()
    keys: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {}
    rng = np.random.default_rng(seed)
    for m in EXISTING:
        if m in methods:
            keys[m] = np.asarray(existing_key(m, scores, rng, truth), dtype=float)
    full = np.ones(n, dtype=bool)
    y_noisy = data.y_train.detach().cpu().numpy().astype(np.int64).reshape(-1)
    C = int(data.num_classes or int(y_noisy.max()) + 1)
    if any(m in methods for m in ("self_confidence", "knn_shapley", "loo_value")):
        eng = ActivationEngine(model, data.X_train, data.y_train, query_case_ids=torch.arange(n))
        info["engine_train_check_max_abs_diff"] = eng.check_max_abs_diff
        if "self_confidence" in methods:
            P = eng.predict(full)
            keys["self_confidence"] = P[np.arange(n), eng.y]
        if "knn_shapley" in methods:
            keys["knn_shapley"] = knn_shapley(eng)
        if "loo_value" in methods:
            keys["loo_value"] = eng.removal_values(full, "nll")[0]
        del eng
    if "knn_shapley_raw" in methods:
        raw = ActivationEngine.from_arrays(neg_distances(data.X_train, data.X_train, True), y_noisy, y_noisy,
                                           top_k=raw_k, num_classes=C)
        keys["knn_shapley_raw"] = knn_shapley(raw)
        del raw
    if any(m in methods for m in ("knn_shapley_valref", "loo_value_valref")):
        ev = ActivationEngine(model, data.X_val, data.y_val)
        info["engine_val_check_max_abs_diff"] = ev.check_max_abs_diff
        if "knn_shapley_valref" in methods:
            keys["knn_shapley_valref"] = knn_shapley(ev)
        if "loo_value_valref" in methods:
            keys["loo_value_valref"] = ev.removal_values(full, "nll")[0]
        del ev
    if "knn_shapley_raw_valref" in methods:
        y_val = data.y_val.detach().cpu().numpy().astype(np.int64).reshape(-1)
        rv = ActivationEngine.from_arrays(neg_distances(data.X_val, data.X_train, False), y_noisy, y_val,
                                          top_k=raw_k, num_classes=C)
        keys["knn_shapley_raw_valref"] = knn_shapley(rv)
    unknown = set(methods) - set(keys)
    if unknown:
        raise ValueError(f"unknown flagging method(s) {sorted(unknown)}")
    for m, k in keys.items():
        if k.shape != (n,) or not np.all(np.isfinite(k)):
            raise ValueError(f"detector {m} gave a key of shape {k.shape} or a non-finite value")
    return keys, info


def ranking(key: np.ndarray, case_ids: np.ndarray) -> np.ndarray:
    """Active-slot indices, most suspicious first (``revise.flag_ranking``'s rule)."""
    return np.lexsort((case_ids, key))


def auroc(truth: np.ndarray, suspicion: np.ndarray) -> float:
    """Mann-Whitney AUROC with average ranks for ties (= sklearn roc_auc_score); nan with one class only."""
    truth = np.asarray(truth, dtype=bool)
    pos, neg = int(truth.sum()), int((~truth).sum())
    if not pos or not neg:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(suspicion)
    return float((r[truth].sum() - pos * (pos + 1) / 2) / (pos * neg))


def average_precision(truth: np.ndarray, suspicion: np.ndarray) -> float:
    """sklearn's average_precision_score (step-wise, tied scores form one threshold)."""
    truth = np.asarray(truth, dtype=bool)
    if not truth.any():
        return float("nan")
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(truth, suspicion))


def detection_metrics(key: np.ndarray, truth: np.ndarray, case_ids: np.ndarray) -> dict[str, float]:
    """AUROC, AP (suspicion = -key) and precision at the noise count (lexsort order, as flagged)."""
    truth = np.asarray(truth, dtype=bool)
    nb = int(truth.sum())
    order = ranking(key, case_ids)
    return {"auroc": auroc(truth, -key), "ap": average_precision(truth, -key),
            "pnc": float(truth[order[:nb]].mean()) if nb else float("nan")}


def budget_count(frac: float, n: int) -> int:
    """Review budget b = floor(frac * n + 0.5) training cases (at least 1; our choice)."""
    if isinstance(frac, bool) or not 0.0 < float(frac) <= 1.0:
        raise ValueError(f"review budget fraction must be in (0, 1], got {frac!r}")
    return max(1, int(np.floor(float(frac) * int(n) + 0.5)))


def frac_tag(frac: float) -> str:
    """Label part of a budget fraction: 0.05 -> 'f05', 0.1 -> 'f10', 0.125 -> 'f12.5'."""
    pct = round(float(frac) * 100, 6)
    return f"f{int(pct):02d}" if pct == int(pct) else f"f{pct:g}"


def drop_metrics(engine_test, order: np.ndarray, b: int) -> dict[str, float]:
    """Test accuracy and nll of the core's retrieval with the top-b flagged cases masked out (no retraining)."""
    mask = np.ones(engine_test.n, dtype=bool)
    mask[order[:b]] = False
    P = engine_test.predict(mask)
    y = engine_test.y
    return {"accuracy": float((P.argmax(1) == y).mean()),
            "loss": float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-8, None)).mean())}


def noise_flagging_ablation(model, data, keys: dict[str, np.ndarray], core_cfg, *, truth_corrupted: np.ndarray,
                            true_labels: np.ndarray, budgets: list[tuple[float, int]], methods: list[str],
                            retrain_epochs: int, run_id: str, core_optimizer=None, retrain_lr_scale: float = 1.0,
                            capture_artifacts: bool = False, matched_training_control: bool = False,
                            engine_test=None) -> list[dict[str, Any]]:
    """``revise.flagging_ablation`` with precomputed keys, budgets as ``(fraction, count)`` and extra fields.

    Per method and budget, exactly as ``flagging_ablation``: a simulated reviewer inspects the top-b flagged cases and
    relabels the truly corrupted ones (M1 = edit only, M2 = edit + ``retrain_epochs``, MC = matched control). Added:
    ``review_budget_frac``, the method's own detection metrics (``detect_auroc``, ``detect_ap``,
    ``precision_at_noisecount``), every detector's detection metrics (``det_<name>_{auroc,ap,pnc}``) and the drop repair
    (``test_M1drop_accuracy``, ``test_M1drop_loss``; engine on the test rows).
    """
    ids = model.active_case_ids().cpu().numpy()
    if model.case_count() != len(data.y_train) or not np.array_equal(ids, np.arange(len(data.y_train))):
        raise ValueError("the ablation expects the full-memory model whose slots equal training rows")
    truth = np.asarray(truth_corrupted, dtype=bool)
    for frac, b in budgets:
        if isinstance(b, bool) or not isinstance(b, (int, np.integer)) or not 0 <= b <= len(ids):
            raise ValueError("review budgets must be integer counts within the active case base")
    det = {m: detection_metrics(k, truth, ids) for m, k in keys.items()}
    det_fields = {f"det_{m}_{k}": v for m, d in det.items() for k, v in d.items()}
    if engine_test is None:
        engine_test = ActivationEngine(model, data.X_test, data.y_test)
    full = drop_metrics(engine_test, np.zeros(0, dtype=np.int64), 0)
    n_bad = int(truth.sum())
    rows = []
    for method in methods:
        order = ranking(keys[method], ids)
        for frac, b in budgets:
            inspected = order[:b]
            hits = inspected[truth[inspected]]
            log = InterventionLog(f"{run_id}-{method}-b{b}")

            def edit(m, lg, hits=hits, method=method):
                for slot in hits:
                    lg.relabel(m, int(ids[slot]), int(true_labels[slot]), actor="simulated_oracle_reviewer",
                               reason=f"flagged_by_{method}")
                return [int(ids[s]) for s in hits]

            y_fixed = data.y_train.clone()
            if len(hits):
                y_fixed[torch.as_tensor(hits)] = torch.as_tensor(true_labels[hits], dtype=y_fixed.dtype)
            res = evaluate_m0_m1_m2(
                model, data, core_cfg, edit, log, retrain_epochs=retrain_epochs,
                influenced_mask=lambda m, e: influenced_by(m, data.X_test, e), y_train=y_fixed,
                core_optimizer=core_optimizer, retrain_lr_scale=retrain_lr_scale,
                capture_artifacts=capture_artifacts, matched_training_control=matched_training_control)
            drop = drop_metrics(engine_test, order, b)
            rows.append({
                "method": method,
                "review_budget": int(b),
                "review_budget_frac": float(frac),
                "n_train": int(len(ids)),
                "n_noisy": n_bad,
                "precision_at_budget": float(truth[inspected].mean()) if b else 0.0,
                "recall_at_budget": float(truth[inspected].sum() / max(n_bad, 1)),
                "cases_inspected": int(b),
                "corrections": len(hits),
                "detect_auroc": det[method]["auroc"],
                "detect_ap": det[method]["ap"],
                "precision_at_noisecount": det[method]["pnc"],
                "test_M1drop_accuracy": drop["accuracy"],
                "test_M1drop_loss": drop["loss"],
                "test_engine_full_accuracy": full["accuracy"],
                "engine_test_check_max_abs_diff": float(engine_test.check_max_abs_diff),
                **det_fields,
                **{k: v for k, v in res.items() if k != "edited_case_ids"},
                "interventions": log.records,
            })
    return rows
