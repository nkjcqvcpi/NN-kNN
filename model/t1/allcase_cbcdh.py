"""Heuzi's case-based CDH (two-tier NN-kNN adaptation) on the recorded all-case retrieval (pure functions, no I/O).

Exploratory, our choice, not a PI decision (configs/t1/handoff_20261126/p7-cb-cdh/DECLARATION.md).

The second tier is Heuzi's ``model.t1.case_based_cdh.CaseBasedCDH`` with his ``fixed`` metric, used unchanged: its
constructor builds the directed pair bank from the frozen first tier (each training case's 4 heaviest leave-one-out
neighbours, optional random pairs, plus every reverse pair), its ``_problem_keys`` gives the search keys (signed
difference, optional weighted midpoint, optional feature scale) and its adaptation NN-kNN holds the keys and the
signed solution differences. ``anchor_deltas`` computes, for given anchors, the correction ``Delta_a`` exactly as his
``tools/t1_case_based_cdh_compare.fixed_predictions`` does (double-precision Euclidean distance, softmax over every
eligible pair, classification restricted to pairs whose source class is the anchor class), but only for the anchors
it is given instead of every training case (his pilot adapts all cases, infeasible on 3000-row tasks).

How the corrected anchors are combined (our choice, the analogue of the pair-RF modes of
``model/t1/allcase_pair_adapter.py``):

* ``res``: ``final = p0_all + alpha * sum_{a in topK} w_a Delta_a`` (classification: ``w_a`` divided by the query's
  total weight); cases outside the K anchors keep their own solution, so ``alpha = 0`` is retrieval exactly.
* ``ren``: ``final = sum_{topK} w~_a (y_a + alpha Delta_a) = p0 + alpha * sum w~_a Delta_a`` (renormalised top K).

With every training case as anchor, ``res`` is his ``CaseBasedCDH.forward`` (``final = p0 + sum_a w_a Delta_a``)
mixed by his ``torch.lerp(p0, final, alpha)``. Classification: clamp at 0 and renormalise (a no-op here: a corrected
anchor is a mixture of destination one-hots).
"""
from __future__ import annotations

from itertools import product

import numpy as np
import torch

from model.nnknn_model import normalize_cases

MODES = ("res", "ren")  # tie order of the selection: res before ren (as pair-RF)
# Heuzi's cb3/cb4 grid (tools/t1_case_based_cdh_compare.py), repeated here so a change there cannot silently change
# a recorded unit; tests/test_t1_allcase_cbcdh.py asserts they are equal.
BANKS = (0, 4)
FEATURE_SCALES = ("standard", "retrieval")
CONTEXT_WEIGHTS = (0., 1., 3.)
TEMPERATURES = (.05, .15, .4)
STRENGTHS = (0., .25, .5, .75, 1.)
PAIR_NEIGHBORS = 4  # his min(SETTINGS["pair_neighbors"], top_k), top_k = 10 on every task
DISTANCE_BUDGET = 8_000_000  # distances per cdist chunk (64 MB in double)


def bank_grid():
    """His bank order: product(BANKS, FEATURE_SCALES, CONTEXT_WEIGHTS)."""
    return [dict(random_pairs=r, scale=s, context_weight=c) for r, s, c in product(BANKS, FEATURE_SCALES,
                                                                                   CONTEXT_WEIGHTS)]


def grid_rows(bank_index, settings):
    """Grid points of one bank in selection order: temperature, strength, then mode (his order, mode innermost)."""
    return [dict(bank=bank_index, **settings, tau=tau, strength=strength, mode=mode)
            for tau, strength, mode in product(TEMPERATURES, STRENGTHS, MODES)]


def select(rows):
    """His rule: lowest validation error, then validation task loss; remaining ties: the first in grid order."""
    return min(range(len(rows)), key=lambda i: (rows[i]["val_error"], rows[i]["val_task_loss"], i))


def case_labels(model):
    return model.labels.float().reshape(len(model.labels), -1)


@torch.no_grad()
def anchor_deltas(bank, query_features, case_features, labels, indices, temperatures, *,
                  budget=DISTANCE_BUDGET, votes_for=None):
    """Corrections ``Delta`` of the anchors ``indices`` (B, K) of B queries, one per temperature: (T, B, K, C).

    ``bank`` is a ``CaseBasedCDH`` (fixed metric); ``query_features`` (B, d) and ``case_features`` (n, d) are the frozen
    first tier's feature representation, ``labels`` (n, C) its case solutions. Also returns ``empty`` (B, K): anchors
    without any eligible pair (their Delta is 0). ``votes_for=i`` additionally returns the pair votes (T, K, P) of
    query i (0 on ineligible pairs) for a trace.
    """
    q = torch.as_tensor(query_features, dtype=torch.float32)
    cf = torch.as_tensor(case_features, dtype=torch.float32)
    idx = torch.as_tensor(np.array(indices), dtype=torch.long)
    B, K = idx.shape
    keys = bank._problem_keys(cf[idx], q[:, None, :]).flatten(0, 1)
    pair_keys = bank.adaptation.cases.double()
    pair_targets = bank.adaptation.labels
    C = pair_targets.shape[1]
    deltas = torch.zeros((len(temperatures), B * K, C), dtype=torch.float32)
    empty = torch.zeros(B * K, dtype=torch.bool)
    every = torch.arange(B * K)
    if bank.task_type == "classification":
        anchor_classes = labels[idx].argmax(-1).flatten()
        groups = [(every[anchor_classes == c], bank.source_classes == c) for c in range(labels.shape[1])]
    else:
        groups = [(every, torch.ones(len(pair_keys), dtype=torch.bool))]
    trace = None
    if votes_for is not None:
        trace = torch.zeros((len(temperatures), K, len(pair_keys)), dtype=torch.float32)
    for rows, eligible in groups:
        if not len(rows):
            continue
        if not eligible.any():
            empty[rows] = True
            continue
        cases, targets = pair_keys[eligible], pair_targets[eligible]
        positions = eligible.nonzero(as_tuple=True)[0]
        for chunk in rows.split(max(1, budget // len(cases))):
            # as fixed_predictions: double-precision distance, scores cast back to the key dtype, then softmax
            scores = -torch.cdist(keys[chunk].double(), cases).to(keys.dtype)
            for t, tau in enumerate(temperatures):
                votes = normalize_cases(scores, normalizer="softmax", tau=tau)
                deltas[t, chunk] = votes @ targets
                if trace is not None:
                    mine = (chunk // K) == votes_for
                    if mine.any():
                        trace[t, (chunk[mine] % K)[:, None], positions[None, :]] = votes[mine]
    out = dict(deltas=deltas.reshape(len(temperatures), B, K, C).numpy(), empty=empty.reshape(B, K).numpy())
    if trace is not None:
        out["votes"] = trace.numpy()
    return out


def full_correction(part, deltas, case_targets, kind, mode):
    """(base, full) of one mode at alpha = 1; ``deltas`` (B, K, C) of the anchors ``part["indices"]``."""
    d = np.asarray(deltas, dtype=np.float64)
    if mode == "res":
        base = np.asarray(part["p0_all"], dtype=np.float64)
        w = np.asarray(part["w_raw"], dtype=np.float64)
        if kind == "classification":
            w = w / np.asarray(part["total"], dtype=np.float64)[:, None]
    elif mode == "ren":
        base = np.asarray(part["p0"], dtype=np.float64)
        w = np.asarray(part["weights"], dtype=np.float64)
    else:
        raise ValueError(f"unknown mode {mode}")
    full = base + (w[..., None] * d).sum(1)
    if kind == "classification":
        full = np.maximum(full, 0.)
        full = full / full.sum(1, keepdims=True).clip(1e-12)
    if not np.isfinite(full).all():
        raise ValueError("non-finite case-based CDH prediction")
    return base, full


def mix(base, full, alpha):
    """His ``torch.lerp(p0, final, strength)``: alpha 0 is the mode's base, alpha 1 the full correction."""
    return base + alpha * (full - base)


def wrong_count(prediction, target, kind):
    if kind != "classification":
        return None
    return int((np.asarray(prediction).argmax(1) != np.asarray(target).astype(int)).sum())


def all_anchor_part(W, p0_all):
    """A context part whose anchors are every training case: indices 0..n-1, weights W (B, n) (recorded top K written
    in by the caller), total = row sums, and the recorded ``p0_all`` as base (``res`` mode only)."""
    W = np.asarray(W, dtype=np.float64)
    B, n = W.shape
    total = W.sum(1)
    return dict(indices=np.broadcast_to(np.arange(n), (B, n)), w_raw=W, total=total, weights=W / total[:, None],
                p0_all=np.asarray(p0_all, dtype=np.float64))


def first_query_trace(bank, votes, part, deltas, *, top=5):
    """Readable trace of query 0: anchors (case id, raw weight, renormalised weight, Delta) and each anchor's ``top``
    heaviest pairs (source, destination, vote, solution difference)."""
    pairs = bank.pair_case_ids.cpu().numpy()
    diffs = bank.adaptation.labels.cpu().numpy()
    anchors = []
    for k, case in enumerate(np.asarray(part["indices"][0])):
        v = votes[k]
        order = np.argsort(-v, kind="stable")[:top]
        anchors.append(dict(case=int(case), w_raw=float(part["w_raw"][0][k]), w_ren=float(part["weights"][0][k]),
                            delta=[float(x) for x in deltas[0, k]], eligible_pairs=int((v > 0).sum()),
                            pairs=[dict(source=int(pairs[j, 0]), destination=int(pairs[j, 1]), vote=float(v[j]),
                                        difference=[float(x) for x in diffs[j]]) for j in order if v[j] > 0]))
    return anchors
