"""Per-query retrieval flags of a recorded all-case core (pure functions, no I/O).

Exploratory, our choice, not a PI decision (configs/t1/fix_pairrf_20261207_r760/DECLARATION.md). Driver:
tools/t1_fix_pairrf.py. ``query_flags`` gives, for every query row, the quantities whose per-unit totals
``allcase_fix.diagnostics`` records with each evaluation unit (same retrieval, same thresholds), so that the effect of
the pair random-forest adapter can be split by query: whether the top-1 case (highest attention) is collapsed (learned
distance < 1e-8 without being an exact input duplicate of the query), whether the top-1 case's effective weight row has
a negative entry, and the attention mass on collapsed cases and on cases with a negative weight entry.
"""
from __future__ import annotations

import numpy as np
import torch

from model.t1 import allcase_fix as acf

FLAGS = ("top1_collapsed", "top1_duplicate", "top1_neg_case", "collapsed_mass", "neg_case_mass", "top1_weight")


@torch.no_grad()
def query_flags(model: acf.AllCaseFix, X: torch.Tensor) -> dict:
    """{flag: array [n_queries]} on the query rows ``X`` (no exclusion: queries are not cases), plus ``neg_cases``
    (number of cases whose effective weight row has a negative entry) and ``n_cases``. ``top1_collapsed`` summed
    equals ``allcase_fix.diagnostics(...)['test_top1_collapsed']`` on the same rows (tested)."""
    base = model.base
    was = base.training
    base.eval()
    n = base.case_count()
    neg_case = (model.weights() < 0).any(1)
    cases = base.cases[:n]
    step = acf.eval_rows(n, max(base.feature_dim, cases.shape[1]))
    out = {k: [] for k in FLAGS}
    for s in range(0, X.shape[0], step):
        xb = X[s:s + step]
        r = model.retrieve(xb)
        d, w = r["distances"], r["weights"]
        dup = (xb.unsqueeze(1) == cases.unsqueeze(0)).all(-1)  # [B, N] exact input duplicates
        coll = (d < acf.COLLAPSE_DISTANCE) & ~dup
        top = w.argmax(1)
        rows = torch.arange(xb.shape[0])
        out["top1_collapsed"].append(coll[rows, top])
        out["top1_duplicate"].append(dup[rows, top])
        out["top1_neg_case"].append(neg_case[top])
        out["collapsed_mass"].append((w * coll.to(w.dtype)).sum(1))
        out["neg_case_mass"].append((w * neg_case.to(w.dtype)[None, :]).sum(1))
        out["top1_weight"].append(w[rows, top])
    base.train(was)
    res = {k: (torch.cat(v).cpu().numpy() if v else np.zeros(0)) for k, v in out.items()}
    for k in ("top1_collapsed", "top1_duplicate", "top1_neg_case"):
        res[k] = res[k].astype(bool)
    for k in ("collapsed_mass", "neg_case_mass", "top1_weight"):
        res[k] = res[k].astype(np.float64)
    res["neg_cases"] = int(neg_case.sum())
    res["n_cases"] = int(n)
    return res
