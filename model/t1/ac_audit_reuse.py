"""Frozen AC-Audit with query-level reuse. No dataset or query labels required.

Use ac_audit.load_reuse(task, seed).predict(X) for new, preprocessed CPU
queries. Unlike the three training folds, inference uses the full case base.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit, ac_audit_release, insert_clean, records


@dataclass
class Reuse:
    retriever: torch.nn.Module
    choice: str
    fitted: object
    alpha: float | None = None

    @torch.no_grad()
    def predict(self, X: torch.Tensor) -> np.ndarray:
        """Probabilities or standardized regression predictions on unseen queries."""
        if X.ndim != 2 or not len(X) or X.device.type != "cpu":
            raise ValueError("Expected a non-empty CPU matrix of preprocessed inputs")
        vote = ac_audit.predict(self.retriever, X).astype(np.float64)
        if self.choice == "base":
            return vote
        return self._adapt(self._neighbours(X), vote)

    @torch.no_grad()
    def _neighbours(self, X):
        base = self.retriever.base
        raw = base.cases[:base.case_count()].numpy().astype(np.float64)
        sd = raw.std(0)
        # Training used the official prediction batch size for p0_all and
        # 128 rows per call for the top ten. Reproduce both chunking rules.
        return insert_clean.extend_context(dict(
            task_type=base.task_type, K=10, feature_space="common_input",
            feature_mean=raw.mean(0), feature_std=np.where(sd < 1e-6, 1., sd)), self.retriever, X)

    def _adapt(self, ctx, vote):
        if self.choice == "base":
            return vote
        test = dict(ctx["test"], p0_all=vote)
        if self.choice == "cross":
            from tools import t1_ac_query_adapt as qa
            pred = qa.predict(ctx, test, "query", self.fitted)
            return qa.blend(vote, pred, self.alpha)
        from model.t1 import oof_adaptation as oa
        return oa.predict(self.fitted, ctx, test)[self.choice]


def load(task, seed, *, method="correct", root=None, study=None):
    from tools import t1_ac_oof as oo, t1_ac_pair_rf as rf, t1_ac_query_control as ctl
    if method not in ("correct", "cross"):
        raise ValueError("Expected correct or cross")
    if study is None:
        study = oo.CENTERED_STUDY
    if study not in (oo.OOF_STUDY, oo.CENTERED_STUDY):
        raise ValueError("Unknown correction study")
    entry = ac_audit_release._entry(task, seed, None)
    model = ac_audit.load(task, seed, root=root)
    original = rf.load_context(oo.SOURCE, entry, root)
    cross = oo.required(rf.key(ctl.OOF_STUDY, task, seed, "ctx"), root=root, arrays=False)
    if (cross.config["source"] != rf.identity(original) or cross.config["protocol"] != oo.PROTOCOL
            or len(cross.config["folds"]) != oo.folds.FOLDS):
        raise ValueError("Wrong OOF context")
    if method == "correct":
        unit = oo.required(rf.key(study, task, seed, "correction"), root=root, arrays=False)
        sources = unit.config["sources"]
        if sources["base_ctx"] != rf.identity(original) or sources["oof_ctx"] != rf.identity(cross):
            raise ValueError("Correction does not match this AC-Audit model")
        choice = records.record(unit, "selection")["correct"]
        if choice not in ("base", "local", "context"):
            raise ValueError("Invalid validation choice")
        if choice == "base":
            return Reuse(model, choice, None)
        state_name, alpha = "model", None
    else:
        unit = oo.required(rf.key(ctl.STUDY, task, seed, "fit"), root=root, arrays=False)
        sources = unit.config["inputs"]
        if sources["original"] != rf.identity(original) or sources["cross"] != rf.identity(cross):
            raise ValueError("ExtraTrees does not match this AC-Audit model")
        state_name = choice = "cross"
        alpha = records.record(unit, "selection")["cross"]["alpha"]
        if alpha not in ctl.qa.ALPHAS:
            raise ValueError("Unknown mixing coefficient")
    state = unit.load_state(state_name, map_location="cpu")
    if tracking.state_digest(state) != unit.states()[state_name]["state_sha256"]:
        raise ValueError("Wrong adapter state digest")
    fitted = records.unpack(state)
    if method == "correct" and fitted.get("centered", False) != (study == oo.CENTERED_STUDY):
        raise ValueError("Incorrect feature transform for correction study")
    return Reuse(model, choice, fitted, alpha)
