"""Frozen solution differences on a selected AC-Audit retriever, for unseen rows."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit, ac_audit_release as release, ac_case_effects as ce
from model.t1 import ac_contrast as cc, allcase_fix as acf, records


@dataclass
class DifferenceReuse:
    retriever: torch.nn.Module
    fitted: dict
    weights: dict
    choice: str

    @torch.no_grad()
    def predict(self, X):
        """Use every stored case. Input X is already preprocessed as at training."""
        if X.ndim != 2 or not len(X) or X.device.type != "cpu":
            raise ValueError("Expected a non-empty CPU matrix of preprocessed inputs")
        model = self.retriever.eval()
        base = model.base
        n = base.case_count()
        cls = base.task_type == "classification"
        train = base.cases[:n].detach().numpy().astype(np.float64)
        cases = cc.values(self.fitted, train, train, cls)
        query = cc.values(self.fitted, train, X.detach().numpy(), cls)
        matrix = torch.from_numpy(cases.reshape(n, -1))
        y = base.labels[:n].double().reshape(n, -1)
        step = acf.eval_rows(n, base.feature_dim, fast_distance=model.spec.get("fast_distance", False))
        outputs = []
        for start in range(0, len(X), step):
            w = model.retrieve(X[start : start + step])["weights"].double()
            w /= w.sum(1, keepdim=True)
            vote = (w @ y).numpy()
            anchor = (w @ matrix).numpy().reshape(len(w), len(self.fitted), -1)
            options = ce.anchored(vote, query[start : start + step], anchor, self.fitted, cls)
            outputs.append(ce.mixture(options, self.weights))
        return np.concatenate(outputs)


def load(task, seed, method, root=None):
    from tools import t1_ac_case_effects as driver, t1_ac_pair_rf as rf
    from tools.t1_ac_oof import required

    entry = release._entry(task, seed, None)
    fit = required(
        rf.key(driver.DELTA, task, seed, "fit"),
        dict(source=entry, estimator=cc.SETTINGS, algorithm="anchor_effects_v1"),
        root,
        False,
    )
    unit = required(rf.key(driver.PLAIN, task, seed, "eval"), root=root, arrays=False)
    sources = unit.config["sources"]
    if (
        sources["delta"] != rf.identity(fit)
        or sources["base"]["digest"] != entry["result_digest"]
        or sources["base"]["unit"] != entry["source"]
        or unit.config["protocol"] != driver.CONFIG
    ):
        raise ValueError("Solution-difference model does not match AC-Audit")
    state = fit.load_state("heads", map_location="cpu")
    if tracking.state_digest(state) != fit.states()["heads"]["state_sha256"]:
        raise ValueError("Invalid function state digest")
    heads = records.unpack(state)
    weights = records.record(unit, "weights")[method]
    if list(heads) != records.record(fit, "row")["heads"] or set(weights) != {"base", *heads}:
        raise ValueError("Wrong solution functions")
    if method == "fixed" and weights["base"] != 0.25:
        raise ValueError("Unexpected mixing rule")
    return DifferenceReuse(ac_audit.load(task, seed, root=root), heads, weights, method)
