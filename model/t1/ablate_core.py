"""Per-case design ablation of the all-case NN-kNN core (``tools/t1_grid_search.py`` families ``nnknn_abl_nob``,
``nnknn_abl_shw``, ``nnknn_abl_wknn``, ``nnknn_abl_knn``; study ablate_20261208_r760).

Exploratory, our choice, not a PI decision (configs/t1/ablate_20261208/DECLARATION.md). Opt-in: only a grid config
whose ``families`` name one of these families reaches this module; every other family and every Table 1 code path are
unchanged and never import it. The shared core files (model/nnknn_model.py, model/common/core.py) are used, never
edited.

Every arm is the control ``nnknn_ac`` of model/t1/allcase_fix.py (``AllCaseFix`` with leaky glocal weights, floored
class-mass loss, leave-one-out by id, softmax over every case, built by ``allcase_fix.build`` with the same RNG use and
trained by ``allcase_fix.train``) with some of its parameters FROZEN (``requires_grad`` false, so ``make_optimizer``
leaves them out and Adam never moves them). Nothing in the code path changes; only what is learned does:

* the per-case score is ``z_n = b_n - d_n(q)``, ``d_n(q) = sqrt(sum_d W_nd (q_d - c_nd) ** 2)`` and
  ``W = leaky(G) @ leaky(F)`` with per-case mixing ``G`` [N, S] (``glocal_weights``) over shared patterns ``F`` [S, D]
  (``glocal_weightor.feature_weights``); prediction = softmax(z / tau) over every stored case.
* ``nob`` (a): no per-case bias: ``b`` set to 0 and frozen (the knn_mean warm start is replaced). A constant bias is
  invisible to the softmax over cases, so this equals "bias frozen at its uniform initial value".
* ``shw`` (b): shared feature weights: ``G`` frozen at its initial value. ``NN_KNN_Model`` initialises every row of
  ``G`` to ``softmax(ones(S)) = 1/S``, so every case keeps the same mixing and ``W_n = mean_s leaky(F_s)`` for all n:
  ONE weight vector for all cases, learned through the same ``F`` parameters, initial value, learning rate and
  optimizer group as the control (the arm starts from exactly the control's initial W). Chosen over "S = 1": with one
  pattern each case still has a learned scalar ``leaky(g_n)`` (a per-case bandwidth), so the weights would not be
  shared.
* ``wknn`` (c): both (= a learned diagonal-metric soft kNN with temperature tau; with representation ``mlp`` the metric
  sits on the jointly learned MLP features).
* ``knn`` (d): the floor, nothing learned: representation ``raw`` (no MLP), ``W`` exactly 1 (``F`` = e_1 rows, ``G`` =
  e_1 columns: ``W_nd = leaky(1) * leaky(1) = 1``), ``b`` = 0, the winner's tau; ``d`` is the Euclidean distance of the
  preprocessed inputs. Not trained (there is no trainable parameter); the validation loss is recorded once.

``spec`` (``info['spec']['ablation']``) records what is frozen; ``parameter_counts`` gives the learned parameters by
role. Prediction, reload and diagnostics are allcase_fix's (``predict``, ``from_state``, ``diagnostics``).
"""
from __future__ import annotations

import dataclasses
from typing import Callable

import numpy as np
import torch

from model.common.core import CoreConfig
from model.t1 import allcase_fix as acf

CORE_FAMILY = acf.CONTROL  # "nnknn_ac": the code path of every arm
SPECS = {
    "nnknn_abl_nob": dict(bias="zero", mixing="learned", patterns="learned"),
    "nnknn_abl_shw": dict(bias="learned", mixing="frozen", patterns="learned"),
    "nnknn_abl_wknn": dict(bias="zero", mixing="frozen", patterns="learned"),
    "nnknn_abl_knn": dict(bias="zero", mixing="frozen", patterns="identity"),
}
CONTROL_SPEC = dict(bias="learned", mixing="learned", patterns="learned")
FAMILIES = tuple(SPECS)
ARM = {"nnknn_abl_nob": "nob", "nnknn_abl_shw": "shw", "nnknn_abl_wknn": "wknn", "nnknn_abl_knn": "knn"}
FAMILY = {v: k for k, v in ARM.items()}


def check_spec(spec: dict) -> dict:
    if (spec.get("bias") not in ("learned", "zero") or spec.get("mixing") not in ("learned", "frozen")
            or spec.get("patterns") not in ("learned", "identity")):
        raise ValueError(f"unknown ablation spec {spec!r}")
    if spec["patterns"] == "identity" and (spec["bias"] != "zero" or spec["mixing"] != "frozen"):
        raise ValueError("identity weights (plain soft kNN) freeze the bias and the mixing too")
    return dict(bias=spec["bias"], mixing=spec["mixing"], patterns=spec["patterns"])


@torch.no_grad()
def freeze(model: acf.AllCaseFix, spec: dict) -> None:
    """Apply ``spec`` to a freshly built model (before any training step)."""
    base = model.base
    if spec["bias"] == "zero":
        base.biases.fill_(0.0)
        base.biases.requires_grad_(False)
        base.t1_bias_init = {"rule": "fixed_zero", "replaced": dict(base.t1_bias_init)}
        base.case_default_bias = 0.0
    G, Fw = base.glocal_weights, base.glocal_weightor.feature_weights
    if spec["mixing"] == "frozen":
        n = base.case_count()
        if spec["patterns"] != "identity" and not bool((G[:n] == G[:1]).all()):
            raise AssertionError("the mixing must be shared by every case when it is frozen (NN_KNN_Model init 1/S)")
        G.requires_grad_(False)
    if spec["patterns"] == "identity":
        Fw.zero_()
        Fw[0].fill_(1.0)
        G.zero_()
        G[:, 0] = 1.0
        Fw.requires_grad_(False)
    base._invalidate_case_cache()


def trainable(model: acf.AllCaseFix) -> list[str]:
    """Names of the parameters that receive gradient in the retrieval (``negative_weights`` is unused by the
    all-case path and left out)."""
    return [k for k, p in model.base.named_parameters() if p.requires_grad and k != "negative_weights"]


def parameter_counts(model: acf.AllCaseFix, spec: dict) -> dict:
    """Learned parameters by role: per-case bias (N), per-case mixing (N x S), shared patterns (S x D'), encoder
    (MLP; 0 for raw); ``per_case`` = bias + mixing, ``shared`` = patterns + encoder. ``weight_dof`` = the dimension of
    the feature weights as a function of the case: N x D' when the mixing is learned (rank <= S per case), D' when it
    is shared, 0 for identity. tau is selected, not learned, and not counted."""
    base = model.base
    n = base.case_count()
    S, D = base.glocal_weightor.feature_weights.shape
    enc = sum(p.numel() for p in base.feature_extractor.parameters()) if base.feature_extractor is not None else 0
    bias = n if spec["bias"] == "learned" else 0
    mixing = n * S if spec["mixing"] == "learned" else 0
    patterns = S * D if spec["patterns"] == "learned" else 0
    encoder = enc if spec["patterns"] != "identity" else 0
    return dict(n_cases=int(n), patterns_S=int(S), feature_dim=int(D), input_dim=int(base.cases.shape[1]),
                bias=int(bias), mixing=int(mixing), patterns=int(patterns), encoder=int(encoder),
                per_case=int(bias + mixing), shared=int(patterns + encoder), total=int(bias + mixing + patterns + encoder),
                weight_dof=int(n * D if spec["mixing"] == "learned" else (D if spec["patterns"] == "learned" else 0)))


def fit(family: str, params: dict, data: dict, seed: int, epochs: int, patience: int,
        core_settings: Callable[[dict], dict], spec: dict | None = None):
    """Fit the arm on the grid's train/validation dict (validation rows are only scored). ``spec`` overrides the
    family's (tests only; ``CONTROL_SPEC`` gives the control ``nnknn_ac`` bit for bit)."""
    if family not in SPECS and spec is None:
        raise ValueError(f"unknown ablation family {family!r}")
    spec = check_spec(spec if spec is not None else SPECS[family])
    params = acf.check_parameters(CORE_FAMILY, params)
    if spec["patterns"] == "identity" and params["representation"] != "raw":
        raise ValueError(f"{family}: plain soft kNN takes the inputs as they are: representation must be raw")
    task = data["task"]
    cc = CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience, **core_settings(params))
    acf_spec = dict(family=family, task=task, classes=data["classes"], seed=int(seed),
                    n_features=int(data["X_train"].shape[1]), **acf.SWITCHES[CORE_FAMILY],
                    lambda_case_bias=float(cc.lambda_case_bias), bias_penalty_active=bool(cc.lambda_case_bias),
                    ablation=dict(spec))
    model = acf.build(data["X_train"], data["y_train"], cc, data["classes"], acf_spec)
    freeze(model, spec)
    names = trainable(model)
    if names:
        opt, record = acf.train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc)
        opt_state = opt.state_dict()
    else:  # plain soft kNN: nothing to learn
        val, _ = acf.validation_loss(model, data["X_val"], data["y_val"])
        record, opt_state = dict(best_epoch=0, best_val=val, epochs_run=0, history=[]), None
    counts = parameter_counts(model, spec)
    info = dict(core=dataclasses.asdict(cc), spec=acf_spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=opt_state,
                ablation=dict(spec=dict(spec), trainable=names, counts=counts), **record)
    return model, info


@torch.no_grad()
def predict(model: acf.AllCaseFix, X) -> np.ndarray:
    return acf.predict(model, X)


@torch.no_grad()
def diagnostics(model: acf.AllCaseFix, X, y) -> dict:
    """``allcase_fix.diagnostics`` plus the arm's spec and learned-parameter counts."""
    out = acf.diagnostics(model, X, y)
    spec = check_spec(model.spec.get("ablation") or CONTROL_SPEC)
    out["ablation"] = dict(spec=spec, counts=parameter_counts(model, spec))
    return out


def from_state(state: dict) -> acf.AllCaseFix:
    """Rebuild a trained arm from a trial unit's ``model`` state (``allcase_fix.from_state``)."""
    return acf.from_state(state)
