"""AC-Audit with a fixed softmax temperature derived from the initial training geometry.

The only grid change from nnknn_aa_all_i is radius_divisor in place of tau.
The trained model has the ordinary audit_ablate.from_state format.
"""
from __future__ import annotations

import dataclasses
import math
from numbers import Real

import torch

from model.common.core import CoreConfig
from model.common.geometry import active_case_features
from model.t1 import allcase_fix as acf
from model.t1 import audit_ablate as aa
from model.t1.records import storable

FAMILY = "nnknn_aa_all_i"
MIN_TAU = 1e-8  # same floor as normalize_cases and log_space_class_loss
MATRIX_THRESHOLD = 800


def matrix_distance(q: torch.Tensor, c: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Evaluate the same weighted distances without allocating a [batch, cases, features] tensor."""
    dtype = q.dtype
    q, c, W = q.double(), c.double(), W.double()
    wc = W * c
    norms = q.square() @ W.T + (wc * c).sum(1)
    squared = torch.addmm(norms, q, wc.T, alpha=-2)
    # With nonnegative W, the two norm terms also bound the cross term.
    # Recompute ambiguous pairs by subtraction, so an almost-duplicate retains
    # its distance and gradient. Bound scratch space even for many exact ties.
    with torch.no_grad():
        ambiguous = squared <= (8 * q.shape[1] * torch.finfo(q.dtype).eps) * norms
        i, j = ambiguous.nonzero(as_tuple=True)
    if i.numel():
        block = max(1, (1 << 20) // q.shape[1])
        if i.numel() > block:
            squared = squared.masked_fill(ambiguous, 0.0)
        for rows, cols in zip(i.split(block), j.split(block)):
            if i.numel() > block:
                with torch.no_grad():
                    distinct = (q[rows] != c[cols]).any(1)
                    rows, cols = rows[distinct], cols[distinct]
            if rows.numel():
                squared[rows, cols] = ((q[rows] - c[cols]).square() * W[cols]).sum(1)
    return torch.sqrt(torch.relu(squared)).to(dtype)


@torch.no_grad()
def _radius(model: aa.AuditFix, divisor: float) -> dict:
    """Keep zero-distance neighbours in B. Only a zero mean triggers a fallback."""
    base = model.base
    B = float(base.t1_bias_init["value"])
    if not math.isfinite(B) or B < 0:
        raise ValueError("Non-finite or negative initial neighbourhood radius")
    scale, fallback = B, None
    if B == 0:
        # Groups of >= 6 duplicates can yield B=0 even with several distinct points.
        z, W = active_case_features(base), model.weights()
        nearest = []
        fast = model.spec.get("fast_distance", False)
        distance = matrix_distance if model.spec.get("matrix_distance") else acf.weighted_distance
        if fast:
            distance = acf.fast_distance
        for block in z.split(acf.eval_rows(*z.shape, fast_distance=fast)):
            d = distance(block, z, W)
            nearest.append(d.masked_fill(d == 0, torch.inf).amin(1))
        distances = torch.cat(nearest)
        positive = distances[torch.isfinite(distances)]
        if positive.numel():
            scale, fallback = float(positive.double().mean()), "mean_nearest_positive"
        else:
            scale, fallback = 1.0, "unit_scale"
    tau = max(scale / divisor, MIN_TAU)
    if not math.isfinite(tau):
        raise ValueError("Non-finite temperature from radius_divisor")
    return dict(B=B, tau=tau, divisor=divisor, k=base.t1_bias_init["k"], scale=scale,
                fallback=fallback, floored=scale / divisor < MIN_TAU)


def fit(params, data, seed, epochs, patience, *, device="cpu"):
    """Build once, set tau before the first update, and return the restored model on CPU."""
    from tools.t1_grid_search import nnknn_core_settings

    params = dict(params)
    divisor = params.pop("radius_divisor", None)
    if "tau" in params or isinstance(divisor, bool) or not isinstance(divisor, Real) or not (
            math.isfinite(divisor) and divisor > 0):
        raise ValueError("Supply a finite positive radius_divisor in place of tau")
    if len(data["X_train"]) < 2:
        raise ValueError("Leave-one-out requires at least two training cases")
    dev = torch.device(device)
    # The shared LazyLinear initialisation uses CPU inputs. The warm start does
    # not read tau, so there is no need to build or seed a second model.
    train = dict(data, X_train=data["X_train"].cpu(), y_train=aa.check_target(data["y_train"]).cpu(),
                 X_val=data["X_val"], y_val=aa.check_target(data["y_val"]))
    params["tau"] = 1.0
    core, audit = aa.check_parameters(FAMILY, params, data["task"])
    cc = CoreConfig(task_type=data["task"], seed=seed, epochs=epochs, patience=patience,
                    bias_init_k=5, **nnknn_core_settings(core))
    spec = aa.make_spec(FAMILY, aa.family_switches(FAMILY), params, audit, cc, train, seed)
    spec["matrix_distance"] = len(train["X_train"]) > MATRIX_THRESHOLD
    model = aa.build(train["X_train"], train["y_train"], cc, train["classes"], spec)
    radius = _radius(model, float(divisor))
    cc.tau = model.base.tau = model.base.config["tau"] = radius["tau"]
    model.base._invalidate_case_cache()
    model.to(dev)
    opt, record = aa.train(model, train["X_train"].to(dev), train["y_train"].to(dev),
                           train["X_val"].to(dev), train["y_val"].to(dev), cc)
    model.cpu().eval()
    model.base._invalidate_case_cache()
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=storable(opt.state_dict()),
                audit=dict(parameters=dict(audit), role="AC-Audit with a fixed radius-based temperature"),
                device=str(dev), radius=radius, **record)
    return model, info
