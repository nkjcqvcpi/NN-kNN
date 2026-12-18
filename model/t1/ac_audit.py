"""AC-Audit: ID leave-one-out, all-case softmax, and independent optimizer groups.

The model returned by fit/load is an AuditFix. Always retrieve through the wrapper,
which implements the positive glocal metric and the audited loss.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from numbers import Real

import torch

from model.common.core import CoreConfig
from model.t1 import audit_ablate as aa, audit_radius as radius, records

FAMILY = radius.FAMILY
BATCH = 64
EPOCHS = 300
PATIENCE = 40
MAX_UPDATES = EPOCHS * 64
STALE_UPDATES = PATIENCE * 64


def schedule(n):
    """Budget in full, shuffled passes. Every training row participates in every pass."""
    steps = math.ceil(n / BATCH)
    if n < 2:
        raise ValueError("Leave-one-out requires at least two training cases")
    return min(EPOCHS, max(1, MAX_UPDATES // steps)), min(PATIENCE, STALE_UPDATES // steps)


def validate(params, task):
    p = dict(params)
    if task not in ("regression", "classification") or p.get("representation") not in ("raw", "mlp"):
        raise ValueError("Invalid task or representation")
    positive = {"lr_bias", "lr_weights", "glocal_fw_set_num", "radius_divisor" if "radius_divisor" in p else "tau"}
    penalties = {"lambda_case_bias"} | ({"lambda_expdist"} if task == "regression" else set())
    if set(p) != positive | penalties | {"representation", "lr_feature"}:
        raise ValueError(f"Invalid AC-Audit parameter keys for {task}")
    if type(p["glocal_fw_set_num"]) is not int:
        raise ValueError("glocal_fw_set_num must be an integer")
    if p["representation"] == "mlp":
        positive.add("lr_feature")
    elif p["lr_feature"] is not None:
        raise ValueError("Raw representations have no encoder learning rate")
    for k in positive | penalties:
        x = p[k]
        if not isinstance(x, Real) or isinstance(x, bool) or not math.isfinite(x) or x < 0 or (k in positive and x == 0):
            raise ValueError(f"Invalid {k}")
    return p


def optimizer(model, cc):
    """Bias b, both glocal parameters G and F, and the optional feature extractor."""
    base = model.base
    groups = [dict(name="bias", params=[base.biases], lr=cc.lr_case),
              dict(name="weights", params=[base.glocal_weights, base.glocal_weightor.feature_weights], lr=cc.lr_glocal)]
    if base.feature_extractor is not None:
        groups.append(dict(name="feature", params=list(base.feature_extractor.parameters()), lr=cc.lr_feature))
    return torch.optim.Adam(groups, weight_decay=cc.weight_decay)


def _train(model, train, cc, device, progress):
    opt = optimizer(model, cc)
    trainable = [p for group in opt.param_groups for p in group["params"]]
    x, y, xv, yv = (train[k].to(device) for k in ("X_train", "y_train", "X_val", "y_val"))
    g = torch.Generator().manual_seed(cc.seed)
    best, best_epoch, state, history = math.inf, 0, None, []
    model.base._invalidate_case_cache()
    for ep in range(1, cc.epochs + 1):
        model.train()
        batches = torch.randperm(len(x), generator=g).to(device).split(cc.batch_size)
        total = x.new_zeros(3, dtype=torch.float64)
        skipped = 0
        for b in batches:
            opt.zero_grad(set_to_none=True)
            r = model.retrieve(x[b], query_case_ids=b)
            task, left = model.task_loss(r, y[b])
            skipped += left
            loss = task
            if model.spec["bias_penalty_active"]:
                loss = loss + model.bias_penalty(cc.lambda_case_bias)
            if model.spec["locality_active"]:
                loss = loss + model.locality(r, y[b])[0]
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, cc.grad_clip)
            opt.step()
            total[0] += loss.detach() * len(b)
            total[1] += task.detach() * len(b)
            total[2] += (norm > cc.grad_clip)
            del r, task, loss
        val = aa.validation(model, xv, yv)
        combined, plain, clips = total.tolist()
        score = val["val_criterion"]
        if not math.isfinite(score) or not math.isfinite(combined):
            raise FloatingPointError(f"Non-finite loss at epoch {ep}")
        entry = dict(epoch=ep, train_loss=combined/len(x), train_task_loss=plain/len(x),
                     train_queries_left_out=skipped, n_cases=len(x), batches=len(batches),
                     clip_fraction=clips/len(batches), val_loss=score, **val)
        history.append(entry)
        if progress:
            progress(ep, entry)
        if score < best - 1e-9:
            best, best_epoch = score, ep
            state = copy.deepcopy((model.state_dict(), opt.state_dict()))
        elif ep - best_epoch > cc.patience:
            break
    model.load_state_dict(state[0])
    model.base._invalidate_case_cache()
    return dict(best_epoch=best_epoch, best_val=best, epochs_run=ep, history=history,
                optimizer_state=records.storable(state[1]))


def fit(params, data, seed, *, device="cpu", progress=None):
    """Fit on all cases, with validation supplied separately. No test data is needed."""
    p = validate(params, data["task"])
    train = dict(data, X_train=data["X_train"].cpu(), y_train=aa.check_target(data["y_train"]).cpu(),
                 y_val=aa.check_target(data["y_val"]))
    n = len(train["X_train"])
    epochs, patience = schedule(n)
    cc = CoreConfig(task_type=train["task"], seed=seed, epochs=epochs, patience=patience, batch_size=BATCH,
                    bias_init_k=5, top_k=10, pre_topk_mask=False, glocal_fw_set_num=p["glocal_fw_set_num"],
                    representation=p["representation"], tau=p.get("tau", 1.), lr_case=p["lr_bias"],
                    lr_glocal=p["lr_weights"], lr_feature=p["lr_feature"] or 0., lambda_case_bias=p["lambda_case_bias"])
    spec = aa.make_spec(FAMILY, aa.family_switches(FAMILY), dict(top_k=10), p, cc, train, seed)
    spec.update(fast_distance=n > radius.MATRIX_THRESHOLD, independent_rates=True)
    model = aa.build(train["X_train"], train["y_train"], cc, train["classes"], spec)
    extra = {}
    if "radius_divisor" in p:
        scale = radius._radius(model, p["radius_divisor"])
        cc.tau = model.base.tau = model.base.config["tau"] = scale["tau"]
        extra["radius"] = scale
    model.to(device)
    record = _train(model, train, cc, device, progress)
    model.eval()
    model.base._invalidate_case_cache()
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), audit=dict(parameters=p, role="AC-Audit"),
                device=str(device), **extra, **record)
    return model, info


def from_state(state):
    model = aa.from_state(state)
    if model.spec["family"] != FAMILY or model.spec["loo"] != "id" or model.spec["weighting"] != "glocal_fix":
        raise ValueError("Expected an AC-Audit checkpoint")
    return model


predict = aa.predict
retrieval = aa.retrieval


def load(task: str, seed: int, *, root=None, manifest=None, device="cpu") -> aa.AuditFix:
    """Load this release's validation-selected checkpoint without accessing a dataset."""
    from model.t1 import ac_audit_release

    return ac_audit_release.load(task, seed, root=root, manifest=manifest, device=device)


def load_with_data(task: str, seed: int, *, root=None, manifest=None, device="cpu"):
    """Load the checkpoint and its verified, preprocessed full-training split."""
    from model.t1 import ac_audit_release

    return ac_audit_release.load_with_data(task, seed, root=root, manifest=manifest, device=device)


def load_reuse(task: str, seed: int, *, method="fixed", root=None):
    """Load solution differences (fixed or anchor) or the earlier correct/cross heads."""
    if method in ("fixed", "anchor"):
        from model.t1 import ac_delta_release
        return ac_delta_release.load(task, seed, method, root)
    if method not in ("correct", "cross"):
        raise ValueError("Expected fixed, anchor, correct or cross")
    from model.t1 import ac_audit_reuse

    return ac_audit_reuse.load(task, seed, method=method, root=root)
