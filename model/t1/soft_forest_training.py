"""Recorded frozen/joint fine-tuning of imported forests, with exact epoch resume."""
from __future__ import annotations

import copy
import numpy as np
import torch

from .forest_alternating import task_loss
from .pairwise_adaptation import metrics
from .soft_forest import cached_terms, online_terms, predict_cached


@torch.no_grad()
def predict_online(model, adapter, x, *, batch_size=16):
    model.eval()
    model._invalidate_case_cache()
    adapter.eval()
    batches, locality = [], 0.
    for start in range(0, len(x), batch_size):
        query = x[start:start+batch_size].to(model.cases.device)
        terms = online_terms(model, adapter, query)
        batches.append({k: terms[k].cpu().numpy() for k in ("p0", "final", "weights", "indices")})
        locality += float(terms["locality"]) * len(query)
    result = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
    result["mean_learned_distance"] = locality / len(x)
    model._invalidate_case_cache()
    return result


def _gradient_norm(loss, parameters):
    if not parameters or not loss.requires_grad:
        return 0.
    grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    return float(sum((g.detach().double().square().sum() for g in grads if g is not None),
        torch.tensor(0., dtype=torch.float64, device=loss.device)).sqrt())


def train_soft_forest(adapter, context, settings, *, seed, run, model=None, data=None,
                      core_config=None, core_optimizer=None, adapter_optimizer_state=None,
                      locality_weight=0., near_scale=1., retrieval_weight=1.):
    """Frozen mode uses the exact saved context; joint mode recomputes retrieval.

    Joint loss is L_final + retrieval_weight*L_pre + the existing scaled locality
    term and case-bias penalty. No pair/residual supervision, gate or distillation.
    Optimizer updates accumulate microbatches to preserve the configured batch
    size while bounding the exact forest's memory use.
    """
    if run is None or settings["epochs"] < 1 or settings["patience"] < 1:
        raise ValueError("recorded run and positive budgets required")
    if min(settings["batch_size"], settings["microbatch_size"]) < 1:
        raise ValueError("positive batch sizes required")
    joint = model is not None
    if joint and (data is None or core_config is None or core_optimizer is None):
        raise ValueError("joint mode requires data, core configuration and continuing optimizer")
    if joint:
        if not torch.equal(model.cases.cpu(), data.X_train.cpu()):
            raise ValueError("training cases/data differ")
        if not torch.equal(model.case_ids.cpu(), torch.arange(len(data.X_train))):
            raise ValueError("case IDs must match training row indices")
        if not np.array_equal(data.y_train.cpu().numpy(), context["train"]["target"]):
            raise ValueError("training targets/data differ")
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+173)
    optimizer = torch.optim.Adam(adapter.parameters(), lr=settings["adapter_lr"], weight_decay=0.)
    if adapter_optimizer_state is not None:
        optimizer.load_state_dict(copy.deepcopy(adapter_optimizer_state))
    parameters = [p for p in adapter.parameters() if p.requires_grad]
    core_parameters = [p for p in model.parameters() if p.requires_grad] if joint else []
    best, history, bad, first, stopped = None, [], 0, 1, False

    def snapshot(epoch, val):
        return dict(epoch=epoch, val_loss=val["task_loss"], val_error=val["error"],
            adapter=copy.deepcopy(adapter.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
            model=copy.deepcopy(model.state_dict()) if joint else None,
            core_optimizer=copy.deepcopy(core_optimizer.state_dict()) if joint else None)

    def validate():
        prediction = (predict_online(model, adapter, data.X_val, batch_size=settings["microbatch_size"])["final"]
            if joint else predict_cached(adapter, context, context["val"], batch_size=settings["microbatch_size"]))
        return metrics(prediction, context["val"]["target"], context["task_type"])

    resumed = run.load_resume()
    if resumed is not None:
        state = resumed.state
        adapter.load_state_dict(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        if joint:
            model.load_state_dict(state["model"])
            core_optimizer.load_state_dict(state["core_optimizer"])
            model._invalidate_case_cache()
        best, history, bad = state["best"], state["history"], state["bad"]
        first, stopped = state["epoch"]+1, state["stopped"]
        resumed.restore_rng({"shuffle": generator})
    else:
        initial = validate()
        best = snapshot(0, initial)
        run.log_step(0, dict(val_loss=initial["task_loss"], val_error=initial["error"]))

    n = len(context["train"]["target"])
    device = adapter.forest.thresholds.device
    y = torch.as_tensor(context["train"]["target"], device=device)
    for epoch in range(first, settings["epochs"]+1) if not stopped else ():
        adapter.train()
        if joint:
            model.train()
            model._invalidate_case_cache()
        order = torch.randperm(n, generator=generator)
        sums = dict(final=0., pre=0., locality=0.)
        updates, adapter_grad, core_grad, feature_probe, direct_probe = 0, 0., 0., 0., 0.
        for batch in order.split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            if joint:
                core_optimizer.zero_grad(set_to_none=True)
            for micro in batch.split(settings["microbatch_size"]):
                ids = micro.to(device)
                if joint:
                    terms = online_terms(model, adapter, data.X_train[micro].to(device), query_case_ids=ids)
                else:
                    terms = cached_terms(adapter, context, context["train"], micro.numpy())
                post = task_loss(terms["final"], y[ids], context["task_type"])
                pre = task_loss(terms["p0"], y[ids], context["task_type"])
                loss = post
                if joint:
                    loss = loss + retrieval_weight * pre + locality_weight * terms["locality"] / max(near_scale, 1e-8)
                    if core_config.lambda_case_bias:
                        loss = loss + core_config.lambda_case_bias * model.biases.square().mean()
                    if updates == 0 and int(micro[0]) == int(batch[0]):
                        feature_probe = _gradient_norm(task_loss(terms["feature_path"], y[ids], context["task_type"]), core_parameters)
                        direct_probe = _gradient_norm(task_loss(terms["direct_path"], y[ids], context["task_type"]), core_parameters)
                    sums["locality"] += float(terms["locality"].detach()) * len(micro)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite soft forest objective")
                (loss * (len(micro) / len(batch))).backward()
                sums["final"] += float(post.detach()) * len(micro)
                sums["pre"] += float(pre.detach()) * len(micro)
            adapter_grad += float(torch.nn.utils.clip_grad_norm_(parameters, settings["grad_clip"], error_if_nonfinite=True))
            if joint:
                core_grad += float(torch.nn.utils.clip_grad_norm_(core_parameters, core_config.grad_clip, error_if_nonfinite=True))
                core_optimizer.step()
            optimizer.step()
            updates += 1
        val = validate()
        rec = dict(epoch=epoch, train_final_loss=sums["final"]/n, train_pre_loss=sums["pre"]/n,
            train_locality=sums["locality"]/n, val_loss=val["task_loss"], val_error=val["error"],
            adapter_gradient_norm=adapter_grad/updates, core_gradient_norm=core_grad/updates,
            correction_feature_path_gradient=feature_probe, direct_aggregation_path_gradient=direct_probe,
            adapter_updates=updates, retrieval_updates=updates if joint else 0)
        history.append(rec)
        if (val["task_loss"], val["error"]) < (best["val_loss"], best["val_error"]):
            best, bad = snapshot(epoch, val), 0
        else:
            bad += 1
        stopped = bad >= settings["patience"]
        run.log_step(epoch, rec)
        run.save_resume(dict(adapter=adapter.state_dict(), optimizer=optimizer.state_dict(),
            model=model.state_dict() if joint else None,
            core_optimizer=core_optimizer.state_dict() if joint else None,
            best=best, history=history, bad=bad, epoch=epoch, stopped=stopped),
            step=epoch, generators={"shuffle": generator})
        print(f"[epoch] {epoch} val={val['error']:.6f} best={best['epoch']} joint={joint}", flush=True)
        if stopped:
            break
    adapter.load_state_dict(best["adapter"])
    optimizer.load_state_dict(best["optimizer"])
    adapter.eval()
    if joint:
        model.load_state_dict(best["model"])
        core_optimizer.load_state_dict(best["core_optimizer"])
        model.eval()
        model._invalidate_case_cache()
    return dict(history=history, selected_epoch=best["epoch"], epochs_run=len(history),
        val_loss=best["val_loss"], val_error=best["val_error"],
        optimizer=copy.deepcopy(optimizer.state_dict()))
