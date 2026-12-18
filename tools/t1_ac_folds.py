"""Fit AC-Audit from scratch on fold complements for held-out case retrieval."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from model.common import tracking
from model.t1 import ac_audit as ac, ac_audit_release as release, allcase_fix as acf
from model.t1 import audit_final_data, data as data_module, native_baselines as nb, records, sota_gap as sg
from tools import t1_audit_final as final, t1_sota_gap as gap

FOLDS = 3
K = 10


def prepare(data, seed, keep, held):
    """Refit preprocessing (including regression scale) on the complement only."""
    import pandas as pd
    x, y, _ = data_module._load_raw(data.name, data.task_type, seed)
    if isinstance(x, pd.DataFrame):
        num = x.select_dtypes(include="number").columns.tolist()
        cat = [c for c in x.columns if c not in num]
    else:
        num, cat = [], []
        x = np.asarray(x)
    idx = data.meta["split_indices"]
    tr = np.asarray(idx["train"])
    val = np.asarray(idx["validation"])[gap.row_sets(data, seed)["A"]]
    if np.intersect1d(tr[held], np.r_[tr[keep], val]).size:
        raise ValueError("Held queries overlap the fold training or early stopping data")
    train = tr[keep]
    transform = nb._reference_transform(x, num, cat, train)
    y = np.asarray(y).reshape(-1)
    if data.task_type == "classification":
        if set(y[train]) != set(range(data.num_classes)):
            raise ValueError("Fold training set lacks a class")
        yt = torch.as_tensor(y[train], dtype=torch.long)
        yv = torch.as_tensor(y[val], dtype=torch.long)
        scale = None
    else:
        mu, sd = float(y[train].mean()), float(y[train].std() + 1e-8)
        yt = torch.tensor((y[train]-mu)/sd, dtype=torch.float32)
        yv = torch.tensor((y[val]-mu)/sd, dtype=torch.float32)
        scale = (mu, sd)
    fit = dict(X_train=torch.from_numpy(transform(train)), y_train=yt,
               X_val=torch.from_numpy(transform(val)), y_val=yv,
               task=data.task_type, classes=data.num_classes)
    return fit, torch.from_numpy(transform(tr[held])), scale


@torch.no_grad()
def retrieve(model, queries, device):
    model.eval()
    base = model.base
    step = acf.eval_rows(base.case_count(), base.feature_dim, fast_distance=model.spec["fast_distance"])
    buffers = []
    for chunk in queries.split(step):
        result = model.retrieve(chunk.to(device))
        weights = result["weights"]
        p0 = weights @ base.labels.float()
        if model.spec["task"] == "classification":
            p0 /= p0.sum(1, keepdim=True).clamp_min(1e-12)
        w, ids = weights.topk(K, dim=1)
        buffers.append(dict(indices=ids.cpu().numpy(), w_raw=w.double().cpu().numpy(),
                            total=weights.double().sum(1).cpu().numpy(), p0_all=p0.double().cpu().numpy()))
        del result, weights
    return {k: np.concatenate([b[k] for b in buffers]) for k in buffers[0]}


def key(study, task, seed, j):
    return records.key(study, task, f"fold{j}", f"s{seed}")


def config(task, seed, j):
    entry = release._entry(task, seed, None)
    return dict(protocol="crossfit_ac_v1", task=task, seed=seed, source=entry,
                params=final.plan(task, seed)[entry["arm"]], n_folds=FOLDS, fold=j,
                early_stop="A", preprocessing="fit_complement_only", k=K)


def run_fold(study, task, seed, j, device="cpu", root=None):
    cfg = config(task, seed, j)
    def compute(run):
        run.load_resume()
        data = audit_final_data.load(task, seed)
        fold = sg.folds(data.y_train, data.task_type, seed, FOLDS)
        held, keep = np.flatnonzero(fold == j), np.flatnonzero(fold != j)
        fit, queries, scale = prepare(data, seed, keep, held)
        def progress(ep, row):
            if ep == 1 or ep % 30 == 0:
                print(f"[epoch] {task} {seed} f{j} {ep} {row['val_loss']:.5f}", flush=True)
        model, info = ac.fit(cfg["params"], fit, seed, device=device, progress=progress)
        records.log_curves(run, info["history"])
        part = retrieve(model, queries, device)
        if scale:
            mu, sd = scale
            mu_all, sd_all = data.y_scale
            part["p0_all"] = (part["p0_all"]*sd + (mu-mu_all))/sd_all
        part.update(rows=held, subset=keep)
        run.save_state("model", records.storable(dict(model_state=model.state_dict(), info=info)))
        run.save_state("part", records.storable(part))
        row = dict(n_train=len(keep), n_query=len(held), scale=scale, device=device,
                   split_sha256=gap.split_sha(data), best_epoch=info["best_epoch"], epochs_run=info["epochs_run"])
        run.log_record("row", row)
        run.log_final(records.numeric(row))
    return gap.ensure(key(study, task, seed, j), cfg, compute, root).info.run_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--plan", type=Path, help="JSON list of [task,seed,jobs] (jobs ignored)")
    group.add_argument("--tasks", nargs="+")
    parser.add_argument("--seeds", nargs="+", type=int, default=[50, 51, 52])
    args = parser.parse_args()
    records.check_study(args.study)
    items = (json.loads(args.plan.read_text()) if args.plan else
             [(t, s, 1) for t in (args.tasks or gap.stems()) for s in args.seeds])
    if len(set((t, s) for t, s, _ in items)) != len(items):
        parser.error("Repeated task/seed")
    jobs = [(args.study, t, s, j, args.device) for t, s, _ in items for j in range(FOLDS)]
    torch.set_num_threads(1)
    if args.workers == 1:
        for job in jobs:
            run_fold(*job)
    else:
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"),
                                 initializer=torch.set_num_threads, initargs=(1,)) as pool:
            pending = [pool.submit(run_fold, *job) for job in jobs]
            for p in pending:
                p.result()


if __name__ == "__main__":
    main()
