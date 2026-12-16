"""Why is the current all-case core ``ac`` worse than the IJCAI-25 NN-kNN paper? (study p25_gap_20261215_r760)

Exploratory, our choice, not a PI decision (configs/t1/p25_gap_20261215/DECLARATION.md, written before any unit
existed). A diagnostic: every number it produces is descriptive. Model: ``model/t1/nnknn_p25.py`` (family
``nnknn_p25``, one switch per difference between the paper's network "P25" and ``ac``). Sub-commands:

    python tools/t1_p25_gap.py run --study S --protocol paper|t1 --tasks T.. --arm A.. [--folds F.. | --seeds N..]
                                   [--configs CID..] [--device cpu|cuda]
        train and record every (arm, task, configuration, fold/seed) unit under runs/t1/S/<protocol>/<task>/<arm>/
        <cid>/<f<fold>|s<seed>>; a complete unit is skipped (never retrained), a unit complete with another config
        fails (ConfigMismatchError).
    python tools/t1_p25_gap.py jobs --study S [--batch first|lowtau|second|hlr|all] [--device cpu]
        print the runner command lines in order: per (task, protocol) the arms; the cheap tasks (zebra, zebra_special,
        iris, wine) are grouped into two lines per (task, protocol) (the arms on the P25 side, the arms on the ac
        side), the others get one line per (arm, task, protocol); then the summary. ``lowtau`` (added 2026-12-15 after
        the first batch): the three arms ac_lowtau, ac_lowtau_ce, ac_raw_ce on zebra and zebra_special, one line per
        (task, protocol); ``second`` includes them (one more grouped line for iris and wine, one line per arm for the
        others). ``hlr`` (added 2026-12-16 after Heuzi's findings): ac_lowtau_hlr (tau 0.05 / 0.1, lr 0.05 / 0.1) on
        zebra and zebra_special, one line per (task, protocol).
    python tools/t1_p25_gap.py timing [--tasks T..] [--epochs 20] [--assume-epochs 150]
        time a few epochs of one P25 and one ac configuration per task (paper protocol, fold 0, nothing recorded)
        and print the estimated CPU hours per task and batch.
    python tools/t1_p25_gap.py arms [--check]
        write (or compare) configs/t1/p25_gap_20261215/arms.json from the definitions below.
    python tools/t1_p25_gap.py summarize --study S [--out DIR]
        read runs/ only and write results/t1/S/summary.md and CSV files (descriptive, no decision rule); exits 2 when a
        unit of a task that has any unit is missing (the files are written and say INCOMPLETE).

Protocols. ``paper``: the data generated the authors' way (``datasets/cls_small_data.py``, the legacy generator,
equal to upstream fd957e9 apart from a commented import; Zebra uses np.random.seed(42); raw coordinates), the
notebook's 10-fold split ``KFold(10, shuffle=True, random_state=42)``; each fold trains twice: ``full`` (case base =
the nine training folds, the paper's exact protocol, selection by test-fold accuracy) and ``split`` (a validation part
of the test fold's size, stratified, split off the training folds; case base = the rest; every rule recorded on the
same curve); the accuracy rules are read with patience 40 (paper text) and 100 (the authors' recorded Zebra run),
training continuing until every rule has stopped. ``t1``: the T1 loader and split of model/t1/data.py (60/20/20
stratified, split seed = evaluation seed; zebra rows drawn with that seed), raw inputs from ``_load_raw`` and the T1
split indices.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("NNKNN_DEVICE", "cpu")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from model.common import tracking  # noqa: E402
from model.t1 import records  # noqa: E402
from model.t1 import nnknn_p25 as p25  # noqa: E402

DEFAULT_STUDY = "p25_gap_20261215_r760"
PACK = REPO / "configs" / "t1" / "p25_gap_20261215"
STATUS = "exploratory, our choice, not a PI decision"
VERSION = 1
FIRST_BATCH = ("zebra", "zebra_special")
SECOND_BATCH = ("iris", "wine", "breast_cancer", "balance", "digits")
TASKS = FIRST_BATCH + SECOND_BATCH
CHEAP = ("zebra", "zebra_special", "iris", "wine")
PROTOCOLS = ("paper", "t1")
FOLDS = tuple(range(10))
SEEDS = tuple(range(50, 60))
EPOCHS = {"paper": 1000, "t1": 300}  # notebook training_epochs 1000; ac's allcase_fix budget 300
PATIENCE = 40  # paper text ("no improvement for 40 epochs") and ac
KFOLD_SEED = 42  # the notebook's KFold(n_splits=10, shuffle=True, random_state=42)
VAL_SPLIT_SEED = 1000  # + fold: the validation part of the paper protocol's 'split' variant
T1_SPLITS = dict(test_frac=0.2, val_frac=0.2)

# P25 side: S, k from Table 2; lr 1e-2 paper text, 5e-2 notebook Zebra cell; batch 100 config.yaml, 32 the saved
# output of the authors' recorded Zebra 10-fold run ("Training started for 1000 epochs with batch size 32")
P25_HP = dict(S=(1, 4), k=(1, 5), lr=(1e-2, 5e-2), batch=(100, 32))
AC_HP = dict(S=(1, 4), tau=(0.25, 0.5, 1.0, 2.0), lr=(1e-3, 1e-2), batch=(64,))  # ac's all-case grid
FIXED_K, FIXED_TAU = 5, 1.0  # recorded, without effect: k outside sigmoid + knn_raw, tau outside softmax

FLIP_FROM_P25 = {"act": "p25_softmax", "case_weight": "p25_nocw", "loss": "p25_massnll", "loo": "p25_loo",
                 "scale": "p25_standard", "bias_init": "p25_acbias"}
FLIP_FROM_AC = {"act": "ac_sigmoid", "case_weight": "ac_cw", "loss": "ac_cesums", "loo": "ac_noloo",
                "scale": "ac_raw", "bias_init": "ac_knnbias"}
ARMS: dict[str, tuple[str, dict]] = {"p25": ("p25", dict(p25.P25_END)), "ac_like": ("ac", dict(p25.AC_END))}
for _sw, _name in FLIP_FROM_P25.items():
    ARMS[_name] = ("p25", {**p25.P25_END, _sw: p25.AC_END[_sw]})
for _sw, _name in FLIP_FROM_AC.items():
    ARMS[_name] = ("ac", {**p25.AC_END, _sw: p25.P25_END[_sw]})
P25_SIDE = ("p25",) + tuple(FLIP_FROM_P25.values())
AC_SIDE = ("ac_like",) + tuple(FLIP_FROM_AC.values())
LADDER = tuple(ARMS)  # the 14 arms of the first batch; their entries, grids and unit keys never change

# Added 2026-12-15 after the first batch (DECLARATION.md section 9), appended so that no ladder arm changes.
# H-tau: ac's tau grid (lowest 0.25) is too soft on standardised inputs; H-loss: the class-mass NLL is the other cause.
LOWTAU_TAU = (0.005, 0.01, 0.02, 0.05, 0.1)
LOWTAU_ARMS = ("ac_lowtau", "ac_lowtau_ce", "ac_raw_ce")
ARMS["ac_lowtau"] = ("ac", dict(p25.AC_END))
ARMS["ac_lowtau_ce"] = ("ac", {**p25.AC_END, "loss": p25.P25_END["loss"]})
ARMS["ac_raw_ce"] = ("ac", {**p25.AC_END, "scale": p25.P25_END["scale"], "loss": p25.P25_END["loss"]})
ARM_TAU = {"ac_lowtau": LOWTAU_TAU, "ac_lowtau_ce": LOWTAU_TAU}  # every other softmax arm: AC_HP["tau"]
LOWTAU_REFERENCE = ("ac_like", "ac_raw", "ac_cesums", "p25")

# Added 2026-12-16 after Heuzi's findings of 2026-12-15 (DECLARATION.md section 10), appended so that no earlier arm
# changes. H-lr: a low temperature needs a learning rate of 0.05 or higher (F9: the audited all-case model reaches
# 100.00% / 98.48% on Zebra with tau 0.05 and lr 0.05 / 0.1), so the ac end at tau 0.05 / 0.1 is retried with lr
# 0.05 / 0.1 (the lowtau arms used ac's lr grid, 1e-3 / 1e-2).
HLR_ARMS = ("ac_lowtau_hlr",)
ARMS["ac_lowtau_hlr"] = ("ac", dict(p25.AC_END))
HLR_HP = dict(tau=(0.05, 0.1), lr=(0.05, 0.1))   # S (1, 4) and batch 64 from ac's grid
HLR_REFERENCE = ("ac_lowtau", "ac_like", "ac_raw", "p25")

# Paper Table 2 (IJCAI-25), NN-kNN accuracy mean (sd) by (task, w = S, k)
PAPER_TABLE2 = {
    ("iris", 1, 5): (0.980, 0.031), ("iris", 4, 5): (0.973, 0.044),
    ("zebra", 1, 1): (0.945, 0.164), ("zebra", 4, 1): (0.964, 0.073),
    ("zebra", 1, 5): (0.800, 0.172), ("zebra", 4, 5): (0.982, 0.036),
    ("zebra_special", 1, 1): (0.764, 0.057), ("zebra_special", 4, 1): (0.923, 0.041),
    ("zebra_special", 1, 5): (0.718, 0.076), ("zebra_special", 4, 5): (0.932, 0.047),
    ("wine", 1, 1): (0.922, 0.075), ("wine", 4, 1): (0.972, 0.038),
    ("wine", 1, 5): (0.838, 0.103), ("wine", 4, 5): (0.843, 0.110),
    ("breast_cancer", 1, 5): (0.986, 0.019), ("breast_cancer", 4, 5): (0.984, 0.018),
    ("balance", 1, 5): (0.942, 0.025), ("balance", 4, 5): (0.952, 0.032),
    ("digits", 1, 5): (0.983, 0.008), ("digits", 4, 5): (0.986, 0.010),
}
PAPER_NAME = {"zebra": "Zebra (a)", "zebra_special": "Zebra (b)", "iris": "Iris", "wine": "Wine",
              "breast_cancer": "Breast Cancer", "balance": "Balance", "digits": "Digits"}

# the paper protocol also reads its accuracy rules with the notebook run's patience 100 (``*_p100``, same curves)
VARIANT_RULES = {("paper", "full"): ("test_acc", "test_acc_p100"),
                 ("paper", "split"): ("test_acc", "test_acc_p100", "val_acc", "val_acc_p100", "val_loss"),
                 ("t1", "split"): ("test_acc", "val_acc", "val_loss")}
# reading -> (protocol, variant, within-run rule, configuration criterion, mode); the value is always the test accuracy
READINGS = {
    "paper_i": ("paper", "full", "test_acc", "test_acc", "max"),  # the paper's protocol (selection on the test fold)
    "paper_i_p100": ("paper", "full", "test_acc_p100", "test_acc", "max"),  # the same, patience 100 (notebook run)
    "paper_i_split": ("paper", "split", "test_acc", "test_acc", "max"),  # the same on the smaller case base
    "paper_i_split_p100": ("paper", "split", "test_acc_p100", "test_acc", "max"),
    "honest_ii": ("paper", "split", "val_acc", "val_acc", "max"),  # the same rule on a validation part
    "honest_ii_p100": ("paper", "split", "val_acc_p100", "val_acc", "max"),
    "honest_ii_loss": ("paper", "split", "val_loss", "val_loss", "min"),
    "t1_valloss": ("t1", "split", "val_loss", "val_loss", "min"),  # ac's protocol (primary T1 reading)
    "t1_valacc": ("t1", "split", "val_acc", "val_acc", "max"),
    "t1_oracle": ("t1", "split", "test_acc", "test_acc", "max"),  # selection on the T1 test rows (reference)
}
MAIN_READINGS = ("paper_i", "paper_i_p100", "honest_ii", "honest_ii_p100", "t1_valloss")
PATIENCE_SETS = (("40", "paper_i", "paper_i_split", "honest_ii"), ("100", "paper_i_p100", "paper_i_split_p100",
                                                                   "honest_ii_p100"))


# ----------------------------------------------------------------------------- arms and configurations


def active_hparams(arm: str) -> tuple[str, ...]:
    """The hyperparameters that are grid values with an effect in ``arm``: S, lr and batch always; k only under
    sigmoid with knn_raw (B also sets the slope); tau only under softmax."""
    _, spec = ARMS[arm]
    out = ["S", "lr", "batch"]
    if spec["act"] == "sigmoid" and spec["bias_init"] == "knn_raw":
        out.append("k")
    if spec["act"] == "softmax":
        out.append("tau")
    return tuple(out)


def arm_grid(arm: str) -> list[dict]:
    """Every configuration of ``arm``: S, lr and batch from its origin's grid; k only where it has an effect (sigmoid
    with knn_raw, where B also sets the slope); tau only under softmax (from ac's grid). Batch varies last, so the
    first value (100 on the P25 side) comes first in grid order."""
    origin, spec = ARMS[arm]
    hp = P25_HP if origin == "p25" else AC_HP
    active = active_hparams(arm)
    ks = P25_HP["k"] if "k" in active else (FIXED_K,)
    taus = ARM_TAU.get(arm, AC_HP["tau"]) if "tau" in active else (FIXED_TAU,)
    if arm in HLR_ARMS:   # its own tau and lr values (section 10)
        taus, hp = HLR_HP["tau"], dict(hp, lr=HLR_HP["lr"])
    return [dict(S=S, k=k, tau=tau, lr=lr, batch=b)
            for S, k, tau, lr, b in itertools.product(hp["S"], ks, taus, hp["lr"], hp["batch"])]


def cid(params: dict) -> str:
    return f"S{params['S']}-k{params['k']}-t{params['tau']:g}-lr{params['lr']:g}-b{params['batch']}"


def arms_document() -> dict:
    return dict(status=STATUS, study=DEFAULT_STUDY, family=p25.FAMILY, version=VERSION,
                switches={k: dict(p25=v[0], ac=v[1]) for k, v in p25.SWITCHES.items()},
                arms={a: dict(origin=o, spec=s, configurations=[cid(p) for p in arm_grid(a)])
                      for a, (o, s) in ARMS.items()},
                tasks=dict(first_batch=list(FIRST_BATCH), second_batch=list(SECOND_BATCH)),
                protocols=dict(paper=dict(folds=list(FOLDS), kfold="KFold(10, shuffle=True, random_state=42)",
                                          variants=["full", "split"]),
                               t1=dict(seeds=list(SEEDS), **T1_SPLITS)),
                epochs=EPOCHS, patience=PATIENCE,
                rules={name: dict(stream=r[0], metric=r[1], mode=r[2], patience=p25.rule_patience(name, PATIENCE))
                       for name, r in p25.RULES.items()},
                variant_rules={f"{p}/{v}": list(r) for (p, v), r in VARIANT_RULES.items()},
                readings={k: list(v) for k, v in READINGS.items()},
                lowtau=dict(added="2026-12-15, after the first batch (DECLARATION.md section 9)",
                            arms=list(LOWTAU_ARMS), tau=list(LOWTAU_TAU),
                            tau_arms=sorted(ARM_TAU), tasks=list(FIRST_BATCH) + list(SECOND_BATCH)),
                hlr=dict(added="2026-12-16, after Heuzi's findings of 2026-12-15 (DECLARATION.md section 10)",
                         arms=list(HLR_ARMS), tau=list(HLR_HP["tau"]), lr=list(HLR_HP["lr"]),
                         tasks=list(FIRST_BATCH)))


# ----------------------------------------------------------------------------- data


def paper_dataset(task: str) -> tuple[np.ndarray, np.ndarray]:
    """The authors' data (the legacy generator ``datasets/cls_small_data.py``); the global numpy RNG is left as it
    was. Balance: the legacy ``BAL`` parse on the shared ``balance-scale.data`` (the legacy function reads a Colab
    path)."""
    import datasets.cls_small_data as legacy
    if task == "balance":
        from datasets.paths import datasets_root
        Xs, ys = [], []
        for line in (datasets_root() / "balance-scale.data").read_text().splitlines(keepends=True):
            if len(line) < 9:
                continue
            Xs.append([int(line[2]), int(line[4]), int(line[6]), int(line[8])])
            ys.append({"L": 0, "B": 1, "R": 2}[line[0]])
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64)
    fn = {"zebra": "Zebra", "zebra_special": "Zebra_Special", "iris": "Iris", "wine": "Wine",
          "breast_cancer": "Breast_Cancer", "digits": "Digits"}[task]
    state = np.random.get_state()
    try:
        X, y = getattr(legacy, fn)()
    finally:
        np.random.set_state(state)
    return X.numpy().astype(np.float32), y.numpy().astype(np.int64)


def paper_folds(n: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import KFold
    return [(np.asarray(a), np.asarray(b)) for a, b in KFold(n_splits=10, shuffle=True, random_state=KFOLD_SEED).split(np.arange(n))]


def paper_split(task: str, fold: int) -> dict:
    from sklearn.model_selection import train_test_split
    X, y = paper_dataset(task)
    tr, te = paper_folds(len(y))[int(fold)]
    case, va = train_test_split(tr, test_size=len(te), random_state=VAL_SPLIT_SEED + int(fold), stratify=y[tr])
    return dict(X=X, y=y, variants={"full": (tr, None, te), "split": (np.sort(case), np.sort(va), te)},
                source="legacy generator datasets/cls_small_data.py (upstream fd957e9)")


def t1_split(task: str, seed: int) -> dict:
    from model.t1 import data as t1data
    d = t1data.make_splits(task, "classification", int(seed), **T1_SPLITS)
    X, y, _ = t1data._load_raw(task, "classification", int(seed))
    s = d.meta["split_indices"]
    idx = {k: np.asarray(s[k], dtype=np.int64) for k in ("train", "validation", "test")}
    return dict(X=np.asarray(X, dtype=np.float32), y=np.asarray(y, dtype=np.int64),
                variants={"split": (idx["train"], idx["validation"], idx["test"])},
                source="model/t1/data.py make_splits (indices) + _load_raw (raw rows)")


def split_data(protocol: str, task: str, split: int) -> dict:
    return paper_split(task, split) if protocol == "paper" else t1_split(task, split)


def scaled(X: np.ndarray, case_idx: np.ndarray, scale: str) -> np.ndarray:
    if scale == "raw":
        return X.astype(np.float32)
    from sklearn.preprocessing import StandardScaler
    return StandardScaler().fit(X[case_idx]).transform(X).astype(np.float32)


def digest(sd: dict) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(sd["X"], dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(sd["y"], dtype=np.int64).tobytes())
    for v in sorted(sd["variants"]):
        for part in sd["variants"][v]:
            h.update(b"|" + (b"none" if part is None else np.asarray(part, dtype=np.int64).tobytes()))
    return h.hexdigest()


def case_groups(task: str, n_rows: int, case_idx: np.ndarray) -> dict:
    """Case groups for the pattern record. Zebra (b) by row origin: both generators (legacy ``Zebra_Special`` and
    ``datasets/classification_data._zebra``) concatenate two equal blocks, the first with x on the grid 0..100 (x
    decides the class, ``x_relevant``; it includes the rows at exactly x = 100) and the second with x = 100 + U[0,
    100) (y decides the class, ``y_relevant``). A raw-x threshold would misplace the x = 100 rows of the first block."""
    case_idx = np.asarray(case_idx, dtype=np.int64)
    if task == "zebra_special":
        first = case_idx < int(n_rows) // 2
        return {"x_relevant": first, "y_relevant": ~first}
    return {"all": np.ones(len(case_idx), dtype=bool)}


def split_name(protocol: str, split: int) -> str:
    return f"f{int(split)}" if protocol == "paper" else f"s{int(split)}"


# ----------------------------------------------------------------------------- one unit


def unit_key(study: str, protocol: str, task: str, arm: str, c: str, split: int):
    return records.key(study, protocol, task, arm, c, split_name(protocol, split))


def unit_config(study, protocol, task, arm, params, split, data_digest, epochs, patience) -> dict:
    origin, spec = ARMS[arm]
    return dict(study=study, family=p25.FAMILY, version=VERSION, status=STATUS, protocol=protocol, task=task, arm=arm,
                origin=origin, spec=spec, params=params, cid=cid(params), split=split_name(protocol, split),
                epochs=int(epochs), patience=int(patience), data_sha256=data_digest,
                variants={v: list(r) for (p, v), r in VARIANT_RULES.items() if p == protocol},
                rule_patience={name: p25.rule_patience(name, patience) for (p, _), rules in VARIANT_RULES.items()
                               if p == protocol for name in rules})


def fit_variant(task, spec, params, sd, variant, seed, device, epochs, patience, rules) -> dict:
    """Train one variant; per rule: its epoch, criterion value, the test (and validation) metrics of its state
    (scored once from the restored state), the pattern record and the state itself."""
    case, val, test = sd["variants"][variant]
    Xs = scaled(sd["X"], case, spec["scale"])
    y = sd["y"]
    num_classes = int(len(np.unique(y)))
    t = lambda a: torch.as_tensor(Xs[a], device=device)  # noqa: E731
    ty = lambda a: torch.as_tensor(y[a], device=device)  # noqa: E731
    model = p25.P25Net(t(case), ty(case), num_classes, spec, S=params["S"], k=params["k"], tau=params["tau"], seed=seed)
    streams = {"test": (t(test), ty(test))}
    if val is not None:
        streams["val"] = (t(val), ty(val))
    t0 = time.time()
    out = p25.train(model, t(case), ty(case), lr=params["lr"], batch_size=params["batch"], epochs=epochs,
                    patience=patience, seed=seed, streams=streams, rules=rules)
    seconds = time.time() - t0
    groups = case_groups(task, len(sd["X"]), case)
    res, states = {}, {}
    for name, r in out["rules"].items():
        p25.load_state(model, r["state"])
        m_test = p25.evaluate(model, *streams["test"])
        m_val = p25.evaluate(model, *streams["val"]) if "val" in streams else dict(acc=None, loss=None)
        res[name] = dict(epoch=r["epoch"], value=r["value"], stopped=r["stopped"], test_acc=m_test["acc"],
                         test_loss=m_test["loss"], val_acc=m_val["acc"], val_loss=m_val["loss"],
                         patterns=p25.patterns(model, groups))
        states[name] = r["state"]
    return dict(result=dict(rules=res, epochs_run=out["epochs_run"], seconds=seconds, n_case=int(len(case)),
                            n_val=0 if val is None else int(len(val)), n_test=int(len(test)),
                            bias_init_value=float(model.bias_init_value)),
                history=out["history"], states=states)


def run_unit(study, protocol, task, arm, params, split, *, device="cpu", epochs=None, patience=PATIENCE,
             sd=None, root=None) -> tuple[str, bool]:
    """Record one unit; returns (run id, trained). A complete unit with this config is skipped."""
    sd = split_data(protocol, task, split) if sd is None else sd
    epochs = EPOCHS[protocol] if epochs is None else int(epochs)
    config = unit_config(study, protocol, task, arm, params, split, digest(sd), epochs, patience)
    key = unit_key(study, protocol, task, arm, cid(params), split)
    if tracking.load_unit(key, config=config, root=root, arrays=False) is not None:
        return key.run_id, False
    _, spec = ARMS[arm]
    seed = int(split)
    variants, histories, states = {}, {}, {}
    for (p, v), rules in VARIANT_RULES.items():
        if p != protocol:
            continue
        fv = fit_variant(task, spec, params, sd, v, seed, torch.device(device), epochs, patience, rules)
        variants[v], histories[v], states[v] = fv["result"], fv["history"], fv["states"]
    row = dict(study=study, protocol=protocol, task=task, arm=arm, origin=ARMS[arm][0], spec=spec, params=params,
               cid=cid(params), split=split_name(protocol, split), split_value=int(split), seed=seed, device=device,
               status=STATUS, data_source=sd["source"], variants=variants)
    with tracking.open_run(key, config=config, root=root) as run:
        run.log_record("row", records.ordered(row))
        run.log_record("history", records.ordered(histories))
        records.log_curves(run, histories)
        for v, per_rule in states.items():
            for name, state in per_rule.items():
                run.save_state(f"{v}__{name}", records.storable(state), meta={"kind": "model", "variant": v,
                                                                             "rule": name, "family": p25.FAMILY})
        final = {}
        for v, res in variants.items():
            for name, r in res["rules"].items():
                final[f"{v}/{name}/test_acc"] = r["test_acc"]
                final[f"{v}/{name}/epoch"] = r["epoch"]
            final[f"{v}/epochs_run"] = res["epochs_run"]
        run.log_final(records.numeric(final))
        records.save_rng(run)
    return key.run_id, True


def cmd_run(args) -> int:
    torch.set_num_threads(int(args.threads))
    arms = list(ARMS) if args.arm == ["all"] else args.arm
    for a in arms:
        if a not in ARMS:
            raise SystemExit(f"unknown arm {a!r}; known: {sorted(ARMS)}")
    tasks = list(TASKS) if args.tasks == ["all"] else args.tasks
    for t in tasks:
        if t not in TASKS:
            raise SystemExit(f"unknown task {t!r}; known: {TASKS}")
    off = [(a, t) for a in arms if a in HLR_ARMS for t in tasks if t not in FIRST_BATCH]
    if off and args.arm != ["all"]:
        raise SystemExit(f"{sorted({a for a, _ in off})} is declared on {list(FIRST_BATCH)} only (section 10); "
                         f"not on {sorted({t for _, t in off})}")
    splits = (args.folds if args.folds is not None else list(FOLDS)) if args.protocol == "paper" else \
        (args.seeds if args.seeds is not None else list(SEEDS))
    if args.protocol == "paper" and args.seeds is not None or args.protocol == "t1" and args.folds is not None:
        raise SystemExit("--folds goes with --protocol paper, --seeds with --protocol t1")
    records.check_study(args.study)
    trained = skipped = 0
    for task in tasks:
        for split in splits:
            sd = split_data(args.protocol, task, split)
            for arm in arms:
                if arm in HLR_ARMS and task not in FIRST_BATCH:   # '--arm all': undeclared there, skipped
                    continue
                for params in arm_grid(arm):
                    if args.configs and cid(params) not in args.configs:
                        continue
                    rid, done = run_unit(args.study, args.protocol, task, arm, params, split, device=args.device,
                                         epochs=args.epochs, patience=args.patience, sd=sd)
                    trained, skipped = trained + done, skipped + (not done)
                    print(f"[{'trained' if done else 'skipped'}] {rid}", flush=True)
    print(f"done: {trained} trained, {skipped} skipped (complete units are never retrained)")
    return 0


# ----------------------------------------------------------------------------- jobs and timing


def job_lines(study: str, batch: str = "all", device: str = "cpu") -> list[str]:
    """``first``: the ladder on the first-batch tasks (unchanged since it ran); ``lowtau``: the lowtau arms on the
    first-batch tasks; ``second``: the ladder and the lowtau arms on the second-batch tasks (unchanged since it was
    queued); ``hlr``: ac_lowtau_hlr on the first-batch tasks (section 10); ``all``: the four."""
    base = f"python tools/t1_p25_gap.py run --study {study} --device {device}"
    plan = {"first": [(FIRST_BATCH, LADDER)], "lowtau": [(FIRST_BATCH, LOWTAU_ARMS)],
            "second": [(SECOND_BATCH, LADDER + LOWTAU_ARMS)], "hlr": [(FIRST_BATCH, HLR_ARMS)]}
    plan["all"] = plan["first"] + plan["lowtau"] + plan["second"] + plan["hlr"]
    lines = []
    for tasks, arms in plan[batch]:
        for task in tasks:
            for protocol in PROTOCOLS:
                if task in CHEAP:
                    groups = [g for g in (P25_SIDE, AC_SIDE, LOWTAU_ARMS, HLR_ARMS) if set(g) <= set(arms)]
                else:
                    groups = [(a,) for a in arms]
                for g in groups:
                    lines.append(f"{base} --protocol {protocol} --tasks {task} --arm {' '.join(g)}")
    lines.append(f"python tools/t1_p25_gap.py summarize --study {study}")
    return lines


def cmd_jobs(args) -> int:
    for line in job_lines(args.study, args.batch, args.device):
        print(line)
    return 0


def units_per_task(task: str | None = None) -> dict:
    """Units per protocol on one task: every arm declared there (the hlr arms on the first-batch tasks only; with no
    task, the arms of the ladder and the lowtau batch)."""
    arms = [a for a in ARMS if a not in HLR_ARMS or (task is not None and task in FIRST_BATCH)]
    return {p: sum(len(arm_grid(a)) for a in arms) * (len(FOLDS) if p == "paper" else len(SEEDS)) for p in PROTOCOLS}


def cmd_timing(args) -> int:
    torch.set_num_threads(int(args.threads))
    total = {}
    print("task, s/epoch p25 b100 (full), s/epoch p25 b32 (full), s/epoch ac (full), est. CPU-h paper, est. CPU-h t1 (assuming "
          f"{args.assume_epochs} epochs per training)")
    for task in args.tasks:
        sd = paper_split(task, 0)
        per = []
        p25_b32 = next(p for p in arm_grid("p25") if p["batch"] == 32)
        for arm, params in (("p25", arm_grid("p25")[0]), ("p25", p25_b32), ("ac_like", arm_grid("ac_like")[0])):
            t0 = time.time()
            fit_variant(task, ARMS[arm][1], params, sd, "full", 0, torch.device(args.device), args.epochs, 10 ** 9,
                        ("test_acc",))
            per.append((time.time() - t0) / args.epochs)
        s = float(np.mean(per))
        n_all = len(sd["y"])
        # cost per epoch ~ (case base)^2: 'full' = 0.9 n, 'split' = 0.8 n, T1 = 0.6 n against the timed 'full'
        counts = units_per_task(task)
        h_paper = counts["paper"] * s * (1 + (0.8 / 0.9) ** 2) * args.assume_epochs / 3600
        h_t1 = counts["t1"] * s * (0.6 / 0.9) ** 2 * args.assume_epochs / 3600
        total[task] = (h_paper, h_t1)
        print(f"{task} (n={n_all}), {per[0]:.4f}, {per[1]:.4f}, {per[2]:.4f}, {h_paper:.1f}, {h_t1:.1f}", flush=True)
    for name, tasks in (("first", FIRST_BATCH), ("second", SECOND_BATCH)):
        have = [t for t in tasks if t in total]
        if have:
            print(f"batch {name}: {sum(sum(total[t]) for t in have):.1f} CPU-h over {have}")
    return 0


def cmd_arms(args) -> int:
    path = PACK / "arms.json"
    text = json.dumps(arms_document(), indent=1) + "\n"
    if args.check:
        if not path.is_file() or path.read_text() != text:
            print(f"{path} differs from the definitions in tools/t1_p25_gap.py")
            return 1
        print(f"{path} matches")
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {path}")
    return 0


# ----------------------------------------------------------------------------- summary


def collect(study: str, root=None) -> list[dict]:
    tree = records.unit_tree(study, root=root)
    if not tree.is_dir():
        return []
    out = []
    for info in tracking.iter_runs(tree):
        data = tracking.load_run(info.path, arrays=False)
        try:
            row = records.record(data, "row")
        except KeyError:
            continue
        if row.get("study") == study and row.get("arm") in ARMS:
            out.append(row)
    return out


def index(rows: list[dict]) -> dict:
    """{(protocol, task, arm): {cid: {split: row}}}"""
    idx: dict = {}
    for r in rows:
        idx.setdefault((r["protocol"], r["task"], r["arm"]), {}).setdefault(r["cid"], {})[r["split"]] = r
    return idx


def expected_splits(protocol: str) -> list[str]:
    return [split_name(protocol, s) for s in (FOLDS if protocol == "paper" else SEEDS)]


def completeness(idx: dict) -> tuple[list[dict], int]:
    present_tasks = {(p, t) for p, t, _ in idx}
    rows, missing_total = [], 0
    for protocol, task in sorted(present_tasks):
        for arm in ARMS:
            if arm in HLR_ARMS and task not in FIRST_BATCH:   # declared on zebra and zebra_special only
                continue
            got = idx.get((protocol, task, arm), {})
            exp = len(arm_grid(arm)) * len(expected_splits(protocol))
            have = sum(1 for c in (cid(p) for p in arm_grid(arm)) for s in expected_splits(protocol) if s in got.get(c, {}))
            batch = "lowtau" if arm in LOWTAU_ARMS else "hlr" if arm in HLR_ARMS else "ladder"
            rows.append(dict(protocol=protocol, task=task, arm=arm, batch=batch,
                             expected=exp, complete=have, missing=exp - have))
            missing_total += exp - have
    return rows, missing_total


def rule_entry(row: dict, variant: str, rule: str) -> dict | None:
    v = row["variants"].get(variant)
    return None if v is None else v["rules"].get(rule)


def select_config(per_cid: dict, variant: str, rule: str, criterion: str, mode: str, order: list[str],
                  splits: list[str]) -> str | None:
    """The configuration with the best mean ``criterion`` over the splits (only configurations complete on every
    split); ties go to the first in grid order."""
    best, best_c = None, None
    for c in order:
        units = per_cid.get(c, {})
        if not all(s in units for s in splits):
            continue
        entries = [rule_entry(units[s], variant, rule) for s in splits]
        if any(e is None for e in entries):
            continue
        vals = [e[criterion] for e in entries]
        if any(v is None or not math.isfinite(float(v)) for v in vals):
            continue
        m = float(np.mean(vals))
        if best is None or (m > best if mode == "max" else m < best):
            best, best_c = m, c
    return best_c


def reading_values(idx: dict, protocol: str, task: str, arm: str, reading: str, only=None) -> dict | None:
    """Selected configuration and its per-split test accuracies under ``reading`` (``only``: a predicate on the
    configuration's parameters restricting the candidates)."""
    p, variant, rule, criterion, mode = READINGS[reading]
    if p != protocol or (protocol, task, arm) not in idx:
        return None
    per_cid = idx[(protocol, task, arm)]
    present = {s for u in per_cid.values() for s in u}
    use = [s for s in expected_splits(protocol) if s in present]  # a partial run (fewer folds/seeds) reads what exists
    order = [cid(pp) for pp in arm_grid(arm) if only is None or only(pp)]
    c = select_config(per_cid, variant, rule, criterion, mode, order, use)
    if c is None:
        return None
    vals = {s: float(rule_entry(per_cid[c][s], variant, rule)["test_acc"]) for s in use}
    return dict(cid=c, values=vals, **stats(list(vals.values())))


def stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=float)
    if not a.size:
        return dict(mean=None, sd=None, min=None, max=None, n=0)
    return dict(mean=float(a.mean()), sd=float(a.std()), min=float(a.min()), max=float(a.max()), n=int(a.size))


def paired(a: dict, b: dict) -> dict:
    """b - a over the common splits (b = the flipped arm)."""
    common = [s for s in a["values"] if s in b["values"]]
    d = np.asarray([b["values"][s] - a["values"][s] for s in common], dtype=float)
    if not d.size:
        return dict(mean=None, sd=None, min=None, max=None, n=0, up=0, tie=0, down=0)
    return dict(mean=float(d.mean()), sd=float(d.std()), min=float(d.min()), max=float(d.max()), n=int(d.size),
                up=int((d > 0).sum()), tie=int((d == 0).sum()), down=int((d < 0).sum()))


def per_config_rows(idx: dict) -> list[dict]:
    out = []
    for (protocol, task, arm), per_cid in sorted(idx.items()):
        for params in arm_grid(arm):
            c = cid(params)
            units = per_cid.get(c, {})
            if not units:
                continue
            row = dict(protocol=protocol, task=task, arm=arm, cid=c, **params, n=len(units))
            for reading, (p, variant, rule, criterion, _) in READINGS.items():
                if p != protocol:
                    continue
                e = [rule_entry(u, variant, rule) for u in units.values()]
                e = [x for x in e if x is not None]
                row[f"{reading}_test_acc"] = stats([x["test_acc"] for x in e])["mean"]
                row[f"{reading}_test_acc_sd"] = stats([x["test_acc"] for x in e])["sd"]
                row[f"{reading}_criterion"] = stats([x[criterion] for x in e if x[criterion] is not None])["mean"]
                row[f"{reading}_epoch"] = stats([x["epoch"] for x in e])["mean"]
            out.append(row)
    return out


def matched_pairs(origin: str, arm: str) -> list[tuple[dict, dict]]:
    """(origin configuration, arm configuration) pairs equal in every hyperparameter both arms use."""
    shared = set(active_hparams(origin)) & set(active_hparams(arm))
    return [(po, pa) for po in arm_grid(origin) for pa in arm_grid(arm) if all(po[h] == pa[h] for h in shared)]


def matched_rows(idx: dict, tasks: list[str]) -> list[dict]:
    """Configuration-matched one-switch differences: per reading (its within-run rule only), task, end, switch and
    matched configuration pair, the arm minus origin test accuracy paired by fold/seed."""
    out = []
    for reading, (protocol, variant, rule, _, _) in READINGS.items():
        for task in tasks:
            for end, origin, flips in (("p25", "p25", FLIP_FROM_P25), ("ac", "ac_like", FLIP_FROM_AC)):
                uo_all = idx.get((protocol, task, origin), {})
                for sw, arm in flips.items():
                    ua_all = idx.get((protocol, task, arm), {})
                    for po, pa in matched_pairs(origin, arm):
                        uo, ua = uo_all.get(cid(po), {}), ua_all.get(cid(pa), {})
                        vo, va = {}, {}
                        for s in expected_splits(protocol):
                            if s not in uo or s not in ua:
                                continue
                            eo, ea = rule_entry(uo[s], variant, rule), rule_entry(ua[s], variant, rule)
                            if eo is None or ea is None or eo["test_acc"] is None or ea["test_acc"] is None:
                                continue
                            vo[s], va[s] = float(eo["test_acc"]), float(ea["test_acc"])
                        if not vo:
                            continue
                        d = paired(dict(values=vo), dict(values=va))
                        hp = lambda a, p, h: p[h] if h in active_hparams(a) else "-"  # noqa: E731
                        out.append(dict(reading=reading, task=task, end=end, switch=sw, arm=arm, origin=origin,
                                        S=po["S"], lr=po["lr"], batch=po["batch"], k_origin=hp(origin, po, "k"),
                                        k_arm=hp(arm, pa, "k"), tau_origin=hp(origin, po, "tau"),
                                        tau_arm=hp(arm, pa, "tau"), origin_cid=cid(po), arm_cid=cid(pa),
                                        origin_mean=float(np.mean(list(vo.values()))),
                                        arm_mean=float(np.mean(list(va.values()))),
                                        **{f"diff_{k}": v for k, v in d.items()}))
    return out


def matched_aggregate(rows: list[dict]) -> list[tuple[tuple, list[dict]]]:
    groups: dict = {}
    for r in rows:
        groups.setdefault((r["reading"], r["task"], r["end"], r["switch"], r["arm"]), []).append(r)
    return list(groups.items())


def fmt(x, nd=3) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def summarize(study: str, out: Path | None = None, root=None) -> tuple[Path, int]:
    rows = collect(study, root)
    idx = index(rows)
    out = Path(out) if out is not None else records.results_dir(records.unit_tree(study, root=root), root)
    out.mkdir(parents=True, exist_ok=True)
    comp, missing = completeness(idx)
    tasks = [t for t in TASKS if any(k[1] == t for k in idx)]
    md = [f"# p25_gap: why is ac worse than the IJCAI-25 paper? ({study})", "",
          f"Status: **{STATUS}**. Diagnostic, descriptive only; no decision rule. Declaration: "
          "configs/t1/p25_gap_20261215/DECLARATION.md. Accuracy = share of test rows classified correctly; mean (sd "
          "over folds or seeds, numpy std as in the paper's notebook).", ""]
    if missing:
        md += [f"**INCOMPLETE: {missing} unit(s) missing** (completeness.csv).", ""]
    # readings per arm
    arm_rows = []
    for task in tasks:
        for arm in ARMS:
            for reading in READINGS:
                protocol = READINGS[reading][0]
                r = reading_values(idx, protocol, task, arm, reading)
                if r is None:
                    continue
                arm_rows.append(dict(task=task, arm=arm, reading=reading, protocol=protocol, cid=r["cid"],
                                     mean=r["mean"], sd=r["sd"], min=r["min"], max=r["max"], n=r["n"]))
    get = {(r["task"], r["arm"], r["reading"]): r for r in arm_rows}
    md += ["## 1. Accuracy per arm (selected configuration per reading)", "",
           "Readings: `paper_i` = paper protocol, case base = nine folds, epoch and configuration chosen by test-fold "
           "accuracy (the paper's selection); `paper_i_split` = the same selection on the smaller case base of the "
           "`split` variant; `honest_ii` = same curve as `paper_i_split`, epoch and configuration chosen by the "
           "validation part's accuracy, test fold scored once; `honest_ii_loss` = chosen by the validation loss; "
           "`t1_valloss` = T1 split, ac's early stopping and configuration choice on the validation loss (primary T1 "
           "reading); `t1_valacc` = on validation accuracy; `t1_oracle` = epoch and configuration by T1 test "
           "accuracy (reference only). `*_p100`: the same reading with patience 100 instead of 40 for the within-run "
           "rule (the authors' recorded Zebra run; read from the same curves, training continues until every rule "
           "has stopped).", ""]
    for task in tasks:
        md += [f"### {task} ({PAPER_NAME[task]})", "", "| arm | " + " | ".join(READINGS) + " |",
               "|---|" + "---|" * len(READINGS)]
        for arm in ARMS:
            if arm in HLR_ARMS and not any((task, arm, rd) in get for rd in READINGS):
                continue   # section 10's arm: a row only where it has units (no row of "-" elsewhere)
            cells = [f"{fmt(get[(task, arm, rd)]['mean'])} ({fmt(get[(task, arm, rd)]['sd'])})"
                     if (task, arm, rd) in get else "-" for rd in READINGS]
            md.append(f"| {arm} | " + " | ".join(cells) + " |")
        md.append("")
    # selection effect
    md += ["## 2. How much of the paper's number is selection on the test fold (paper protocol, per arm)", "",
           "selection = `paper_i_split - honest_ii` (same trained curves, paired by fold); case base = "
           "`paper_i - paper_i_split` (nine folds against nine folds minus the validation part); total = "
           "`paper_i - honest_ii`. mean (sd) over the 10 folds. Patience 40 (paper text) and 100 (the authors' "
           "recorded run: `paper_i_p100`, `paper_i_split_p100`, `honest_ii_p100`).", "",
           "| task | arm | patience | paper_i | honest_ii | selection | case base | total |",
           "|---|---|---|---|---|---|---|---|"]
    sel_rows = []
    for task in tasks:
        for arm in ARMS:
            for pat, ra, rb, rc in PATIENCE_SETS:
                a, b, c = (reading_values(idx, "paper", task, arm, r) for r in (ra, rb, rc))
                if a is None or b is None or c is None:
                    continue
                sel, base, tot = paired(c, b), paired(b, a), paired(c, a)
                sel_rows.append(dict(task=task, arm=arm, patience=int(pat), paper_i=a["mean"], paper_i_split=b["mean"],
                                     honest_ii=c["mean"], selection_mean=sel["mean"], selection_sd=sel["sd"],
                                     case_base_mean=base["mean"], case_base_sd=base["sd"], total_mean=tot["mean"],
                                     total_sd=tot["sd"]))
                md.append(f"| {task} | {arm} | {pat} | {fmt(a['mean'])} | {fmt(c['mean'])} | {fmt(sel['mean'])} "
                          f"({fmt(sel['sd'])}) | {fmt(base['mean'])} ({fmt(base['sd'])}) | {fmt(tot['mean'])} "
                          f"({fmt(tot['sd'])}) |")
    md.append("")
    # Table 2 alongside
    md += ["## 3. P25 arm against the paper's Table 2 (fixed configurations, no configuration choice)", "",
           "Per (S = w, k, lr, batch): mean (sd) over folds; `paper_i` = epoch by test-fold accuracy (patience 40; "
           "`_p100`: patience 100), `honest_ii` = epoch by validation accuracy, `t1_valloss` = T1 split with ac's "
           "early stopping.", "",
           "| task | w | k | lr | batch | Table 2 | paper_i | paper_i_p100 | honest_ii | honest_ii_p100 | t1_valloss |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    pc = per_config_rows(idx)
    pcg = {(r["protocol"], r["task"], r["arm"], r["cid"]): r for r in pc}
    t2_rows = []
    for task in tasks:
        for params in arm_grid("p25"):
            c = cid(params)
            pr, tr = pcg.get(("paper", task, "p25", c)), pcg.get(("t1", task, "p25", c))
            if pr is None and tr is None:
                continue
            t2 = PAPER_TABLE2.get((task, params["S"], params["k"]))
            cell = dict(task=task, w=params["S"], k=params["k"], lr=params["lr"], batch=params["batch"],
                        table2=None if t2 is None else t2[0], table2_sd=None if t2 is None else t2[1])
            for rd, src in (("paper_i", pr), ("paper_i_p100", pr), ("honest_ii", pr), ("honest_ii_p100", pr),
                            ("t1_valloss", tr)):
                cell[rd] = src and src.get(f"{rd}_test_acc")
                cell[f"{rd}_sd"] = src and src.get(f"{rd}_test_acc_sd")
            t2_rows.append(cell)
            md.append(f"| {task} | {params['S']} | {params['k']} | {params['lr']:g} | {params['batch']} | "
                      f"{'-' if t2 is None else f'{t2[0]:.3f} ({t2[1]:.3f})'} | "
                      + " | ".join(f"{fmt(cell[rd])} ({fmt(cell[f'{rd}_sd'])})" for rd in
                                   ("paper_i", "paper_i_p100", "honest_ii", "honest_ii_p100", "t1_valloss")) + " |")
    md.append("")
    # one-switch differences
    md += ["## 4. One switch at a time (flipped arm minus its origin, paired by fold / seed)", "",
           "From the P25 end each arm flips one switch to ac's value; from the ac end one switch to the paper's value. "
           "`all` = ac_like minus p25 (every switch and the hyperparameter grids differ). mean (sd) [min, max] "
           "up/tie/down. Each arm's configuration is selected separately, so a difference here can include a change of "
           "configuration; section 4b compares at identical shared hyperparameters.", ""]
    sw_rows = []
    for reading in READINGS:
        protocol = READINGS[reading][0]
        block = []
        for task in tasks:
            for end, origin, flips in (("p25", "p25", FLIP_FROM_P25), ("ac", "ac_like", FLIP_FROM_AC)):
                a = reading_values(idx, protocol, task, origin, reading)
                if a is None:
                    continue
                for sw, arm in list(flips.items()) + [("all", "ac_like" if end == "p25" else "p25")]:
                    b = reading_values(idx, protocol, task, arm, reading)
                    if b is None:
                        continue
                    d = paired(a, b)
                    sw_rows.append(dict(reading=reading, task=task, end=end, switch=sw, arm=arm, origin=origin,
                                        origin_mean=a["mean"], arm_mean=b["mean"], **{f"diff_{k}": v for k, v in d.items()}))
                    block.append(f"| {task} | {end} | {sw} | {arm} | {fmt(a['mean'])} | {fmt(b['mean'])} | "
                                 f"{fmt(d['mean'])} ({fmt(d['sd'])}) [{fmt(d['min'])}, {fmt(d['max'])}] | "
                                 f"{d['up']}/{d['tie']}/{d['down']} |")
        if block:
            md += [f"### {reading}", "", "| task | end | switch | arm | origin | arm acc | diff | up/tie/down |",
                   "|---|---|---|---|---|---|---|---|", *block, ""]
    # configuration-matched differences
    m_rows = matched_rows(idx, tasks)
    md += ["## 4b. One switch at a time, configuration-matched (paired by fold / seed)", "",
           "Each one-switch arm against its end arm at identical shared hyperparameters: S, lr and batch always "
           "(the same origin grid), k where both arms use it (sigmoid with knn_raw), tau where both use it (softmax); "
           "a hyperparameter used by one side only is listed per value (e.g. each tau of a softmax arm against each "
           "k of `p25`). The within-run rule is the reading's; no configuration is selected. Aggregate per switch: "
           "number of matched configuration pairs, mean of their mean differences, [min, max] of those means, "
           "configuration pairs with mean difference > 0 / = 0 / < 0, and fold/seed differences up/tie/down summed "
           "over the pairs. Every pair: switches_matched.csv; the full table below for the main readings "
           f"({', '.join(MAIN_READINGS)}).", "",
           "| reading | task | end | switch | arm | pairs | mean of means | [min, max] | pairs +/0/- | folds up/tie/down |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for key, grp in matched_aggregate(m_rows):
        reading, task, end, sw, arm = key
        means = [r["diff_mean"] for r in grp]
        md.append(f"| {reading} | {task} | {end} | {sw} | {arm} | {len(grp)} | {fmt(float(np.mean(means)))} | "
                  f"[{fmt(min(means))}, {fmt(max(means))}] | {sum(m > 0 for m in means)}/{sum(m == 0 for m in means)}/"
                  f"{sum(m < 0 for m in means)} | {sum(r['diff_up'] for r in grp)}/{sum(r['diff_tie'] for r in grp)}/"
                  f"{sum(r['diff_down'] for r in grp)} |")
    md.append("")
    for reading in MAIN_READINGS:
        block = [r for r in m_rows if r["reading"] == reading]
        if not block:
            continue
        md += [f"### {reading}, every matched pair", "",
               "| task | end | switch | S | lr | batch | k (origin / arm) | tau (origin / arm) | origin acc | arm acc | "
               "diff | up/tie/down |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in block:
            md.append(f"| {r['task']} | {r['end']} | {r['switch']} | {r['S']} | {r['lr']:g} | {r['batch']} | "
                      f"{r['k_origin']} / {r['k_arm']} | {r['tau_origin']} / {r['tau_arm']} | {fmt(r['origin_mean'])} | "
                      f"{fmt(r['arm_mean'])} | {fmt(r['diff_mean'])} ({fmt(r['diff_sd'])}) | "
                      f"{r['diff_up']}/{r['diff_tie']}/{r['diff_down']} |")
        md.append("")
    # mechanical reading
    md += ["## 5. Mechanical reading: which single switch moves accuracy most from each end", "",
           "Largest absolute mean paired difference among the six one-switch arms (the `all` row excluded); "
           "descriptive, not a test.", "", "| reading | task | end | switch | mean diff | runner-up | its mean diff |",
           "|---|---|---|---|---|---|---|"]
    mech_rows = []
    for reading in READINGS:
        for task in tasks:
            for end in ("p25", "ac"):
                cand = [r for r in sw_rows if r["reading"] == reading and r["task"] == task and r["end"] == end
                        and r["switch"] != "all" and r["diff_mean"] is not None]
                cand.sort(key=lambda r: -abs(r["diff_mean"]))
                if not cand:
                    continue
                top, nxt = cand[0], (cand[1] if len(cand) > 1 else None)
                mech_rows.append(dict(reading=reading, task=task, end=end, switch=top["switch"], diff=top["diff_mean"],
                                      runner_up=nxt and nxt["switch"], runner_up_diff=nxt and nxt["diff_mean"]))
                md.append(f"| {reading} | {task} | {end} | {top['switch']} | {fmt(top['diff_mean'])} | "
                          f"{'-' if nxt is None else nxt['switch']} | {fmt(None if nxt is None else nxt['diff_mean'])} |")
    md.append("")
    # patterns
    md += ["## 6. Learned patterns on Zebra (b) (zebra_special): does one pattern ignore x and another y?", "",
           "For the selected configuration of `p25` and `ac_like`: per fold / seed, each pattern's share of x "
           "(lrelu(F) row normalised; x share near 1 = ignores y, near 0 = ignores x), the number of cases whose "
           "dominant pattern (argmax of lrelu(G)) is each pattern by region, and the mean x share of the cases' "
           "effective weights W by region. Regions by row origin (the generator's block): `x_relevant` = the first "
           "block (x on the grid 0..100, rows at x = 100 included), `y_relevant` = the second (x in [100, 200)).", ""]
    pat_rows = []
    for arm in ("p25", "ac_like"):
        for reading in MAIN_READINGS:
            protocol, variant, rule, _, _ = READINGS[reading]
            r = reading_values(idx, protocol, "zebra_special", arm, reading)
            if r is None:
                continue
            md += [f"### {arm}, {reading} (configuration {r['cid']})", "",
                   "| split | pattern x shares | dominant counts x_relevant | dominant counts y_relevant | "
                   "W x share x_relevant | W x share y_relevant |",
                   "|---|---|---|---|---|---|"]
            for s in r["values"]:
                e = rule_entry(idx[(protocol, "zebra_special", arm)][r["cid"]][s], variant, rule)
                pt = e["patterns"]
                xs = [row[0] for row in pt["F_share"]]
                gl, gr = pt["groups"].get("x_relevant", {}), pt["groups"].get("y_relevant", {})
                wl = (gl.get("mean_W_share") or [None])[0]
                wr = (gr.get("mean_W_share") or [None])[0]
                pat_rows.append(dict(arm=arm, reading=reading, cid=r["cid"], split=s, pattern_x_share=xs,
                                     dominant_left=gl.get("dominant_pattern_counts"),
                                     dominant_right=gr.get("dominant_pattern_counts"), W_x_share_left=wl,
                                     W_x_share_right=wr))
                md.append(f"| {s} | {', '.join(fmt(x, 2) for x in xs)} | {gl.get('dominant_pattern_counts')} | "
                          f"{gr.get('dominant_pattern_counts')} | {fmt(wl, 2)} | {fmt(wr, 2)} |")
            md.append("")
    lt_rows, prof_rows, lt_md = lowtau_section(idx, tasks)
    md += lt_md
    md += ["## 7. Completeness", "", f"{sum(r['complete'] for r in comp)} of {sum(r['expected'] for r in comp)} "
           f"expected units complete over the tasks that have any unit ({', '.join(tasks) or 'none'}).", ""]
    write_csv(out / "arms.csv", arm_rows)
    write_csv(out / "per_config.csv", pc)
    write_csv(out / "selection_effect.csv", sel_rows)
    write_csv(out / "table2.csv", t2_rows)
    write_csv(out / "switches.csv", sw_rows)
    write_csv(out / "switches_matched.csv", m_rows)
    write_csv(out / "mechanical_reading.csv", mech_rows)
    write_csv(out / "patterns.csv", pat_rows)
    write_csv(out / "completeness.csv", comp)
    write_csv(out / "lowtau.csv", lt_rows)
    write_csv(out / "lowtau_tau_profile.csv", prof_rows)
    (out / "summary.md").write_text("\n".join(md) + "\n")
    return out, missing


def params_of(arm: str, c: str) -> dict:
    return next(p for p in arm_grid(arm) if cid(p) == c)


def tau_cell(arm: str, c: str) -> str:
    return f"{params_of(arm, c)['tau']:g}" if "tau" in active_hparams(arm) else "-"


DIFF_KEYS = ("mean", "sd", "min", "max", "n", "up", "tie", "down")  # the fields of paired()


def lowtau_section(idx: dict, tasks: list[str]) -> tuple[list[dict], list[dict], list[str]]:
    """Section 8 (DECLARATION.md section 9): the lowtau arms against ac_like, ac_raw, ac_cesums and p25, each arm at
    its own selected configuration, paired by fold / seed, with the selected tau; and a tau profile (per tau value the
    best configuration over S and lr by the reading's criterion)."""
    rows, prof, md = [], [], []
    have = [t for t in tasks if any((p, t, a) in idx for p in PROTOCOLS for a in LOWTAU_ARMS + HLR_ARMS)]
    if not have:
        return rows, prof, md
    md += ["## 8. Low temperature and the paper's loss from the ac end (lowtau batch; H-tau, H-loss)", "",
           "`ac_lowtau` = ac_like with tau in {" + ", ".join(f"{t:g}" for t in LOWTAU_TAU) + "}; `ac_lowtau_ce` = the "
           "same tau grid with the paper's cross-entropy on raw class sums; `ac_raw_ce` = ac end with raw inputs and the "
           "paper's loss, ac's tau grid. Each arm at its own selected configuration (selected tau in brackets); diff = "
           "lowtau arm minus reference, mean over the common folds / seeds, up/tie/down. Descriptive.", ""]
    for reading in READINGS:
        protocol = READINGS[reading][0]
        block = []
        for task in have:
            refs = {a: reading_values(idx, protocol, task, a, reading) for a in LOWTAU_REFERENCE}
            for arm in LOWTAU_ARMS:
                b = reading_values(idx, protocol, task, arm, reading)
                if b is None:
                    continue
                cells = []
                for ref in LOWTAU_REFERENCE:
                    a = refs[ref]
                    d = paired(a, b) if a is not None else None
                    rows.append(dict(reading=reading, task=task, arm=arm, arm_cid=b["cid"], arm_tau=tau_cell(arm, b["cid"]),
                                     arm_mean=b["mean"], arm_sd=b["sd"], reference=ref,
                                     reference_cid=None if a is None else a["cid"],
                                     reference_tau=None if a is None else tau_cell(ref, a["cid"]),
                                     reference_mean=None if a is None else a["mean"],
                                     **{f"diff_{k}": None if d is None else d[k] for k in DIFF_KEYS}))
                    cells.append("-" if d is None else f"{fmt(a['mean'])} [{tau_cell(ref, a['cid'])}]: {fmt(d['mean'])} "
                                                       f"{d['up']}/{d['tie']}/{d['down']}")
                block.append(f"| {task} | {arm} | {fmt(b['mean'])} ({fmt(b['sd'])}) [{tau_cell(arm, b['cid'])}] | "
                             + " | ".join(cells) + " |")
        if block:
            md += [f"### {reading}", "", "| task | arm | acc (sd) [tau] | " + " | ".join(
                f"vs {r}: acc [tau]: diff up/tie/down" for r in LOWTAU_REFERENCE) + " |",
                   "|---|---|---|" + "---|" * len(LOWTAU_REFERENCE), *block, ""]
    md += ["### 8b. Tau profile (main readings)", "",
           "Per tau value: the configuration over S and lr chosen by the reading's criterion among that tau's "
           "configurations, its mean test accuracy (sd). `ac_like` and `ac_raw` use ac's grid, the lowtau arms theirs.", ""]
    prof_arms = ("ac_like", "ac_raw", "ac_cesums") + LOWTAU_ARMS
    for reading in MAIN_READINGS:
        protocol = READINGS[reading][0]
        block = []
        for task in have:
            for arm in prof_arms:
                if "tau" not in active_hparams(arm):
                    continue
                cells = []
                for tau in sorted({p["tau"] for p in arm_grid(arm)}):
                    r = reading_values(idx, protocol, task, arm, reading, only=lambda p, t=tau: p["tau"] == t)
                    if r is None:
                        continue
                    prof.append(dict(reading=reading, task=task, arm=arm, tau=tau, cid=r["cid"], mean=r["mean"],
                                     sd=r["sd"], n=r["n"]))
                    cells.append(f"{tau:g}: {fmt(r['mean'])} ({fmt(r['sd'])})")
                if cells:
                    block.append(f"| {task} | {arm} | " + "; ".join(cells) + " |")
        if block:
            md += [f"#### {reading}", "", "| task | arm | tau: acc (sd) |", "|---|---|---|", *block, ""]
    md += hlr_section(idx, have, rows, prof)
    return rows, prof, md


def lr_cell(arm: str, c: str) -> str:
    return f"{params_of(arm, c)['lr']:g}"


def hlr_section(idx: dict, have: list[str], rows: list[dict], prof: list[dict]) -> list[str]:
    """Section 8c (DECLARATION.md section 10): ac_lowtau_hlr against ac_lowtau, ac_like, ac_raw and p25, each arm at its
    own selected configuration (tau and lr shown), paired by fold / seed; and a (tau, lr) profile of ac_lowtau_hlr and
    ac_lowtau at tau 0.05 and 0.1 (per cell the best S by the reading's criterion). Rows are appended to ``rows`` (with
    ``arm_lr`` / ``reference_lr``) and ``prof`` (with ``lr``); nothing is written without an ac_lowtau_hlr unit."""
    hl = [t for t in have if any((p, t, a) in idx for p in PROTOCOLS for a in HLR_ARMS)]
    if not hl:
        return []
    md = ["### 8c. High learning rate at low temperature (hlr batch; H-lr, section 10)", "",
          "`ac_lowtau_hlr` = ac_like (standardised inputs) with tau in {" + ", ".join(f"{t:g}" for t in HLR_HP["tau"])
          + "} and lr in {" + ", ".join(f"{v:g}" for v in HLR_HP["lr"]) + "} (S 1 / 4, batch 64); Heuzi's finding "
          "(2026-12-15) is that a low temperature needs a learning rate of 0.05 or higher. Each arm at its own selected "
          "configuration [tau, lr]; diff = ac_lowtau_hlr minus reference over the common folds / seeds, up/tie/down. "
          "Descriptive.", ""]
    def cell(arm, c):
        return f"{tau_cell(arm, c)}, {lr_cell(arm, c)}"
    for reading in READINGS:
        protocol = READINGS[reading][0]
        block = []
        for task in hl:
            refs = {a: reading_values(idx, protocol, task, a, reading) for a in HLR_REFERENCE}
            for arm in HLR_ARMS:
                b = reading_values(idx, protocol, task, arm, reading)
                if b is None:
                    continue
                cells = []
                for ref in HLR_REFERENCE:
                    a = refs[ref]
                    d = paired(a, b) if a is not None else None
                    rows.append(dict(reading=reading, task=task, arm=arm, arm_cid=b["cid"], arm_tau=tau_cell(arm, b["cid"]),
                                     arm_mean=b["mean"], arm_sd=b["sd"], reference=ref,
                                     reference_cid=None if a is None else a["cid"],
                                     reference_tau=None if a is None else tau_cell(ref, a["cid"]),
                                     reference_mean=None if a is None else a["mean"],
                                     **{f"diff_{k}": None if d is None else d[k] for k in DIFF_KEYS},
                                     arm_lr=lr_cell(arm, b["cid"]),
                                     reference_lr=None if a is None else lr_cell(ref, a["cid"])))
                    cells.append("-" if d is None else f"{fmt(a['mean'])} [{cell(ref, a['cid'])}]: {fmt(d['mean'])} "
                                                       f"{d['up']}/{d['tie']}/{d['down']}")
                block.append(f"| {task} | {arm} | {fmt(b['mean'])} ({fmt(b['sd'])}) [{cell(arm, b['cid'])}] | "
                             + " | ".join(cells) + " |")
        if block:
            md += [f"#### {reading}", "", "| task | arm | acc (sd) [tau, lr] | " + " | ".join(
                f"vs {r}: acc [tau, lr]: diff up/tie/down" for r in HLR_REFERENCE) + " |",
                   "|---|---|---|" + "---|" * len(HLR_REFERENCE), *block, ""]
    md += ["#### 8c profile: (tau, lr) cells at tau " + " / ".join(f"{t:g}" for t in HLR_HP["tau"]) + " (main readings)",
           "", "Per (tau, lr): the best S by the reading's criterion, its mean test accuracy (sd); ac_lowtau holds lr "
           "0.001 / 0.01, ac_lowtau_hlr lr 0.05 / 0.1.", ""]
    for reading in MAIN_READINGS:
        protocol = READINGS[reading][0]
        block = []
        for task in hl:
            for arm in ("ac_lowtau",) + HLR_ARMS:
                cells = []
                for tau, lr in sorted({(p["tau"], p["lr"]) for p in arm_grid(arm) if p["tau"] in HLR_HP["tau"]}):
                    r = reading_values(idx, protocol, task, arm, reading,
                                       only=lambda p, t=tau, v=lr: p["tau"] == t and p["lr"] == v)
                    if r is None:
                        continue
                    prof.append(dict(reading=reading, task=task, arm=arm, tau=tau, cid=r["cid"], mean=r["mean"],
                                     sd=r["sd"], n=r["n"], lr=lr))
                    cells.append(f"{tau:g}, {lr:g}: {fmt(r['mean'])} ({fmt(r['sd'])})")
                if cells:
                    block.append(f"| {task} | {arm} | " + "; ".join(cells) + " |")
        if block:
            md += [f"##### {reading}", "", "| task | arm | tau, lr: acc (sd) |", "|---|---|---|", *block, ""]
    return md


def write_csv(path: Path, rows: list[dict]) -> None:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def cmd_summarize(args) -> int:
    out, missing = summarize(args.study, args.out)
    print(f"wrote {out / 'summary.md'}" + (f" (INCOMPLETE: {missing} unit(s) missing)" if missing else ""))
    return 2 if missing else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--study", required=True)
    r.add_argument("--protocol", required=True, choices=PROTOCOLS)
    r.add_argument("--tasks", nargs="+", required=True)
    r.add_argument("--arm", nargs="+", required=True)
    r.add_argument("--folds", nargs="+", type=int)
    r.add_argument("--seeds", nargs="+", type=int)
    r.add_argument("--configs", nargs="+")
    r.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--epochs", type=int, default=None, help="default: 1000 (paper), 300 (t1)")
    r.add_argument("--patience", type=int, default=PATIENCE)
    j = sub.add_parser("jobs")
    j.add_argument("--study", default=DEFAULT_STUDY)
    j.add_argument("--batch", default="all", choices=("first", "lowtau", "second", "hlr", "all"))
    j.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    t = sub.add_parser("timing")
    t.add_argument("--tasks", nargs="+", default=list(TASKS))
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--assume-epochs", type=int, default=150)
    t.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    t.add_argument("--threads", type=int, default=1)
    a = sub.add_parser("arms")
    a.add_argument("--check", action="store_true")
    s = sub.add_parser("summarize")
    s.add_argument("--study", required=True)
    s.add_argument("--out")
    args = ap.parse_args(argv)
    return dict(run=cmd_run, jobs=cmd_jobs, timing=cmd_timing, arms=cmd_arms, summarize=cmd_summarize)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
