"""Stage 0 diagnostic probes of the 2026-12-13 SOTA-gap plan (study sota_gap_20261213_r760; pure functions, no I/O).

Exploratory, our choice, not a PI decision (configs/t1/sota_gap_20261213/DECLARATION.md). Plan:
``reports/2026-12-13-nnknn-vs-sota-diagnosis.md`` (sections 3 and 4). Driver: tools/t1_sota_gap.py. Nothing here
edits model/nnknn_model.py, model/common/core.py or a Table 1 code path; the all-case core is
``model.t1.allcase_fix`` (family ``nnknn_ac``), trained through ``model.t1.insert_clean.train`` unchanged.

Contents (one block per probe, in the plan's priority order):

* task sets of the plan (focus 12, guard 4, families A / B / C, the H10 tasks);
* row splits: the validation halves A / B (``val_halves``) and the query subsample of S0-6 (``query_subsample``);
* the cross-seed selection rule (``cross_seed``): an option is chosen on one development seed's rows and scored on
  the other seed's rows, then the other way round;
* scores of a prediction (``score_rows``: error, wrong count, loss, wrong-direction share of the corrections);
* S0-7: TabPFN v2 on the raw columns (``raw_matrices``, ``tabpfn_estimator``, ``tabpfn_predict``);
* S0-11: the instrumented core training (``CurveRun``, ``fit_core_with_curves``) and the stopping rule
  (``stopping_mismatch``);
* S0-12: exact duplicates, noise floor and target skew (``duplicate_stats``, ``skewness``);
* adapter contexts: ``truncate_context`` (a K context from a larger one), ``case_values`` / ``combine`` (the pair
  forest's per-case values and the res / ren rules of model/t1/allcase_pair_adapter.py, split in two so other value
  functions can be plugged in);
* S0-3: the attention-weighted local linear correction (``local_linear``);
* S0-4: case replacement (``random_cases``, ``deranged_cases``, ``replace_cases``) and the difference-only forest
  (``diff_features``, ``fit_diff_forest``, ``diff_values``);
* S0-10: folds and out-of-fold retrieval (``folds``, ``oof_part``) and pairs from any query part (``part_pairs``);
* S0-2: ``MncaRetriever`` (the ModernNCA retrieval behind build_context's model interface).
"""
from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch

STUDY = "sota_gap_20261213_r760"
STATUS = "exploratory, our choice, not a PI decision"
DEV_SEEDS = (20, 21)
EVAL_SEEDS = (50, 51, 52)
HALF_SALT = 20261213     # val_halves: random_state = seed + HALF_SALT
FOLD_SALT = 20261214     # folds: random_state = seed + FOLD_SALT
PERM_SALT = 20261215     # random_cases / deranged_cases: SeedSequence([seed, PERM_SALT, repeat])
QUERY_SALT = 20261216    # query_subsample: SeedSequence([seed, QUERY_SALT])

# ----------------------------------------------------------------------------- task sets (plan section 4.0, 2.2)

FOCUS12 = ("regression__airfoil", "regression__yacht", "regression__tabarena_363625", "regression__car",
           "regression__tabarena_363686", "regression__tabarena_363693",
           "classification__tabarena_363711", "classification__tabarena_363702", "classification__tabarena_363704",
           "classification__tabarena_363681", "classification__tabarena_363623", "classification__tabarena_363626")
GUARD4 = ("classification__digits", "classification__tabarena_363614", "regression__wine", "regression__abalone")
FOCUS_GUARD = FOCUS12 + GUARD4
FAMILY_A = ("regression__airfoil", "regression__yacht", "regression__tabarena_363625", "regression__car",
            "regression__tabarena_363686", "regression__energy_efficiency", "regression__body_fat",
            "regression__tabarena_363693", "regression__diabets")
FAMILY_B = ("classification__tabarena_363711", "classification__tabarena_363702", "classification__tabarena_363704",
            "classification__tabarena_363681", "classification__tabarena_363623", "classification__tabarena_363626")
FAMILY_C = ("classification__iris", "classification__wine", "classification__balance",
            "classification__breast_cancer", "classification__zebra_special")
H10_TASKS = ("classification__tabarena_363681", "classification__tabarena_363704", "classification__tabarena_363623")


def task_type_of(stem: str) -> str:
    return stem.split("__", 1)[0]


# ----------------------------------------------------------------------------- row splits


def _stratifiable(labels: np.ndarray, test_size: float) -> bool:
    _, counts = np.unique(labels, return_counts=True)
    n, k = len(labels), len(counts)
    n_test = int(np.ceil(test_size * n))
    return bool(counts.min() >= 2 and n_test >= k and n - n_test >= k)


def val_halves(y, task_type: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(A, B): the validation rows of one split in two halves (A = floor(n/2) rows), stratified by class for
    classification when every class can be split, ``train_test_split(random_state=seed + HALF_SALT)``; both sorted.
    A trains or selects, B scores (only where a probe says so)."""
    from sklearn.model_selection import train_test_split
    y = np.asarray(y.cpu() if isinstance(y, torch.Tensor) else y)
    n = len(y)
    if n < 4:
        raise ValueError(f"cannot halve {n} validation rows")
    labels = y.reshape(n, -1)[:, 0].astype(np.int64) if task_type == "classification" else None
    strat = labels if labels is not None and _stratifiable(labels, 0.5) else None
    a, b = train_test_split(np.arange(n), train_size=n // 2, random_state=int(seed) + HALF_SALT, stratify=strat)
    return np.sort(a), np.sort(b)


def query_subsample(n: int, seed: int, cap: int) -> np.ndarray:
    """At most ``cap`` of the ``n`` validation rows (sorted), uniformly without replacement, seeded by the split
    seed; all rows when n <= cap."""
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), QUERY_SALT]))
    return np.sort(rng.choice(n, size=int(cap), replace=False))


# ----------------------------------------------------------------------------- scores and selection


def score_rows(pred, y, task_type: str, rows=None, base=None) -> dict:
    """Scores of a prediction on ``rows`` (all rows when None): ``err`` (classification error = wrong / n, regression
    RMSE in standardised units), ``wrong`` (classification), ``loss`` (log loss with probabilities clipped at 1e-12
    and renormalised, or MSE), ``n``. With ``base`` (the retrieval prediction p0) and regression: ``moved`` (rows
    where |pred - base| > 1e-12) and ``dir_wrong`` (share of the moved rows whose correction pred - base has the
    other sign than y - base, a row with y == base counted wrong)."""
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y.cpu() if isinstance(y, torch.Tensor) else y)
    if rows is not None:
        rows = np.asarray(rows, dtype=np.int64)
        pred, y = pred[rows], y[rows]
        base = None if base is None else np.asarray(base, dtype=np.float64)[rows]
    n = int(len(y))
    if n == 0:
        raise ValueError("no rows to score")
    if task_type == "classification":
        yt = y.reshape(n, -1)[:, 0].astype(np.int64)
        p = np.clip(pred.reshape(n, -1), 1e-12, None)
        p = p / p.sum(1, keepdims=True)
        wrong = int((p.argmax(1) != yt).sum())
        return dict(err=wrong / n, wrong=wrong, loss=float(-np.log(p[np.arange(n), yt]).mean()), n=n)
    d = pred.reshape(n) - y.reshape(n).astype(np.float64)
    out = dict(err=float(np.sqrt(np.mean(d ** 2))), wrong=None, loss=float(np.mean(d ** 2)), n=n)
    if base is not None:
        b = np.asarray(base, dtype=np.float64).reshape(n)
        step = pred.reshape(n) - b
        moved = np.abs(step) > 1e-12
        good = np.sign(step) == np.sign(y.reshape(n).astype(np.float64) - b)
        out.update(moved=int(moved.sum()), dir_wrong=float((moved & ~good).sum() / moved.sum()) if moved.any()
                   else float("nan"))
    return out


def selection_key(score: Mapping, order: int) -> tuple:
    """Option ranking on the selection rows: error, then loss, then the option's declared order."""
    return (score["err"], score["loss"], order)


def cross_seed(scores: Mapping[int, Mapping[str, Mapping[str, Mapping]]], options: Sequence[str], select_rows: str,
               score_rows_name: str, seeds: Sequence[int] = DEV_SEEDS) -> dict:
    """The cross-seed rule of plan section 4.0: for each scoring seed s, the option is chosen on the OTHER seed's
    ``select_rows`` scores and its score on seed s's ``score_rows_name`` rows is returned.

    ``scores[seed][option][rows]`` = a ``score_rows`` dict. Returns {s: dict(score, option=..., selected_on=s')}.
    Exactly two seeds; an option missing on either seed is not eligible (ValueError when none is)."""
    seeds = tuple(int(s) for s in seeds)
    if len(seeds) != 2:
        raise ValueError("the cross-seed rule needs exactly two development seeds")
    out = {}
    for s, other in ((seeds[0], seeds[1]), (seeds[1], seeds[0])):
        eligible = [(i, o) for i, o in enumerate(options) if o in scores.get(other, {}) and o in scores.get(s, {})]
        if not eligible:
            raise ValueError(f"no option scored on both seeds {s} and {other}")
        _, chosen = min(eligible, key=lambda io: selection_key(scores[other][io[1]][select_rows], io[0]))
        out[s] = dict(scores[s][chosen][score_rows_name], option=chosen, selected_on=other)
    return out


def within_seed(scores: Mapping[str, Mapping[str, Mapping]], options: Sequence[str], select_rows: str,
                score_rows_name: str) -> dict:
    """Selection on ``select_rows`` of the same seed, score on ``score_rows_name`` (used with halves A / B only)."""
    eligible = [(i, o) for i, o in enumerate(options) if o in scores]
    _, chosen = min(eligible, key=lambda io: selection_key(scores[io[1]][select_rows], io[0]))
    return dict(scores[chosen][score_rows_name], option=chosen)


# ----------------------------------------------------------------------------- S0-7: TabPFN v2 on the raw columns

PFN_MAX_TRAIN = 10000   # TabPFN v2's documented regime (10K rows, 500 features, 10 classes)
PFN_MAX_FEATURES = 500


def raw_matrices(view) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], dict]:
    """(X_train, X_val, X_test, categorical column indices, encoding summary) of a ``native_baselines.RawView``:
    numeric columns unscaled with NaN kept (TabPFN imputes itself), categorical columns as ordinal codes of the
    training categories in sorted string order (a missing value is its own category ``__nan__``); a category first
    seen in validation / test is NaN. Numeric columns first, then categorical ones (the frame's order within each)."""
    from model.t1 import native_baselines as nb
    num = [nb.numeric_matrix(view.part(p), view.numeric) for p in ("train", "validation", "test")]
    cats = [nb.category_strings(view.part(p), view.categorical) for p in ("train", "validation", "test")]
    levels = {}
    coded = [np.zeros((len(view.part(p)), len(view.categorical)), dtype=np.float64)
             for p in ("train", "validation", "test")]
    for j, c in enumerate(view.categorical):
        cats_c = sorted(set(cats[0][c]))
        code = {v: float(i) for i, v in enumerate(cats_c)}
        levels[c] = len(cats_c)
        for part, frame in zip(coded, cats):
            part[:, j] = [code.get(v, np.nan) for v in frame[c]]
    mats = [np.concatenate([a, b], 1).astype(np.float32) for a, b in zip(num, coded)]
    d_num = len(view.numeric)
    cat_idx = list(range(d_num, d_num + len(view.categorical)))
    summary = dict(d_num=d_num, n_categorical=len(view.categorical), levels=[levels[c] for c in view.categorical],
                   unseen_val=int(np.isnan(coded[1]).sum()), unseen_test=int(np.isnan(coded[2]).sum()))
    return mats[0], mats[1], mats[2], cat_idx, summary


def pfn_in_regime(n_train: int, n_features: int, num_classes: int | None) -> str | None:
    from model.t1.tabpfn_baseline import MAX_CLASSES
    if n_train > PFN_MAX_TRAIN:
        return f"{n_train} training rows > {PFN_MAX_TRAIN}"
    if n_features > PFN_MAX_FEATURES:
        return f"{n_features} features > {PFN_MAX_FEATURES}"
    if num_classes is not None and num_classes > MAX_CLASSES:
        return f"{num_classes} classes > {MAX_CLASSES}"
    return None


def resolve_device(device: str) -> str:
    """``auto``: cuda when torch sees a GPU, else cpu; ``cuda`` refuses to run without one; ``cpu`` is the fallback."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda: no GPU visible to torch (use --device cpu for the CPU fallback)")
    if device not in ("cuda", "cpu"):
        raise ValueError(f"unknown device {device!r}")
    return device


def tabpfn_estimator(task: str, n_estimators: int, seed: int, device: str, cat_idx: Sequence[int]):
    """A TabPFN v2 estimator from the pinned checkpoint and package of model/t1/tabpfn_baseline.py (version and
    sha256 checked), ``n_estimators`` ensemble members, ``random_state`` = the split seed, the categorical column
    indices of ``raw_matrices``, ``ignore_pretraining_limits`` (needed above 1000 rows on CPU)."""
    from model.t1 import tabpfn_baseline as tp
    tp.check_version()
    path, digest = tp.checkpoint(task)
    from tabpfn import TabPFNClassifier, TabPFNRegressor
    from tabpfn.constants import ModelVersion
    ctor = TabPFNClassifier if task == "classification" else TabPFNRegressor
    model = ctor.create_default_for_version(
        ModelVersion.V2, model_path=str(path), n_estimators=int(n_estimators), device=device,
        ignore_pretraining_limits=True, random_state=int(seed), n_preprocessing_jobs=1, show_progress_bar=False,
        categorical_features_indices=list(cat_idx) or None)
    return model, dict(tabpfn_version=tp.PACKAGE_VERSION, model_version=tp.MODEL_VERSION, checkpoint=path.name,
                       checkpoint_sha256=digest, n_estimators=int(n_estimators), device=device)


def tabpfn_predict(model, X: np.ndarray, task: str, num_classes: int | None) -> np.ndarray:
    """Class probabilities over all ``num_classes`` labels (0 for a class absent from the context) or values [n, 1]."""
    from model.t1.tabpfn_baseline import expand_proba
    if task != "classification":
        return np.asarray(model.predict(X), dtype=np.float64).reshape(-1, 1)
    return expand_proba(model.predict_proba(X), model.classes_, num_classes)


def constant_context(y: np.ndarray, task: str, num_classes: int | None) -> np.ndarray | None:
    """The prediction for a context TabPFN cannot fit (one class, or a constant target), else None: probability 1
    on the single class, or the constant."""
    y = np.asarray(y)
    if task == "classification":
        classes = np.unique(y.astype(np.int64))
        if len(classes) == 1:
            out = np.zeros((1, int(num_classes)))
            out[0, classes[0]] = 1.0
            return out
        return None
    if float(np.ptp(y.astype(np.float64))) < 1e-12:
        return np.array([[float(y.reshape(-1)[0])]])
    return None


# ----------------------------------------------------------------------------- S0-11: curves of the core


def val_metrics(pred, y, task: str) -> dict:
    """The epoch's validation numbers recorded next to the early-stopping loss: ``val_error`` (1 - accuracy or
    standardised RMSE), ``val_wrong`` (classification), ``val_nll`` (log loss of the class mass, clipped at 1e-12)."""
    s = score_rows(pred, y, task)
    out = dict(val_error=s["err"])
    if task == "classification":
        out.update(val_wrong=s["wrong"], val_nll=s["loss"])
    return out


class CurveRun:
    """A tracking Run for ``insert_clean.train``: every ``log_step`` (once per epoch, after the validation loss) also
    records the epoch's validation error and log loss of the model in its current state (eval mode, no gradient,
    no RNG use); everything else is the wrapped run's. Training is unchanged by the wrapper (tested)."""

    def __init__(self, run, model, X_val, y_val, task: str):
        self._run, self._model, self._X, self._y, self._task = run, model, X_val, y_val, task
        self.curve: list[dict] = []

    def log_step(self, step: int, values: Mapping[str, Any]) -> None:
        from model.t1 import allcase_fix as acf
        extra = val_metrics(acf.predict(self._model, self._X), self._y, self._task)
        row = {**values, **extra}
        self.curve.append(dict(epoch=int(step), **row))
        self._run.log_step(step, row)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._run, name)


def fit_core_with_curves(params: dict, data: dict, seed: int, epochs: int, patience: int, core_settings: Callable,
                         run) -> tuple[Any, dict, list]:
    """``insert_clean.fit_core`` (= the grid's nnknn_ac fit, same seeding, build, optimizer and early stopping) with
    the per-epoch validation error recorded through ``CurveRun``. Returns (model, info, curve rows of this session)."""
    import dataclasses
    from model.common.core import CoreConfig
    from model.t1 import allcase_fix as acf
    from model.t1 import insert_clean as ic
    params = acf.check_parameters(ic.FAMILY, params)
    torch.manual_seed(seed)
    np.random.seed(seed)
    task = data["task"]
    cc = CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience, **core_settings(params))
    spec = dict(family=ic.FAMILY, task=task, classes=data["classes"], seed=int(seed),
                n_features=int(data["X_train"].shape[1]), **acf.SWITCHES[ic.FAMILY],
                lambda_case_bias=float(cc.lambda_case_bias), bias_penalty_active=bool(cc.lambda_case_bias))
    model = acf.build(data["X_train"], data["y_train"], cc, data["classes"], spec)
    curve_run = CurveRun(run, model, data["X_val"], data["y_val"], task) if run is not None else None
    opt, record = ic.train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], cc, run=curve_run)
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(model.base.case_default_bias),
                bias_init=dict(model.base.t1_bias_init), optimizer_state=opt.state_dict(), **record)
    return model, info, (curve_run.curve if curve_run is not None else [])


def stopping_mismatch(epochs: Sequence[int], val_loss: Sequence[float], val_error: Sequence[float],
                      val_wrong: Sequence[int] | None = None, best_epoch: int | None = None) -> dict:
    """The H10 test on one unit's curves. ``e_loss`` = the epoch of minimum validation loss (the restored epoch:
    ``best_epoch`` when given, else the first minimum), ``e_err`` = the first epoch of minimum validation error
    (wrong counts when given, exact); ``err_at_loss_min`` / ``err_min``; ``drops_after`` = some epoch after e_loss
    has a strictly lower error than e_loss (classification: at least one fewer wrong row)."""
    ep = np.asarray(epochs, dtype=np.int64)
    loss = np.asarray(val_loss, dtype=np.float64)
    err = np.asarray(val_error, dtype=np.float64)
    if not (len(ep) == len(loss) == len(err)) or len(ep) == 0 or np.any(np.diff(ep) <= 0):
        raise ValueError("curves must be non-empty, aligned and by increasing epoch")
    key = np.asarray(val_wrong, dtype=np.float64) if val_wrong is not None else err
    i_loss = int(np.flatnonzero(ep == best_epoch)[0]) if best_epoch is not None and best_epoch in ep else \
        int(np.argmin(loss))
    i_err = int(np.argmin(key))
    after = key[i_loss + 1:]
    drops = bool(len(after) and after.min() < key[i_loss] - (0.5 if val_wrong is not None else 1e-12))
    return dict(epoch_loss_min=int(ep[i_loss]), epoch_err_min=int(ep[i_err]), err_at_loss_min=float(err[i_loss]),
                err_min=float(err[i_err]), err_min_after_loss_min=float(err[i_loss + 1:].min()) if len(after) else None,
                loss_min=float(loss[i_loss]), epochs_run=int(ep[-1]), drops_after=drops,
                gap_epochs=int(ep[i_err] - ep[i_loss]))


# ----------------------------------------------------------------------------- S0-12: duplicates and noise floor


def _row_keys(*mats: np.ndarray) -> list[np.ndarray]:
    """Integer group ids of exactly equal rows across ``mats`` (same ids in every matrix; NaN equals NaN)."""
    allx = np.concatenate([np.ascontiguousarray(np.nan_to_num(m.astype(np.float64), nan=np.inf)) for m in mats])
    allx = np.where(allx == 0.0, 0.0, allx)  # -0.0 == 0.0
    view = np.ascontiguousarray(allx).view(np.dtype((np.void, allx.dtype.itemsize * allx.shape[1])))
    _, inv = np.unique(view.reshape(-1), return_inverse=True)
    out, start = [], 0
    for m in mats:
        out.append(inv[start:start + len(m)].reshape(-1))
        start += len(m)
    return out


def duplicate_stats(X_train, y_train, X_test, y_test, task: str, min_groups: int = 20) -> dict:
    """Exact-duplicate structure of one split (on the preprocessed feature rows) and the noise floor it implies.

    Training side: ``dup_groups`` (groups of >= 2 identical training rows), ``dup_rows_share`` (training rows in such
    groups). Floor, from those groups only (defined when there are at least ``min_groups``): classification
    ``floor_err`` = leave-one-out error of predicting each row by the majority label of the other rows of its group
    (ties count half); regression ``floor_rmse`` = sqrt of the pooled within-group variance
    sum (y - mean_g)^2 / sum (n_g - 1) (standardised targets: comparable to the RMSE of the models).
    Test side: ``test_dup_share`` (test rows equal to some training row), ``test_dup_label_disagree`` (classification:
    share of those whose label differs from the majority label of the training group; regression: their RMSE
    against the group mean)."""
    Xtr, Xte = np.asarray(X_train), np.asarray(X_test)
    ytr = np.asarray(y_train).reshape(len(Xtr), -1)[:, 0]
    yte = np.asarray(y_test).reshape(len(Xte), -1)[:, 0]
    gtr, gte = _row_keys(Xtr, Xte)
    ids, counts = np.unique(gtr, return_counts=True)
    dup_ids = ids[counts >= 2]
    in_dup = np.isin(gtr, dup_ids)
    out = dict(n_train=int(len(Xtr)), n_test=int(len(Xte)), dup_groups=int(len(dup_ids)),
               dup_rows_share=float(in_dup.mean()) if len(Xtr) else float("nan"))
    cls = task == "classification"
    if cls:
        ytr_i, yte_i = ytr.astype(np.int64), yte.astype(np.int64)
    floor = float("nan")
    if len(dup_ids) >= min_groups:
        if cls:
            err, n = 0.0, 0
            for g in dup_ids:
                lab = ytr_i[gtr == g]
                cnt = np.bincount(lab)
                for v in lab:
                    c = cnt.copy()
                    c[v] -= 1
                    top = np.flatnonzero(c == c.max())
                    err += 1.0 - (v in top) / len(top)
                    n += 1
            floor = err / n
        else:
            ss, df = 0.0, 0
            for g in dup_ids:
                v = ytr[gtr == g].astype(np.float64)
                ss += float(((v - v.mean()) ** 2).sum())
                df += len(v) - 1
            floor = math.sqrt(ss / df)
    out["floor_err" if cls else "floor_rmse"] = floor
    hit = np.isin(gte, gtr)
    out["test_dup_share"] = float(hit.mean()) if len(Xte) else float("nan")
    disagree = float("nan")
    if hit.any():
        if cls:
            bad = []
            for i in np.flatnonzero(hit):
                cnt = np.bincount(ytr_i[gtr == gte[i]])
                bad.append(cnt.argmax() != yte_i[i])
            disagree = float(np.mean(bad))
        else:
            d = [yte[i] - ytr[gtr == gte[i]].astype(np.float64).mean() for i in np.flatnonzero(hit)]
            disagree = float(np.sqrt(np.mean(np.square(d))))
    out["test_dup_label_disagree"] = disagree
    return out


def skewness(y) -> float:
    """Sample skewness (Fisher, biased: the third standardised moment) of the training targets."""
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    s = y.std()
    return float(np.mean(((y - y.mean()) / s) ** 3)) if s > 0 else float("nan")


def spearman(x, y) -> tuple[float, float, int]:
    """(rho, two-sided p, n) over the finite pairs; nan when fewer than 4."""
    from scipy.stats import spearmanr
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return float("nan"), float("nan"), int(ok.sum())
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue), int(ok.sum())


# ----------------------------------------------------------------------------- adapter contexts


def truncate_part(part: Mapping, k: int, targets: np.ndarray) -> dict:
    """The part of a K' context restricted to its k heaviest cases (k <= K'): ``build_context``'s fields recomputed
    from the kept ones (indices / w_raw are already sorted by weight, descending)."""
    k = int(k)
    if k < 1 or k > part["indices"].shape[1]:
        raise ValueError(f"k={k} outside 1..{part['indices'].shape[1]}")
    out = dict(part)
    out["indices"] = np.ascontiguousarray(part["indices"][:, :k])
    out["w_raw"] = np.ascontiguousarray(part["w_raw"][:, :k])
    top = out["w_raw"].sum(1)
    if not np.all(top > 0):
        raise ValueError("a query has no positive retrieval weight in its top k")
    out["weights"] = out["w_raw"] / top[:, None]
    out["mass"] = top / part["total"]
    out["p0"] = (out["weights"][..., None] * np.asarray(targets, dtype=np.float64)[out["indices"]]).sum(1)
    return out


def truncate_context(context: Mapping, K: int) -> dict:
    """A context with K cases per query from one built with more (``build_context(model, data, K)`` up to ties in
    the weights, tested)."""
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    out = {k: v for k, v in context.items() if k not in ("train", "val", "test")}
    out["K"] = int(K)
    for split in ("train", "val", "test"):
        if split in context:
            out[split] = truncate_part(context[split], K, targets)
    return out


def case_values(forest, context: Mapping, part: Mapping, indices: np.ndarray | None = None,
                batch_size: int = 256) -> np.ndarray:
    """The pair forest's per-case values [n, K] (regression: the antisymmetric difference delta(q, c); classification:
    the symmetric same-class probability) for the query rows of ``part`` and the cases ``indices`` (default: the
    part's own), as ``allcase_pair_adapter.predict_modes`` computes them."""
    from model.t1.pairwise_adaptation import forest_pair_predict
    z = np.asarray(context["case_z"], dtype=np.float32)
    idx = np.asarray(part["indices"] if indices is None else indices)
    q_all = np.asarray(part["query_z"], dtype=np.float32)
    out = []
    for start in range(0, len(q_all), batch_size):
        i = idx[start:start + batch_size]
        q = q_all[start:start + batch_size]
        a = np.broadcast_to(q[:, None, :], (*i.shape, q.shape[-1])).reshape(-1, q.shape[-1]).copy()
        b = z[i].reshape(a.shape)
        out.append(forest_pair_predict(forest, a, b, context["task_type"]).reshape(i.shape))
    return np.concatenate(out) if out else np.zeros(idx.shape)


def combine(context: Mapping, part: Mapping, values: np.ndarray, mode: str) -> np.ndarray:
    """The res / ren rules of ``allcase_pair_adapter.predict_modes`` applied to per-case ``values`` (equal to it for
    the forest's own values, tested)."""
    from model.t1.allcase_pair_adapter import per_case_distribution
    from model.t1.pairwise_adaptation import classification_from_affinity
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    i, w = part["indices"], np.asarray(part["weights"], dtype=np.float64)
    w_raw = np.asarray(part["w_raw"], dtype=np.float64)
    p0_all = np.asarray(part["p0_all"], dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    if context["task_type"] == "classification":
        if mode == "ren":
            return classification_from_affinity(values, targets[i], w, context["prior"])
        dist = per_case_distribution(values, targets[i], context["prior"])
        share = w_raw / np.asarray(part["total"], dtype=np.float64)[:, None]
        res = np.maximum(p0_all + (share[..., None] * (dist - targets[i])).sum(1), 0.)
        return res / res.sum(1, keepdims=True).clip(1e-12)
    if mode == "ren":
        return np.asarray(part["p0"], dtype=np.float64) + (w * values).sum(1, keepdims=True)
    return p0_all + (w_raw * values).sum(1, keepdims=True)


# ----------------------------------------------------------------------------- S0-3: local linear correction

LL_KS = (32, 64, 128)
LL_RIDGES = (1e-3, 1e-2, 1e-1, 1.0)


def local_linear(context: Mapping, part: Mapping, k: int, ridge: float, batch_size: int = 256) -> tuple:
    """(p0_k, correction) [n, 1] each, regression. On the query's k heaviest cases with renormalised attention
    w~ (sum 1): xbar = sum w~ x_i, p0_k = sum w~ y_i, gamma = the weighted ridge slope of y on x over those cases
    (centred, intercept unpenalised, penalty ``ridge`` on gamma; dual K x K solve), correction = gamma^T (q - xbar).
    Then sum_i w~_i (y_i + gamma^T (q - x_i)) = p0_k + correction. gamma uses the cases' representations and labels
    only, never the query's label. x, q = the standardised core representation of build_context (case_z, query_z)."""
    if context["task_type"] != "regression":
        raise ValueError("the local linear probe is for regression")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive")
    p = truncate_part(part, k, context["case_targets"])
    z = np.asarray(context["case_z"], dtype=np.float64)
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    corr = []
    for start in range(0, len(p["query_z"]), batch_size):
        sl = slice(start, start + batch_size)
        q = np.asarray(p["query_z"][sl], dtype=np.float64)
        i, w = p["indices"][sl], p["weights"][sl]
        x, y = z[i], targets[i]
        xbar, ybar = (w[..., None] * x).sum(1), (w[..., None] * y).sum(1)
        rw = np.sqrt(w)[..., None]
        u, v = rw * (x - xbar[:, None, :]), rw * (y - ybar[:, None, :])
        gram = u @ np.swapaxes(u, 1, 2) + ridge * np.eye(u.shape[1])[None]
        alpha = np.linalg.solve(gram, v)                       # [B, k, 1]
        gamma = np.swapaxes(u, 1, 2) @ alpha                   # [B, D, 1] = (U^T U + ridge I)^-1 U^T v
        corr.append(((q - xbar)[:, None, :] @ gamma)[:, 0])
    return np.asarray(p["p0"], dtype=np.float64), np.concatenate(corr)


# ----------------------------------------------------------------------------- S0-4: case replacement, diff forest

PERM_REPEATS = 5


def random_cases(n_queries: int, K: int, n_cases: int, seed: int, repeat: int) -> np.ndarray:
    """[n_queries, K] training case indices drawn uniformly with replacement (validation queries are not cases, so
    nothing is excluded)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), PERM_SALT, int(repeat)]))
    return rng.integers(0, int(n_cases), size=(int(n_queries), int(K)))


def derangement(n: int, rng) -> np.ndarray:
    """A uniformly shuffled permutation with no fixed point (fixed points rotated among themselves; one left over
    swaps with a random other row). ValueError for n < 2."""
    if n < 2:
        raise ValueError("a derangement needs at least two rows")
    p = rng.permutation(n)
    fixed = np.flatnonzero(p == np.arange(n))
    if len(fixed) >= 2:
        p[fixed] = p[np.roll(fixed, 1)]
    elif len(fixed) == 1:
        i = int(fixed[0])
        j = int(rng.integers(0, n - 1))
        j += j >= i
        p[i], p[j] = p[j], p[i]
    assert not np.any(p == np.arange(n))
    return p


def deranged_cases(indices: np.ndarray, seed: int, repeat: int) -> np.ndarray:
    """Each query gets the top-K cases of another query, rank for rank (a derangement of the query rows)."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), PERM_SALT + 1, int(repeat)]))
    return np.asarray(indices)[derangement(len(indices), rng)]


def replace_cases(context: Mapping, part: Mapping, new_indices: np.ndarray) -> dict:
    """The part with its top-K cases replaced by ``new_indices`` (same shape), the weights unchanged: ``p0`` (top-K
    retrieval) and ``p0_all`` (all-case retrieval: the K replaced cases' labels swapped, the rest kept) recomputed."""
    targets = np.asarray(context["case_targets"], dtype=np.float64)
    new = np.asarray(new_indices)
    if new.shape != np.asarray(part["indices"]).shape:
        raise ValueError("replacement indices must have the part's shape")
    share = np.asarray(part["w_raw"], dtype=np.float64) / np.asarray(part["total"], dtype=np.float64)[:, None]
    out = dict(part)
    out["indices"] = new
    out["p0"] = (np.asarray(part["weights"], dtype=np.float64)[..., None] * targets[new]).sum(1)
    out["p0_all"] = np.asarray(part["p0_all"], dtype=np.float64) + \
        (share[..., None] * (targets[new] - targets[np.asarray(part["indices"])])).sum(1)
    return out


def diff_features(a: np.ndarray, b: np.ndarray, yb: np.ndarray) -> np.ndarray:
    """``pairrf_diff`` inputs: [a - b, y_c] (no query position): the case-to-query difference and the case label
    (regression: the value; classification: its one-hot row)."""
    return np.concatenate((np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32),
                           np.asarray(yb, dtype=np.float32).reshape(len(a), -1)), axis=-1)


def fit_diff_forest(context: Mapping, pairs: Mapping, settings: Mapping, seed: int):
    """A random forest with the local pair forest's settings (trees, depth, features, leaf, bootstrap) on
    ``diff_features`` of the retrieved training pairs (targets: regression y_q - y_c, classification same class;
    pair weights as given). Not symmetrised: the reverse pair would need the query's label."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    targets = np.asarray(context["case_targets"], dtype=np.float32)
    x = diff_features(pairs["a"], pairs["b"], targets[np.asarray(pairs["case_index"])])
    y = np.asarray(pairs["target"]).reshape(-1)
    cls = context["task_type"] == "classification"
    ctor = RandomForestClassifier if cls else RandomForestRegressor
    model = ctor(n_estimators=int(settings["n_estimators"]), max_depth=settings["max_depth"],
                 max_features=settings["max_features"], min_samples_leaf=settings["min_samples_leaf"],
                 bootstrap=bool(settings.get("bootstrap", True)), random_state=int(seed), n_jobs=1)
    model.fit(x, y.astype(int) if cls else y, sample_weight=np.asarray(pairs["weight"], dtype=np.float64))
    return model


def diff_values(forest, context: Mapping, part: Mapping, indices: np.ndarray | None = None,
                batch_size: int = 256) -> np.ndarray:
    """Per-case values [n, K] of a ``fit_diff_forest`` model (regression delta, classification same-class
    probability; 0 when the forest saw one class only)."""
    z = np.asarray(context["case_z"], dtype=np.float32)
    targets = np.asarray(context["case_targets"], dtype=np.float32)
    idx = np.asarray(part["indices"] if indices is None else indices)
    q_all = np.asarray(part["query_z"], dtype=np.float32)
    cls = context["task_type"] == "classification"
    out = []
    for start in range(0, len(q_all), batch_size):
        i = idx[start:start + batch_size]
        q = q_all[start:start + batch_size]
        a = np.broadcast_to(q[:, None, :], (*i.shape, q.shape[-1])).reshape(-1, q.shape[-1])
        x = diff_features(a, z[i].reshape(a.shape), targets[i].reshape(len(a), -1))
        if cls:
            classes = np.asarray(forest.classes_)
            v = forest.predict_proba(x)[:, int(np.flatnonzero(classes == 1)[0])] if 1 in classes else np.zeros(len(x))
        else:
            v = forest.predict(x)
        out.append(np.asarray(v, dtype=np.float64).reshape(i.shape))
    return np.concatenate(out) if out else np.zeros(idx.shape)


# ----------------------------------------------------------------------------- S0-10: cross-fitting

N_FOLDS = 5


def folds(y, task: str, seed: int, k: int = N_FOLDS) -> np.ndarray:
    """Fold id (0..k-1) of every training row: ``StratifiedKFold`` for classification when every class has at least
    k rows, else ``KFold``; shuffled, ``random_state = seed + FOLD_SALT``."""
    from sklearn.model_selection import KFold, StratifiedKFold
    y = np.asarray(y.cpu() if isinstance(y, torch.Tensor) else y)
    n = len(y)
    labels = y.reshape(n, -1)[:, 0].astype(np.int64) if task == "classification" else None
    strat = labels is not None and int(np.bincount(labels)[np.unique(labels)].min()) >= k
    split = (StratifiedKFold if strat else KFold)(n_splits=k, shuffle=True, random_state=int(seed) + FOLD_SALT)
    fold = np.full(n, -1, dtype=np.int64)
    for j, (_, te) in enumerate(split.split(np.zeros(n), labels if strat else None)):
        fold[te] = j
    return fold


def oof_part(full_train_part: Mapping, fold: np.ndarray, per_fold: Mapping[int, Mapping]) -> dict:
    """The ``train`` part of a context whose neighbour sets come from out-of-fold retrieval.

    ``full_train_part``: the full core's train part (``query_z`` = the full core's case representation, ``target``).
    ``per_fold[j]``: ``rows`` (the training rows of fold j, the queries), ``subset`` (the training rows the fold-j
    core holds as cases, in its case order), ``indices`` / ``w_raw`` / ``total`` (the fold-j core's top-K retrieval of
    those queries, indices into ``subset``). The neighbour indices are mapped back to training rows; features stay
    the full core's (so pairs live in the representation the forest is applied in)."""
    n = len(fold)
    K = None
    idx = w_raw = total = None
    for j, f in per_fold.items():
        rows = np.asarray(f["rows"])
        if not np.array_equal(np.sort(rows), np.flatnonzero(fold == j)):
            raise ValueError(f"fold {j}: the query rows are not the fold's rows")
        subset = np.asarray(f["subset"])
        if np.isin(rows, subset).any():
            raise ValueError(f"fold {j}: a query row is among the fold core's cases")
        fi = np.asarray(f["indices"])
        if idx is None:
            K = fi.shape[1]
            idx, w_raw, total = np.zeros((n, K), np.int64), np.zeros((n, K)), np.zeros(n)
        idx[rows] = subset[fi]
        w_raw[rows] = np.asarray(f["w_raw"], dtype=np.float64)
        total[rows] = np.asarray(f["total"], dtype=np.float64)
    if idx is None or set(per_fold) != set(range(int(fold.max()) + 1)):
        raise ValueError("every fold needs its retrieval")
    top = w_raw.sum(1)
    if not np.all(top > 0):
        raise ValueError("a query has no positive out-of-fold weight in its top K")
    out = dict(full_train_part)
    out.update(indices=idx, w_raw=w_raw, total=total, weights=w_raw / top[:, None], mass=top / total)
    return out


def part_pairs(context: Mapping, part: Mapping, rows: np.ndarray | None = None) -> dict:
    """Retrieved training pairs (``alternative_adaptation.retrieved_pairs``' definition) from any part: queries =
    the part's rows ``rows`` (all when None) with their own representations and labels, cases = their top-K; weights
    per query sum to one, scaled to mean one. Used for out-of-fold train parts and for validation queries."""
    targets = np.asarray(context["case_targets"])
    rows = np.arange(len(part["indices"])) if rows is None else np.asarray(rows)
    ind = np.asarray(part["indices"])[rows]
    w = np.asarray(part["weights"], dtype=np.float64)[rows]
    n, k = ind.shape
    qi_local, ci = np.repeat(np.arange(n), k), ind.reshape(-1)
    weight = w.reshape(-1)
    keep = weight > 0
    qi_local, ci, weight = qi_local[keep], ci[keep], weight[keep]
    if not np.allclose(np.bincount(qi_local, weights=weight, minlength=n), 1., atol=1e-6):
        raise ValueError("pairs must give every query equal mass")
    qrows = rows[qi_local]
    qt = np.asarray(part["target"])
    if context["task_type"] == "classification":
        target = (qt.reshape(len(qt), -1)[:, 0].astype(np.int64)[qrows] == targets[ci].argmax(1)).astype(np.float32)
        target = target[:, None]
    else:
        target = (qt.reshape(len(qt), -1)[qrows].astype(np.float64) - targets[ci].astype(np.float64)).astype(np.float32)
    return dict(a=np.asarray(part["query_z"], dtype=np.float32)[qrows],
                b=np.asarray(context["case_z"], dtype=np.float32)[ci], target=target,
                weight=(weight / weight.mean()).astype(np.float32), query_index=qrows, case_index=ci)


# ----------------------------------------------------------------------------- S0-2: ModernNCA retrieval


class MncaRetriever:
    """``allcase_pair_adapter.build_context``'s model interface for a trained ModernNCA (``ModernNCABaseline`` or
    ``native_baselines.NativeModernNCA``, eval mode): weights = softmax(-||e(q) - e(c)||_2 / T) over every training
    case (the model's own prediction rule, so weights @ labels is its prediction), ``query_features`` = e(q),
    ``case_features`` = e(c) (the encoder output), training queries leave themselves out by id. ``cases`` are the
    make_splits training rows (the quantile transform of modernnca_q is applied inside)."""

    def __init__(self, model, X_train: torch.Tensor, y_train: torch.Tensor, task: str, classes: int | None):
        self.model = model
        self.net = model.net if hasattr(model, "pre") else model
        self.pre = model.pre if hasattr(model, "pre") else None
        self.net.eval()
        self.cases = X_train
        n = len(y_train)
        self.case_ids = torch.arange(n)
        if task == "classification":
            self.labels = torch.nn.functional.one_hot(y_train.long(), int(classes)).float()
        else:
            self.labels = y_train.float().view(-1, 1)
        with torch.no_grad():
            cand = self.net.candidate_x
            mine = self._transform(X_train)
            if cand.shape != mine.shape or not torch.allclose(cand.float(), mine.float(), atol=1e-5):
                raise AssertionError("the model's candidate rows are not the (transformed) training rows")
            self._case_enc = self.net.net.encode(cand)

    def _transform(self, x):
        return self.pre.transform(x) if self.pre is not None else x

    def eval(self):
        self.net.eval()
        return self

    def requires_grad_(self, flag: bool = True):
        self.net.requires_grad_(flag)
        return self

    @torch.no_grad()
    def retrieve(self, x, exclude_identical: bool = False, query_case_ids=None):
        if exclude_identical:
            raise ValueError("ModernNCA retrieval excludes by case id only")
        e = self.net.net.encode(self._transform(x))
        d = torch.cdist(e, self._case_enc, p=2) / self.net.net.T
        logits = -d
        if query_case_ids is not None:
            ids = torch.as_tensor(query_case_ids).view(-1)
            logits[torch.arange(len(ids)), ids] = -torch.inf
        w = torch.softmax(logits, dim=-1)
        return dict(weights=w, distances=d, query_features=e, case_features=self._case_enc,
                    case_indices=torch.arange(len(self.case_ids)))


# ----------------------------------------------------------------------------- verdicts (plan section 4.1)


def verdict_low_high(gmr: float, low: float, high: float, low_text: str, high_text: str,
                     between: str = "inconclusive (between the declared thresholds)") -> str:
    if not math.isfinite(gmr):
        return "not computable"
    if gmr <= low:
        return low_text
    if gmr > high:
        return high_text
    return between


def mean(values: Iterable[float]) -> float:
    v = [x for x in values if x is not None and math.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")
