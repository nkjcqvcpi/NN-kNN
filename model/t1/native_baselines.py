"""Baselines with their native input handling (configs/t1/native_baselines_20261208/DECLARATION.md).

Exploratory, our choice, not a PI decision. The recorded CatBoost, TabM and ModernNCA families of
tools/t1_grid_search.py all receive model/t1/data.py's standardised + one-hot matrix. The families here keep the
split, seeds, grids and budget of the recorded ones and change only the input handling:

* ``catboost_native``: the raw columns of the loaded frame. Numeric columns (pandas number dtype, data.py's rule)
  unscaled, missing values left as NaN for CatBoost (``nan_mode`` Min, its default); every other column passed as a
  CatBoost categorical feature (``cat_features``) as strings, a missing value as its own category ``"__nan__"``. Tasks
  loaded as arrays have numeric columns only: the family then differs from the recorded one by the (affine)
  standardisation alone.
* ``tabm_native``: the TabM recipe as far as the installed ``tabm`` 0.0.3 supports it: numeric columns mean-imputed
  (training rows), columns constant on the training rows dropped, ``QuantileTransformer(output_distribution="normal",
  n_quantiles=max(min(n // 30, 1000), 10), subsample=1e9)`` fitted on the training rows plus Gaussian noise of std
  ``1e-3 / max(std, 1e-3)`` (rtdl ``lib/data.py``), then ``rtdl_num_embeddings.PiecewiseLinearEmbeddings`` (quantile
  bins of ``compute_bins``, ``n_bins = min(48, n_train - 1)``, ``d_embedding`` 16, ``activation`` False, version B);
  categorical columns as integer codes with ``cat_cardinalities`` (TabM one-hot encodes them itself): the training
  categories in sorted order, a missing value as its own category, one spare code for a category unseen in training.
  Regression targets are standardised (data.py already does it). Optimiser, batches, loss and early stopping are the
  recorded ``tabm`` loop of tools/t1_grid_search.fit_candidate, unchanged.
* ``modernnca_q``: the recorded ModernNCA behind the same quantile transform on its leading numeric columns (the
  one-hot block unchanged); the transform of a standardised column equals the one of its raw column (monotone), the
  noise is ``1e-3 / max(std, 1e-3)`` of the standardised column (std 1: 1e-3).

Every transform is fitted on the training rows only; validation rows are only scored. The raw rows come from
``model.t1.data._load_raw`` with the split indices make_splits recorded, and are checked against make_splits' own
tensors (``raw_view``: data.py's transformer refitted on the raw training rows must reproduce the training,
validation and test tensors), so a mismatch of rows or order fails loudly.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

RECIPE = "native_baselines_v1"
FAMILIES = ("catboost_native", "tabm_native", "modernnca_q")
SOURCE_FAMILY = {"catboost_native": "catboost", "tabm_native": "tabm", "modernnca_q": "modernnca"}
MISSING = "__nan__"
STREAM_NOISE = 0x5154  # numpy SeedSequence([seed, STREAM_NOISE]): the quantile-fit noise (as model/t1/prep_variants.py)
QT_NOISE = 1e-3
PLE_BINS = 48
PLE_D_EMBEDDING = 16
PARITY_ATOL = 1e-4


# ----------------------------------------------------------------------------- raw rows


@dataclass
class RawView:
    """The raw rows of one split, aligned with make_splits' tensors (same indices, same order)."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    numeric: list
    categorical: list
    from_frame: bool
    summary: dict = field(default_factory=dict)

    def part(self, name: str) -> pd.DataFrame:
        return {"train": self.train, "validation": self.val, "test": self.test}[name]


def _reference_transform(X, numeric, categorical, tr_idx):
    """data.py's preprocessing exactly (the same scikit-learn objects and order), fitted on the training rows."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    if isinstance(X, pd.DataFrame):
        t = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()), numeric),
            ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False)), categorical)], sparse_threshold=0.)
        t.fit(X.iloc[tr_idx])
        return lambda a: np.asarray(t.transform(X.iloc[a]), dtype=np.float32)
    t = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler()).fit(X[tr_idx])
    return lambda a: np.asarray(t.transform(X[a]), dtype=np.float32)


def raw_view(full, seed: int) -> RawView:
    """Raw rows of ``full`` (a make_splits bundle of seed ``seed``), checked against its tensors."""
    from model.t1 import data as data_module
    if full.name.startswith("synthetic"):
        raise ValueError(f"{full.name}: native baselines need a real dataset")
    idx = full.meta.get("split_indices")
    if not idx:
        raise ValueError(f"{full.name} s{seed}: the split bundle records no split_indices")
    if idx.get("maintenance"):
        raise ValueError("native baselines support maint_frac 0 only")
    X, _, _ = data_module._load_raw(full.name, full.task_type, seed)
    tr, va, te = (np.asarray(idx[k], dtype=np.int64) for k in ("train", "validation", "test"))
    if isinstance(X, pd.DataFrame):
        numeric = X.select_dtypes(include="number").columns.tolist()
        categorical = [c for c in X.columns if c not in numeric]
        frame, from_frame = X, True
    else:
        X = np.asarray(X)
        numeric, categorical = [f"x{i}" for i in range(X.shape[1])], []
        frame, from_frame = pd.DataFrame(X, columns=numeric), False
    ref = _reference_transform(X, numeric, categorical, tr)
    for name, rows, tensor in (("train", tr, full.X_train), ("validation", va, full.X_val), ("test", te, full.X_test)):
        mine, theirs = ref(rows), tensor.numpy()
        if mine.shape != theirs.shape or not np.allclose(mine, theirs, atol=PARITY_ATOL, rtol=0):
            raise ValueError(f"{full.name} s{seed}: raw {name} rows do not reproduce make_splits' tensors "
                             f"(shapes {mine.shape} / {theirs.shape})")
    take = lambda a: frame.iloc[a].reset_index(drop=True)  # noqa: E731
    view = RawView(take(tr), take(va), take(te), numeric, categorical, from_frame)
    num_train = view.train[numeric].to_numpy(dtype=np.float64, na_value=np.nan) if numeric else np.zeros((len(tr), 0))
    view.summary = dict(from_frame=from_frame, d_num=len(numeric), n_categorical=len(categorical),
                        categorical_train_levels=[int(view.train[c].nunique(dropna=False)) for c in categorical],
                        numeric_missing_train=int(np.isnan(num_train).sum()),
                        categorical_missing_train=int(sum(int(view.train[c].isna().sum()) for c in categorical)),
                        parity_atol=PARITY_ATOL)
    return view


def numeric_matrix(frame: pd.DataFrame, numeric: list) -> np.ndarray:
    if not numeric:
        return np.zeros((len(frame), 0), dtype=np.float64)
    return frame[numeric].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def category_strings(frame: pd.DataFrame, categorical: list) -> pd.DataFrame:
    """Categorical columns as strings, a missing value as the category ``MISSING``."""
    out = pd.DataFrame(index=range(len(frame)))
    for c in categorical:
        col = frame[c].reset_index(drop=True)
        out[c] = [MISSING if pd.isna(v) else str(v) for v in col.astype(object)]
    return out


def expand_proba(p: np.ndarray, classes, num_classes: int) -> np.ndarray:
    out = np.zeros((len(p), num_classes), dtype=np.float64)
    out[:, np.asarray(classes, dtype=np.int64)] = p
    return out


def quantile_fit(X: np.ndarray, seed: int):
    """rtdl's quantile transform to a normal distribution, fitted on ``X`` (training rows) plus noise of std
    ``1e-3 / max(std, 1e-3)`` per column; the rows themselves are transformed without noise."""
    from sklearn.preprocessing import QuantileTransformer
    n = len(X)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=max(min(n // 30, 1000), 10),
                             subsample=1_000_000_000, random_state=seed)
    rng = np.random.default_rng(np.random.SeedSequence([seed, STREAM_NOISE]))
    std = X.std(0, keepdims=True)
    qt.fit(X + QT_NOISE / np.maximum(std, QT_NOISE) * rng.standard_normal(X.shape))
    return qt


# ----------------------------------------------------------------------------- catboost_native


class NativeCatBoost:
    """CatBoost on raw columns with cat_features; predict takes a raw frame (``RawView`` part)."""

    family = "catboost_native"

    def __init__(self, model, numeric, categorical, task, num_classes):
        self.model, self.numeric, self.categorical = model, list(numeric), list(categorical)
        self.task, self.num_classes = task, num_classes

    @staticmethod
    def frame(raw: pd.DataFrame, numeric, categorical) -> pd.DataFrame:
        out = pd.DataFrame(numeric_matrix(raw, numeric), columns=[f"n{i}" for i in range(len(numeric))])
        cats = category_strings(raw, categorical)
        for i, c in enumerate(categorical):
            out[f"c{i}"] = cats[c].to_numpy(dtype=object)
        return out

    def cat_indices(self) -> list[int]:
        return list(range(len(self.numeric), len(self.numeric) + len(self.categorical)))

    def predict(self, X=None, frame=None) -> np.ndarray:
        from catboost import Pool
        pool = Pool(self.frame(frame, self.numeric, self.categorical), cat_features=self.cat_indices())
        if self.task == "classification":
            return expand_proba(self.model.predict_proba(pool), self.model.classes_, self.num_classes)
        return np.asarray(self.model.predict(pool), dtype=np.float64).reshape(-1)


def fit_catboost(params, data, seed, patience):
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool
    raw: RawView = data["raw"]
    wrapper = NativeCatBoost(None, raw.numeric, raw.categorical, data["task"], data["classes"])
    cats = wrapper.cat_indices()
    train = Pool(wrapper.frame(raw.train, raw.numeric, raw.categorical), data["y_train"].numpy(), cat_features=cats)
    val = Pool(wrapper.frame(raw.val, raw.numeric, raw.categorical), data["y_val"].numpy(), cat_features=cats)
    ctor = CatBoostClassifier if data["task"] == "classification" else CatBoostRegressor
    model = ctor(**params, random_seed=seed, thread_count=1, verbose=False, allow_writing_files=False)
    model.fit(train, eval_set=val, early_stopping_rounds=patience)
    wrapper.model = model
    return wrapper, dict(best_epoch=model.get_best_iteration(), cat_features=cats,
                         catboost_cat_feature_indices=[int(i) for i in model.get_cat_feature_indices()])


# ----------------------------------------------------------------------------- tabm_native


class TabMPreprocessor:
    """Train-fitted TabM inputs: quantile-normal numerics (constant training columns dropped) and categorical codes."""

    def __init__(self, numeric, categorical, seed):
        self.numeric, self.categorical, self.seed = list(numeric), list(categorical), seed

    def fit(self, raw: pd.DataFrame) -> "TabMPreprocessor":
        X = numeric_matrix(raw, self.numeric)
        all_missing = np.isnan(X).all(0)
        with np.errstate(all="ignore"):
            self.mean = np.where(all_missing, 0.0, np.nanmean(np.where(all_missing[None, :], 0.0, X), 0))
        X = np.where(np.isnan(X), self.mean[None, :], X)
        self.keep = np.array([len(np.unique(X[:, j])) > 1 for j in range(X.shape[1])], dtype=bool)
        X = X[:, self.keep]
        self.qt = quantile_fit(X, self.seed) if X.shape[1] else None
        cats = category_strings(raw, self.categorical)
        self.levels = [sorted(set(cats[c])) for c in self.categorical]
        self.cardinalities = [len(lv) + 1 for lv in self.levels]  # one spare code: a category unseen in training
        if not X.shape[1] and not self.categorical:
            raise ValueError("tabm_native: no non-constant numeric column and no categorical column")
        return self

    @property
    def d_num(self) -> int:
        return int(self.keep.sum())

    def transform(self, raw: pd.DataFrame):
        X = numeric_matrix(raw, self.numeric)
        X = np.where(np.isnan(X), self.mean[None, :], X)[:, self.keep]
        x_num = torch.tensor(self.qt.transform(X), dtype=torch.float32) if self.d_num else None
        x_cat = None
        if self.categorical:
            cats = category_strings(raw, self.categorical)
            codes = []
            for c, lv in zip(self.categorical, self.levels):
                index = {v: i for i, v in enumerate(lv)}
                codes.append([index.get(v, len(lv)) for v in cats[c]])
            x_cat = torch.tensor(np.asarray(codes, dtype=np.int64).T.reshape(len(raw), -1), dtype=torch.long)
        return x_num, x_cat

    def summary(self) -> dict:
        return dict(d_num_in=len(self.numeric), d_num=self.d_num, dropped_constant=int((~self.keep).sum()),
                    cat_cardinalities=list(self.cardinalities))


class NativeTabM(torch.nn.Module):
    family = "tabm_native"

    def __init__(self, pre: TabMPreprocessor, net, task):
        super().__init__()
        self.pre, self.net, self.task = pre, net, task

    def forward(self, x_num, x_cat):
        return self.net(x_num, x_cat)

    def predict(self, X=None, frame=None) -> np.ndarray:
        return tabm_output(self, *self.pre.transform(frame), self.task)


def tabm_output(model, x_num, x_cat, task) -> np.ndarray:
    """The recorded ``tabm`` prediction (tools/t1_grid_search.prediction): softmax mean over the k heads, or the mean
    (regression as a vector)."""
    model.eval()
    n = len(x_num) if x_num is not None else len(x_cat)
    parts = []
    with torch.no_grad():
        for s in torch.arange(n).split(128):
            out = model(None if x_num is None else x_num[s], None if x_cat is None else x_cat[s])
            parts.append((out.softmax(-1).mean(1) if task == "classification" else out.mean(1)[:, 0]).cpu())
    return torch.cat(parts).numpy()


def fit_tabm(params, data, seed, epochs, patience, numeric_metrics):
    """The recorded tabm loop (tools/t1_grid_search.fit_candidate) on the native inputs."""
    from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
    from tabm import TabM
    raw: RawView = data["raw"]
    task = data["task"]
    pre = TabMPreprocessor(raw.numeric, raw.categorical, seed).fit(raw.train)
    xn, xc = pre.transform(raw.train)
    vn, vc = pre.transform(raw.val)
    n_bins = min(PLE_BINS, len(data["y_train"]) - 1)
    emb = None
    if pre.d_num:
        emb = PiecewiseLinearEmbeddings(compute_bins(xn, n_bins=n_bins), d_embedding=PLE_D_EMBEDDING,
                                        activation=False, version="B")
    output = data["classes"] if task == "classification" else 1
    net = TabM.make(n_num_features=pre.d_num, cat_cardinalities=pre.cardinalities or None, d_out=output,
                    num_embeddings=emb, **{k: v for k, v in params.items() if k not in {"lr", "weight_decay"}})
    model = NativeTabM(pre, net, task)
    opt = torch.optim.Adam(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    best, bad, history = (float("inf"), None, -1), 0, []
    gen = torch.Generator().manual_seed(seed)
    y_train = data["y_train"]
    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(y_train), generator=gen)
        for b in perm.split(64):
            out = model(None if xn is None else xn[b], None if xc is None else xc[b])
            y = y_train[b]
            target = y[:, None].expand(-1, out.shape[1])  # TabM's heads must each learn; averaging is prohibited
            loss = F.cross_entropy(out.flatten(0, 1), target.flatten()) if output > 1 else F.mse_loss(out[..., 0], target)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite neural baseline loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = numeric_metrics(tabm_output(model, vn, vc, task), data["y_val"].numpy(), task)
        history.append(dict(epoch=epoch, validation_loss=val["loss"]))
        if val["loss"] < best[0] - 1e-9:
            best, bad = (val["loss"], copy.deepcopy(model.state_dict()), epoch), 0
        else:
            bad += 1
        if bad > patience:
            break
    model.load_state_dict(best[1])
    return model, dict(best_epoch=best[2], epochs_run=epoch, history=history, n_bins=n_bins if pre.d_num else 0,
                       inputs=pre.summary())


# ----------------------------------------------------------------------------- modernnca_q


class QuantileNumeric:
    """The quantile transform on the leading ``d_num`` (standardised numeric) columns; the rest unchanged."""

    def __init__(self, d_num: int, seed: int):
        self.d_num, self.seed = int(d_num), seed

    def fit(self, X: torch.Tensor) -> "QuantileNumeric":
        self.qt = quantile_fit(X[:, :self.d_num].numpy().astype(np.float64), self.seed) if self.d_num else None
        return self

    def transform(self, X: torch.Tensor) -> torch.Tensor:
        if not self.d_num:
            return X
        q = torch.tensor(self.qt.transform(X[:, :self.d_num].numpy().astype(np.float64)), dtype=X.dtype)
        return torch.cat([q, X[:, self.d_num:]], 1)


class NativeModernNCA:
    family = "modernnca_q"

    def __init__(self, pre: QuantileNumeric, net):
        self.pre, self.net = pre, net

    def case_count(self) -> int:
        return int(self.net.candidate_x.shape[0]) if hasattr(self.net, "candidate_x") else -1

    def predict(self, X=None, frame=None) -> np.ndarray:
        from model.t1.modernnca_baseline import predict
        return predict(self.net, self.pre.transform(X))


def fit_modernnca_q(params, data, seed, epochs, patience, numeric_metrics):
    from model.t1.modernnca_baseline import fit, predict
    pre = QuantileNumeric(data["numeric_columns"], seed).fit(data["X_train"])
    inner = dict(data, X_train=pre.transform(data["X_train"]), X_val=pre.transform(data["X_val"]))
    inner.pop("raw", None)
    def validation_loss(net):  # the grid's early-stopping criterion on the transformed validation rows
        return numeric_metrics(predict(net, inner["X_val"]), data["y_val"].numpy(), data["task"])["loss"]
    net, info = fit(params, inner, seed, epochs, patience, validation_loss)
    return NativeModernNCA(pre, net), dict(info, quantile_columns=pre.d_num)


# ----------------------------------------------------------------------------- dispatch


def fit(family, params, data, seed, epochs, patience, numeric_metrics):
    """Fit one candidate on the training rows (``data`` holds training and validation rows only)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    if family == "catboost_native":
        return fit_catboost(params, data, seed, patience)
    if family == "tabm_native":
        return fit_tabm(params, data, seed, epochs, patience, numeric_metrics)
    if family == "modernnca_q":
        return fit_modernnca_q(params, data, seed, epochs, patience, numeric_metrics)
    raise ValueError(f"unknown native family {family!r}; expected one of {FAMILIES}")


def predict(model, X: torch.Tensor | None = None, frame: pd.DataFrame | None = None) -> np.ndarray:
    """Predictions of a native model: ``X`` (make_splits' tensor rows) and/or ``frame`` (the same rows, raw)."""
    return model.predict(X=X, frame=frame)


def applies(family: str, view_summary: dict) -> bool:
    """modernnca_q changes nothing without a numeric column (tabarena_363702); the others always apply."""
    return not (family == "modernnca_q" and view_summary.get("d_num", 1) == 0)


def to_bytes(model) -> torch.Tensor:
    import io
    import joblib
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return torch.from_numpy(np.frombuffer(buffer.getvalue(), dtype=np.uint8).copy())


def describe(model) -> dict[str, Any]:
    if isinstance(model, NativeCatBoost):
        return dict(numeric=len(model.numeric), categorical=len(model.categorical), cat_features=model.cat_indices())
    if isinstance(model, NativeTabM):
        return model.pre.summary()
    return dict(quantile_columns=model.pre.d_num)
