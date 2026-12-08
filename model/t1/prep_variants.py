"""CatBoost- and TabM-style input preprocessing in front of the all-case NN-kNN retrieval (``tools/t1_grid_search.py``
families ``nnknn_q``, ``nnknn_ple``, ``nnknn_plet``, ``nnknn_cb``, ``nnknn_cbq``, ``nnknn_q_tau``, ``nnknn_ple_tau``).

Exploratory, our choice, not a PI decision (configs/t1/prep_20261208/DECLARATION.md). Opt-in: only a grid config whose
``families`` name one of these families reaches this module; every other family and every Table 1 code path are
unchanged and never import it. The shared core files (model/nnknn_model.py, model/common/core.py) are used, never
edited. The retrieval core is EXACTLY the control ``nnknn_ac`` of model/t1/allcase_fix.py (``allcase_fix.fit`` with
family ``nnknn_ac``: leaky glocal weights, floored class-mass loss, leave-one-out by id, softmax over every case); the
only difference is the input matrix it is given.

Input: the grid's preprocessed tensors (model/t1/data.py: train-fitted mean imputation + standardisation of the
``d_num`` leading numeric columns, most-frequent imputation + one-hot of the categorical columns after them; regression
targets standardised). A :class:`Preprocessor` is fitted on the TRAINING rows only (features and, for target-aware
parts, training targets), and

* ``train_rows()`` gives the encoding of the training rows: they are the stored cases AND the training queries (the
  same vector for case i and training query i, so leave-one-out by id still removes exactly the query itself);
* ``transform(X)`` encodes validation / test / any later query rows with full-training statistics.

Numeric parts (columns ``[0, d_num)``):

* ``standard``: unchanged (the control's input).
* ``quantile``: scikit-learn ``QuantileTransformer(output_distribution="normal", n_quantiles=max(min(n // 30, 1000),
  10), subsample=1e9)`` fitted on the training columns plus Gaussian noise of std ``1e-3 / max(std_col, 1e-3)`` (the
  recipe of Gorishniy et al., rtdl ``lib/data.py`` with ``noise=1e-3``; TabM uses it); the noise enters the fit only,
  the training rows themselves are transformed without noise.
* ``ple``: ``quantile`` then piecewise-linear encoding with quantile bins on the transformed training column:
  ``n_bins = clip(PLE_CAP // d_num, 2, 48)`` (48 = rtdl ``compute_bins`` default; ``PLE_CAP`` = 128 dimensions for
  the whole numeric block), edges = unique quantiles at ``n_bins + 1`` equally spaced levels (rtdl's rule).
* ``ple_tree``: ``quantile`` then PLE with target-aware bins (rtdl ``compute_bins`` with ``tree_kwargs``):
  one ``DecisionTreeClassifier`` / ``DecisionTreeRegressor`` per column with ``max_leaf_nodes = n_bins``,
  ``min_samples_leaf = min(64, max(5, n // 50))``, ``min_impurity_decrease = 1e-4``, ``random_state = 0``; edges =
  column min, max and every split threshold.

PLE values: component t of a column with edges b_0 < ... < b_k is ``clip((x - b_{t-1}) / (b_t - b_{t-1}), 0, 1)``:
every value lies in [0, 1] and is non-decreasing in x (rtdl leaves the first component unbounded below and the last
unbounded above; we clamp both, so a query outside the training range saturates instead of extrapolating). A column
with one distinct training value becomes one column of zeros.

Categorical part (one-hot groups ``[start, end)`` after the numeric block, ``nnknn_variants.one_hot_groups``):

* ``onehot``: unchanged.
* ``ts`` (CatBoost-style, CatBoost 1.2.10 defaults read from ``get_all_params``: ``one_hot_max_size`` 2, simple CTRs
  ``Borders`` + ``Counter``): a group with at most 2 training categories keeps its one-hot columns; a larger group is
  replaced by target statistics ``(sum of target vectors in the category + a * prior) / (count + a)`` with ``a = 1``
  and prior = mean target vector, plus one ``Counter`` column (category frequency in the training rows, target-free).
  Target vector: classification with C > 2 classes the indicators of classes 0..C-2 (the last is redundant), C = 2 the
  class-1 indicator, regression the standardised target. Training rows (cases and training queries): OUT-OF-FOLD,
  5 folds from a seeded permutation; the sums, counts and prior of row i come from the other folds only, so row i's own
  target never enters its own encoding (sklearn ``TargetEncoder`` cross fitting). Validation/test queries: statistics
  and prior of all training rows; a category absent from the training rows (all-zero group) gets the prior and
  frequency 0.

Not reproduced (declared): CatBoost's several priors (0, 0.5, 1) and target borders, its ordered (permutation) online
statistics and feature combinations; its quantised numeric borders (254 GreedyLogSum borders on at most 3000 training
rows change a numeric value by at most one border interval, and a distance is not invariant to them the way a tree is,
so numerics stay continuous); its NaN handling (data.py has already imputed every missing value).
"""
from __future__ import annotations

import io
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from model.t1 import allcase_fix as acf

CORE_FAMILY = "nnknn_ac"  # the retrieval core of every arm: the control's code path, unchanged
SPECS = {
    "nnknn_q": dict(numeric="quantile", categorical="onehot"),
    "nnknn_ple": dict(numeric="ple", categorical="onehot"),
    "nnknn_plet": dict(numeric="ple_tree", categorical="onehot"),
    "nnknn_cb": dict(numeric="standard", categorical="ts"),
    "nnknn_cbq": dict(numeric="quantile", categorical="ts"),
    "nnknn_q_tau": dict(numeric="quantile", categorical="onehot"),
    "nnknn_ple_tau": dict(numeric="ple", categorical="onehot"),
}
FAMILIES = tuple(SPECS)
ARM = {"nnknn_q": "q", "nnknn_ple": "ple", "nnknn_plet": "plet", "nnknn_cb": "cb", "nnknn_cbq": "cbq",
       "nnknn_q_tau": "q_tau", "nnknn_ple_tau": "ple_tau"}
NUMERIC_MODES = ("standard", "quantile", "ple", "ple_tree")
CATEGORICAL_MODES = ("onehot", "ts")
QT_NOISE = 1e-3
PLE_MAX_BINS = 48
PLE_CAP = 128
TREE_MIN_LEAF_CAP = 64
TREE_MIN_IMPURITY_DECREASE = 1e-4
ONE_HOT_MAX_SIZE = 2
TS_PRIOR_WEIGHT = 1.0
TS_FOLDS = 5
MAX_INPUT_DIM = 1024  # every arm: a wider input fails loudly (memory is cases x patterns x D)
STREAM_NOISE, STREAM_FOLDS = 0x5154, 0x7473  # numpy SeedSequence streams [seed, stream]


def check_spec(spec: dict) -> dict:
    if spec.get("numeric") not in NUMERIC_MODES or spec.get("categorical") not in CATEGORICAL_MODES:
        raise ValueError(f"unknown preprocessing spec {spec!r}")
    return dict(numeric=spec["numeric"], categorical=spec["categorical"])


def ple_bins(d_num: int) -> int:
    """Bins per numeric column: ``clip(PLE_CAP // d_num, 2, 48)``."""
    return int(min(PLE_MAX_BINS, max(2, PLE_CAP // max(1, int(d_num)))))


def tree_min_leaf(n: int) -> int:
    return int(min(TREE_MIN_LEAF_CAP, max(5, int(n) // 50)))


def ple_encode(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """[n, k] PLE of one column with edges b_0 < ... < b_k: clip((x - b_{t-1}) / (b_t - b_{t-1}), 0, 1); one zero
    column when there is no bin (k = 0)."""
    x = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    edges = np.asarray(edges, dtype=np.float64)
    if len(edges) < 2:
        return np.zeros((x.shape[0], 1))
    left, width = edges[:-1][None, :], np.diff(edges)[None, :]
    return np.clip((x - left) / width, 0.0, 1.0)


def quantile_edges(column: np.ndarray, n_bins: int) -> np.ndarray:
    """rtdl ``compute_bins`` (quantile rule): unique quantiles (linear interpolation) at n_bins + 1 levels."""
    column = np.asarray(column, dtype=np.float64)
    return np.unique(np.quantile(column, np.linspace(0.0, 1.0, n_bins + 1)))


def tree_edges(column: np.ndarray, y: np.ndarray, n_bins: int, classification: bool) -> np.ndarray:
    """rtdl ``compute_bins`` (tree rule): column min, max and every split threshold of a tree on (column, y)."""
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    column = np.asarray(column, dtype=np.float64)
    edges = [float(column.min()), float(column.max())]
    if edges[0] < edges[1]:
        ctor = DecisionTreeClassifier if classification else DecisionTreeRegressor
        tree = ctor(max_leaf_nodes=max(2, int(n_bins)), min_samples_leaf=tree_min_leaf(len(column)),
                    min_impurity_decrease=TREE_MIN_IMPURITY_DECREASE, random_state=0).fit(column.reshape(-1, 1), y).tree_
        edges += [float(tree.threshold[i]) for i in range(tree.node_count)
                  if tree.children_left[i] != tree.children_right[i]]
    return np.unique(np.asarray(edges))


def target_vectors(y: np.ndarray, task: str, classes: int | None) -> np.ndarray:
    """[n, m] target vectors of the target statistics: classes 0..C-2 (C > 2), the class-1 indicator (C = 2), the
    standardised target (regression)."""
    if task == "classification":
        y = np.asarray(y, dtype=np.int64)
        C = int(classes)
        if C <= 2:
            return (y == 1).astype(np.float64)[:, None]
        return np.eye(C, dtype=np.float64)[y][:, : C - 1]
    return np.asarray(y, dtype=np.float64).reshape(-1, 1)


def category_index(block: np.ndarray) -> np.ndarray:
    """Category index of every row of one one-hot group; -1 for an all-zero row (category unseen in training)."""
    block = np.asarray(block)
    idx = block.argmax(1)
    idx[block.max(1) <= 0] = -1
    return idx


def ts_stats(cat: np.ndarray, T: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-category sums [k, m] and counts [k] of the target vectors T over the rows with category ``cat`` (>= 0)."""
    sums = np.zeros((k, T.shape[1]))
    counts = np.zeros(k)
    ok = cat >= 0
    np.add.at(sums, cat[ok], T[ok])
    np.add.at(counts, cat[ok], 1.0)
    return sums, counts


def ts_value(cat: np.ndarray, sums: np.ndarray, counts: np.ndarray, prior: np.ndarray) -> np.ndarray:
    a = TS_PRIOR_WEIGHT
    out = np.repeat(prior[None, :], len(cat), axis=0)
    ok = cat >= 0
    out[ok] = (sums[cat[ok]] + a * prior[None, :]) / (counts[cat[ok]][:, None] + a)
    return out


class Preprocessor:
    """Train-fitted input encoder of one arm (see the module docstring). Pure numpy/scikit-learn; pickled into the
    unit's model state (``state_bytes``)."""

    def __init__(self, spec: dict, d_num: int, groups: list, task: str, classes: int | None, seed: int):
        self.spec = check_spec(spec)
        self.d_num, self.groups = int(d_num), [list(map(int, g)) for g in groups]
        self.task, self.classes, self.seed = task, classes, int(seed)
        self.n_features = None
        self.qt = None
        self.edges = None
        self.n_bins = None
        self.ts = []  # per group: None (kept one-hot) or dict(k, sums, counts, prior, freq)
        self._train = None

    # -- fitting

    def fit(self, X_train, y_train) -> "Preprocessor":
        X = _np(X_train)
        y = _np(y_train)
        n, D = X.shape
        self.n_features = D
        if not 0 <= self.d_num <= D:
            raise ValueError(f"d_num {self.d_num} outside 0..{D}")
        if self.groups and (self.groups[0][0] != self.d_num or self.groups[-1][1] != D
                            or any(a[1] != b[0] for a, b in zip(self.groups, self.groups[1:]))):
            raise ValueError("the one-hot groups must tile the columns after the numeric block")
        if not self.groups and self.d_num != D:
            raise ValueError(f"{D - self.d_num} non-numeric columns but no one-hot group")
        num = X[:, : self.d_num].astype(np.float64)
        mode = self.spec["numeric"]
        if mode != "standard" and self.d_num:
            from sklearn.preprocessing import QuantileTransformer
            rng = np.random.default_rng([self.seed, STREAM_NOISE])
            std = num.std(0, keepdims=True)
            noisy = num + (QT_NOISE / np.maximum(std, QT_NOISE)) * rng.standard_normal(num.shape)
            self.qt = QuantileTransformer(output_distribution="normal", n_quantiles=max(min(n // 30, 1000), 10),
                                          subsample=10 ** 9, random_state=self.seed).fit(noisy)
            if mode in ("ple", "ple_tree"):
                qnum = self.qt.transform(num)
                self.n_bins = ple_bins(self.d_num)
                if mode == "ple":
                    self.edges = [quantile_edges(qnum[:, j], self.n_bins) for j in range(self.d_num)]
                else:
                    self.edges = [tree_edges(qnum[:, j], y, self.n_bins, self.task == "classification")
                                  for j in range(self.d_num)]
        self.ts = [None] * len(self.groups)
        train_cat_parts = None
        if self.spec["categorical"] == "ts" and self.groups:
            T = target_vectors(y, self.task, self.classes)
            folds = fold_ids(n, self.seed)
            train_cat_parts = []
            for gi, (s, e) in enumerate(self.groups):
                if e - s <= ONE_HOT_MAX_SIZE:
                    train_cat_parts.append(X[:, s:e].astype(np.float64))
                    continue
                k = e - s
                cat = category_index(X[:, s:e])
                sums, counts = ts_stats(cat, T, k)
                self.ts[gi] = dict(k=k, sums=sums, counts=counts, prior=T.mean(0), freq=counts / n)
                oof = np.zeros((n, T.shape[1]))
                for f in np.unique(folds):
                    out_f, in_f = folds != f, folds == f
                    s_f, c_f = ts_stats(cat[out_f], T[out_f], k)
                    oof[in_f] = ts_value(cat[in_f], s_f, c_f, T[out_f].mean(0))
                freq = np.where(cat >= 0, self.ts[gi]["freq"][np.maximum(cat, 0)], 0.0)[:, None]
                train_cat_parts.append(np.concatenate([oof, freq], axis=1))
        self._train = self._assemble(self._numeric(num), X, train_cat_parts)
        if self._train.shape[1] > MAX_INPUT_DIM:
            raise ValueError(f"encoded input has {self._train.shape[1]} columns (limit {MAX_INPUT_DIM})")
        return self

    # -- encoding

    def _numeric(self, num: np.ndarray) -> np.ndarray:
        mode = self.spec["numeric"]
        if mode == "standard" or not self.d_num:
            return num
        q = self.qt.transform(num)
        if mode == "quantile":
            return q
        return np.concatenate([ple_encode(q[:, j], self.edges[j]) for j in range(self.d_num)], axis=1)

    def _assemble(self, numeric: np.ndarray, X: np.ndarray, cat_parts) -> np.ndarray:
        if cat_parts is None:
            cat_parts = [X[:, s:e].astype(np.float64) for s, e in self.groups]
        return np.concatenate([numeric, *cat_parts], axis=1) if cat_parts else numeric

    def train_rows(self) -> torch.Tensor:
        """Encoding of the training rows (stored cases and training queries; out-of-fold statistics). Available after
        ``fit`` only: it is not pickled (a reloaded model's stored cases hold it)."""
        if self._train is None:
            raise ValueError("training encoding not available: read the model's stored cases")
        return torch.as_tensor(self._train, dtype=torch.float32)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_train"] = None
        state["_summary"] = self.summary() if self._train is not None else self.__dict__.get("_summary")
        return state

    def transform(self, X) -> torch.Tensor:
        """Encoding of query rows (validation, test, later queries) with full-training statistics."""
        X = _np(X)
        if X.shape[1] != self.n_features:
            raise ValueError(f"expected {self.n_features} input columns, got {X.shape[1]}")
        parts = None
        if self.spec["categorical"] == "ts" and self.groups:
            parts = []
            for gi, (s, e) in enumerate(self.groups):
                st = self.ts[gi]
                if st is None:
                    parts.append(X[:, s:e].astype(np.float64))
                    continue
                cat = category_index(X[:, s:e])
                stat = ts_value(cat, st["sums"], st["counts"], st["prior"])
                freq = np.where(cat >= 0, st["freq"][np.maximum(cat, 0)], 0.0)[:, None]
                parts.append(np.concatenate([stat, freq], axis=1))
        out = self._assemble(self._numeric(X[:, : self.d_num].astype(np.float64)), X, parts)
        return torch.as_tensor(out, dtype=torch.float32)

    # -- description

    def identity(self) -> bool:
        """True when the encoding equals the input (nothing to transform on this task)."""
        numeric_same = self.spec["numeric"] == "standard" or self.d_num == 0
        cat_same = self.spec["categorical"] == "onehot" or all(t is None for t in self.ts)
        return numeric_same and cat_same

    def summary(self) -> dict:
        if self._train is None and getattr(self, "_summary", None) is not None:
            return dict(self._summary)
        ts_groups = [i for i, t in enumerate(self.ts) if t is not None]
        widths = [len(e) - 1 if len(e) >= 2 else 1 for e in self.edges] if self.edges is not None else None
        return dict(spec=dict(self.spec), d_num=self.d_num, n_groups=len(self.groups), input_features=self.n_features,
                    encoded_features=int(self._train.shape[1]), identity=self.identity(), ple_bins_target=self.n_bins,
                    ple_bins_per_column=widths, ts_groups=len(ts_groups),
                    one_hot_kept_groups=len(self.groups) - len(ts_groups) if self.spec["categorical"] == "ts" else None,
                    qt_n_quantiles=None if self.qt is None else int(self.qt.n_quantiles_))

    def state_bytes(self) -> torch.Tensor:
        import joblib
        buf = io.BytesIO()
        joblib.dump(self, buf)
        return torch.from_numpy(np.frombuffer(buf.getvalue(), dtype=np.uint8).copy())

    @staticmethod
    def from_bytes(blob) -> "Preprocessor":
        import joblib
        raw = blob.numpy().tobytes() if isinstance(blob, torch.Tensor) else bytes(np.asarray(blob, dtype=np.uint8))
        return joblib.load(io.BytesIO(raw))


def fold_ids(n: int, seed: int, folds: int = TS_FOLDS) -> np.ndarray:
    """Fold of every training row: a seeded permutation dealt into min(folds, n) folds."""
    k = max(1, min(int(folds), int(n)))
    perm = np.random.default_rng([int(seed), STREAM_FOLDS]).permutation(n)
    out = np.empty(n, dtype=np.int64)
    out[perm] = np.arange(n) % k
    return out


def _np(X) -> np.ndarray:
    return X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)


# ----------------------------------------------------------------------------- the model


class PrepModel(nn.Module):
    """``core`` (an AllCaseFix ``nnknn_ac`` over the encoded training rows) behind the train-fitted ``pre``."""

    def __init__(self, pre: Preprocessor, core: acf.AllCaseFix, family: str):
        super().__init__()
        self.pre = pre
        self.core = core
        self.family = family

    def case_count(self) -> int:
        return self.core.case_count()

    def encode(self, X) -> torch.Tensor:
        return self.pre.transform(X)

    def forward(self, X):
        return self.core(self.encode(X))


def fit(family: str, params: dict, data: dict, seed: int, epochs: int, patience: int,
        core_settings: Callable[[dict], dict], spec: dict | None = None):
    """Fit the arm on the grid's train/validation dict (validation rows are only scored): the preprocessor on the
    training rows, then ``allcase_fix.fit('nnknn_ac', ...)`` on the encoded rows. ``spec`` overrides the family's
    (tests only). Needs ``numeric_columns`` and ``categorical_groups`` in ``data``."""
    if family not in SPECS and spec is None:
        raise ValueError(f"unknown preprocessing family {family!r}")
    spec = check_spec(spec if spec is not None else SPECS[family])
    if "numeric_columns" not in data or "categorical_groups" not in data:
        raise ValueError(f"{family} needs numeric_columns and categorical_groups")
    pre = Preprocessor(spec, data["numeric_columns"], data["categorical_groups"], data["task"], data["classes"],
                       seed).fit(data["X_train"], data["y_train"])
    inner = dict(X_train=pre.train_rows(), y_train=data["y_train"], X_val=pre.transform(data["X_val"]),
                 y_val=data["y_val"], task=data["task"], classes=data["classes"])
    core, info = acf.fit(CORE_FAMILY, params, inner, seed, epochs, patience, core_settings)
    info = dict(info, prep_family=family, prep=pre.summary(), prep_state=pre.state_bytes())
    return PrepModel(pre, core, family), info


@torch.no_grad()
def predict(model: PrepModel, X) -> np.ndarray:
    return acf.predict(model.core, model.encode(X))


@torch.no_grad()
def diagnostics(model: PrepModel, X, y) -> dict:
    """``allcase_fix.diagnostics`` on the encoded query rows, plus the encoder's summary."""
    out = acf.diagnostics(model.core, model.encode(X), y)
    out["prep"] = model.pre.summary()
    return out


def from_state(state: dict) -> PrepModel:
    """Rebuild a trained arm from a trial unit's ``model`` state (``{model_state, info}``)."""
    info = state["info"]
    core_state = {k[len("core."):]: v for k, v in state["model_state"].items() if k.startswith("core.")}
    core = acf.from_state(dict(model_state=core_state, info=info))
    pre = Preprocessor.from_bytes(info["prep_state"])
    model = PrepModel(pre, core, info["prep_family"])
    model.eval()
    return model
