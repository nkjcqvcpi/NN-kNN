"""ModernNCA as a comparison family of the T1 baselines grid (``tools/t1_grid_search.py`` family ``modernnca``).

Exploratory, our choice, not a PI decision (configs/t1/baselines_20261130/DECLARATION.md). Opt-in: only a grid config
whose ``families`` name ``modernnca`` reaches this module; no Table 1 code path imports it.

Model: Ye, Yin, Zhan, "Revisiting Nearest Neighbor for Tabular Data: A Deep Tabular Baseline Two Decades Later"
(ICLR 2025). Vendored (not installed) from https://github.com/LAMDA-Tabular/TALENT at commit
39b54024902955e51063a34bce17d514cd68ff42 (main, fetched 2026-11-30):

* ``MLP_Block`` and ``ModernNCA``: TALENT/model/models/modernNCA.py, logic unchanged. Two mechanical changes: the
  ``make_module`` factory is replaced by a direct ``PLREmbeddings`` construction (same module, same construction
  order), and the body of ``forward`` is split into ``encode`` and ``mixture`` so prediction can encode the candidate
  set once (``predict_mixture``, numerically the official evaluation step) and return the mixture probabilities
  without the final ``log``. ``forward`` still returns exactly what the official one returns.
* ``PeriodicEmbeddings`` and ``PLREmbeddings`` (the ``lite=True`` branch, the official default):
  TALENT/model/lib/tabr/utils.py (itself from yandex-research/tabular-dl-tabr).
* The training step (candidate pool = the training rows outside the batch, AdamW, ``nll_loss`` on the log mixture
  for classification, ``mse_loss`` for regression; evaluation against the full training set):
  TALENT/model/methods/modernNCA.py (``train_epoch``, ``validate``, ``predict``).
* Defaults and search space: TALENT/configs/default/modernNCA.json, TALENT/configs/opt_space/modernNCA.json.

Declared deviations from the official protocol (each also in the DECLARATION):

* budget: the grid's epochs/patience (screen 60/15, refit 300/40) instead of 200/20; early stopping on the grid's
  validation loss (log loss or MSE, ``bad > patience``) instead of on accuracy/RMSE; the best state is restored;
* batches (small-N rule): an epoch splits a random permutation of the N training rows into
  ``max(2, ceil(N / 1024))`` near-equal batches (``torch.tensor_split``), so a batch holds at most 1024 rows and at
  most ceil(N/2): every batch leaves at least floor(N/2) training rows in the candidate pool. The official code
  (batch size 1024, ``permutation.split``) puts every training set of at most 1024 rows into one batch: the pool
  outside the batch is then empty, the subsample has 0 rows, the candidates are the batch itself with the diagonal
  masked (leave-one-out over the training set), ``sample_rate`` has no effect and an epoch is one gradient step.
  Most of our tasks have fewer than 1024 training rows (the smallest 66), so the official batch would make the
  tuned ``sample_rate`` inert;
* inputs: the grid's preprocessed float32 tensors (train-fitted mean imputation and standardisation of numeric
  columns, most-frequent imputation and one-hot encoding of categorical columns); TALENT runs in float64 unless
  ``--use_float``. As in TALENT (``cat_policy`` tabr_ohe, ``torch.cat([X_num, X_cat])``) the PLR embeddings apply to
  the numeric columns only and the one-hot columns go to the encoder unchanged: model/t1/data.py puts the numeric
  columns first, and the grid passes their count (``numeric_columns`` in the data dict, from
  ``tools/t1_grid_search.numeric_column_count``) as ``d_num``; with ``d_num`` 0 no embedding is used (official);
* classification uses all C classes of the task (``d_out = C``): a class absent from the training rows has
  probability exactly 0 (TALENT label-encodes the training labels).
"""
from __future__ import annotations

import copy
import math
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCE = dict(repository="https://github.com/LAMDA-Tabular/TALENT", commit="39b54024902955e51063a34bce17d514cd68ff42",
              files=["TALENT/model/models/modernNCA.py", "TALENT/model/methods/modernNCA.py",
                     "TALENT/model/lib/tabr/utils.py", "TALENT/configs/default/modernNCA.json",
                     "TALENT/configs/opt_space/modernNCA.json"])
MAX_BATCH = 1024  # official batch size (TALENT/configs/deep_configs.json) and evaluation chunk
EPS = 1e-7        # official: logits = log(mixture + 1e-7)
PARAMETERS = frozenset({"dim", "d_block", "n_blocks", "dropout", "temperature", "sample_rate", "lr", "weight_decay",
                        "n_frequencies", "frequency_scale", "d_embedding"})


# ----------------------------------------------------------------------------- vendored: TALENT/model/lib/tabr/utils.py


class PeriodicEmbeddings(nn.Module):
    def __init__(self, n_features: int, n_frequencies: int, frequency_scale: float) -> None:
        super().__init__()
        self.frequencies = nn.Parameter(torch.normal(0.0, frequency_scale, (n_features, n_frequencies)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 2
        x = 2 * torch.pi * self.frequencies[None] * x[..., None]
        x = torch.cat([torch.cos(x), torch.sin(x)], -1)
        return x


class PLREmbeddings(nn.Sequential):
    """PLR embeddings, ``lite=True`` branch only (the official ModernNCA default)."""

    def __init__(self, n_features: int, n_frequencies: int, frequency_scale: float, d_embedding: int,
                 lite: bool) -> None:
        if not lite:
            raise ValueError("only the lite PLR embeddings (the official ModernNCA default) are vendored")
        super().__init__(
            PeriodicEmbeddings(n_features, n_frequencies, frequency_scale),
            nn.Linear(2 * n_frequencies, d_embedding),
            nn.ReLU(),
        )


# ----------------------------------------------------------------------------- vendored: TALENT/model/models/modernNCA.py


class MLP_Block(nn.Module):
    def __init__(self, d_in: int, d: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm1d(d_in),
            nn.Linear(d_in, d),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(d, d_in)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ModernNCA(nn.Module):
    def __init__(self, *, d_in: int, d_num: int, d_out: int, dim: int, dropout: float, d_block: int, n_blocks: int,
                 num_embeddings: Optional[dict], temperature: float = 1.0, sample_rate: float = 0.8) -> None:
        super().__init__()
        self.d_in = d_in if num_embeddings is None else d_num * num_embeddings['d_embedding'] + d_in - d_num
        self.d_out = d_out
        self.d_num = d_num
        self.dim = dim
        self.dropout = dropout
        self.d_block = d_block
        self.n_blocks = n_blocks
        self.T = temperature
        self.sample_rate = sample_rate
        if n_blocks > 0:
            self.post_encoder = nn.Sequential(*[
                MLP_Block(dim, d_block, dropout)
                for _ in range(n_blocks)
            ], nn.BatchNorm1d(dim))
        self.encoder = nn.Linear(self.d_in, dim)
        self.num_embeddings = (
            None
            if num_embeddings is None
            else PLREmbeddings(n_features=d_num, **{k: v for k, v in num_embeddings.items() if k != "type"})
        )

    def encode(self, x):
        """Official forward, embedding + encoder (+ MLP blocks) of one set of rows."""
        if self.num_embeddings is not None and self.d_num > 0:
            x_num, x_cat = x[:, :self.d_num], x[:, self.d_num:]
            x_num = self.num_embeddings(x_num).flatten(1)
            x = torch.cat([x_num, x_cat], dim=-1)
        x = self.encoder(x)
        if self.n_blocks > 0:
            x = self.post_encoder(x)
        return x

    def mixture(self, x, y, candidate_x, candidate_y, is_train):
        """Official forward up to (excluding) the final log: softmax(-distance / T) over the candidates applied to
        their one-hot labels (classification, shape (B, d_out)) or their labels (regression, shape (B, 1))."""
        if is_train:
            data_size = candidate_x.shape[0]
            retrival_size = int(data_size * self.sample_rate)
            sample_idx = torch.randperm(data_size)[:retrival_size]
            candidate_x = candidate_x[sample_idx]
            candidate_y = candidate_y[sample_idx]
        x = self.encode(x)
        candidate_x = self.encode(candidate_x)
        if is_train:
            assert y is not None
            candidate_x = torch.cat([x, candidate_x])
            candidate_y = torch.cat([y, candidate_y])
        return self._weigh(x, candidate_x, candidate_y, is_train)

    def _weigh(self, x, candidate_x, candidate_y, is_train):
        if self.d_out > 1:
            candidate_y = F.one_hot(candidate_y, self.d_out).to(x.dtype)
        elif len(candidate_y.shape) == 1:
            candidate_y = candidate_y.unsqueeze(-1)
        # default euclidean distance (official)
        distances = torch.cdist(x, candidate_x, p=2)
        distances = distances / self.T
        # remove the label of training index
        if is_train:
            distances = distances.fill_diagonal_(torch.inf)
        distances = F.softmax(-distances, dim=-1)
        return torch.mm(distances, candidate_y)

    def forward(self, x, y, candidate_x, candidate_y, is_train):
        logits = self.mixture(x, y, candidate_x, candidate_y, is_train)
        if self.d_out > 1:
            # the mixture is already normalized: its log goes to nll_loss (official)
            logits = torch.log(logits + EPS)
        return logits.squeeze(-1)

    def predict_mixture(self, x, candidate_x, candidate_y, chunk: int = MAX_BATCH):
        """Official evaluation step (``is_train=False``, the full training set as candidates) in chunks of ``chunk``
        query rows; the candidates are encoded once (the official loop re-encodes them per batch: same values)."""
        encoded = self.encode(candidate_x)
        return torch.cat([self._weigh(self.encode(part), encoded, candidate_y, False) for part in x.split(chunk)])


# ----------------------------------------------------------------------------- grid family


class ModernNCABaseline(nn.Module):
    """A ModernNCA network plus its candidate set (the training rows only) as buffers, so the ``model`` state of a
    trial unit (``state_dict``) is everything prediction needs."""

    def __init__(self, spec: dict, candidate_x: torch.Tensor, candidate_y: torch.Tensor) -> None:
        super().__init__()
        self.spec = dict(spec)
        self.net = ModernNCA(**self.spec)
        self.register_buffer("candidate_x", candidate_x.detach().clone())
        self.register_buffer("candidate_y", candidate_y.detach().clone())

    def forward(self, x):
        """Class probabilities over all ``d_out`` classes, or the regression prediction (1-D)."""
        out = self.net.predict_mixture(x, self.candidate_x, self.candidate_y)
        return out if self.net.d_out > 1 else out[:, 0]


def check_parameters(params: dict) -> None:
    if set(params) != PARAMETERS:
        raise ValueError(f"modernnca parameters must be exactly {sorted(PARAMETERS)}, got {sorted(params)}")
    if not 0 < float(params["sample_rate"]) <= 1:
        raise ValueError("modernnca sample_rate must lie in (0, 1]")


def model_spec(params: dict, n_features: int, d_out: int, d_num: int) -> dict:
    """Constructor arguments of ``ModernNCA``: PLR-lite embeddings on the ``d_num`` leading (numeric) columns, the
    remaining (one-hot) columns passed to the encoder unchanged (official)."""
    if isinstance(d_num, bool) or not 0 <= int(d_num) <= int(n_features):
        raise ValueError(f"modernnca d_num must lie in [0, {n_features}], got {d_num!r}")
    return dict(d_in=int(n_features), d_num=int(d_num), d_out=int(d_out), dim=int(params["dim"]),
                dropout=float(params["dropout"]), d_block=int(params["d_block"]), n_blocks=int(params["n_blocks"]),
                temperature=float(params["temperature"]), sample_rate=float(params["sample_rate"]),
                num_embeddings=dict(type="PLREmbeddings", n_frequencies=int(params["n_frequencies"]),
                                    frequency_scale=float(params["frequency_scale"]),
                                    d_embedding=int(params["d_embedding"]), lite=True))


def batch_count(n_train: int) -> int:
    """Batches per epoch (small-N rule): ``max(2, ceil(N / 1024))`` near-equal batches."""
    if n_train < 4:
        raise ValueError(f"modernnca needs at least 4 training rows, got {n_train}")
    return max(2, math.ceil(n_train / MAX_BATCH))


def batches(n_train: int, n_batches: int):
    """One epoch's batches: a permutation from the global torch generator (official ``make_random_batches``) split
    into ``n_batches`` near-equal parts."""
    return torch.tensor_split(torch.randperm(n_train), n_batches)


def check_pool(n_train: int, n_batches: int, spec: dict) -> int:
    """The smallest candidate subsample of an epoch; BatchNorm (``n_blocks`` > 0) in training needs at least 2 rows."""
    smallest = int((n_train - math.ceil(n_train / n_batches)) * spec["sample_rate"])
    if spec["n_blocks"] > 0 and smallest < 2:
        raise ValueError(f"{n_train} training rows leave a candidate subsample of {smallest} rows; BatchNorm in the MLP "
                         "blocks needs at least 2")
    return smallest


def fit(params: dict, data: dict, seed: int, epochs: int, patience: int,
        validation_loss: Callable[[nn.Module], float]):
    """Train ModernNCA on ``data`` (the grid's train/validation dict plus ``numeric_columns``, the count of leading
    numeric columns; the validation stream is used only through ``validation_loss``, the grid's early-stopping
    criterion) and return the best-validation model and its info.

    The global torch generator drives initialisation, batches, candidate subsamples and dropout, as in the official
    code; it is seeded with ``seed`` inside ``torch.random.fork_rng``, so the caller's global generator state is the
    same after the fit as before it."""
    check_parameters(params)
    if "numeric_columns" not in data:
        raise ValueError("modernnca needs data['numeric_columns'] (the leading numeric columns that get PLR embeddings)")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _fit(params, data, epochs, patience, validation_loss)


def _fit(params, data, epochs, patience, validation_loss):
    X, y = data["X_train"], data["y_train"]
    n = len(y)
    classification = data["task"] == "classification"
    d_out = int(data["classes"]) if classification else 1
    spec = model_spec(params, X.shape[1], d_out, data["numeric_columns"])
    n_batches = batch_count(n)
    smallest = check_pool(n, n_batches, spec)
    model = ModernNCABaseline(spec, X, y)
    opt = torch.optim.AdamW(model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"]))
    indices = torch.arange(n)
    best, bad, history, epoch = (float("inf"), None, -1), 0, [], 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_idx in batches(n, n_batches):
            pool = indices[~torch.isin(indices, batch_idx)]
            pred = model.net(X[batch_idx], y[batch_idx], X[pool], y[pool], True)
            loss = F.nll_loss(pred, y[batch_idx]) if classification else F.mse_loss(pred, y[batch_idx])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite ModernNCA loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = float(validation_loss(model))
        history.append(dict(epoch=epoch, validation_loss=val))
        if val < best[0] - 1e-9:
            best, bad = (val, copy.deepcopy(model.state_dict()), epoch), 0
        else:
            bad += 1
        if bad > patience:
            break
    if best[1] is None:
        raise ValueError("ModernNCA produced no finite validation loss")
    model.load_state_dict(best[1])
    info = dict(spec=spec, best_epoch=best[2], epochs_run=epoch, history=history, n_train=n,
                batches_per_epoch=n_batches, max_batch_rows=math.ceil(n / n_batches), smallest_subsample=smallest,
                candidate_y_dtype=str(y.dtype), source=SOURCE)
    return model, info


@torch.no_grad()
def predict(model: ModernNCABaseline, X: torch.Tensor) -> np.ndarray:
    model.eval()
    return model(X).detach().cpu().numpy()


def from_state(state: dict) -> ModernNCABaseline:
    """Rebuild a trained model from a trial unit's ``model`` state (``{model_state, info}``)."""
    info, weights = state["info"], state["model_state"]
    model = ModernNCABaseline(info["spec"], torch.zeros_like(weights["candidate_x"]),
                              torch.zeros_like(weights["candidate_y"]))
    model.load_state_dict(weights)
    model.eval()
    return model
