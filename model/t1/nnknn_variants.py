"""NN-kNN variants of the T1 baselines grid (``tools/t1_grid_search.py`` families ``nnknn_emb``, ``nnknn_ens``,
``nnknn_samp``, ``nnknn_ts``, ``nnknn_plus``).

Exploratory, our choice, not a PI decision (configs/t1/nnknn_variants_20261201/DECLARATION.md). Opt-in: only a grid
config whose ``families`` name one of these families reaches this module; the plain ``nnknn`` family, every other
family and every Table 1 code path are unchanged and never import it.

Each family is the grid's plain ``nnknn`` candidate (the same ``CoreConfig`` through ``nnknn_core_settings``, the same
``build_model``, the same optimizer groups, batch order, LOO training queries, gradient clipping, validation loss and
early stopping as ``model.common.core.train_retrieval``) with one trick of a strong tabular model switched on. The
retrieval is the plain model's function written in matrix form (``retrieval_output``; equal up to float rounding,
much cheaper on wide inputs):

* ``nnknn_emb`` (TabM / ModernNCA numeric embeddings): piecewise-linear encoding (PLE, Gorishniy et al. 2022, the
  rtdl_num_embeddings formula) of each leading numeric column with quantile bin edges of the training rows only
  (``emb_bins`` bins, fewer when a column has fewer distinct training values); one-hot columns pass through;
* ``nnknn_ens`` (TabM, BatchEnsemble-style): ``ens_members`` members share the case base, the case biases, the glocal
  weights and the MLP; member m has its own multiplicative input vector ``r_m`` (initialised 1 + 0.1 N(0, 1), seeded)
  applied to queries and cases alike before the representation/distance, and its own additive per-case bias
  ``delta_m`` (initialised 0). Members retrieve and vote on their own; the loss is the mean of the member losses and
  the prediction is the mean of the member probabilities (classification) or values (regression);
* ``nnknn_samp`` (ModernNCA stochastic candidates): each training batch sees only a random ``sample_rate`` share of
  the training cases (``max(ceil(rate * N), top_k + 1)``, at most N; one seeded generator; the query's own case is
  excluded by identity as in the plain loop); validation and test retrieve over all cases;
* ``nnknn_ts`` (CatBoost ordered target statistics): one block of extra columns per categorical source column (its
  one-hot group): the smoothed target mean of the row's category, ``(sum + a * prior) / (count + a)`` with prior
  weight ``a = ts_prior_weight`` and ``prior`` the training-row mean of the target vector (classification: one
  column per class, or the class-1 rate for two classes; regression: the standardised target). A training row used
  as a training query gets the ordered statistic (only rows before it in one seeded permutation of the training rows);
  stored cases and validation/test queries get the statistic of all training rows (an unseen category: the prior).
  The one-hot columns stay. A task without a categorical column is refused (it would equal ``nnknn``);
* ``nnknn_plus``: emb + ens + samp, + ts on a task with a categorical column.
"""
from __future__ import annotations

import copy
import dataclasses
import math
from typing import Callable

import numpy as np
import torch
import torch.nn as nn

from model.common.core import CoreConfig, build_model, make_optimizer, task_loss
from model.common.geometry import active_case_features
from model.nnknn_model import classification_class_mass_loss, normalize_cases

FAMILIES = ("nnknn_emb", "nnknn_ens", "nnknn_samp", "nnknn_ts", "nnknn_plus")
BASE_PARAMETERS = frozenset({"representation", "top_k", "lr_case", "glocal_fw_set_num", "tau"})
SWITCHES = {"nnknn_emb": ("emb_bins",), "nnknn_ens": ("ens_members",), "nnknn_samp": ("sample_rate",),
            "nnknn_ts": ("ts_prior_weight",),
            "nnknn_plus": ("emb_bins", "ens_members", "sample_rate", "ts_prior_weight")}
ENS_INIT_STD = 0.1
STREAMS = {"ensemble_init": 1, "sampling": 2, "ts_permutation": 3}
PREDICT_BATCH = 512  # query rows per evaluation forward (memory [rows, cases])


def stream_seed(seed: int, stream: str) -> int:
    """A seed of its own for one random stream of a variant, derived from the trial seed (the plain nnknn streams,
    i.e. the global generator of build_model and the batch-order generator seeded with the trial seed, are untouched)."""
    return int(np.random.SeedSequence([int(seed), STREAMS[stream]]).generate_state(1)[0])


def check_parameters(family: str, params: dict) -> tuple[dict, dict]:
    """(base nnknn parameters, variant switches) of a candidate; the keys must be exactly the plain grid's five plus
    the family's switches."""
    if family not in SWITCHES:
        raise ValueError(f"unknown NN-kNN variant family {family!r}")
    expected = BASE_PARAMETERS | set(SWITCHES[family])
    if set(params) != expected:
        raise ValueError(f"{family} parameters must be exactly {sorted(expected)}, got {sorted(params)}")
    switches = {k: params[k] for k in SWITCHES[family]}
    if "emb_bins" in switches and (isinstance(switches["emb_bins"], bool) or int(switches["emb_bins"]) < 1):
        raise ValueError("emb_bins must be a positive integer")
    if "ens_members" in switches and (isinstance(switches["ens_members"], bool) or int(switches["ens_members"]) < 1):
        raise ValueError("ens_members must be a positive integer")
    if "sample_rate" in switches and not 0 < float(switches["sample_rate"]) <= 1:
        raise ValueError("sample_rate must lie in (0, 1]")
    if "ts_prior_weight" in switches and not float(switches["ts_prior_weight"]) > 0:
        raise ValueError("ts_prior_weight must be positive")
    return {k: params[k] for k in BASE_PARAMETERS}, switches


def data_requirements(family: str) -> set[str]:
    """Data keys a family needs beyond the grid's train/validation dict (filled by fit_trial from training rows and
    column types only)."""
    switches = SWITCHES[family]
    if "ts_prior_weight" in switches:
        return {"numeric_columns", "categorical_groups"}
    return {"numeric_columns"} if "emb_bins" in switches else set()


def one_hot_groups(X_train: torch.Tensor, d_num: int, n_categorical: int) -> list[list[int]]:
    """``[start, end)`` column ranges of the one-hot groups (one per categorical source column) that model/t1/data.py
    puts after the ``d_num`` numeric columns. Read from the training rows only: a group is the shortest run of columns
    from ``start`` whose sum is 1 in every training row (every category of a train-fitted encoder occurs in a training
    row, so the run ends exactly at the group's last column). The count must equal ``n_categorical``."""
    block = X_train[:, d_num:].double()
    groups, start, n = [], 0, block.shape[1]
    while start < n:
        total = torch.zeros(block.shape[0], dtype=torch.float64)
        end = start
        while end < n:
            total = total + block[:, end]
            end += 1
            if bool((total == 1).all()):
                break
        else:
            raise ValueError(f"one-hot block from column {d_num + start} does not close into a group")
        groups.append([d_num + start, d_num + end])
        start = end
    if len(groups) != int(n_categorical):
        raise ValueError(f"{len(groups)} one-hot groups found, {n_categorical} categorical columns expected")
    return groups


# ----------------------------------------------------------------------------- piecewise-linear encoding


def quantile_edges(column: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin edges of one training column: ``min(n_bins, distinct values - 1)`` quantile bins (linear interpolation),
    duplicates removed after the float32 cast; one edge (no bin) for a constant column."""
    column = np.asarray(column, dtype=np.float64)
    k = min(int(n_bins), len(np.unique(column)) - 1)
    if k < 1:
        return np.unique(column.astype(np.float32))[:1]
    return np.unique(np.quantile(column, np.linspace(0.0, 1.0, k + 1)).astype(np.float32))


class PiecewiseLinearEncoding(nn.Module):
    """PLE of the leading numeric columns. Column j with edges b_0 < ... < b_k (k bins) becomes k values
    e_t = (x - b_{t-1}) / (b_t - b_{t-1}), the first clamped to <= 1, the inner ones to [0, 1], the last to >= 0
    (rtdl_num_embeddings; a single bin is the unclamped linear map). A constant column (no bin) becomes one 0."""

    def __init__(self, edges: torch.Tensor, bins: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("edges", edges.detach().clone().float())   # [d_num, max_bins + 1], NaN padded
        self.register_buffer("bins", bins.detach().clone().long())      # [d_num], 0 = constant column

    @classmethod
    def fit(cls, X_num_train: torch.Tensor, n_bins: int) -> "PiecewiseLinearEncoding":
        cols = [quantile_edges(X_num_train[:, j].numpy(), n_bins) for j in range(X_num_train.shape[1])]
        width = max([len(c) for c in cols], default=1)
        edges = torch.full((len(cols), width), float("nan"))
        for j, c in enumerate(cols):
            edges[j, :len(c)] = torch.from_numpy(c)
        return cls(edges, torch.tensor([len(c) - 1 for c in cols], dtype=torch.long))

    @property
    def out_features(self) -> int:
        return int(sum(max(int(b), 1) for b in self.bins))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = []
        for j, k in enumerate(self.bins.tolist()):
            if k == 0:
                parts.append(torch.zeros_like(x[:, j:j + 1]))
                continue
            e = self.edges[j, :k + 1]
            v = (x[:, j:j + 1] - e[:-1]) / (e[1:] - e[:-1])
            if k > 1:
                v = torch.cat([v[:, :1].clamp_max(1.0), v[:, 1:-1].clamp(0.0, 1.0), v[:, -1:].clamp_min(0.0)], 1)
            parts.append(v)
        return torch.cat(parts, 1) if parts else x[:, :0]


# ----------------------------------------------------------------------------- ordered target statistics


def target_matrix(y: torch.Tensor, task: str, classes: int | None) -> np.ndarray:
    """Targets the statistics average: one-hot over the task's classes (two classes: the class-1 column only), or the
    standardised regression target as one column."""
    if task == "classification":
        onehot = np.eye(int(classes))[y.numpy().astype(np.int64)]
        return onehot[:, 1:] if int(classes) == 2 else onehot
    return y.double().numpy().reshape(-1, 1)


def row_categories(X: torch.Tensor, groups) -> np.ndarray:
    """[B, G] category index of every row in every one-hot group; -1 for a row whose group is all zero (a category
    the training rows never had)."""
    out = np.empty((X.shape[0], len(groups)), dtype=np.int64)
    for g, (s, e) in enumerate(groups):
        block = X[:, s:e].numpy()
        out[:, g] = np.where(block.sum(1) > 0, block.argmax(1), -1)
    return out


def ordered_statistics(categories: np.ndarray, targets: np.ndarray, order: np.ndarray, prior: np.ndarray,
                       weight: float, widths) -> np.ndarray:
    """[N, G * S] ordered statistics of training rows: row ``order[p]`` sees only rows ``order[:p]`` of its category,
    ``(sum + weight * prior) / (count + weight)``. Its own target is never used (``prior`` is passed in).
    ``widths``: the number of categories of every group."""
    n, n_groups = categories.shape
    s = targets.shape[1]
    out = np.empty((n, n_groups * s))
    for g in range(n_groups):
        sums, counts = np.zeros((int(widths[g]), s)), np.zeros(int(widths[g]))
        for i in order:
            c = categories[i, g]
            out[i, g * s:(g + 1) * s] = (sums[c] + weight * prior) / (counts[c] + weight)
            sums[c] += targets[i]
            counts[c] += 1
    return out


class TargetStatistics(nn.Module):
    """Per one-hot group: the category sums and counts of the training targets (buffers ``sums_<g>``, ``counts_<g>``)
    and the prior (training-row mean of the targets)."""

    def __init__(self, groups, prior: torch.Tensor, sums: list[torch.Tensor], counts: list[torch.Tensor],
                 weight: float) -> None:
        super().__init__()
        self.groups = [list(map(int, g)) for g in groups]
        self.weight = float(weight)
        self.register_buffer("prior", prior.detach().clone().double())
        for g, (s, c) in enumerate(zip(sums, counts)):
            self.register_buffer(f"sums_{g}", s.detach().clone().double())
            self.register_buffer(f"counts_{g}", c.detach().clone().double())

    @classmethod
    def fit(cls, X_train, y_train, task, classes, groups, weight) -> "TargetStatistics":
        targets = target_matrix(y_train, task, classes)
        cats = row_categories(X_train, groups)
        if (cats < 0).any():
            raise ValueError("every training row must have a category in every one-hot group")
        sums, counts = [], []
        for g, (s, e) in enumerate(groups):
            onehot = np.eye(e - s)[cats[:, g]]
            sums.append(torch.from_numpy(onehot.T @ targets))
            counts.append(torch.from_numpy(onehot.sum(0)))
        return cls(groups, torch.from_numpy(targets.mean(0)), sums, counts, weight)

    @classmethod
    def from_state(cls, spec: dict, weights: dict, prefix: str = "stats.") -> "TargetStatistics":
        groups = spec["groups"]
        return cls(groups, weights[prefix + "prior"], [weights[f"{prefix}sums_{g}"] for g in range(len(groups))],
                   [weights[f"{prefix}counts_{g}"] for g in range(len(groups))], spec["prior_weight"])

    @property
    def width(self) -> int:
        return len(self.groups) * int(self.prior.numel())

    def full(self, X: torch.Tensor) -> torch.Tensor:
        """Statistics of all training rows for any rows (stored cases, validation and test queries)."""
        cats = row_categories(X, self.groups)
        prior = self.prior.numpy()
        cols = []
        for g in range(len(self.groups)):
            sums, counts = getattr(self, f"sums_{g}").numpy(), getattr(self, f"counts_{g}").numpy()
            table = (sums + self.weight * prior) / (counts[:, None] + self.weight)
            c = cats[:, g]
            cols.append(np.where((c >= 0)[:, None], table[np.maximum(c, 0)], prior[None]))
        return torch.from_numpy(np.concatenate(cols, 1)).float()

    def ordered(self, X_train, y_train, task, classes, order) -> torch.Tensor:
        """Ordered statistics of the training rows as training queries (``order``: one permutation of them)."""
        return torch.from_numpy(ordered_statistics(row_categories(X_train, self.groups),
                                                   target_matrix(y_train, task, classes), np.asarray(order),
                                                   self.prior.numpy(), self.weight,
                                                   [e - s for s, e in self.groups])).float()


# ----------------------------------------------------------------------------- the variant model


def transform_rows(X: torch.Tensor, d_num: int | None, encoder: PiecewiseLinearEncoding | None,
                   stats: TargetStatistics | None, ts_values: torch.Tensor | None = None) -> torch.Tensor:
    """Model input of raw rows: PLE of the ``d_num`` leading (numeric) columns and the other (one-hot) columns
    unchanged, then the target-statistic columns (``ts_values`` if given, i.e. the ordered statistics of training
    queries; else those of all training rows). Without encoder and statistics the rows themselves."""
    parts = [X] if encoder is None else [encoder(X[:, :d_num]), X[:, d_num:]]
    if stats is not None:
        parts.append(stats.full(X) if ts_values is None else ts_values)
    return torch.cat(parts, 1) if len(parts) > 1 else X


class NNKNNVariant(nn.Module):
    """A plain NN_KNN_Model (``base``, its cases = the transformed training rows) plus the input transform (PLE of the
    numeric columns, target-statistic columns) and the ensemble's member vectors. The ``model`` state of a trial unit
    (``state_dict``) and ``info['spec']`` are everything prediction needs (``from_state``).

    Retrieval (``member_output``) is the plain model's ``forward`` for the configuration the grid trains (score
    ``bias - distance``, pre-top-k mask, softmax with temperature ``tau``, identity LOO, optional ``case_mask``, class
    mass / weighted value), written with the squared distance in matrix form,
    ``sum_d W_nd (q_d - c_nd)^2 = (q*q) W^T - 2 q (W*c)^T + sum_d W_nd c_nd^2`` (``W`` = the glocal per-case feature
    weights), instead of the [queries, cases, dims] elementwise tensor of ``NN_KNN_Model.retrieve``: the same
    function up to float rounding (tested against ``NN_KNN_Model.forward``), at the cost of a matrix product."""

    def __init__(self, spec: dict, base: nn.Module, encoder: PiecewiseLinearEncoding | None = None,
                 stats: TargetStatistics | None = None) -> None:
        super().__init__()
        self.spec = dict(spec)
        self.base = base
        self.encoder = encoder
        self.stats = stats
        members = int(spec.get("ens_members") or 0)
        if members:
            self.ens_scale = nn.Parameter(torch.ones(members, base.cases.shape[1], device=base.cases.device))
            self.ens_bias = nn.Parameter(torch.zeros(members, base.case_capacity(), device=base.cases.device))
        else:
            self.ens_scale = self.ens_bias = None
        check_core(base)

    def transform(self, X: torch.Tensor, stats: torch.Tensor | None = None) -> torch.Tensor:
        return transform_rows(X, self.spec["d_num"], self.encoder, self.stats, stats)

    @property
    def members(self) -> int:
        return 1 if self.ens_scale is None else int(self.ens_scale.shape[0])

    def member_output(self, m: int, Xt: torch.Tensor, *, query_case_ids=None, case_mask=None) -> torch.Tensor:
        """Final prediction of member ``m`` on transformed queries: the plain retrieval with the cases and queries
        multiplied by ``r_m`` and the case biases shifted by ``delta_m`` (the plain model without an ensemble)."""
        base = self.base
        n = base.case_count()
        cases, biases = base.cases[:n], base.biases[:n]
        if self.ens_scale is not None:
            r = self.ens_scale[m]
            cases, Xt, biases = cases * r, Xt * r, biases + self.ens_bias[m, :n]
        return retrieval_output(base, Xt, cases, biases, query_case_ids=query_case_ids, case_mask=case_mask)

    def member_retrieval(self, m: int, Xt: torch.Tensor, *, query_case_ids=None) -> dict:
        """Retrieval of member ``m`` on transformed queries (``retrieval_weights``: representations in the member's
        space, distances, weights over the training cases in order); ``aggregate(self.base, weights)`` is its
        prediction."""
        base = self.base
        n = base.case_count()
        cases, biases = base.cases[:n], base.biases[:n]
        if self.ens_scale is not None:
            r = self.ens_scale[m]
            cases, Xt, biases = cases * r, Xt * r, biases + self.ens_bias[m, :n]
        return retrieval_weights(base, Xt, cases, biases, query_case_ids=query_case_ids)

    @torch.no_grad()
    def retrieval(self, Xt: torch.Tensor, *, query_case_ids=None) -> dict:
        """Frozen retrieval for a reuse stage on top of a recorded unit (e.g. the pair random-forest adapter):
        ``members`` (one ``member_retrieval`` dict per member) and ``weights`` = the member-averaged weights [B, N]
        over the training cases in order, whose ``aggregate`` is the unit's prediction (the mean of the member
        predictions: class mass and weighted values are linear in the weights). Without an ensemble ``weights`` and
        the representations are those of the single model."""
        was = self.training
        self.eval()
        members = [self.member_retrieval(m, Xt, query_case_ids=query_case_ids) for m in range(self.members)]
        self.train(was)
        weights = members[0]["weights"] if len(members) == 1 else torch.stack([r["weights"] for r in members]).mean(0)
        return dict(members=members, weights=weights, case_indices=members[0]["case_indices"])

    def training_query_inputs(self, X_train: torch.Tensor, y_train: torch.Tensor) -> torch.Tensor:
        """The transformed training rows as training queries exactly as the fit used them (ordered target
        statistics from the recorded seed's permutation; else the stored cases' inputs)."""
        if self.stats is None:
            return self.transform(X_train)
        order = np.random.default_rng(stream_seed(self.spec["seed"], "ts_permutation")).permutation(len(y_train))
        return self.transform(X_train, self.stats.ordered(X_train, y_train, self.spec["task"], self.spec["classes"],
                                                          order))

    def member_outputs(self, Xt: torch.Tensor, **kw) -> list[torch.Tensor]:
        """Final predictions of every member on transformed queries (one entry without an ensemble)."""
        return [self.member_output(m, Xt, **kw) for m in range(self.members)]

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Prediction on raw rows (no LOO): the mean of the member probabilities / values."""
        outs = self.member_outputs(self.transform(X))
        return outs[0] if len(outs) == 1 else torch.stack(outs).mean(0)

    def case_count(self) -> int:
        return self.base.case_count()


def check_core(base) -> None:
    """The configuration ``retrieval_output`` implements (the grid's nnknn: CoreConfig.to_model_kwargs)."""
    cfg = base.config
    if (cfg.get("case_score_mode") != "bias_minus_distance" or base.case_normalizer != "softmax"
            or not base.normalize_over_cases or base.feature_distance_metric is not None
            or base.momentum_encoder is not None or getattr(base, "mcb_normalize_embeddings", False)
            or base.nn_cdh is not None or getattr(base, "classification_adapter", None) is not None
            or base.sampling_cases_flag or base.top_k_mode):
        raise ValueError("nnknn variants implement the grid's nnknn core only (bias_minus_distance, softmax, "
                         "no MCB, no adapter, no case sampling)")


def learned_distance(base, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """[B, N] learned distance of ``NN_KNN_Model.retrieve`` (glocal-weighted Euclidean over representations) between
    query representations ``q`` [B, D] and case representations ``c`` [N, D] of the first N case slots."""
    if base.glocal_weightor is None:
        W = torch.ones_like(c)
    else:
        fw = torch.nn.functional.leaky_relu(base.glocal_weightor.feature_weights, negative_slope=0.001)
        gw = torch.nn.functional.leaky_relu(base.glocal_weights[:c.shape[0]], negative_slope=0.001)
        W = gw @ fw
    Wc = W * c
    d2 = (q * q) @ W.T - 2.0 * (q @ Wc.T) + (Wc * c).sum(1)[None]
    return torch.sqrt(torch.relu(d2))


def retrieval_output(base, Xt, cases, biases, *, query_case_ids=None, case_mask=None) -> torch.Tensor:
    """``NN_KNN_Model.forward(Xt, exclude_identical=False, ...)[0]`` of the grid's core on the given cases/biases."""
    return aggregate(base, retrieval_weights(base, Xt, cases, biases, query_case_ids=query_case_ids,
                                             case_mask=case_mask)["weights"])


def aggregate(base, w: torch.Tensor) -> torch.Tensor:
    """Class mass (normalised) or weighted value of retrieval weights ``w`` [B, N] over the first N cases."""
    n = w.shape[1]
    labels = base.labels[:n].to(w.dtype)
    if base.task_type == "classification":
        p = w @ labels
        return p / p.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return w @ labels.view(n, -1)[:, :1]


def retrieval_weights(base, Xt, cases, biases, *, query_case_ids=None, case_mask=None) -> dict:
    """The retrieval step of ``retrieval_output``: ``query_features`` [B, D], ``case_features`` [N, D], ``distances``
    and ``weights`` [B, N] over the first N case slots (training rows in order), as ``NN_KNN_Model.retrieve``."""
    fe = base.feature_extractor
    q, c = (Xt, cases) if fe is None else (fe(Xt), fe(cases))
    dist = learned_distance(base, q, c)
    z = biases[None] - dist
    n = z.shape[1]
    excluded = None
    if query_case_ids is not None:
        qids = torch.as_tensor(query_case_ids, device=z.device).view(-1)
        excluded = qids[:, None] == base.case_ids[:n][None, :]
    if case_mask is not None:
        out = (~torch.as_tensor(case_mask, dtype=torch.bool, device=z.device)[:n])[None].expand_as(z)
        excluded = out if excluded is None else (excluded | out)
    if excluded is not None:
        z = z.masked_fill(excluded, float("-inf"))
    if base.config.get("pre_topk_mask", False):
        k = min(int(base.config.get("top_k", 20)), n)
        top_vals, top_idx = torch.topk(z, k=k, dim=1)
        z = torch.full_like(z, float("-inf")).scatter(1, top_idx, top_vals)
    w = normalize_cases(z, normalizer="softmax", tau=base.tau, dim=1)
    if excluded is not None:
        w = w.masked_fill(excluded, 0.0)
        denom = w.sum(dim=1, keepdim=True)
        all_zero = denom <= 0
        if all_zero.any():
            allowed = (~excluded).float()
            w = torch.where(all_zero, allowed / allowed.sum(dim=1, keepdim=True).clamp_min(1.0), w)
            denom = w.sum(dim=1, keepdim=True)
        w = w / denom.clamp_min(1e-12)
    return dict(query_features=q, case_features=c, distances=dist, weights=w,
                case_indices=torch.arange(n, device=w.device))


def build_base(X_case: torch.Tensor, y: torch.Tensor, cc: CoreConfig, classes) -> nn.Module:
    """``build_model`` with the knn_mean warm start (the mean k-th nearest non-self learned distance,
    ``kth_neighbor_learned_distance``) computed with ``learned_distance`` (matrix form) instead of the elementwise
    case-case tensor, which needs [512, N, D] blocks (tens of GB for 1243 columns x 3000 cases). The same value up to
    float rounding; the same RNG use."""
    if cc.bias_init != "knn_mean":
        return build_model(X_case, y, cc, classes)
    model = build_model(X_case, y, dataclasses.replace(cc, bias_init="manual"), classes)
    if cc.bias_init_k < 1:
        raise ValueError("k must be positive")
    with torch.no_grad():
        feats = active_case_features(model)
        D = torch.cat([learned_distance(model, part, feats) for part in feats.split(512)])
        D.fill_diagonal_(float("inf"))
        r = torch.topk(D, min(cc.bias_init_k, D.shape[1] - 1), dim=1, largest=False).values[:, -1]
        r = r[torch.isfinite(r)]
        init_bias = float(r.mean().item()) if r.numel() else 0.0
        model.biases.fill_(init_bias)
    model.case_default_bias = init_bias
    model.t1_bias_init = {"rule": cc.bias_init, "k": cc.bias_init_k, "value": init_bias}
    return model


def candidate_mask(n: int, rate: float, top_k: int, generator: torch.Generator) -> torch.Tensor:
    """Training candidates of one batch: ``min(n, max(ceil(rate * n), top_k + 1))`` cases drawn without replacement."""
    m = min(n, max(math.ceil(round(float(rate) * n, 9)), int(top_k) + 1))
    mask = torch.zeros(n, dtype=torch.bool)
    mask[torch.randperm(n, generator=generator)[:m]] = True
    return mask


@torch.no_grad()
def predict_tensor(model: NNKNNVariant, X: torch.Tensor) -> torch.Tensor:
    """Mean prediction of raw rows in eval mode, in chunks of ``PREDICT_BATCH`` rows."""
    was = model.training
    model.eval()
    out = torch.cat([model(x) for x in X.split(PREDICT_BATCH)])
    model.train(was)
    return out


def validation_loss(model: NNKNNVariant, X_val: torch.Tensor, y_val: torch.Tensor) -> float:
    """The plain loop's criterion (``evaluate(...)['loss_pre']``: class-mass NLL / MSE) of the mean prediction."""
    out = predict_tensor(model, X_val)
    if model.base.task_type == "classification":
        return float(classification_class_mass_loss(out, y_val).item())
    return float(torch.mean((out.view(-1) - y_val.float().view(-1)) ** 2).item())


def train(model: NNKNNVariant, X_query: torch.Tensor, y: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor,
          cc: CoreConfig, sample_rate: float | None, seed: int):
    """``train_retrieval`` (no checkpoint hook, no resume, best state restored) with the variants' training step:
    member losses averaged, the candidate mask of ``nnknn_samp``, ``X_query`` as the training queries."""
    base = model.base
    opt = make_optimizer(base, cc)
    if model.ens_scale is not None:
        opt.add_param_group({"params": [model.ens_scale], "lr": cc.lr_glocal, "name": "ensemble_scale"})
        opt.add_param_group({"params": [model.ens_bias], "lr": cc.lr_case, "name": "ensemble_bias"})
    g = torch.Generator().manual_seed(cc.seed)  # the plain loop's batch order
    sampler = torch.Generator().manual_seed(stream_seed(seed, "sampling")) if sample_rate is not None else None
    n = X_query.size(0)
    best, best_opt, bad, history, ep = (math.inf, None, -1), None, 0, [], 0
    for ep in range(1, cc.epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot, nb = 0.0, 0
        for s in range(0, n, cc.batch_size):
            b = perm[s:s + cc.batch_size]
            mask = None if sampler is None else candidate_mask(base.case_count(), sample_rate, cc.top_k, sampler)
            outs = model.member_outputs(X_query[b], query_case_ids=b, case_mask=mask)
            losses = [task_loss(base, o, y[b]) for o in outs]
            loss = losses[0] if len(losses) == 1 else torch.stack(losses).mean()
            if cc.lambda_case_bias:
                loss = loss + cc.lambda_case_bias * (base.biases[: base.case_count()] ** 2).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cc.grad_clip)
            opt.step()
            tot += float(loss.item())
            nb += 1
        val = validation_loss(model, X_val, y_val)
        history.append({"epoch": ep, "train_loss": tot / max(nb, 1), "val_loss": val, "n_cases": base.case_count()})
        if val < best[0] - 1e-9:
            best, best_opt, bad = (val, copy.deepcopy(model.state_dict()), ep), copy.deepcopy(opt.state_dict()), 0
        else:
            bad += 1
            if bad > cc.patience:
                break
    if best[1] is not None:
        model.load_state_dict(best[1])
        base._invalidate_case_cache()
        opt.load_state_dict(best_opt)
    return opt, dict(best_epoch=best[2], best_val=best[0], epochs_run=ep, history=history)


def fit(family: str, params: dict, data: dict, seed: int, epochs: int, patience: int,
        core_settings: Callable[[dict], dict]):
    """Fit one variant candidate on the grid's train/validation dict (plus ``numeric_columns`` /
    ``categorical_groups`` where the family needs them; the validation rows are only scored). ``core_settings`` is
    the grid's ``nnknn_core_settings``. Returns the model and its info (``core``, ``spec``, training record)."""
    base_params, switches = check_parameters(family, params)
    task, classes = data["task"], data["classes"]
    X, y = data["X_train"], data["y_train"]
    missing = data_requirements(family) - set(data)
    if missing:
        raise ValueError(f"{family} needs data {sorted(missing)}")
    d_num = int(data["numeric_columns"]) if "numeric_columns" in data else None
    groups = [list(map(int, g)) for g in data.get("categorical_groups", [])]
    ts_weight = switches.get("ts_prior_weight")
    if ts_weight is not None and not groups:
        if family == "nnknn_ts":
            raise ValueError("nnknn_ts: this task has no categorical feature, so nnknn_ts would equal nnknn; "
                             "the family is declared only for tasks with a categorical column")
        ts_weight = None  # nnknn_plus on a task without a categorical column: emb + ens + samp
    encoder = PiecewiseLinearEncoding.fit(X[:, :d_num], int(switches["emb_bins"])) if "emb_bins" in switches else None
    stats = TargetStatistics.fit(X, y, task, classes, groups, float(ts_weight)) if ts_weight is not None else None
    members = int(switches.get("ens_members") or 0)
    spec = dict(family=family, task=task, classes=classes, seed=int(seed), n_features=int(X.shape[1]), d_num=d_num,
                emb_bins=switches.get("emb_bins"), ens_members=members or None,
                sample_rate=switches.get("sample_rate"),
                ts=None if stats is None else dict(groups=groups, prior_weight=float(ts_weight),
                                                   width=stats.width))
    cc = CoreConfig(task_type=task, seed=seed, epochs=epochs, patience=patience, **core_settings(base_params))
    X_case = transform_rows(X, d_num, encoder, stats)  # stored cases: statistics of all training rows
    X_query = X_case
    if stats is not None:  # training queries: ordered statistics
        order = np.random.default_rng(stream_seed(seed, "ts_permutation")).permutation(len(y))
        X_query = transform_rows(X, d_num, encoder, stats, stats.ordered(X, y, task, classes, order))
    spec["input_features"] = int(X_case.shape[1])
    base = build_base(X_case, y, cc, classes)
    model = NNKNNVariant(spec, base, encoder, stats)
    if members:
        gen = torch.Generator().manual_seed(stream_seed(seed, "ensemble_init"))
        with torch.no_grad():
            model.ens_scale.add_(ENS_INIT_STD * torch.randn(model.ens_scale.shape, generator=gen))
    opt, record = train(model, X_query, y, data["X_val"], data["y_val"], cc, switches.get("sample_rate"), seed)
    info = dict(core=dataclasses.asdict(cc), spec=spec, case_default_bias=float(base.case_default_bias),
                optimizer_state=opt.state_dict(), **record)
    return model, info


@torch.no_grad()
def predict(model: NNKNNVariant, X: torch.Tensor) -> np.ndarray:
    """The grid's prediction: probabilities [n, C] or values [n, 1]."""
    return predict_tensor(model, X).detach().cpu().numpy()


def from_state(state: dict) -> NNKNNVariant:
    """Rebuild a trained variant from a trial unit's ``model`` state (``{model_state, info}``)."""
    info, weights = state["info"], state["model_state"]
    spec = info["spec"]
    core = dict(info["core"])
    core["mlp_dims"] = tuple(core["mlp_dims"])
    cc = dataclasses.replace(CoreConfig(**core), bias_init="manual")
    labels = weights["base.labels"]
    y = labels.argmax(1) if spec["task"] == "classification" else labels.reshape(-1)
    base = build_model(weights["base.cases"], y, cc, spec["classes"])
    base.case_default_bias = float(info["case_default_bias"])
    encoder = (PiecewiseLinearEncoding(weights["encoder.edges"], weights["encoder.bins"])
               if "encoder.edges" in weights else None)
    stats = TargetStatistics.from_state(spec["ts"], weights) if spec.get("ts") else None
    model = NNKNNVariant(spec, base, encoder, stats)
    model.load_state_dict(weights)
    base._invalidate_case_cache()
    model.eval()
    return model
