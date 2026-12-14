"""The corrected wide case-based core ``nnknn_wide2`` and its shared-weight ensemble ``nnknn_be`` (Stage 1, second round
of the 2026-12-13 SOTA-gap plan, study sota_gap_20261213_r760; DECLARATION section 10).

Exploratory, our choice, not a PI decision. Opt-in: only a Stage 1 arm that names ``nnknn_wide2`` or ``nnknn_be``
reaches this module. model/t1/nnknn_wide.py (the recorded ``nnknn_wide`` units), model/nnknn_model.py,
model/common/core.py and every Table 1 code path are unchanged; this module only imports pieces of nnknn_wide
(distances, validation scores, early-stopping order, device, ``NonFiniteLoss``) and of modernnca_baseline (the vendored
PLR embeddings and ``MLP_Block``).

The prediction is still the attention-weighted combination of the stored cases' labels. Every difference between
``nnknn_wide`` and the repo's ModernNCA-q that the first-round diagnosis ranked as possibly relevant is a switch, and
the default (``MNCA_EQUIVALENT``) is ModernNCA-q's choice:

* ``input``: ``quantile`` = modernnca_q's transform of the leading numeric columns (``native_baselines.QuantileNumeric``,
  the same fit with the same seed; its quantile tables are kept as buffers), one-hot columns unchanged; ``standard`` =
  the grid's standardised inputs (nnknn_wide).
* encoder: PLR-lite on the numeric columns (``plr``), ``Linear(width, dim)``, ``n_blocks`` blocks; ``block`` ``mnca`` =
  ModernNCA's ``MLP_Block`` (BN, Linear(dim, d_block), ReLU, Dropout, Linear(d_block, dim)), ``plain`` = nnknn_wide's
  block (BN, Linear(dim, dim), ReLU, Dropout); ``final_norm`` ``mnca`` = a final BatchNorm only when ``n_blocks`` > 0
  (ModernNCA), ``always`` = always (nnknn_wide).
* distance ``d = ||e(q) - e(c)||_2`` (nnknn_wide's expansion, no [B, N, D] tensor); score ``z = b - d``; attention
  ``softmax(z / tau)`` over the eligible cases; ``tau`` fixed (``learn_tau`` off; ModernNCA's T) or learned.
* per-case bias (``case_bias``, off in ModernNCA): when on, it is updated by a lazy Adam step that touches only the
  cases in the step's candidate set (no momentum drift of cases that were not sampled; nnknn_wide's AdamW group moved
  every bias every step), learning rate ``lr_bias``, no decay.
* ``sampling`` ``mnca`` = ModernNCA's training step (repo small-N rule): ``max(2, ceil(N / 1024))`` near-equal batches
  per epoch, candidates = the batch itself (own case masked) plus ``floor(sample_rate x (N - B))`` uniformly drawn
  training rows outside the batch, so at least about half the cases are candidates; ``uniform`` = nnknn_wide's step
  (batches of ``batch_size`` rows, candidates a uniform ``sample_rate`` share of all N cases, own case masked).
* ``encode`` ``separate`` = queries and the extra candidates go through the encoder in two passes (ModernNCA's two
  train-mode BatchNorm passes); ``joint`` = one pass over both (nnknn_wide).
* ``cls_loss`` ``mnca`` = ``nll(log(mixture + 1e-7))`` (ModernNCA, every query counts); ``exact`` = ``-log sum`` over the
  eligible same-class cases in log space (nnknn_wide; a query without such a case is left out and counted). Regression:
  MSE of the weighted label in both.
* ``stop_metric`` ``loss`` (ModernNCA: validation log loss / MSE, improvement below best - 1e-9, ``bad > patience``) or
  ``error`` (ties broken by the loss). The best state is restored.

Optimiser: one AdamW group over every encoder parameter (``lr``, ``weight_decay``; ModernNCA's single group), plus the
log temperature at ``lr`` without decay when learned. A ModernNCA-q network with the same hyperparameters and the same
weights gives the same prediction and the same training-step loss (``parity_params``, ``copy_from_modernnca``; tested).

``nnknn_be`` (``members`` = k): a TabM-mini style shared-weight ensemble. The encoder input (after the PLR embeddings)
is multiplied by a per-member adapter vector (random signs, one sign per source column; trained), then every layer is
shared; BatchNorm sees the k members' rows as one batch. Member j has its own embeddings, its own attention
``w_j = softmax(z_j / tau)`` over the stored cases and its own prediction ``w_j @ labels``; training minimises the mean of
the members' losses on the same batch and candidates; the prediction is the mean of the member predictions, which is
``(mean_j w_j) @ labels``: still a weighted combination of stored-case labels whose weights are the mean attention.

Retrieval interface (``retrieve``; ``base`` is the model): as nnknn_wide, so ``allcase_pair_adapter.build_context`` and
the deletion tools run unchanged. ``cases`` are the grid's (standardised) training rows; the transform is applied
inside. ``weights`` = the (mean) attention; for k = 1 ``scores`` = b - d and ``distances`` = d; for k > 1 ``scores`` =
``tau * log(mean_j w_j)`` (so ``softmax(scores / tau)`` is the mean attention; -inf on an excluded case),
``distances`` = the member-mean distance, ``query_features`` / ``case_features`` = the member-mean embeddings (the pair
forest's inputs). The deletion tools renormalise the mean attention over the remaining cases, not each member's (an
approximation for k > 1, declared).

``nnknn_bea`` (DECLARATION section 16, round 6): ``nnknn_be`` plus an adaptation network ``delta`` trained jointly with
the retrieval (section "nnknn_bea" at the end of this module). Same encoder, inputs, sampling, loss form and training
loop (the hooks ``adaptation_parameters``, ``step_extras``, ``predict_rows`` and ``epoch_extras`` of ``WideCBR2`` are
no-ops for ``nnknn_wide2`` / ``nnknn_be``); each case's contribution to member j's prediction becomes
``y_i + delta(q, i)`` (regression) or ``softmax(a onehot(y_i) + delta(q, i))`` (classification) on the member's top
``adapt_topk`` cases by attention weight, ``delta`` = 0 on the rest.
"""
from __future__ import annotations

import copy
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.t1 import nnknn_wide as nw
from model.t1.modernnca_baseline import EPS as MNCA_EPS
from model.t1.modernnca_baseline import MAX_BATCH, MLP_Block, PLREmbeddings

FAMILY = "nnknn_wide2"
BE = "nnknn_be"
BEA = "nnknn_bea"
FAMILIES = (FAMILY, BE, BEA)
NonFiniteLoss = nw.NonFiniteLoss
PLR_KEYS = nw.PLR_KEYS
PARAMETERS = frozenset({"input", "plr", *PLR_KEYS, "dim", "n_blocks", "block", "d_block", "final_norm", "dropout", "lr",
                        "weight_decay", "tau", "learn_tau", "case_bias", "lr_bias", "sampling", "sample_rate",
                        "batch_size", "encode", "cls_loss", "stop_metric"})
BE_PARAMETERS = PARAMETERS | {"members"}
# nnknn_bea's fixed adaptation settings (DECLARATION 16.2): hidden width = adapt_frac x d_block, delta on each member's
# top adapt_topk cases by attention weight, classification scale a = -ln(1e-7) (the 1e-7 floor of be's loss)
ADAPT_FIXED = dict(adapt_frac=0.125, adapt_topk=256, adapt_scale=-math.log(MNCA_EPS))
BEA_PARAMETERS = BE_PARAMETERS | set(ADAPT_FIXED)
CHOICES = dict(input=("quantile", "standard"), block=("mnca", "plain"), final_norm=("mnca", "always"),
               sampling=("mnca", "uniform"), encode=("separate", "joint"), cls_loss=("mnca", "exact"),
               stop_metric=nw.STOP_METRICS)
# ModernNCA-q's choice of every switch (the first value of each CHOICES entry, no per-case bias, fixed temperature)
MNCA_EQUIVALENT = dict(input="quantile", block="mnca", final_norm="mnca", learn_tau=False, case_bias=False,
                       lr_bias=None, sampling="mnca", batch_size=None, encode="separate", cls_loss="mnca",
                       stop_metric="loss")
EVAL_ELEMENTS = 1 << 25   # attention-matrix elements (members x rows x cases) per evaluation chunk
BIAS_BETAS, BIAS_EPS = (0.9, 0.999), 1e-8


# ----------------------------------------------------------------------------- parameters


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def check_parameters(params: dict, family: str = FAMILY) -> dict:
    """The candidate's parameters, validated: exactly ``PARAMETERS`` (``BE_PARAMETERS`` for nnknn_be,
    ``BEA_PARAMETERS`` for nnknn_bea)."""
    want = {BE: BE_PARAMETERS, BEA: BEA_PARAMETERS}.get(family, PARAMETERS)
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")
    if set(params) != want:
        raise ValueError(f"{family} parameters must be exactly {sorted(want)}, got {sorted(params)}")
    p = dict(params)
    for k, allowed in CHOICES.items():
        if p[k] not in allowed:
            raise ValueError(f"{k} must be one of {allowed}, got {p[k]!r}")
    for flag in ("plr", "learn_tau", "case_bias"):
        if not isinstance(p[flag], bool):
            raise ValueError(f"{flag} must be true or false")
    if p["plr"]:
        if not (_is_int(p["n_frequencies"]) and p["n_frequencies"] > 0 and _is_int(p["d_embedding"])
                and p["d_embedding"] > 0 and float(p["frequency_scale"]) > 0):
            raise ValueError("plr needs positive n_frequencies, d_embedding (int) and frequency_scale")
    elif any(p[k] is not None for k in PLR_KEYS):
        raise ValueError(f"without plr the keys {PLR_KEYS} must be null")
    if not (_is_int(p["dim"]) and p["dim"] > 0 and _is_int(p["n_blocks"]) and p["n_blocks"] >= 0):
        raise ValueError("dim must be a positive int and n_blocks a non-negative int")
    if p["block"] == "mnca":
        if not (_is_int(p["d_block"]) and p["d_block"] > 0):
            raise ValueError("block mnca needs a positive int d_block")
    elif p["d_block"] is not None:
        raise ValueError("block plain has no d_block (null)")
    if not 0.0 <= float(p["dropout"]) < 1.0:
        raise ValueError("dropout must lie in [0, 1)")
    if not (float(p["lr"]) > 0 and float(p["weight_decay"]) >= 0 and float(p["tau"]) > 0):
        raise ValueError("lr and tau must be positive, weight_decay non-negative")
    if p["case_bias"]:
        if p["lr_bias"] is None or not float(p["lr_bias"]) > 0:
            raise ValueError("case_bias needs a positive lr_bias")
    elif p["lr_bias"] is not None:
        raise ValueError("without case_bias lr_bias must be null")
    if not 0.0 < float(p["sample_rate"]) <= 1.0:
        raise ValueError("sample_rate must lie in (0, 1]")
    if p["sampling"] == "uniform":
        if not (_is_int(p["batch_size"]) and p["batch_size"] >= 2):
            raise ValueError("sampling uniform needs an int batch_size >= 2")
    elif p["batch_size"] is not None:
        raise ValueError("sampling mnca fixes the batches (max(2, ceil(N / 1024)) per epoch): batch_size must be null")
    if family == BE and not (_is_int(p["members"]) and p["members"] >= 2):
        raise ValueError("nnknn_be needs an int members >= 2")
    if family == BEA:
        if not (_is_int(p["members"]) and p["members"] >= 2):
            raise ValueError("nnknn_bea needs an int members >= 2")
        if not (0.0 < float(p["adapt_frac"]) <= 1.0 and _is_int(p["adapt_topk"]) and p["adapt_topk"] >= 1
                and float(p["adapt_scale"]) > 0):
            raise ValueError("nnknn_bea needs adapt_frac in (0, 1], an int adapt_topk >= 1 and adapt_scale > 0")
        if p["cls_loss"] != "mnca":
            raise ValueError("nnknn_bea trains on the adapted mixture: cls_loss must be mnca")
    return p


def parity_params(mnca: dict) -> dict:
    """The nnknn_wide2 parameters equal to a ModernNCA-q candidate (``modernnca_baseline.PARAMETERS``)."""
    return dict(MNCA_EQUIVALENT, plr=True, n_frequencies=int(mnca["n_frequencies"]),
                frequency_scale=float(mnca["frequency_scale"]), d_embedding=int(mnca["d_embedding"]),
                dim=int(mnca["dim"]), n_blocks=int(mnca["n_blocks"]), d_block=int(mnca["d_block"]),
                dropout=float(mnca["dropout"]), lr=float(mnca["lr"]), weight_decay=float(mnca["weight_decay"]),
                tau=float(mnca["temperature"]), sample_rate=float(mnca["sample_rate"]))


# ----------------------------------------------------------------------------- input transform


def quantile_transformer(quantiles: np.ndarray, references: np.ndarray):
    """A fitted scikit-learn ``QuantileTransformer`` (normal output) rebuilt from its tables."""
    from sklearn.preprocessing import QuantileTransformer
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=len(references), subsample=1_000_000_000)
    qt.quantiles_ = np.asarray(quantiles, dtype=np.float64)
    qt.references_ = np.asarray(references, dtype=np.float64)
    qt.n_quantiles_ = len(references)
    qt.n_features_in_ = int(qt.quantiles_.shape[1])
    return qt


def fit_quantile(X_train: torch.Tensor, d_num: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(quantiles, references) of modernnca_q's transform of the ``d_num`` leading columns (same fit, same seed)."""
    from model.t1.native_baselines import QuantileNumeric
    qt = QuantileNumeric(d_num, seed).fit(X_train.detach().cpu().float()).qt
    return np.asarray(qt.quantiles_, dtype=np.float64), np.asarray(qt.references_, dtype=np.float64)


# ----------------------------------------------------------------------------- the model


def _adapter_signs(members: int, chunks: list[int], generator: torch.Generator) -> torch.Tensor:
    """[members, sum(chunks)] random signs, one sign per chunk (TabM-mini's first-adapter initialisation). The members'
    sign rows are distinct whenever the 2^len(chunks) patterns allow it (drawn without replacement), so that no two
    members start identical on tasks with few columns; with fewer patterns than members, repeats are unavoidable."""
    c = len(chunks)
    if c < 63 and 2 ** c >= members:
        if c <= 20:
            codes = torch.randperm(2 ** c, generator=generator)[:members]
        else:   # a collision among 2^21+ patterns is negligible but still excluded
            seen: list[int] = []
            while len(seen) < members:
                v = int(torch.randint(0, 2 ** c, (1,), generator=generator))
                if v not in seen:
                    seen.append(v)
            codes = torch.as_tensor(seen)
        bits = (codes[:, None] >> torch.arange(c)[None, :]) & 1
        signs = bits.float() * 2 - 1
    else:
        signs = torch.randint(0, 2, (members, c), generator=generator).float() * 2 - 1
    return torch.repeat_interleave(signs, torch.as_tensor(chunks), dim=1)


class Encoder2(nn.Module):
    """PLR-lite on the ``d_num`` leading columns (when ``plr``) -> [per-member adapter] -> Linear(., dim) ->
    n_blocks x block -> [final BN]. ``forward`` returns [k, B, dim] (k = members, 1 without)."""

    def __init__(self, d_in: int, d_num: int, p: dict, members: int | None, seed: int) -> None:
        super().__init__()
        self.d_num = int(d_num) if p["plr"] else 0
        if self.d_num > 0:
            self.plr = PLREmbeddings(self.d_num, int(p["n_frequencies"]), float(p["frequency_scale"]),
                                     int(p["d_embedding"]), lite=True)
            width = self.d_num * int(p["d_embedding"]) + d_in - self.d_num
            chunks = [int(p["d_embedding"])] * self.d_num + [1] * (d_in - self.d_num)
        else:
            self.plr = None
            width = d_in
            chunks = [1] * d_in
        dim = int(p["dim"])
        self.linear = nn.Linear(width, dim)
        if p["block"] == "mnca":
            blocks = [MLP_Block(dim, int(p["d_block"]), float(p["dropout"])) for _ in range(int(p["n_blocks"]))]
        else:
            blocks = [nn.Sequential(nn.BatchNorm1d(dim), nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(float(p["dropout"])))
                      for _ in range(int(p["n_blocks"]))]
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.BatchNorm1d(dim) if (p["final_norm"] == "always" or int(p["n_blocks"]) > 0) else None
        if members:
            g = torch.Generator().manual_seed(int(seed) + 7919)
            self.adapter = nn.Parameter(_adapter_signs(int(members), chunks, g))
        else:
            self.adapter = None

    @property
    def members(self) -> int:
        return 1 if self.adapter is None else int(self.adapter.shape[0])

    @property
    def has_batch_norm(self) -> bool:
        return self.norm is not None or len(self.blocks) > 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.plr is not None:
            x = torch.cat([self.plr(x[:, :self.d_num]).flatten(1), x[:, self.d_num:]], dim=1)
        k = self.members
        if self.adapter is not None:
            x = (x[None] * self.adapter[:, None, :]).reshape(k * x.shape[0], x.shape[1])
        x = self.linear(x)
        for block in self.blocks:
            x = block(x)
        if self.norm is not None:
            x = self.norm(x)
        return x.view(k, -1, x.shape[-1])


def pairwise_distances(q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """[k, B, N] Euclidean distances of [k, B, D] queries and [k, N, D] cases (nnknn_wide's expansion per member)."""
    d2 = (q * q).sum(-1, keepdim=True) + (c * c).sum(-1)[:, None, :] - 2.0 * (q @ c.transpose(1, 2))
    return torch.sqrt(d2.clamp_min(nw.DIST_EPS))


class WideCBR2(nn.Module):
    """The stored cases (``cases``: the grid's training rows in order; ``cases_in``: the encoder inputs), their labels
    (one-hot [N, C] or [N, 1]), the quantile tables, the encoder, the per-case biases and the temperature.
    ``state_dict`` plus ``info['spec']`` is everything prediction needs."""

    def __init__(self, spec: dict, X_train: torch.Tensor, y_train: torch.Tensor, quantile=None) -> None:
        super().__init__()
        self.spec = dict(spec)
        p = self.spec["params"]
        n = int(X_train.shape[0])
        if n < 2:
            raise ValueError(f"{self.spec['family']} needs at least two stored cases")
        X_train = X_train.detach().float()
        self.register_buffer("cases", X_train.clone())
        self.q_cols = int(self.spec["d_num"]) if p["input"] == "quantile" else 0
        if self.q_cols:
            if quantile is None:
                raise ValueError("input quantile needs the fitted quantile tables")
            self.register_buffer("q_quantiles", torch.as_tensor(quantile[0], dtype=torch.float64).clone())
            self.register_buffer("q_references", torch.as_tensor(quantile[1], dtype=torch.float64).clone())
        self._qt = None
        self.register_buffer("cases_in", self.prep(X_train).cpu())
        if self.spec["task"] == "classification":
            labels = F.one_hot(y_train.long().view(-1), int(self.spec["classes"])).float()
        else:
            labels = y_train.detach().float().view(-1, 1).clone()
        self.register_buffer("labels", labels)
        self.register_buffer("case_ids", torch.arange(n))
        self.encoder = Encoder2(int(X_train.shape[1]), int(self.spec["d_num"]), p, p.get("members"),
                                int(self.spec["seed"]))
        if p["case_bias"]:
            self.biases = nn.Parameter(torch.zeros(n))
        else:
            self.register_buffer("biases", torch.zeros(n))
        log_tau = torch.tensor(math.log(float(p["tau"])))
        if p["learn_tau"]:
            self.log_tau = nn.Parameter(log_tau)
        else:
            self.register_buffer("log_tau", log_tau)
        self._case_cache = None

    # -- the names the reuse and explanation tools read (``model.base`` is the model)

    @property
    def base(self) -> "WideCBR2":
        return self

    @property
    def task_type(self) -> str:
        return self.spec["task"]

    @property
    def tau(self) -> float:
        return float(self.log_tau.detach().exp())

    @property
    def feature_dim(self) -> int:
        return int(self.spec["params"]["dim"])

    @property
    def members(self) -> int:
        return self.encoder.members

    def case_count(self) -> int:
        return int(self.cases.shape[0])

    def train(self, mode: bool = True):
        self._case_cache = None
        return super().train(mode)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        self._case_cache = None
        self._qt = None
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @property
    def device(self) -> torch.device:
        return self.cases.device

    # -- inputs

    def prep(self, X: torch.Tensor) -> torch.Tensor:
        """Grid rows -> encoder inputs (the quantile transform of the leading numeric columns when ``input`` is
        quantile), on the model's device."""
        X = X.float()
        if not self.q_cols:
            return X.to(self.device)
        if self._qt is None:
            self._qt = quantile_transformer(self.q_quantiles.cpu().numpy(), self.q_references.cpu().numpy())
        Xc = X.detach().cpu()
        q = torch.tensor(self._qt.transform(Xc[:, :self.q_cols].numpy().astype(np.float64)), dtype=torch.float32)
        return torch.cat([q, Xc[:, self.q_cols:]], 1).to(self.device)

    # -- retrieval

    def case_embeddings(self) -> torch.Tensor:
        """[k, N, dim] e(c) of every stored case; cached in eval mode without gradient."""
        if self.training or torch.is_grad_enabled():
            return self.encoder(self.cases_in)
        if self._case_cache is None:
            self._case_cache = self.encoder(self.cases_in)
        return self._case_cache

    def temperature(self) -> torch.Tensor:
        return self.log_tau.exp()

    def retrieve_in(self, Xin: torch.Tensor, query_case_ids=None) -> dict:
        """Retrieval of encoder-input rows over every stored case (module docstring); ``member_weights`` [k, B, N]."""
        n = self.case_count()
        idx = torch.arange(n, device=self.device)
        q = self.encoder(Xin)
        c = self.case_embeddings()
        d = pairwise_distances(q, c)
        excluded = None
        if query_case_ids is not None:
            qids = torch.as_tensor(query_case_ids, device=self.device).view(-1)
            if qids.numel() != Xin.shape[0]:
                raise ValueError("query_case_ids must have one ID per query")
            excluded = qids[:, None] == self.case_ids[None, :]
        z = self.biases[None, None, :] - d
        s = z / self.temperature()   # scaled before masking: no inf * 0 in the temperature's gradient
        if excluded is not None:
            s = s.masked_fill(excluded[None], float("-inf"))
        wk = torch.softmax(s, dim=-1)
        k = wk.shape[0]
        if k == 1:
            scores, dist = z[0], d[0]
        else:
            scores = self.temperature() * (torch.logsumexp(torch.log_softmax(s, dim=-1), dim=0) - math.log(k))
            dist = d.mean(0)
        return dict(scores=scores, distances=dist, weights=wk.mean(0), member_weights=wk, excluded=excluded,
                    query_features=q.mean(0), case_features=c.mean(0), case_indices=idx, member_query_features=q,
                    member_case_features=c)

    def retrieve(self, X: torch.Tensor, *, query_case_ids=None, exclude_identical: bool = False,
                 distance_exclusion: bool = False) -> dict:
        if exclude_identical or distance_exclusion:
            raise ValueError(f"{self.spec['family']} retrieval excludes by case id only")
        return self.retrieve_in(self.prep(X), query_case_ids)

    def aggregate(self, w: torch.Tensor, case_index: torch.Tensor | None = None) -> torch.Tensor:
        labels = self.labels if case_index is None else self.labels[case_index]
        return w @ labels

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.aggregate(self.retrieve(X)["weights"])

    # -- hooks of the training loop (no-ops here; ``AdaptiveCBR`` overrides them)

    def adaptation_parameters(self) -> list:
        """Parameters trained in the encoder's AdamW group besides the encoder's own (none here)."""
        return []

    def step_extras(self, r: dict) -> dict:
        """A training step's retrieval as ``task_loss`` reads it (unchanged here)."""
        return r

    def epoch_extras(self) -> dict:
        """Extra numbers for the epoch's history record (none here)."""
        return {}

    def predict_rows(self, Xin: torch.Tensor) -> torch.Tensor:
        """The prediction of encoder-input rows (one chunk)."""
        return self.aggregate(self.retrieve_in(Xin)["weights"])

    def eval_rows(self) -> int:
        return int(max(1, min(MAX_BATCH, EVAL_ELEMENTS // max(1, self.members * self.case_count()))))

    @torch.no_grad()
    def top_cases(self, X: torch.Tensor, k: int, *, query_case_ids=None) -> tuple[torch.Tensor, torch.Tensor]:
        r = self.retrieve(X, query_case_ids=query_case_ids)
        return r["weights"].topk(min(int(k), self.case_count()), dim=1)


# ----------------------------------------------------------------------------- training pieces


def mnca_batches(n: int, generator: torch.Generator) -> tuple:
    """ModernNCA's epoch (repo small-N rule): a permutation split into ``max(2, ceil(n / 1024))`` near-equal batches."""
    if n < 4:
        raise ValueError(f"sampling mnca needs at least 4 training rows, got {n}")
    return torch.tensor_split(torch.randperm(n, generator=generator), max(2, math.ceil(n / MAX_BATCH)))


def mnca_extra(n: int, batch: torch.Tensor, rate: float, generator: torch.Generator) -> torch.Tensor:
    """ModernNCA's candidate subsample: ``int(rate x |pool|)`` uniformly drawn rows of the pool outside the batch."""
    keep = torch.ones(n, dtype=torch.bool)
    keep[batch] = False
    pool = torch.arange(n)[keep]
    return pool[torch.randperm(len(pool), generator=generator)[:int(len(pool) * rate)]]


def step_retrieval(model: WideCBR2, Xin: torch.Tensor, batch: torch.Tensor, cand: torch.Tensor, *,
                   queries_are_candidates: bool) -> dict:
    """One training step's retrieval of the batch rows against the candidate cases ``cand`` (train mode).

    ``queries_are_candidates`` (sampling mnca): ``cand = [batch, extra]`` and the batch's own embeddings are its
    candidate embeddings (ModernNCA's ``torch.cat([x, candidate_x])``). Encoding: ``separate`` passes or one ``joint``
    pass. ``excluded`` [B, M] marks each query's own case; logits / weights are [k, B, M]."""
    dev = model.device
    batch, cand = batch.to(dev), cand.to(dev)
    enc = model.encoder
    b = len(batch)
    joint = model.spec["params"]["encode"] == "joint"
    if queries_are_candidates:
        extra = cand[b:]
        if joint:
            c = enc(Xin[cand])
            q = c[:, :b]
        else:
            q = enc(Xin[batch])
            c = torch.cat([q, enc(Xin[extra])], dim=1) if len(extra) else q
    elif joint:
        e = enc(Xin[torch.cat([batch, cand])])
        q, c = e[:, :b], e[:, b:]
    else:
        q, c = enc(Xin[batch]), enc(Xin[cand])
    d = pairwise_distances(q, c)
    excluded = batch[:, None] == model.case_ids[cand][None, :]
    z = model.biases[cand][None, None, :] - d
    logits = (z / model.temperature()).masked_fill(excluded[None], float("-inf"))
    return dict(scores=z, distances=d, logits=logits, weights=torch.softmax(logits, dim=-1), excluded=excluded,
                case_index=cand, query_features=q, case_features=c)


def task_loss(model: WideCBR2, r: dict, y: torch.Tensor) -> tuple[torch.Tensor, int]:
    """(mean over members of the member loss, queries left out). Regression: MSE of the weighted label.
    Classification ``mnca``: ``nll(log(mixture + 1e-7))`` over every query; ``exact``: ``-logsumexp`` of the log
    attention over the eligible same-class cases, queries without one left out (counted)."""
    cand = r["case_index"]
    labels = model.labels[cand]
    if model.task_type != "classification":
        pred = (r["mixture"] if "mixture" in r else r["weights"] @ labels)[..., 0]   # mixture: nnknn_bea
        return torch.mean((pred - y.float().view(1, -1)) ** 2), 0
    yl = y.long().view(-1)
    if model.spec["params"]["cls_loss"] == "mnca":
        mix = r["mixture"] if "mixture" in r else r["weights"] @ labels   # [k, B, C]
        p_true = mix.gather(-1, yl.view(1, -1, 1).expand(mix.shape[0], -1, 1))[..., 0]
        return -torch.log(p_true + MNCA_EPS).mean(), 0
    same = labels.argmax(1)[None, :] == yl[:, None]
    eligible = same & ~r["excluded"]
    rows = eligible.any(1)
    skipped = int((~rows).sum())
    if not bool(rows.any()):
        return r["logits"].masked_fill(r["excluded"][None], 0.0).sum() * 0.0, skipped
    log_w = torch.log_softmax(r["logits"][:, rows], dim=-1)
    nll = -torch.logsumexp(log_w.masked_fill(~eligible[rows][None], float("-inf")), dim=-1)
    return nll.mean(), skipped


class LazyBiasAdam:
    """Adam on the per-case bias vector that updates only the cases of the step's candidate set (each case keeps its
    own step count for the bias correction); the other cases do not move. No weight decay."""

    def __init__(self, param: torch.Tensor, lr: float) -> None:
        self.param, self.lr = param, float(lr)
        self.m = torch.zeros_like(param)
        self.v = torch.zeros_like(param)
        self.t = torch.zeros_like(param)

    @torch.no_grad()
    def step(self, idx: torch.Tensor) -> None:
        if self.param.grad is None:
            return
        idx = torch.unique(idx.to(self.param.device))
        g = self.param.grad[idx]
        b1, b2 = BIAS_BETAS
        self.t[idx] += 1
        self.m[idx] = b1 * self.m[idx] + (1 - b1) * g
        self.v[idx] = b2 * self.v[idx] + (1 - b2) * g * g
        mhat = self.m[idx] / (1 - b1 ** self.t[idx])
        vhat = self.v[idx] / (1 - b2 ** self.t[idx])
        self.param[idx] -= self.lr * mhat / (vhat.sqrt() + BIAS_EPS)
        self.param.grad = None


@torch.no_grad()
def predict_in(model: WideCBR2, Xin: torch.Tensor) -> torch.Tensor:
    was = model.training
    model.eval()
    step = model.eval_rows()
    out = torch.cat([model.predict_rows(Xin[s:s + step]) for s in range(0, Xin.shape[0], step)])
    model.train(was)
    return out


@torch.no_grad()
def predict(model: WideCBR2, X: torch.Tensor) -> np.ndarray:
    """The grid's prediction: probabilities [n, C] or values [n, 1]."""
    return predict_in(model, model.prep(X)).detach().cpu().numpy()


def make_optimizer(model: WideCBR2, p: dict) -> torch.optim.Optimizer:
    groups = [dict(params=list(model.encoder.parameters()) + model.adaptation_parameters(), lr=float(p["lr"]),
                   weight_decay=float(p["weight_decay"]), name="encoder")]
    if p["learn_tau"]:
        groups.append(dict(params=[model.log_tau], lr=float(p["lr"]), weight_decay=0.0, name="tau"))
    return torch.optim.AdamW(groups)


def build(params: dict, data: dict, seed: int, device=None, family: str = FAMILY) -> WideCBR2:
    p = check_parameters(params, family)
    need = p["input"] == "quantile" or p["plr"]
    if need and "numeric_columns" not in data:
        raise ValueError(f"{family} with quantile inputs or plr needs data['numeric_columns'] (the leading numeric "
                         "columns)")
    d_num = int(data.get("numeric_columns", 0)) if need else 0
    spec = dict(family=family, task=data["task"], classes=data["classes"], seed=int(seed),
                n_features=int(data["X_train"].shape[1]), d_num=d_num, params=p)
    quantile = fit_quantile(data["X_train"], d_num, int(seed)) if (p["input"] == "quantile" and d_num) else None
    torch.manual_seed(int(seed))
    return model_class(family)(spec, data["X_train"], data["y_train"], quantile).to(nw.resolve_device(device))


def train(model: WideCBR2, y: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor, seed: int, epochs: int,
          patience: int, log_step=None) -> dict:
    """The training loop (module docstring) on the stored cases; ``X_val`` are grid rows (transformed here).
    Returns the record (best epoch, best validation scores, epochs run, history)."""
    p = model.spec["params"]
    dev = model.device
    Xin = model.cases_in
    y = y.to(dev)
    Xv, y_val = model.prep(X_val), y_val.to(dev)
    opt = make_optimizer(model, p)
    bias_opt = LazyBiasAdam(model.biases, p["lr_bias"]) if p["case_bias"] else None
    gen = torch.Generator().manual_seed(int(seed))
    n = model.case_count()
    mnca = p["sampling"] == "mnca"
    separate = p["encode"] == "separate"
    metric = p["stop_metric"]
    best_key, best_state, best_ep, best_scores, bad, history, ep = None, None, -1, None, 0, [], 0
    cuda = dev.type == "cuda"
    for ep in range(1, int(epochs) + 1):
        started = time.perf_counter()
        model.train()
        if mnca:
            batches = mnca_batches(n, gen)
        else:
            batches = torch.tensor_split(torch.randperm(n, generator=gen), max(1, math.ceil(n / int(p["batch_size"]))))
        tot, nb, skipped = 0.0, 0, 0
        for b in batches:
            if mnca:
                extra = mnca_extra(n, b, float(p["sample_rate"]), gen)
                if separate and model.encoder.has_batch_norm and len(extra) == 1:
                    extra = extra[:0]   # a one-row train-mode BatchNorm pass is undefined
                cand = torch.cat([b, extra])
            else:
                cand = nw.sample_candidates(n, float(p["sample_rate"]), gen)
            r = model.step_extras(step_retrieval(model, Xin, b, cand, queries_are_candidates=mnca))
            loss, sk = task_loss(model, r, y[b.to(dev)])
            skipped += sk
            if not torch.isfinite(loss):
                raise NonFiniteLoss(f"non-finite {model.spec['family']} training loss")
            opt.zero_grad()
            if bias_opt is not None:
                model.biases.grad = None
            loss.backward()
            opt.step()
            if bias_opt is not None:
                bias_opt.step(cand)
            tot += float(loss.detach())
            nb += 1
        sc = nw.val_scores(predict_in(model, Xv), y_val, model.task_type)
        if cuda:
            torch.cuda.synchronize(dev)
        rec = dict(epoch=ep, train_loss=tot / max(nb, 1), val_loss=sc["loss"], val_error=sc["error"], tau=model.tau,
                   train_queries_left_out=skipped, batches=nb, epoch_seconds=time.perf_counter() - started,
                   **model.epoch_extras())
        history.append(rec)
        if log_step is not None:
            log_step(ep, {k: v for k, v in rec.items() if k != "epoch"})
        key = nw.criterion_key(sc, metric)
        if nw.improved(key, best_key):
            best_key, best_ep, best_scores, bad = key, ep, sc, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad > int(patience):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return dict(best_epoch=best_ep, best_val=best_scores, stop_metric=metric, epochs_run=ep, history=history)


def fit(params: dict, data: dict, seed: int, epochs: int, patience: int, *, family: str = FAMILY, device=None,
        log_step=None):
    """Fit one candidate on the grid's train/validation dict (validation rows only score epochs and pick the best
    state). Returns the model (eval mode, on ``device``) and its info."""
    model = build(params, data, seed, device, family)
    started = time.perf_counter()
    record = train(model, data["y_train"], data["X_val"], data["y_val"], seed, epochs, patience, log_step=log_step)
    info = dict(spec=model.spec, device=str(model.device), fit_seconds=time.perf_counter() - started,
                parameter_count=int(sum(t.numel() for t in model.parameters())), **record)
    return model, info


@torch.no_grad()
def retrieval(model: WideCBR2, X: torch.Tensor, *, query_case_ids=None) -> dict:
    """Frozen retrieval for a reuse stage (as ``nnknn_wide.retrieval``; chunks of ``model.eval_rows()``)."""
    was = model.training
    model.eval()
    step = model.eval_rows()
    parts = []
    for s in range(0, X.shape[0], step):
        ids = None if query_case_ids is None else torch.as_tensor(query_case_ids).view(-1)[s:s + step]
        parts.append(model.retrieve(X[s:s + step], query_case_ids=ids))
    model.train(was)
    out = {k: torch.cat([p[k] for p in parts]) for k in ("weights", "distances", "scores", "query_features")}
    out.update(case_features=parts[0]["case_features"], case_indices=parts[0]["case_indices"])
    return out


def from_state(state: dict, device="cpu") -> WideCBR2:
    """Rebuild a trained model from a unit's ``model`` state (``{model_state, info}``), in eval mode on ``device``."""
    info, weights = state["info"], state["model_state"]
    spec = info["spec"]
    labels = weights["labels"]
    y = labels.argmax(1) if spec["task"] == "classification" else labels.view(-1)
    quantile = (weights["q_quantiles"].numpy(), weights["q_references"].numpy()) if "q_quantiles" in weights else None
    model = model_class(spec["family"])(spec, weights["cases"], y, quantile)
    model.load_state_dict(weights)
    model.eval()
    return model.to(torch.device(device))


# ----------------------------------------------------------------------------- parity with ModernNCA


@torch.no_grad()
def copy_from_modernnca(model: WideCBR2, net) -> None:
    """Copy the weights of a ``modernnca_baseline.ModernNCA`` network into a parity model (``parity_params``): PLR,
    encoder Linear, MLP blocks and the final BatchNorm (running statistics included)."""
    enc = model.encoder
    if (enc.plr is None) != (net.num_embeddings is None or net.d_num == 0):
        raise ValueError("PLR embeddings differ between the two models")
    if enc.plr is not None:
        enc.plr.load_state_dict(net.num_embeddings.state_dict())
    enc.linear.load_state_dict(net.encoder.state_dict())
    if net.n_blocks > 0:
        for mine, theirs in zip(enc.blocks, list(net.post_encoder)[:-1]):
            mine.load_state_dict(theirs.state_dict())
        enc.norm.load_state_dict(net.post_encoder[-1].state_dict())
    model._case_cache = None


# ----------------------------------------------------------------------------- nnknn_bea (DECLARATION section 16)

DELTA_ELEMENTS = 1 << 25   # members x rows x top-k x hidden width per adaptation chunk (fp32: 128 MB a tensor)


def adapt_width(p: dict) -> int:
    """The adaptation network's hidden width: ``adapt_frac`` x ``d_block`` (``dim`` for a plain block), at least 1."""
    return max(1, int(round(float(p["adapt_frac"]) * int(p["d_block"] or p["dim"]))))


class AdaptiveCBR(WideCBR2):
    """``nnknn_be`` with a learned adaptation step. For query q, member j and case i with encoder outputs h_q, h_i
    (member j's, the embeddings the be distance is computed on), ``delta(q, i)`` = Linear(H, out)(Dropout(ReLU(
    Linear(3 dim, H)([h_q - h_i, h_q, h_i])))), shared by the members; the last layer starts at zero. Member j's
    prediction is ``sum_i w_ji c_ji`` with c_ji = y_i + delta (regression, standardised target) or
    softmax(a onehot(y_i) + delta) (classification), where delta is computed for member j's top ``adapt_topk`` cases by
    w_ji and is 0 for the others; the model's prediction is the mean over the members, as in be.

    The first Linear acts on the concatenation, so it splits exactly into a query part and a case part:
    W [h_q - h_i; h_q; h_i] = (W_d + W_q) h_q + (W_c - W_d) h_i; only the [k, B, top-k, H] hidden layer is formed, in
    query chunks of at most ``DELTA_ELEMENTS`` elements, each under activation checkpointing while training (only the
    chunk's [k, b, out] correction is kept for the backward pass)."""

    def __init__(self, spec: dict, X_train: torch.Tensor, y_train: torch.Tensor, quantile=None) -> None:
        super().__init__(spec, X_train, y_train, quantile)
        p = self.spec["params"]
        dim, width, out = int(p["dim"]), adapt_width(p), int(self.labels.shape[1])
        self.delta = nn.Sequential(nn.Linear(3 * dim, width), nn.ReLU(), nn.Dropout(float(p["dropout"])),
                                   nn.Linear(width, out))
        nn.init.zeros_(self.delta[3].weight)
        nn.init.zeros_(self.delta[3].bias)
        self._mass = [0.0, 0]

    @property
    def topk(self) -> int:
        return int(self.spec["params"]["adapt_topk"])

    @property
    def scale(self) -> float:
        return float(self.spec["params"]["adapt_scale"])

    @property
    def classification(self) -> bool:
        return self.task_type == "classification"

    def adaptation_parameters(self) -> list:
        return list(self.delta.parameters())

    def base_contributions(self, labels: torch.Tensor) -> torch.Tensor:
        """[M, out] each case's contribution at delta = 0: y_i, or softmax(a onehot(y_i)) (off-class share
        exp(-a) / (1 + (C - 1) exp(-a)) <= 1e-7)."""
        return torch.softmax(self.scale * labels, dim=-1) if self.classification else labels

    def _parts(self, q: torch.Tensor, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(u [k, B, H], v [k, M, H]): the query and case parts of the first Linear on [h_q - h_i, h_q, h_i]."""
        lin = self.delta[0]
        d = q.shape[-1]
        wd, wq, wc = lin.weight[:, :d], lin.weight[:, d:2 * d], lin.weight[:, 2 * d:]
        return q @ (wd + wq).T + lin.bias, c @ (wc - wd).T

    def _adapted(self, u: torch.Tensor, v: torch.Tensor, idx: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """[k, b, K, out] adapted contributions c_ji of the cases ``idx`` [k, b, K] (indices into v's rows)."""
        k = idx.shape[0]
        hidden = u[:, :, None, :] + v[torch.arange(k, device=idx.device)[:, None, None], idx]
        delta = self.delta[3](self.delta[2](self.delta[1](hidden)))
        if not self.classification:
            return labels[idx] + delta
        return torch.softmax(self.scale * labels[idx] + delta, dim=-1)

    def _chunk_rows(self, k: int, K: int) -> int:
        return max(1, DELTA_ELEMENTS // max(1, k * K * int(self.delta[0].out_features)))

    def mixture(self, wk: torch.Tensor, q: torch.Tensor, c: torch.Tensor, labels: torch.Tensor) -> dict:
        """Member mixtures [k, B, out] of the attention ``wk`` [k, B, M] over cases with embeddings ``c`` [k, M, D] and
        labels [M, out], queries ``q`` [k, B, D]: ``wk @ c0`` plus, on each member's top-K, w (c_ji - c0_i).
        Returns dict(mixture, top_weights, top_index, mass = the share of the attention on the adapted cases)."""
        K = min(self.topk, wk.shape[-1])
        tw, idx = wk.topk(K, dim=-1)
        c0 = self.base_contributions(labels)
        u, v = self._parts(q, c)
        step = self._chunk_rows(wk.shape[0], K)
        grad = torch.is_grad_enabled() and self.training

        def corr(u_, idx_, tw_, v_):
            return (tw_[..., None] * (self._adapted(u_, v_, idx_, labels) - c0[idx_])).sum(-2)
        parts = []
        for s in range(0, wk.shape[1], step):
            args = (u[:, s:s + step], idx[:, s:s + step], tw[:, s:s + step], v)
            if grad:
                from torch.utils.checkpoint import checkpoint
                parts.append(checkpoint(corr, *args, use_reentrant=False))
            else:
                parts.append(corr(*args))
        mix = wk @ c0 + torch.cat(parts, dim=1)
        return dict(mixture=mix, top_weights=tw, top_index=idx, mass=tw.sum(-1))

    # -- training hooks

    def step_extras(self, r: dict) -> dict:
        m = self.mixture(r["weights"], r["query_features"], r["case_features"], self.labels[r["case_index"]])
        self._mass[0] += float(m["mass"].detach().mean())
        self._mass[1] += 1
        return dict(r, mixture=m["mixture"])

    def epoch_extras(self) -> dict:
        """``adapted_mass``: the mean share of each member's attention on its top-K (adapted) cases over the epoch's
        training steps."""
        total, n = self._mass
        self._mass = [0.0, 0]
        return dict(adapted_mass=total / n) if n else {}

    # -- retrieval and prediction

    def retrieve_in(self, Xin: torch.Tensor, query_case_ids=None, contributions: bool = False) -> dict:
        """be's retrieval plus ``prediction`` [B, out] (the mean of the member mixtures), ``adapted_mass`` [B] and,
        with ``contributions``, ``contributions`` [B, N, out]: case i's adapted contribution, the attention-weighted
        mean over the members of c_ji (y_i, or softmax(a onehot(y_i)), where no member adapts it or its mean weight is
        0), so that ``prediction = sum_i weights_i contributions_i`` exactly."""
        r = super().retrieve_in(Xin, query_case_ids)
        wk, q, c = r["member_weights"], r["member_query_features"], r["member_case_features"]
        m = self.mixture(wk, q, c, self.labels)
        r.update(prediction=m["mixture"].mean(0), adapted_mass=m["mass"].mean(0))
        if contributions:
            r["contributions"] = self._dense_contributions(wk, q, c, m["top_index"])
        return r

    def _dense_contributions(self, wk, q, c, idx) -> torch.Tensor:
        k, B, N = wk.shape
        c0 = self.base_contributions(self.labels)
        u, v = self._parts(q, c)
        step = self._chunk_rows(k, idx.shape[-1])
        num = wk.sum(0)[..., None] * c0[None]                                    # [B, N, out]
        for s in range(0, B, step):
            i = idx[:, s:s + step]
            w = wk[:, s:s + step].gather(-1, i)                                  # [k, b, K]
            d = w[..., None] * (self._adapted(u[:, s:s + step], v, i, self.labels) - c0[i])
            for j in range(k):
                num[s:s + step].scatter_add_(1, i[j][..., None].expand(-1, -1, d.shape[-1]), d[j])
        den = wk.sum(0)[..., None]
        return torch.where(den > 0, num / den.clamp_min(1e-30), c0[None].expand_as(num))

    def retrieve(self, X: torch.Tensor, *, query_case_ids=None, exclude_identical: bool = False,
                 distance_exclusion: bool = False, contributions: bool = False) -> dict:
        if exclude_identical or distance_exclusion:
            raise ValueError(f"{self.spec['family']} retrieval excludes by case id only")
        return self.retrieve_in(self.prep(X), query_case_ids, contributions)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.retrieve(X)["prediction"]

    def predict_rows(self, Xin: torch.Tensor) -> torch.Tensor:
        return self.retrieve_in(Xin)["prediction"]


def model_class(family: str) -> type:
    return AdaptiveCBR if family == BEA else WideCBR2
