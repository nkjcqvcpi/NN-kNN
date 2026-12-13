"""All-case case-based predictor with a learned wide encoder in front of the distance (``tools/t1_grid_search.py`` family
``nnknn_wide``; Stage 1 arm S1-1 of the 2026-12-13 SOTA-gap plan, study sota_gap_20261213_r760).

Exploratory, our choice, not a PI decision (configs/t1/sota_gap_20261213/DECLARATION.md, plan
reports/2026-12-13-nnknn-vs-sota-diagnosis.md section 4.2). Opt-in: only a config or a Stage 1 job that names
``nnknn_wide`` reaches this module; every other family, every finished unit and every Table 1 code path are unchanged
and never import it. model/nnknn_model.py and model/common/core.py are not used here at all.

The prediction is the attention-weighted combination of the stored cases' labels, as in the all-case core:

* encoder ``e``: optional PLR-lite embeddings of the leading numeric columns (``modernnca_baseline.PLREmbeddings``,
  lite branch; the one-hot block passes unchanged), ``Linear(d_in', dim)``, ``n_blocks`` blocks
  ``BatchNorm -> Linear(dim, dim) -> ReLU -> Dropout``, a final ``BatchNorm``;
* distance ``d_i(q) = ||e(q) - e(c_i)||_2`` from one matrix product (``|q|^2 + |c|^2 - 2 q c^T``, clamped at
  ``DIST_EPS`` before the square root); no [B, N, D] tensor is formed;
* score ``z_i = b_i - d_i`` (``b`` the per-case bias, a parameter when ``case_bias`` is on, else zeros);
* attention ``w = softmax(z / tau)`` over the eligible cases; ``tau`` fixed or learned (``learn_tau``: a log-scale
  parameter initialised at the configured value);
* output: classification ``p(c | q) = sum_i w_i [y_i = c]`` (a distribution: w sums to 1, labels are one-hot);
  regression ``y_hat = sum_i w_i y_i`` (inside the range of the stored labels).

Training: queries are batches of training rows; candidates are all stored cases or a uniform sample of
``sample_rate`` of them, drawn anew per batch; the query's own case is never eligible (leave-one-out by case id; a
sampled candidate set may or may not contain it, and when it does it is masked). Loss: classification
``-log sum_{i eligible, y_i = y} w_i`` (exact log space; a query with no eligible case of its class carries no gradient
and is counted), regression MSE. AdamW (encoder: ``lr``, ``weight_decay``; per-case biases: ``lr_bias``, no decay;
log temperature: ``lr``, no decay). Early stopping on the validation rows by ``stop_metric`` (``loss``: log loss of
the class mass clipped at 1e-12 / MSE; ``error``: error rate / RMSE, ties broken by the loss); the best state is
restored. The whole training set, the validation rows and the model sit on one device (``device``; default
``$NNKNN_DEVICE``, else cpu).

Retrieval interface (``retrieve``; ``base`` is the model itself): the names ``allcase_pair_adapter.build_context``
(``retrieve(x, exclude_identical=False, query_case_ids=ids)``, ``cases``, ``labels``, ``case_ids``) and the
explanation and deletion tools (``base.case_count()``, ``base.feature_dim``, ``base.labels``, ``base.biases``,
``base.tau``, ``base.task_type``; ``scores`` z with ``weights = softmax(scores / tau)``, ``distances``) read, so the
pair random-forest adapter and the deletion tests run on it unchanged.
"""
from __future__ import annotations

import copy
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model.t1.modernnca_baseline import PLREmbeddings

FAMILY = "nnknn_wide"
FAMILIES = (FAMILY,)
PLR_KEYS = ("n_frequencies", "frequency_scale", "d_embedding")
PARAMETERS = frozenset({"plr", *PLR_KEYS, "dim", "n_blocks", "dropout", "lr", "weight_decay", "tau", "learn_tau",
                        "case_bias", "lr_bias", "sample_rate", "batch_size", "stop_metric"})
STOP_METRICS = ("loss", "error")
DIST_EPS = 1e-12      # squared-distance floor before the square root (finite gradient at a duplicate)
PROB_CLIP = 1e-12     # validation log loss: probabilities clipped as the grid's numeric_metrics
EVAL_ROWS = 1024      # query rows per evaluation chunk ([rows, N] matrices only)
MIN_CANDIDATES = 2    # a sampled candidate set holds at least two cases, so every query has an eligible one


class NonFiniteLoss(ValueError):
    """A training step produced a non-finite loss (the configuration diverged)."""


# ----------------------------------------------------------------------------- parameters


def _is_int(v) -> bool:
    return isinstance(v, (int, np.integer)) and not isinstance(v, bool)


def check_parameters(params: dict) -> dict:
    """The candidate's parameters, validated: exactly ``PARAMETERS``; PLR keys set iff ``plr``; ``lr_bias`` set iff
    ``case_bias``."""
    if set(params) != PARAMETERS:
        raise ValueError(f"{FAMILY} parameters must be exactly {sorted(PARAMETERS)}, got {sorted(params)}")
    p = dict(params)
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
    if not (_is_int(p["batch_size"]) and p["batch_size"] >= 1):
        raise ValueError("batch_size must be a positive int")
    if p["stop_metric"] not in STOP_METRICS:
        raise ValueError(f"stop_metric must be one of {STOP_METRICS}")
    return p


def resolve_device(device=None) -> torch.device:
    """``device`` (a name or torch.device), else ``$NNKNN_DEVICE``, else cpu; 'auto' = cuda when available."""
    name = str(device) if device is not None else os.environ.get("NNKNN_DEVICE", "cpu")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device cuda requested but no CUDA device is visible")
    return dev


# ----------------------------------------------------------------------------- the model


class Encoder(nn.Module):
    """PLR-lite on the ``d_num`` leading columns (when ``plr``) -> Linear(., dim) -> n_blocks x (BN, Linear, ReLU,
    Dropout) -> BN."""

    def __init__(self, d_in: int, d_num: int, p: dict) -> None:
        super().__init__()
        self.d_num = int(d_num) if p["plr"] else 0
        if self.d_num > 0:
            self.plr = PLREmbeddings(self.d_num, int(p["n_frequencies"]), float(p["frequency_scale"]),
                                     int(p["d_embedding"]), lite=True)
            width = self.d_num * int(p["d_embedding"]) + d_in - self.d_num
        else:
            self.plr = None
            width = d_in
        dim = int(p["dim"])
        self.linear = nn.Linear(width, dim)
        self.blocks = nn.ModuleList([nn.Sequential(nn.BatchNorm1d(dim), nn.Linear(dim, dim), nn.ReLU(),
                                                   nn.Dropout(float(p["dropout"])))
                                     for _ in range(int(p["n_blocks"]))])
        self.norm = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.plr is not None:
            x = torch.cat([self.plr(x[:, :self.d_num]).flatten(1), x[:, self.d_num:]], dim=1)
        x = self.linear(x)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


def pairwise_distances(q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """[B, N] Euclidean distances from one matrix product: sqrt(clamp(|q|^2 + |c|^2 - 2 q c^T, DIST_EPS))."""
    d2 = (q * q).sum(1, keepdim=True) + (c * c).sum(1)[None, :] - 2.0 * (q @ c.T)
    return torch.sqrt(d2.clamp_min(DIST_EPS))


class WideCBR(nn.Module):
    """The stored cases (training rows in order, ``cases``), their labels (one-hot [N, C] or [N, 1]), the encoder, the
    per-case biases and the temperature. ``state_dict`` plus ``info['spec']`` is everything prediction needs."""

    def __init__(self, spec: dict, X_train: torch.Tensor, y_train: torch.Tensor) -> None:
        super().__init__()
        self.spec = dict(spec)
        p = self.spec["params"]
        n = int(X_train.shape[0])
        if n < 2:
            raise ValueError(f"{FAMILY} needs at least two stored cases")
        self.register_buffer("cases", X_train.detach().float().clone())
        if self.spec["task"] == "classification":
            labels = F.one_hot(y_train.long().view(-1), int(self.spec["classes"])).float()
        else:
            labels = y_train.detach().float().view(-1, 1).clone()
        self.register_buffer("labels", labels)
        self.register_buffer("case_ids", torch.arange(n))
        self.encoder = Encoder(int(X_train.shape[1]), int(self.spec["d_num"]), p)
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
    def base(self) -> "WideCBR":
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

    def case_count(self) -> int:
        return int(self.cases.shape[0])

    def _invalidate_case_cache(self) -> None:
        self._case_cache = None

    def train(self, mode: bool = True):
        self._case_cache = None
        return super().train(mode)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        self._case_cache = None
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @property
    def device(self) -> torch.device:
        return self.cases.device

    # -- retrieval

    def case_embeddings(self) -> torch.Tensor:
        """e(c) of every stored case; cached in eval mode without gradient (cleared by train(), load_state_dict)."""
        if self.training or torch.is_grad_enabled():
            return self.encoder(self.cases)
        if self._case_cache is None:
            self._case_cache = self.encoder(self.cases)
        return self._case_cache

    def temperature(self) -> torch.Tensor:
        return self.log_tau.exp()

    def retrieve(self, X: torch.Tensor, *, query_case_ids=None, exclude_identical: bool = False,
                 distance_exclusion: bool = False) -> dict:
        """Retrieval over every stored case: ``scores`` z = b - d, ``distances`` d, ``weights`` softmax(z / tau) over
        the eligible cases (the query's own case excluded when ``query_case_ids`` names it), ``excluded`` (None or
        [B, N]), ``query_features`` e(q), ``case_features`` e(c), ``case_indices``. Queries are moved to the model's
        device; outputs stay there."""
        if exclude_identical or distance_exclusion:
            raise ValueError(f"{FAMILY} retrieval excludes by case id only")
        X = X.to(self.device, dtype=torch.float32)
        n = self.case_count()
        idx = torch.arange(n, device=self.device)
        q = self.encoder(X)
        c = self.case_embeddings()
        d = pairwise_distances(q, c)
        excluded = None
        if query_case_ids is not None:
            qids = torch.as_tensor(query_case_ids, device=self.device).view(-1)
            if qids.numel() != X.shape[0]:
                raise ValueError("query_case_ids must have one ID per query")
            excluded = qids[:, None] == self.case_ids[None, :]
        z = self.biases[None, :] - d
        s = z / self.temperature()   # scaled before masking: no inf * 0 in the temperature's gradient
        w = torch.softmax(s if excluded is None else s.masked_fill(excluded, float("-inf")), dim=1)
        return dict(scores=z, distances=d, weights=w, excluded=excluded, query_features=q, case_features=c,
                    case_indices=idx)

    def aggregate(self, w: torch.Tensor, case_index: torch.Tensor | None = None) -> torch.Tensor:
        """Class mass [B, C] or value [B, 1] of the weights ``w`` over the cases ``case_index`` (default all)."""
        labels = self.labels if case_index is None else self.labels[case_index]
        return w @ labels

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.aggregate(self.retrieve(X)["weights"])

    @torch.no_grad()
    def top_cases(self, X: torch.Tensor, k: int, *, query_case_ids=None) -> tuple[torch.Tensor, torch.Tensor]:
        """(weights [B, k], case indices [B, k]) of the k highest-attention cases (the explanation)."""
        r = self.retrieve(X, query_case_ids=query_case_ids)
        return r["weights"].topk(min(int(k), self.case_count()), dim=1)


# ----------------------------------------------------------------------------- training pieces


def sample_candidates(n: int, rate: float, generator: torch.Generator) -> torch.Tensor:
    """Sorted candidate case indices of one batch: all ``n`` cases at rate 1, else a uniform sample of
    ``max(MIN_CANDIDATES, round(rate * n))`` cases (CPU generator)."""
    if rate >= 1.0:
        return torch.arange(n)
    m = min(n, max(MIN_CANDIDATES, int(round(rate * n))))
    return torch.randperm(n, generator=generator)[:m].sort().values


def training_retrieval(model: WideCBR, X: torch.Tensor, batch: torch.Tensor, cand: torch.Tensor) -> dict:
    """One training step's retrieval: the batch rows (training rows ``batch``) against the candidate cases ``cand``,
    encoded in one pass (train-mode batch norm over both); ``excluded`` [B, M] marks each query's own case."""
    dev = model.device
    batch, cand = batch.to(dev), cand.to(dev)
    e = model.encoder(X[torch.cat([batch, cand])])
    q, c = e[: len(batch)], e[len(batch):]
    d = pairwise_distances(q, c)
    excluded = batch[:, None] == model.case_ids[cand][None, :]
    z = model.biases[cand][None, :] - d
    logits = (z / model.temperature()).masked_fill(excluded, float("-inf"))
    return dict(scores=z, distances=d, logits=logits, weights=torch.softmax(logits, dim=1), excluded=excluded,
                case_index=cand)


def task_loss(model: WideCBR, r: dict, y: torch.Tensor) -> tuple[torch.Tensor, int]:
    """(loss, queries left out). Classification: mean over the queries with an eligible case of their class of
    ``-logsumexp(log_softmax(logits)[same class])``; regression: MSE of the weighted label."""
    cand = r["case_index"]
    if model.task_type != "classification":
        pred = model.aggregate(r["weights"], cand).view(-1)
        return torch.mean((pred - y.float().view(-1)) ** 2), 0
    same = model.labels[cand].argmax(1)[None, :] == y.long().view(-1, 1)
    eligible = same & ~r["excluded"]
    rows = eligible.any(1)
    skipped = int((~rows).sum())
    if not bool(rows.any()):
        return r["logits"].masked_fill(r["excluded"], 0.0).sum() * 0.0, skipped
    log_w = torch.log_softmax(r["logits"][rows], dim=1)
    nll = -torch.logsumexp(log_w.masked_fill(~eligible[rows], float("-inf")), dim=1)
    return nll.mean(), skipped


@torch.no_grad()
def predict_tensor(model: WideCBR, X: torch.Tensor) -> torch.Tensor:
    was = model.training
    model.eval()
    out = torch.cat([model(X[s:s + EVAL_ROWS]) for s in range(0, X.shape[0], EVAL_ROWS)])
    model.train(was)
    return out


@torch.no_grad()
def predict(model: WideCBR, X: torch.Tensor) -> np.ndarray:
    """The grid's prediction: probabilities [n, C] or values [n, 1]."""
    return predict_tensor(model, X).detach().cpu().numpy()


def val_scores(pred: torch.Tensor, y: torch.Tensor, task: str) -> dict:
    """``loss`` (log loss of the class mass clipped at 1e-12 and renormalised / MSE), ``error`` (error rate / RMSE)."""
    if task == "classification":
        p = pred.double().clamp_min(PROB_CLIP)
        p = p / p.sum(1, keepdim=True)
        yt = y.long().view(-1).to(p.device)
        return dict(loss=float(-torch.log(p[torch.arange(len(yt), device=p.device), yt]).mean()),
                    error=float((p.argmax(1) != yt).double().mean()))
    mse = float(((pred.double().view(-1) - y.double().view(-1).to(pred.device)) ** 2).mean())
    return dict(loss=mse, error=math.sqrt(mse))


def criterion_key(scores: dict, metric: str) -> tuple:
    return (scores["loss"],) if metric == "loss" else (scores["error"], scores["loss"])


def improved(new: tuple, best: tuple | None) -> bool:
    """Lexicographic improvement with tolerances (1e-12 on an error, 1e-9 on a loss)."""
    if best is None:
        return True
    for i, (a, b) in enumerate(zip(new, best)):
        tol = 1e-9 if i == len(new) - 1 else 1e-12
        if a < b - tol:
            return True
        if a > b + tol:
            return False
    return False


def make_optimizer(model: WideCBR, p: dict) -> torch.optim.Optimizer:
    groups = [dict(params=list(model.encoder.parameters()), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]),
                   name="encoder")]
    if p["case_bias"]:
        groups.append(dict(params=[model.biases], lr=float(p["lr_bias"]), weight_decay=0.0, name="case_bias"))
    if p["learn_tau"]:
        groups.append(dict(params=[model.log_tau], lr=float(p["lr"]), weight_decay=0.0, name="tau"))
    return torch.optim.AdamW(groups)


def build(params: dict, data: dict, seed: int, device=None) -> WideCBR:
    p = check_parameters(params)
    d_num = int(data.get("numeric_columns", 0)) if p["plr"] else 0
    if p["plr"] and "numeric_columns" not in data:
        raise ValueError(f"{FAMILY} with plr needs data['numeric_columns'] (the leading numeric columns)")
    spec = dict(family=FAMILY, task=data["task"], classes=data["classes"], seed=int(seed),
                n_features=int(data["X_train"].shape[1]), d_num=d_num, params=p)
    torch.manual_seed(int(seed))
    return WideCBR(spec, data["X_train"], data["y_train"]).to(resolve_device(device))


def train(model: WideCBR, X: torch.Tensor, y: torch.Tensor, X_val: torch.Tensor, y_val: torch.Tensor, seed: int,
          epochs: int, patience: int, log_step=None) -> tuple[torch.optim.Optimizer, dict]:
    """The training loop (module docstring). ``log_step(epoch, values)`` (optional) receives each epoch's numbers.
    Returns the optimizer and the record (best epoch, best validation scores, epochs run, history)."""
    p = model.spec["params"]
    dev = model.device
    X, y = X.to(dev, dtype=torch.float32), y.to(dev)
    X_val, y_val = X_val.to(dev, dtype=torch.float32), y_val.to(dev)
    opt = make_optimizer(model, p)
    gen = torch.Generator().manual_seed(int(seed))
    n = X.shape[0]
    bs = min(int(p["batch_size"]), n)
    metric = p["stop_metric"]
    best_key, best_state, best_opt, best_ep, best_scores, bad, history, ep = None, None, None, -1, None, 0, [], 0
    cuda = dev.type == "cuda"
    for ep in range(1, int(epochs) + 1):
        started = time.perf_counter()
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot, nb, skipped = 0.0, 0, 0
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            cand = sample_candidates(n, float(p["sample_rate"]), gen)
            r = training_retrieval(model, X, b, cand)
            loss, sk = task_loss(model, r, y[b.to(dev)])
            skipped += sk
            if not torch.isfinite(loss):
                raise NonFiniteLoss(f"non-finite {FAMILY} training loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.detach())
            nb += 1
        sc = val_scores(predict_tensor(model, X_val), y_val, model.task_type)
        if cuda:
            torch.cuda.synchronize(dev)
        rec = dict(epoch=ep, train_loss=tot / max(nb, 1), val_loss=sc["loss"], val_error=sc["error"], tau=model.tau,
                   train_queries_left_out=skipped, batches=nb, epoch_seconds=time.perf_counter() - started)
        history.append(rec)
        if log_step is not None:
            log_step(ep, {k: v for k, v in rec.items() if k != "epoch"})
        key = criterion_key(sc, metric)
        if improved(key, best_key):
            best_key, best_ep, best_scores, bad = key, ep, sc, 0
            best_state, best_opt = copy.deepcopy(model.state_dict()), copy.deepcopy(opt.state_dict())
        else:
            bad += 1
            if bad > int(patience):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
        opt.load_state_dict(best_opt)
    model.eval()
    return opt, dict(best_epoch=best_ep, best_val=best_scores, stop_metric=metric, epochs_run=ep, history=history)


def fit(params: dict, data: dict, seed: int, epochs: int, patience: int, *, device=None, log_step=None):
    """Fit one candidate on the grid's train/validation dict (validation rows only score epochs and pick the best
    state). Returns the model (eval mode, on ``device``) and its info."""
    model = build(params, data, seed, device)
    started = time.perf_counter()
    opt, record = train(model, data["X_train"], data["y_train"], data["X_val"], data["y_val"], seed, epochs, patience,
                        log_step=log_step)
    info = dict(spec=model.spec, device=str(model.device), fit_seconds=time.perf_counter() - started,
                optimizer_state=opt.state_dict(), parameter_count=int(sum(t.numel() for t in model.parameters())),
                **record)
    return model, info


@torch.no_grad()
def retrieval(model: WideCBR, X: torch.Tensor, *, query_case_ids=None) -> dict:
    """Frozen retrieval for a reuse stage: ``weights`` [B, N] over the stored cases in order, ``distances``,
    ``scores``, ``query_features``, ``case_features``, ``case_indices`` (chunks of ``EVAL_ROWS``; on the model's
    device). Training rows as queries: pass ``query_case_ids`` (their row index) for leave-one-out."""
    was = model.training
    model.eval()
    parts = []
    for s in range(0, X.shape[0], EVAL_ROWS):
        ids = None if query_case_ids is None else torch.as_tensor(query_case_ids).view(-1)[s:s + EVAL_ROWS]
        parts.append(model.retrieve(X[s:s + EVAL_ROWS], query_case_ids=ids))
    model.train(was)
    out = {k: torch.cat([p[k] for p in parts]) for k in ("weights", "distances", "scores", "query_features")}
    out.update(case_features=parts[0]["case_features"], case_indices=parts[0]["case_indices"])
    return out


def from_state(state: dict, device="cpu") -> WideCBR:
    """Rebuild a trained model from a unit's ``model`` state (``{model_state, info}``), in eval mode on ``device``."""
    info, weights = state["info"], state["model_state"]
    spec = info["spec"]
    labels = weights["labels"]
    y = labels.argmax(1) if spec["task"] == "classification" else labels.view(-1)
    model = WideCBR(spec, weights["cases"], y)
    model.load_state_dict(weights)
    model.eval()
    return model.to(torch.device(device))
