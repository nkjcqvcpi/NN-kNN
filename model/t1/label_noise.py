"""Label noise injected into the training labels of a real classification task (revise study ``revnoise_20261130``).

Exploratory, our choice, not a PI decision. The noise model is uniform symmetric flipping: ``k = floor(rate * n + 0.5)``
training rows are drawn uniformly without replacement and each gets a new label drawn uniformly from the other
``C - 1`` classes. The draw is seeded by ``(seed, round(rate * 1000), salt)`` only, so it is the same on every host and
independent of the global RNG (the core's training RNG is untouched).

Only ``y_train`` changes. Validation and test rows stay clean, so the core's early stopping (model selection) uses
clean validation labels; nothing in training reads ``case_truth`` or ``meta["true_labels"]``, which exist only for the
simulated reviewer and for scoring detection. ``T1Data.describe`` drops ``true_labels`` from the manifest.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

DEFAULT_SALT = 20261130


def noise_count(rate: float, n: int) -> int:
    """Number of flipped rows: ``floor(rate * n + 0.5)`` (half rounds up; our choice)."""
    if isinstance(rate, bool) or not 0.0 <= float(rate) < 1.0:
        raise ValueError(f"label noise rate must be in [0, 1), got {rate!r}")
    return int(np.floor(float(rate) * int(n) + 0.5))


def noise_rng(rate: float, seed: int, salt: int = DEFAULT_SALT) -> np.random.Generator:
    return np.random.default_rng([int(seed), int(round(float(rate) * 1000)), int(salt)])


def inject_label_noise(data, rate: float, seed: int, salt: int = DEFAULT_SALT):
    """A copy of ``data`` (T1Data) whose training labels carry uniform label noise; ``data`` itself is unchanged.

    Sets ``case_truth["corrupted"]`` (bool per training row), ``meta["true_labels"]`` (the clean training labels, a
    list) and ``meta["label_noise"]`` (rate, count, salt, noise model).
    """
    if data.task_type != "classification":
        raise ValueError("label noise is implemented for classification only")
    if data.case_truth and "corrupted" in data.case_truth:
        raise ValueError("the dataset already carries corrupted labels (synthetic generator); refusing to add noise")
    C = int(data.num_classes or int(data.y_train.max()) + 1)
    if C < 2:
        raise ValueError("label noise needs at least two classes")
    y_clean = data.y_train.detach().cpu().numpy().astype(np.int64).reshape(-1)
    n = len(y_clean)
    k = noise_count(rate, n)
    rng = noise_rng(rate, seed, salt)
    rows = np.sort(rng.choice(n, size=k, replace=False)) if k else np.zeros(0, dtype=np.int64)
    shift = rng.integers(1, C, size=k)
    y_noisy = y_clean.copy()
    y_noisy[rows] = (y_clean[rows] + shift) % C
    corrupted = np.zeros(n, dtype=bool)
    corrupted[rows] = True
    assert int((y_noisy != y_clean).sum()) == k
    meta = dict(data.meta)
    meta["true_labels"] = y_clean.tolist()
    meta["label_noise"] = {"rate": float(rate), "n_flipped": int(k), "n_train": int(n), "salt": int(salt),
                           "model": "uniform_other_class", "seeded_by": "(seed, round(rate*1000), salt)",
                           "applies_to": "train labels only; validation and test clean"}
    y_train = torch.as_tensor(y_noisy, dtype=data.y_train.dtype).to(data.y_train.device).view(data.y_train.shape)
    return dataclasses.replace(data, y_train=y_train, case_truth={**dict(data.case_truth), "corrupted": corrupted},
                               meta=meta)
