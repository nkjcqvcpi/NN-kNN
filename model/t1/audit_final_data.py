"""Full training streams paired with the 29 AC-Audit reference splits."""
from __future__ import annotations

import math

from model.t1.data import T1Data


def load(task: str, seed: int) -> T1Data:
    """Remove only max_train, fitting the original preprocessing on the full train split.

    Validation, test and maintenance rows must retain their reference order.
    Round 7 also recorded the expected training sizes on seeds 50–52.
    """
    from tools import t1_sota_gap as data_api, t1_sota_stage2 as stage

    seed = int(seed)
    reference = data_api.load_data(task, seed)
    cap = stage.cap_of(task)
    if cap is None:
        return reference
    # A smaller training stream already contains all rows. At equality we
    # must reconstruct it, since the reference alone cannot tell if rows fell out.
    data = reference if len(reference.y_train) < cap else stage.load_full(task, seed)
    # Checks ordered holdouts, train subset and declared sizes against the
    # memoized reference. load_full removes max_train from a copy of the options.
    stage.full_record(task, seed, data)
    return data


def scale(data: T1Data, reference: T1Data) -> float:
    """Multiplier for residuals or RMSE in reference units. For MSE use its square."""
    if (data.name, data.task_type, data.meta["split_seed"]) != (
            reference.name, reference.task_type, reference.meta["split_seed"]):
        raise ValueError("Expected the same task and split seed for the reference")
    if data.task_type == "classification":
        return 1.0
    if data.y_scale is None or reference.y_scale is None:
        raise ValueError("Both regression splits need training target scales")
    sd, ref_sd = float(data.y_scale[1]), float(reference.y_scale[1])
    if not all(math.isfinite(x) and x > 0 for x in (sd, ref_sd)):
        raise ValueError("Expected finite, positive training target scales")
    return sd / ref_sd
