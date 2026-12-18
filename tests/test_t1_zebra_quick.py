"""Checks for the quick Zebra validation and matched audit comparison."""
import torch

from model.common.core import CoreConfig
from model.t1 import audit_ablate as audit
from tools import t1_zebra_quick as study


def test_zero_distance_is_eligible_in_the_audited_model():
    _, params = study.inputs("zebra")
    x = torch.tensor([[0., 0.], [0., 0.], [1e-9, 0.], [1., 1.]])
    y = torch.tensor([0, 0, 0, 1])
    cfg = CoreConfig(task_type="classification", **study.grid.nnknn_core_settings(params))
    spec = audit.make_spec(study.ID_ONLY, audit.family_switches(study.ID_ONLY), params, {}, cfg,
                           dict(X_train=x, y_train=y, task="classification", classes=2), 0)
    model = audit.build(x, y, cfg, 2, spec)
    assert spec["loo"] == "id" and spec["bias_penalty_active"] and spec["loss_active"]
    result = model.retrieve(x[1:2], query_case_ids=[1])
    assert (result["weights"] > 0).tolist() == [[True, False, True, True]]
    previous = model.retrieve(x[1:2], query_case_ids=[1], distance_exclusion=True)
    assert (previous["weights"] > 0).tolist() == [[False, False, False, True]]


def test_selection_uses_validation_only_and_holds_other_parameters_fixed():
    for name in study.TASKS:
        _, base = study.inputs(name)
        fits = [(dict(cid=study.config_id(p), params=p, wrong=1, loss=0.5), i)
                for i, p in enumerate(study.candidates(base))]
        assert len({row["cid"] for row, _ in fits}) == len(fits) == 32
        fits[6][0].update(wrong=0, loss=0.9)
        fits[7][0].update(loss=0.1)
        groups = study.selections(fits, base)
        assert groups["single"] == [fits[6]]
        assert [i for _, i in groups["top5"]] == [6, 7, 0, 1, 2]
        for sets in (4, 16, 32):
            params = groups[f"sets{sets}"][0][0]["params"]
            assert params == dict(base, tau=0.05, lr_case=0.05, lambda_case_bias=100.0,
                                  glocal_fw_set_num=sets)
