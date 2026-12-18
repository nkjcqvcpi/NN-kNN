from types import SimpleNamespace

import pytest
import torch

from tools import t1_ac_search as search


@pytest.mark.parametrize("name,count", [("wine", 37), ("yacht", 36)])
def test_matched_search(name, count):
    _, bases = search.inputs(name)
    common = []
    for arm in search.FAMILIES:
        grid = list(search.candidates(bases, arm))
        assert grid[0] == bases[arm]
        assert {p["lr_case"] for p in grid} == {0.01, 0.05, 0.1}
        assert {p["glocal_fw_set_num"] for p in grid} == {1, 4, 16}
        common.append({tuple(p[k] for k in sorted(search.ac.BASE_PARAMETERS)) for p in grid})
        assert len(common[-1]) == len(grid) == count
    assert common[0] == common[1]
    switches = search.audit.family_switches(search.FAMILIES["ac_audit"])
    assert switches == dict(search.audit.ALL, loo="id")


@pytest.mark.parametrize("name,count", [("breast_cancer", 14), ("energy_efficiency", 13), ("body_fat", 12)])
def test_followup_matches_shared_settings_and_selects_before_testing(name, count):
    _, bases = search.inputs(name)
    fits = {}
    for arm in search.FAMILIES:
        grid = list(search.candidates(bases, arm, compact=True))
        assert grid[0] == bases[arm]
        assert len({search.config_id(p) for p in grid}) == len(grid) == count
        target = 4 if arm == "ac" else 16
        fits[arm] = [(dict(params=p, error=abs(p["glocal_fw_set_num"]-target), loss=i), i)
                     for i, p in enumerate(grid)]
    groups = search.selections(fits, paired=True)
    for source, matched in (("ac_reference", "ac_audit_at_ac_reference"),
                            ("ac_single", "ac_audit_at_ac_single"),
                            ("ac_audit_single", "ac_at_ac_audit_single")):
        p, q = (groups[key][0][0]["params"] for key in (source, matched))
        assert all(p[k] == q[k] for k in search.ac.BASE_PARAMETERS)
        assert ("lambda_case_bias" in p) != ("lambda_case_bias" in q)
    fits["ac"].pop()
    with pytest.raises(ValueError, match="Unmatched"):
        search.selections(fits, paired=True)


def test_selection_uses_validation_and_respects_restricted_grids():
    _, bases = search.inputs("wine")
    candidates = [dict(params=p, error=0.5, loss=0.5) for p in search.candidates(bases, "ac_audit")]
    candidates[-2].update(error=0.0, loss=0.1)
    candidates[2].update(error=0.0, loss=0.2)
    groups = search.selections({"ac_audit": [(row, i) for i, row in enumerate(candidates)]})
    assert groups["ac_audit_single"][0][0] == candidates[-2]
    assert groups["ac_audit_one_set"][0][0] == candidates[2]
    restricted = groups["ac_audit_rate_sets"][0][0]["params"]
    assert (restricted["representation"], restricted["tau"]) == ("mlp", 0.5)
    assert len(groups["ac_audit_top5"]) == 5


@pytest.mark.parametrize("name", [*search.ORIGINAL, *search.FOLLOWUP])
def test_unit_roundtrip_without_retraining(name, tmp_path, monkeypatch):
    root = tmp_path / "runs"
    root.mkdir()
    monkeypatch.setenv("NNKNN_RUNS", str(root))
    monkeypatch.setattr(search, "EPOCHS", 2)
    monkeypatch.setattr(search.grid, "current_source", lambda: "test")
    loader, bases = search.inputs(name)
    task = search.TASKS[name]
    x = torch.randn((40, 4), generator=torch.Generator().manual_seed(3))
    cls = task == "classification"
    y = torch.arange(len(x)) % 2 if cls else x[:, 0]
    full = SimpleNamespace(task_type=task, num_classes=2 if cls else None,
                           y_scale=None if cls else (0., 1.), meta={"split_indices": {"train": list(range(24))}},
                           X_train=x[:24], y_train=y[:24], X_val=x[24:32], y_val=y[24:32],
                           X_test=x[32:], y_test=y[32:])

    def data(seed):
        return full

    data.definition = dict(loader.definition, synthetic=True)
    fits = {}
    for arm in search.FAMILIES:
        params = dict(bases[arm], tau=0.5, glocal_fw_set_num=1)
        fits[arm] = [search.trial("toy", data, name, 50, params, arm, fit=True)]
    first = search.score("toy", name, 50, data, fits)
    monkeypatch.setattr(search.grid, "fit_candidate", lambda *a, **kw: pytest.fail("retrained"))
    for arm, items in fits.items():
        assert search.trial("toy", data, name, 50, items[0][0]["params"], arm, fit=True) == items[0]
    assert search.score("toy", name, 50, data, fits) == first
