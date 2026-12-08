"""tools/t1_validity_checks.py (exploratory, our choice, not a PI decision): read-only fold accounting, tuning-budget
table and the pair-RF vs retrieval-only reconciliation, from configs and recorded summaries only."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("NNKNN_DEVICE", "cpu")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tools import t1_validity_checks as tvc  # noqa: E402

NEEDED = (tvc.SEED_AUDIT, tvc.PAIRRF_ROWS, tvc.MAIN_CELLS, tvc.MAIN_MD, tvc.DEDUP_COMP)


def test_outer_split_mapping_matches_data_py():
    # model/t1/data.py _load_raw: repeat, fold = (seed // folds) % repeats, seed % folds
    assert tvc.outer_split(50, 10, 3) == tvc.outer_split(20, 10, 3) == (6, 2)
    assert tvc.outer_split(51, 10, 3) == tvc.outer_split(21, 10, 3) == (7, 0)
    assert tvc.outer_split(52, 10, 3) == tvc.outer_split(22, 10, 3) == (7, 1)
    assert len({tvc.outer_split(s, 10, 3) for s in range(20, 50)}) == 30


def test_selection_validation_exposure():
    # random holdout: validation rows of dev seeds 20, 21 (val_frac 0.2 of all rows) -> 1 - 0.8^2 of any later test set
    assert abs(tvc.val_exposure_holdout(50, [20, 21]) - 0.36) < 1e-12
    # TabArena 10x3, rel_val 0.25: seed 50 = split (6,2) = seed 20's split (0) + seed 21 (7,0) other repeat (1/6)
    sel = [tvc.outer_split(s, 10, 3) for s in (20, 21)]
    assert abs(tvc.val_exposure_openml((6, 2), sel, 3) - 1 / 6) < 1e-12
    # seed 52 = (7,1): seed 21 (7,0) same repeat (0.25) and seed 20 other repeat (1/6)
    assert abs(tvc.val_exposure_openml((7, 1), sel, 3) - (1 - 0.75 * 5 / 6)) < 1e-12
    # a fresh split in another repeat: 1 - (5/6)^2, never zero
    assert abs(tvc.val_exposure_openml((2, 0), sel, 3) - (1 - (5 / 6) ** 2)) < 1e-12


def test_deep_merge_and_config_loader(tmp_path):
    (tmp_path / "b.yaml").write_text("seeds: [1, 2]\nsplits: {test_frac: 0.2, val_frac: 0.2}\n")
    (tmp_path / "c.yaml").write_text("base: b.yaml\nsplits: {val_frac: 0.1}\ndatasets:\n- {name: x, task_type: regression}\n")
    cfg = tvc.load_config(tmp_path / "c.yaml")
    assert cfg["seeds"] == [1, 2] and cfg["splits"] == {"test_frac": 0.2, "val_frac": 0.1}
    assert tvc.task_keys(cfg) == ["regression__x"]


@pytest.mark.skipif(not all(p.is_file() for p in NEEDED), reason="recorded summaries not in this checkout")
def test_full_run_writes_every_part_and_reproduces_the_recorded_numbers(tmp_path):
    assert tvc.main(["--out", str(tmp_path)]) == 0
    for name in ("fold_accounting.md", "seed_usage.csv", "tabarena_splits.csv", "tuning_budget.md", "reconcile.md",
                 "reconcile.json", "index.md"):
        assert (tmp_path / name).is_file(), name
    rec = json.loads((tmp_path / "reconcile.json").read_text())
    assert all(rec["checks"].values())
    assert rec["dedup"]["wtl"] == rec["weekly"]["wtl"] == "17/4/8"
    assert round(rec["dedup"]["gmr"], 3) == 0.811 and round(rec["weekly"]["gmr"], 3) == 0.786
    assert rec["dedup"]["holm_family_size"] == 7 and rec["weekly"]["holm_family_size"] == 3
    md = (tmp_path / "fold_accounting.md").read_text()
    assert "not a pi decision" in md.lower()
    assert "s and s + 30" in md or "s + 30" in md
    # fresh seeds are 'test fold never scored', not selection-clean; holdout tasks are not the clean ones
    assert "test fold never scored" in md and "selection-clean confirmation needs fresh tasks" in md
    assert "decision-clean" not in md and "never used for a decision" not in md
    assert "not significant" not in (tmp_path / "reconcile.md").read_text()
    # development-seed constants of tools are selection, not test
    rows = [r for r in tvc.tool_seed_usage(["t"]) if "DEV" in r["source"]]
    assert rows and all(r["key"] == "tool_development" for r in rows)


def test_missing_input_fails(monkeypatch, tmp_path):
    monkeypatch.setattr(tvc, "SEED_AUDIT", tmp_path / "nope.json")
    assert tvc.main(["--out", str(tmp_path / "o"), "--only", "folds"]) == 1
