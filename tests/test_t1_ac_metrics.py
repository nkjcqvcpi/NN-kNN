"""Integration of T1's ranking definitions with the AC-Audit evaluation path."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools import t1_ac_metrics as report


def test_ranks_use_pre_softmax_scores_and_all_cases(monkeypatch):
    monkeypatch.setattr(report.allcase_fix, "eval_rows", lambda *a, **kw: 1)
    train = torch.tensor([0] * 10 + [1, 1])
    queries = torch.tensor([[0.], [1.], [2.]])
    data = SimpleNamespace(X_test=queries, y_train=train, y_test=torch.tensor([1, 0, 2]),
                           task_type="classification")

    def retrieve(x):
        assert len(x) == 1
        # Rank 11 is the first relevant case for the first test query.
        return {"scores": torch.arange(12, 0, -1).float().view(1, -1)}

    model = SimpleNamespace(base=SimpleNamespace(feature_dim=1), spec={}, retrieve=retrieve)
    scores = report.score_rankings(model, data)
    assert scores["mrr"] == pytest.approx([1 / 11, 1, 0])
    assert scores["hits@10"] == pytest.approx([0, 1, 0])
    assert scores["precision@5"] == pytest.approx([0, 1, 0])
    assert scores["recall@5"][:2] == pytest.approx([0, .5])
    assert np.isnan(scores["recall@5"][2]) and np.isnan(scores["ndcg@10"][2])


def test_complete_macro_averages_and_missing_relevance(monkeypatch):
    tasks = ("classification__iris", "classification__zebra", "regression__car")
    monkeypatch.setattr(report.gap, "stems", lambda: tasks)
    rows = []
    for i, t in enumerate(tasks):
        for seed in report.sg.EVAL_SEEDS:
            metrics = dict(fixed_accuracy_pct=80 + i, fixed_em_pct=80 + i) if i < 2 else dict(fixed_rmse=.3)
            rows.append(dict(task=t, task_type=t.split("__")[0], seed=seed, queries=100 ** i,
                             mrr=.5 + .1 * i, **metrics, **{"recall@1__undefined": i, "recall@1": .1}))
    _, (cls, subset, reg) = report.aggregate(rows)
    assert cls["mrr"] == pytest.approx(.55)
    assert cls["fixed_accuracy_pct"] == cls["fixed_em_pct"] == 80.5
    assert subset["mrr"] == .5
    assert reg["recall@1__undefined"] == 6
    assert reg["fixed_rmse"] == pytest.approx(.3)
    assert "fixed_accuracy_pct" not in reg and "fixed_rmse" not in cls
    for incomplete in (rows[1:], rows + rows[:1]):
        with pytest.raises(ValueError, match="Missing or duplicate"):
            report.aggregate(incomplete)
