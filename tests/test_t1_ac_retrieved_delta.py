"""Tests for retrieved case differences and the frozen OOF protocol."""
import numpy as np
import pytest
import torch

from model.t1 import ac_retrieved_delta as rd


def test_skew_is_antisymmetric_and_nonseparable():
    z = torch.tensor([[[0., 0., 0.]], [[0., 1., 0.]], [[0., 0., 1.]]])
    delta = rd.difference(z[:, None], z[None]).squeeze(-1)
    torch.testing.assert_close(delta, -delta.T)
    assert not delta.diagonal().count_nonzero()
    assert delta[0, 1] + delta[1, 2] + delta[2, 0] != 0


@pytest.mark.parametrize("cls", [False, True])
@pytest.mark.parametrize("rank", [0, 2])
def test_exact_all_case_aggregation(cls, rank):
    torch.manual_seed(82)
    c = 3 if cls else 1
    z = torch.randn(16, c, 1 + 2 * rank, dtype=torch.float64)
    q, i = z[:5], z[5:]
    w = torch.randn(len(q), len(i), dtype=torch.float64).softmax(1)
    y = torch.randn(len(i), c, dtype=torch.float64)
    if cls:
        y = y.softmax(1)
    expected = (w[:, :, None] * (y[None] + rd.difference(q[:, None], i[None]))).sum(1)
    actual = rd.aggregate(q, i, w, w @ y, cls)
    torch.testing.assert_close(actual, rd.projected(expected, cls))
    if cls:
        assert (actual >= 0).all()
        torch.testing.assert_close(actual.sum(1), torch.ones(5, dtype=actual.dtype))


def test_sampling_preserves_support_and_tail():
    g = torch.Generator().manual_seed(13)
    w = torch.tensor([[.0, .25, .0, .75], [.5, .0, .5, .0]])
    graph = rd.sample_graph(w, g)
    torch.testing.assert_close(torch.gather(w, 1, graph).gt(0), torch.ones_like(graph, dtype=torch.bool))
    assert (graph[0] == 1).sum() == rd.SETTINGS["strata"] // 4
    assert (graph[1] == 2).sum() == rd.SETTINGS["strata"] // 2
    with pytest.raises(ValueError, match="Invalid attention"):
        rd.sample_graph(w * 0., g)


def test_fold_boundary_and_reload():
    x = torch.arange(9).view(9, 1).float() / 10
    ids = torch.arange(9)[:, None].repeat(1, rd.SETTINGS["strata"])
    folds = torch.arange(9) % 3
    args = (folds, x, x, ids, x, False, 2, 19)
    with pytest.raises(ValueError, match="out-of-fold"):
        rd.fit(x, x, ids, *args)
    state = rd.fit(x, x, (ids + 1) % 9, *args)
    first, second = rd.restore(state, 1, 1), rd.restore(state, 1, 1)
    torch.testing.assert_close(first(x), second(x))
    assert 1 <= state["epoch"] <= rd.SETTINGS["max_steps"]


def test_mixing_never_overwrites_more_than_half_the_start():
    a = np.array([1., 2., 3.])
    b = a + 1
    assert rd.mixing(a, b, a) == 0
    assert rd.mixing(a, b, a - 1) == 0
    assert rd.mixing(a, b, b) == .5
