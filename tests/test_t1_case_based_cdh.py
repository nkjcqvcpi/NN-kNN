import copy

import pytest
import torch

from model.nnknn_model import GlocalFeatureWeight, NN_KNN_Model
from model.t1 import case_based_cdh
from model.t1.case_based_cdh import CaseBasedCDH


def retrieval_model(x, y, task, *, k=1):
    return NN_KNN_Model(
        x, y, task_type=task, glocal_weightor=GlocalFeatureWeight(x.shape[1], 1),
        glocal_fw_set_num=1, top_k=k, pre_topk_mask=True, bias_manual_set=True,
        bias_manual_value=0., sampling_cases_flag=False, case_score_mode="neg_distance",
    ).cpu()


def test_both_tiers_use_dense_softmax_and_signed_differences():
    x = torch.tensor([[0.], [1.], [3.], [4.]])
    retrieval = retrieval_model(x, 2 * x, "regression")
    model = CaseBasedCDH(retrieval, metric="fixed", tau=.25)
    query = torch.tensor([[-1.], [5.]])
    result = model(query, trace=True)
    source, destination = model.pair_case_ids.unbind(dim=1)
    torch.testing.assert_close(model.adaptation.cases, x[destination] - x[source])
    torch.testing.assert_close(model.adaptation.labels, 2 * (x[destination] - x[source]))
    assert not model.retrieval.config["pre_topk_mask"]
    assert not model.adaptation.config["pre_topk_mask"]
    differences = query - x.T
    anchor_weights = torch.softmax(-differences.abs(), dim=-1)
    pair_distances = (differences[..., None] - model.adaptation.cases.T).abs()
    pair_weights = torch.softmax(-pair_distances / .25, dim=-1)
    assert pair_weights.shape[-1] > 8
    torch.testing.assert_close(result["anchor_weights"], anchor_weights)
    torch.testing.assert_close(result["pair_weights"], pair_weights)
    assert (result["anchor_weights"] > 0).all()
    assert (result["pair_weights"] > 0).all()
    expected_pre = anchor_weights @ (2 * x)
    expected_shift = (anchor_weights * (pair_weights @ model.adaptation.labels).squeeze(-1)).sum(1, keepdim=True)
    torch.testing.assert_close(result["p0"], expected_pre)
    torch.testing.assert_close(result["final"], expected_pre + expected_shift)
    assert expected_shift[0] < 0 < expected_shift[1]
    assert model.adaptation.nn_cdh is None

    # Checkpoints from the first pilot can still carry the old configuration.
    model.retrieval.config["pre_topk_mask"] = True
    model.adaptation.config["pre_topk_mask"] = True
    restored = copy.deepcopy(model)
    torch.testing.assert_close(restored(query)["final"], result["final"])


@pytest.mark.parametrize("metric", ("shared", "independent"))
def test_training_masks_both_pair_endpoints_and_respects_weight_sharing(metric, monkeypatch):
    monkeypatch.setattr(case_based_cdh, "_DISTANCE_CHUNK_ELEMENTS", 60)
    x = torch.tensor([[0., 0.], [1., 1.], [2., 0.], [3., 1.], [4., 2.], [5., 0.]])
    y = torch.tensor([[0.], [1.], [-2.], [7.], [12.], [4.]])
    retrieval = retrieval_model(x, y, "regression", k=3)
    model = CaseBasedCDH(retrieval, metric=metric).train()
    ids = torch.tensor([1, 3])
    result = model(x[ids], query_case_ids=ids, trace=True)
    used = result["pair_rows"][result["pair_weights"] > 0]
    assert len(used) > 0
    assert not torch.isin(model.pair_case_ids[used], ids).any()
    used_anchors = result["anchor_ids"].masked_fill(result["anchor_weights"] == 0, -1)
    assert not (used_anchors == ids[:, None]).any()
    allowed_pairs = ~torch.isin(model.pair_case_ids, ids).any(dim=1)
    active_anchors = result["anchor_weights"] > 0
    positive_pair_weights = result["pair_weights"][active_anchors] > 0
    assert torch.equal(positive_pair_weights, allowed_pairs.expand_as(positive_pair_weights))
    assert (active_anchors.sum(dim=1) == len(x) - 1).all()

    weightor = model.adaptation.glocal_weightor
    assert (weightor is retrieval.glocal_weightor) == (metric == "shared")
    assert not retrieval.training
    result["final"].square().mean().backward()
    assert all(parameter.grad is None for parameter in retrieval.parameters())
    assert torch.isfinite(model.adaptation.biases.grad).all()
    if metric == "independent":
        assert torch.isfinite(weightor.feature_weights.grad).all()
        assert weightor.feature_weights.grad.abs().sum() > 0


def test_classification_transports_only_matching_source_classes():
    x = torch.arange(6, dtype=torch.float32)[:, None]
    y = torch.eye(3)[torch.tensor([0, 1, 2, 0, 1, 2])]
    model = CaseBasedCDH(retrieval_model(x, y, "classification", k=3), metric="fixed")
    result = model(torch.tensor([[0.4], [4.8]]), trace=True)
    pair_ids = model.pair_case_ids[result["pair_rows"].clamp_min(0)]
    source_classes = y.argmax(dim=1)[pair_ids[..., 0]]
    anchor_classes = y.argmax(dim=1)[result["anchor_ids"]]
    active = result["pair_weights"] > 0
    assert active.any()
    assert ((source_classes == anchor_classes[..., None]) | ~active).all()
    assert torch.equal(active, model.source_classes == anchor_classes[..., None])
    destination_mass = (result["pair_weights"][..., None] * y[pair_ids[..., 1]]).sum(dim=2)
    torch.testing.assert_close(result["final"], (result["anchor_weights"][..., None] * destination_mass).sum(dim=1))
    torch.testing.assert_close(result["final"].sum(dim=1), torch.ones(2))
    assert (result["final"] >= 0).all()

    no_pairs = model(x, query_case_ids=torch.arange(len(x)), trace=True)
    torch.testing.assert_close(no_pairs["final"], no_pairs["p0"])
    assert (no_pairs["pair_rows"] == -1).all()


@pytest.mark.parametrize("kind", ("regression", "classification"))
def test_contextual_grid_agrees_with_full_nnknn(kind):
    from tools.t1_case_based_cdh_compare import fixed_predictions

    x = torch.tensor([[0., 1.], [1., 2.], [2., 3.], [3., 4.], [5., 6.]])
    y = (torch.eye(2)[torch.tensor([0, 1, 0, 1, 0])] if kind == "classification"
         else torch.tensor([[0.], [2.], [-1.], [3.], [2.]]))
    scale = torch.tensor([.5, 2.])
    model = CaseBasedCDH(retrieval_model(x, y, kind), metric="fixed", pair_neighbors=1,
                         random_pair_neighbors=2, context_weight=3., feature_scale=scale, seed=9)
    source, destination = model.pair_case_ids.unbind(dim=1)
    expected = torch.cat(((x[destination] - x[source]) * scale,
                          (x[destination] + x[source]) * 1.5 * scale), dim=1)
    torch.testing.assert_close(model.adaptation.cases, expected)
    assert not (source == destination).any()

    queries = torch.cat((x, x + .01))
    temperatures = (.05, .15, .4)
    for temperature, expected in zip(temperatures, fixed_predictions(model, queries, temperatures)):
        model.adaptation.tau = temperature
        actual = model(queries)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key], rtol=1e-5, atol=1e-6)


def test_local_linear_correction_matches_weighted_ridge():
    from tools.t1_case_based_cdh_compare import local_linear_corrections

    delta = torch.tensor([[0., 1.], [1., 2.], [3., 0.], [-2., 1.]], dtype=torch.float64)
    response = torch.tensor([[2.], [-1.], [3.], [5.]], dtype=torch.float64)
    votes = torch.tensor([[.3, .05, .4, .25], [.1, .2, .2, .5]], dtype=torch.float64)
    query = torch.tensor([[2., 3.], [-1., 2.]], dtype=torch.float64)
    moments = torch.cat((delta, response, delta * response,
                         (delta[:, :, None] * delta[:, None, :]).flatten(1)), dim=1)
    penalties = (.005, .05, .5)
    actual = local_linear_corrections(votes, query, moments, penalties)
    design = torch.cat((torch.ones_like(response), delta), dim=1)
    regularizer = torch.diag(torch.tensor([0., 1., 1.], dtype=torch.float64))
    for index, penalty in enumerate(penalties):
        for row, (weights, features) in enumerate(zip(votes, query)):
            weighted = design.T * weights
            coeff = torch.linalg.solve(weighted @ design + penalty * regularizer, weighted @ response)
            torch.testing.assert_close(actual[index, row], coeff[0] + features @ coeff[1:])
