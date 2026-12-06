"""Two-tier NN-kNN with a directed memory of case differences."""
from __future__ import annotations

import copy

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from model.nnknn_model import NN_KNN_Model


_DISTANCE_CHUNK_ELEMENTS = 4_000_000


class CaseBasedCDH(nn.Module):
    """Adapt each retrieved solution with differences retrieved by a second NN-kNN.

    The first tier and its feature representation are frozen. The second tier
    can use an unweighted distance, its own learned glocal metric, or the same
    glocal module as the first tier. Its case biases and local mixtures are
    independent of those in the first tier. Both tiers normalize over all
    eligible cases and use the full distribution to compute their outputs.
    """

    def __init__(self, retrieval, *, metric, pair_neighbors=4, tau=0.25, context_weight=0.,
                 feature_scale=None, random_pair_neighbors=0, seed=0):
        super().__init__()
        if metric not in {"fixed", "independent", "shared"}:
            raise ValueError(f"unknown adaptation metric: {metric}")
        if metric != "fixed" and retrieval.glocal_weightor is None:
            raise ValueError("learned metrics require a first-tier glocal weightor")
        if (retrieval.case_count() < 2 or not retrieval.normalize_over_cases
                or retrieval.sampling_cases_flag
                or retrieval.case_normalizer != "softmax"
                or retrieval.config.get("case_score_mode") == "hard_knn"):
            raise ValueError("the first tier requires unsampled softmax retrieval with at least two cases")
        if pair_neighbors < 1 or not 0 < tau < float("inf"):
            raise ValueError("neighbor counts and temperature must be positive")
        if (not 0 <= context_weight < float("inf") or random_pair_neighbors < 0):
            raise ValueError("context weight and random pair count must be nonnegative")
        if metric != "fixed" and (context_weight or feature_scale is not None):
            raise ValueError("context keys and explicit feature scales use the fixed distance metric")

        self.retrieval = retrieval.requires_grad_(False).eval()
        self.retrieval.config = {**retrieval.config, "pre_topk_mask": False}
        self.task_type = retrieval.task_type
        self.context_weight = context_weight
        with torch.no_grad():
            active = retrieval.active_case_ids()
            pair_rows = []
            k = min(pair_neighbors, len(active) - 1)
            for rows in torch.arange(len(active), device=active.device).split(128):
                retrieved = retrieval.retrieve(retrieval.cases[rows], exclude_identical=False,
                                               query_case_ids=active[rows])
                weights, columns = retrieved["weights"].topk(k, dim=1)
                anchors = retrieved["case_indices"][columns]
                destinations = rows[:, None].expand_as(anchors)
                pair_rows.append(torch.stack((anchors[weights > 0], destinations[weights > 0]), dim=1))
            if random_pair_neighbors:
                rng = torch.Generator().manual_seed(seed)
                destinations = torch.arange(len(active))[:, None].expand(-1, random_pair_neighbors)
                anchors = torch.randint(len(active) - 1, destinations.shape, generator=rng)
                anchors += anchors >= destinations
                pair_rows.append(torch.stack((anchors.flatten(), destinations.flatten()), dim=1).to(active.device))
            pairs = torch.cat(pair_rows)
            pairs = torch.cat((pairs, pairs.flip(1))).unique(dim=0)
            if len(pairs) == 0:
                raise ValueError("first-tier retrieval produced no adaptation pairs")
            source, destination = pairs.unbind(dim=1)
            features = retrieval._extract_features(torch.arange(len(active), device=active.device))
            labels = retrieval.labels.float().reshape(len(retrieval.labels), -1)
            if feature_scale is not None:
                feature_scale = torch.as_tensor(feature_scale, device=features.device, dtype=features.dtype)
                if (feature_scale.shape != features.shape[1:] or not torch.isfinite(feature_scale).all()
                        or (feature_scale <= 0).any()):
                    raise ValueError("feature scale must give each feature a finite positive multiplier")
            self.register_buffer("feature_scale", feature_scale)
            problem_keys = self._problem_keys(features[source], features[destination])
            solution_difference = labels[destination] - labels[source]
            self.register_buffer("pair_case_ids", active[pairs])
            if self.task_type == "classification":
                self.register_buffer("source_classes", labels[source].argmax(dim=1))

        weightor = retrieval.glocal_weightor if metric != "fixed" else None
        if metric == "independent":
            weightor = copy.deepcopy(weightor).requires_grad_(True)
        self.adaptation = NN_KNN_Model(
            problem_keys, solution_difference, glocal_weightor=weightor,
            task_type="regression", nn_cdh=None, sampling_cases_flag=False,
            glocal_fw_set_num=retrieval.glocal_weightor_set_num if weightor is not None else 1,
            bias_manual_set=True, bias_manual_value=0.0,
            case_score_mode="neg_distance" if metric == "fixed" else "bias_minus_distance",
            case_normalizer="softmax", pre_topk_mask=False, tau=tau,
        ).to(retrieval.cases.device)
        self.adaptation.negative_weights.requires_grad_(False)
        if metric == "fixed":
            self.adaptation.requires_grad_(False)

    def __setstate__(self, state):
        # Earlier CDH checkpoints can embed a top-k setting in both tiers.
        super().__setstate__(state)
        for model in (self.retrieval, self.adaptation):
            model.config = {**model.config, "pre_topk_mask": False}

    def train(self, mode=True):
        super().train(mode)
        self.retrieval.eval()
        return self

    def _problem_keys(self, source, destination):
        scale = getattr(self, "feature_scale", None)
        differences = destination - source
        if scale is not None:
            differences = differences * scale
        context_weight = getattr(self, "context_weight", 0.)
        if context_weight:
            midpoint = (source + destination) * (context_weight / 2)
            if scale is not None:
                midpoint = midpoint * scale
            differences = torch.cat((differences, midpoint), dim=-1)
        return differences

    def _adaptation_votes(self, differences, mask):
        return self.adaptation.retrieve(differences, exclude_identical=False, case_mask=mask)["weights"]

    def forward(self, query, *, query_case_ids=None, trace=False):
        """Return predictions and, optionally, the cases and weights at both tiers.

        For training queries, pass their first-tier case IDs. The first tier
        excludes the query itself and the second tier excludes every pair
        touching any of those IDs, in either direction.
        """
        with torch.no_grad():
            retrieved = self.retrieval.retrieve(query, exclude_identical=False, query_case_ids=query_case_ids)
            case_rows = retrieved["case_indices"]
            case_labels = self.retrieval.labels[case_rows].float().reshape(len(case_rows), -1)
            weights = retrieved["weights"]
            pre = weights @ case_labels
            differences = self._problem_keys(retrieved["case_features"][None, :, :],
                                             retrieved["query_features"][:, None, :])

        flat_weights = weights.flatten()
        flat_differences = differences.flatten(0, 1)
        allowed = torch.ones_like(self.pair_case_ids[:, 0], dtype=torch.bool)
        if query_case_ids is not None:
            ids = torch.as_tensor(query_case_ids, device=query.device)
            allowed = ~torch.isin(self.pair_case_ids, ids).any(dim=1)
        corrections = pre.new_zeros((flat_weights.numel(), case_labels.shape[1]))
        active = (flat_weights > 0).nonzero(as_tuple=True)[0]
        if self.task_type == "classification":
            # A delta can be applied to a class exactly when its source has
            # that class. The resulting proposals are destination class mass.
            anchor_classes = case_labels.argmax(dim=1).expand_as(weights).flatten()
            groups = [(active[anchor_classes[active] == label], allowed & (self.source_classes == label))
                      for label in range(case_labels.shape[1])]
        else:
            groups = [(active, allowed)]

        pair_count = len(self.pair_case_ids)
        chunk_size = max(1, _DISTANCE_CHUNK_ELEMENTS // (pair_count * flat_differences.shape[1]))
        # Chunk queries and recompute their votes in backward when necessary.
        # Each query still sees the entire eligible bank in one softmax.
        recompute = self.training and torch.is_grad_enabled() and len(active) > chunk_size
        if trace:
            pair_indices = torch.arange(pair_count, device=query.device)
            pair_weights = flat_weights.new_zeros((len(flat_weights), pair_count))
        for rows, mask in groups:
            if not len(rows) or not mask.any():
                continue
            for chunk in rows.split(chunk_size):
                if recompute:
                    votes = checkpoint(self._adaptation_votes, flat_differences[chunk], mask,
                                       use_reentrant=False, preserve_rng_state=False)
                else:
                    votes = self._adaptation_votes(flat_differences[chunk], mask)
                corrections[chunk] = votes @ self.adaptation.labels
                if trace:
                    pair_weights[chunk] = votes

        final = pre + (weights[..., None] * corrections.reshape(*weights.shape, -1)).sum(dim=1)
        if self.task_type == "classification":
            pre = pre / pre.sum(dim=1, keepdim=True)
            final = final.clamp_min(0)
            final = final / final.sum(dim=1, keepdim=True)
        result = {"p0": pre, "final": final}
        if trace:
            anchor_ids = self.retrieval.case_ids[case_rows].expand_as(weights)
            result.update(anchor_ids=anchor_ids.masked_fill(weights == 0, -1), anchor_weights=weights,
                          pair_rows=pair_indices.expand_as(pair_weights).masked_fill(
                              pair_weights == 0, -1).reshape(*weights.shape, pair_count),
                          pair_weights=pair_weights.reshape(*weights.shape, pair_count))
        return result
