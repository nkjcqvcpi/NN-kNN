"""Explicit, RF-initialized probabilistic trees for individual-case adaptation.

This is an axis-aligned soft-forest extension, not a reproduction of the original
classification DNDF optimizer. Topology and feature choices stay fixed. Every
leaf contributes its exact reach probability; no sampled/hard/straight-through
routing is used in the differentiable forward pass. Levels contain actual RF
nodes, without padding each tree to a complete binary tree.
"""
from __future__ import annotations

import copy
import numpy as np
import torch
from torch import nn


class _Level(nn.Module):
    def __init__(self, nodes, left, feature, split_index, leaf_index, tree_index):
        super().__init__()
        internal = left[nodes] >= 0
        values = dict(internal_positions=np.flatnonzero(internal),
            leaf_positions=np.flatnonzero(~internal),
            split_indices=split_index[nodes[internal]], features=feature[nodes[internal]],
            leaf_indices=leaf_index[nodes[~internal]], leaf_trees=tree_index[nodes[~internal]])
        for name, value in values.items():
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.long))


class SoftForest(nn.Module):
    """Packed irregular forest. Regression leaves are scalars; class leaves are logits.

    Only finite numeric inputs are supported. The source pipeline imputes missing
    values before retrieval. Original thresholds/values are retained in float64
    for the separate import-fidelity diagnostic, which follows sklearn's float32
    input conversion. Soft computations use the requested parameter dtype.
    """
    def __init__(self, topology, *, temperature=.1, feature_scales=None,
                 classification_smoothing=1e-6, dtype=torch.float32):
        super().__init__()
        if not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be finite and positive")
        if not 0 < classification_smoothing < .5:
            raise ValueError("classification smoothing must be in (0, .5)")
        self.task_type = topology["task_type"]
        self.n_features = int(topology["n_features"])
        self.classification_smoothing = float(classification_smoothing)
        if self.task_type not in ("regression", "classification"):
            raise ValueError("unsupported task")
        def array(name):
            return np.asarray(topology[name])
        left, right, feature = (array(k).astype(np.int64) for k in ("left", "right", "feature"))
        roots, trees = (array(k).astype(np.int64) for k in ("roots", "tree_index"))
        thresholds, node_values = array("threshold").astype(np.float64), array("values").astype(np.float64)
        if not len(roots) or node_values.ndim != 2 or len(left) != len(node_values):
            raise ValueError("invalid forest topology")
        internal, leaves = np.flatnonzero(left >= 0), np.flatnonzero(left < 0)
        if ((right[internal] < 0).any() or (feature[internal] < 0).any()
                or (feature[internal] >= self.n_features).any()):
            raise ValueError("invalid split metadata")
        scale = np.ones(self.n_features) if feature_scales is None else np.asarray(feature_scales, dtype=float)
        if scale.shape != (self.n_features,) or not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("feature scales must be finite, positive and aligned")
        buffers = dict(left=left, right=right, feature=feature, roots=roots, tree_index=trees,
            leaf_nodes=leaves, original_threshold=thresholds, original_values=node_values,
            feature_scales=scale, classes=array("classes"))
        for name, value in buffers.items():
            self.register_buffer(name, torch.from_numpy(value.copy()))
        self.register_buffer("temperature", torch.tensor(float(temperature), dtype=dtype))
        self.register_buffer("gate_scales", torch.as_tensor(scale[feature[internal]], dtype=dtype))
        self.thresholds = nn.Parameter(torch.as_tensor(thresholds[internal].copy(), dtype=dtype))
        values = node_values[leaves].copy()
        if self.task_type == "classification":
            # This explicit smoothing affects soft initialization, never the hard
            # import check. Average probabilities, not per-tree log-probabilities.
            values = values / values.sum(1, keepdims=True)
            values = values + classification_smoothing
            values = np.log(values / values.sum(1, keepdims=True))
        self.leaf_values = nn.Parameter(torch.as_tensor(values, dtype=dtype))
        si, li = np.full(len(left), -1), np.full(len(left), -1)
        si[internal], li[leaves] = np.arange(len(internal)), np.arange(len(leaves))
        levels, nodes, visited = [], roots, []
        while len(nodes):
            visited.extend(nodes.tolist())
            levels.append(_Level(nodes, left, feature, si, li, trees))
            split_nodes = nodes[left[nodes] >= 0]
            nodes = np.concatenate((left[split_nodes], right[split_nodes]))
            if len(levels) > len(left):
                raise ValueError("cyclic topology")
        if sorted(visited) != list(range(len(left))):
            raise ValueError("topology must visit each node exactly once")
        self.levels = nn.ModuleList(levels)

    @classmethod
    def from_sklearn(cls, forest, **kwargs):
        from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
            ExtraTreesRegressor, ExtraTreesClassifier)
        if not isinstance(forest, (RandomForestRegressor, RandomForestClassifier,
                ExtraTreesRegressor, ExtraTreesClassifier)) or forest.n_outputs_ != 1:
            raise ValueError("a fitted single-output sklearn RF/ExtraTrees is required")
        classification = isinstance(forest, (RandomForestClassifier, ExtraTreesClassifier))
        classes = np.asarray(forest.classes_) if classification else np.empty(0, dtype=np.int64)
        if classification and classes.dtype.kind not in "biuf":
            raise ValueError("numeric class labels required")
        parts = {k: [] for k in ("left", "right", "feature", "threshold", "values", "tree_index")}
        roots, offset = [], 0
        for index, estimator in enumerate(forest.estimators_):
            tree = estimator.tree_
            roots.append(offset)
            for name, value in (("left", tree.children_left), ("right", tree.children_right)):
                parts[name].append(np.where(value >= 0, value + offset, -1))
            parts["feature"].append(tree.feature)
            parts["threshold"].append(tree.threshold)
            values = tree.value[:, 0, :].copy()
            if classification:
                if values.shape[1] != len(classes):
                    raise ValueError("tree/global class order mismatch")
                values /= values.sum(1, keepdims=True)
            parts["values"].append(values)
            parts["tree_index"].append(np.full(tree.node_count, index, dtype=np.int64))
            offset += tree.node_count
        topology = dict(task_type="classification" if classification else "regression",
            n_features=int(forest.n_features_in_), roots=np.array(roots, dtype=np.int64), classes=classes,
            **{k: np.concatenate(v) for k, v in parts.items()})
        return cls(topology, **kwargs)

    def _check_input(self, x):
        if x.ndim < 2 or x.shape[-1] != self.n_features or not torch.isfinite(x).all():
            raise ValueError("forest expects finite numeric inputs with the fitted feature dimension")

    def leaf_outputs(self):
        return self.leaf_values.softmax(-1) if self.task_type == "classification" else self.leaf_values

    def forward(self, x, *, return_leaf_probabilities=False):
        self._check_input(x)
        shape = x.shape[:-1]
        x = x.reshape(-1, self.n_features).to(self.thresholds)
        reach = x.new_ones((len(x), len(self.roots)))
        output = x.new_zeros((len(x), self.leaf_values.shape[1]))
        values = self.leaf_outputs()
        masses = []
        leaf_ids = []
        for level in self.levels:
            if level.leaf_positions.numel():
                leaf_mass = reach[:, level.leaf_positions]
                output = output + leaf_mass @ values[level.leaf_indices]
                if return_leaf_probabilities:
                    masses.append(leaf_mass)
                    leaf_ids.append(level.leaf_indices)
            if level.internal_positions.numel():
                indices = level.split_indices
                gate = torch.sigmoid((x[:, level.features] - self.thresholds[indices])
                    / (self.temperature * self.gate_scales[indices]))
                mass = reach[:, level.internal_positions]
                reach = torch.cat((mass * (1 - gate), mass * gate), dim=1)
        output = (output / len(self.roots)).reshape(*shape, values.shape[1])
        if return_leaf_probabilities:
            # Diagnostic only: order the probabilities by the stored leaf index.
            order = torch.cat(leaf_ids).argsort()
            probabilities = torch.cat(masses, 1)[:, order].reshape(*shape, len(self.leaf_nodes))
            return output, probabilities
        return output

    @torch.no_grad()
    def imported_hard(self, x):
        """Original imported RF only, before softening/learning; no smoothing."""
        self._check_input(x)
        shape = x.shape[:-1]
        x = x.reshape(-1, self.n_features).float().double()
        nodes = self.roots.expand(len(x), -1).clone()
        rows = torch.arange(len(x), device=x.device)[:, None]
        for _ in range(len(self.levels)):
            active = self.left[nodes] >= 0
            feature = self.feature[nodes].clamp_min(0)
            go_left = x[rows, feature] <= self.original_threshold[nodes]
            child = torch.where(go_left, self.left[nodes], self.right[nodes])
            nodes = torch.where(active, child, nodes)
        return self.original_values[nodes].mean(1).reshape(*shape, self.original_values.shape[1])

    def checkpoint(self):
        topology = {name: getattr(self, name).detach().cpu().clone() for name in
            ("left", "right", "feature", "roots", "tree_index", "classes")}
        topology.update(task_type=self.task_type, n_features=self.n_features,
            threshold=self.original_threshold.detach().cpu().clone(), values=self.original_values.detach().cpu().clone())
        return dict(version=1, topology=topology, smoothing=self.classification_smoothing,
            dtype=str(self.thresholds.dtype), state=copy.deepcopy(self.state_dict()))

    @classmethod
    def from_checkpoint(cls, saved):
        if saved["version"] != 1 or saved["dtype"] not in ("torch.float32", "torch.float64"):
            raise ValueError("unsupported soft forest checkpoint")
        forest = cls(saved["topology"], classification_smoothing=saved["smoothing"],
            dtype=torch.float64 if saved["dtype"] == "torch.float64" else torch.float32)
        forest.load_state_dict(saved["state"])
        return forest

    def size_info(self):
        return dict(trees=len(self.roots), nodes=len(self.left), leaves=len(self.leaf_nodes),
            max_depth=len(self.levels) - 1, trainable_parameters=sum(p.numel() for p in self.parameters()),
            tensor_bytes=sum(t.numel() * t.element_size() for t in (*self.parameters(), *self.buffers())))


def pair_gate_scales(context):
    """Training-only SD of oriented retrieved-pair features; zero-variance floor."""
    from .alternative_adaptation import retrieved_pairs
    pairs = retrieved_pairs(context)
    a, b = pairs["a"].astype(np.float64), pairs["b"].astype(np.float64)
    ab, ba = np.concatenate((a, b, a-b), -1), np.concatenate((b, a, b-a), -1)
    scale = np.concatenate((ab, ba)).std(0)
    return np.where(scale < 1e-6, 1., scale)


class PairForestAdapter(nn.Module):
    """Preserve the RF pair interface and original case aggregation semantics."""
    def __init__(self, forest, context):
        super().__init__()
        self.forest, self.task_type = forest, context["task_type"]
        if self.task_type != forest.task_type:
            raise ValueError("forest/context task mismatch")
        for name in ("feature_mean", "feature_std"):
            self.register_buffer(name, torch.as_tensor(context[name], dtype=torch.float64).clone())
        self.register_buffer("prior", torch.as_tensor(context["prior"] if context.get("prior") is not None else [], dtype=torch.float64))
        if self.task_type == "classification":
            if len(self.prior) < 2 or not ((self.prior > 0) & (self.prior < 1)).all():
                raise ValueError("classification requires nondegenerate training class priors")
            if not torch.isin(forest.classes, torch.tensor([0, 1], device=forest.classes.device)).all():
                raise ValueError("pair classifier labels must be same-class indicators 0/1")

    def normalize(self, z):
        # Match the original double-precision preprocessing followed by float32.
        return ((z - self.feature_mean) / self.feature_std).to(self.forest.thresholds)

    def pair_values(self, a, b, *, hard=False):
        ab, ba = torch.cat((a, b, a-b), -1), torch.cat((b, a, b-a), -1)
        fn = self.forest.imported_hard if hard else self.forest
        if self.task_type == "regression":
            # Match row positions in the two reductions. A concatenated pass
            # can round identical inputs differently in different SIMD lanes.
            return .5 * (fn(ab)[:, 0] - fn(ba)[:, 0])
        both = fn(torch.cat((ab, ba), 0))
        ab, ba = both[:len(a)], both[len(a):]
        position = torch.nonzero(self.forest.classes == 1).reshape(-1)
        if not len(position):
            return ab[:, 0] * 0
        return .5 * (ab[:, int(position[0])] + ba[:, int(position[0])])

    def proposals(self, query_z, case_z, indices, labels, *, hard=False):
        a = query_z[:, None, :].expand(*indices.shape, query_z.shape[-1]).reshape(-1, query_z.shape[-1])
        b = case_z[indices].reshape_as(a)
        values = self.pair_values(a, b, hard=hard).reshape(indices.shape)
        if self.task_type == "regression":
            return values
        targets = labels[indices].to(values)
        prior = self.prior.to(values)
        anchor_prior = (targets * prior).sum(-1)
        other = (1-values)[..., None] * prior / (1-anchor_prior)[..., None]
        return other * (1-targets) + values[..., None] * targets

    def combine(self, p0, weights, proposals):
        if self.task_type == "regression":
            return p0.to(proposals) + (weights.to(proposals) * proposals).sum(1, keepdim=True)
        final = (weights[..., None].to(proposals) * proposals).sum(1)
        return final / final.sum(1, keepdim=True).clamp_min(1e-12)

    def checkpoint(self):
        return dict(forest=self.forest.checkpoint(), context=dict(task_type=self.task_type,
            feature_mean=self.feature_mean.detach().cpu(), feature_std=self.feature_std.detach().cpu(),
            prior=self.prior.detach().cpu() if self.task_type == "classification" else None))

    @classmethod
    def from_checkpoint(cls, saved):
        return cls(SoftForest.from_checkpoint(saved["forest"]), saved["context"])


def online_terms(model, adapter, query, *, query_case_ids=None):
    """Recompute both sides of every pair; top-k IDs stay discrete as in NN-kNN."""
    if model.momentum_encoder is not None or model.sampling_cases_flag or not model.normalize_over_cases:
        raise ValueError("soft forest requires unsampled normalized retrieval without EMA")
    if not model.config.get("pre_topk_mask"):
        raise ValueError("pre-top-k normalized retrieval required")
    r = model.retrieve(query, exclude_identical=False, query_case_ids=query_case_ids)
    labels = model.labels[r["case_indices"]].float()
    p0 = r["weights"] @ labels
    if adapter.task_type == "classification":
        p0 = p0 / p0.sum(1, keepdim=True).clamp_min(1e-12)
    weights, indices = r["weights"].topk(int(model.config["top_k"]), dim=1)
    if not torch.allclose(weights.sum(1), torch.ones(len(query), device=query.device), atol=1e-6):
        raise ValueError("top-k lost retrieval mass")
    if query_case_ids is not None:
        selected_ids = model.case_ids[r["case_indices"]][indices]
        if ((selected_ids == query_case_ids[:, None]) & (weights > 0)).any():
            raise ValueError("positive-weight self retrieval")
    proposals = adapter.proposals(adapter.normalize(r["query_features"]),
        adapter.normalize(r["case_features"]), indices, labels)
    final = adapter.combine(p0, weights, proposals)
    feature_path = adapter.combine(p0.detach(), weights.detach(), proposals)
    direct_path = adapter.combine(p0, weights, proposals.detach())
    return dict(p0=p0, final=final, feature_path=feature_path, direct_path=direct_path,
        locality=(r["weights"] * r["distances"]).sum(1).mean(), weights=weights,
        indices=r["case_indices"][indices], proposals=proposals)


def cached_terms(adapter, context, part, batch, *, hard=False):
    dtype, device = adapter.forest.thresholds.dtype, adapter.forest.thresholds.device
    def tensor(x, kind=dtype):
        return torch.as_tensor(x, dtype=kind, device=device)
    indices = tensor(part["indices"][batch], torch.long)
    weights, p0 = tensor(part["weights"][batch]), tensor(part["p0"][batch])
    proposals = adapter.proposals(tensor(part["query_z"][batch]), tensor(context["case_z"]),
        indices, tensor(context["case_targets"]), hard=hard)
    return dict(p0=p0, final=adapter.combine(p0, weights, proposals), indices=indices, weights=weights)


@torch.no_grad()
def predict_cached(adapter, context, part, *, batch_size=16, hard=False):
    adapter.eval()
    return np.concatenate([cached_terms(adapter, context, part, slice(start, start+batch_size), hard=hard)
        ["final"].cpu().numpy() for start in range(0, len(part["query_z"]), batch_size)])
