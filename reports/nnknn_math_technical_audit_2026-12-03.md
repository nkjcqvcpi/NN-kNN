# NN-kNN math and technical audit

Discussion notes from December 3, 2026. See the [NN-kNN mathematics and gradient audit](nnknn_math_gradient_audit_2026-12-03.md) for the full findings and verification.

## Retrieval and attention

### Decisions

- Retire Entmax15 from the training workflow and use Softmax (`case_normalizer="softmax"`).
- Retire hard top-k masking before Softmax during training (`pre_topk_mask=False`). Softmax will use every case eligible for the training query. The evaluation setting is still open. This decision concerns which cases enter Softmax. The `top_k` setting also controls explanation length and the regression locality neighborhood.

### Rationale

**Entmax15.** With scores `[0.25, 0.10, -0.20]`, increasing the middle score lowers the first case’s probability. Recomputing the shared cutoff after nudging the score gave a derivative of about `-0.543005`, which also follows from differentiating the constraint that the probabilities sum to one. Autograd gave about `-0.663943` because it held the bisection decisions fixed during backpropagation and missed how the cutoff moves with the middle score. The final normalization still contributed a gradient. [Entmax15 implementation](../model/nnknn_model.py#L476)

**Pre-top-k masking.** With `K=5`, a query whose highest-scoring correct-class case ranks sixth assigns zero probability mass to the correct class. Redistributing attention among the five selected cases leaves that mass at zero because they all have the wrong label. The loss stays near `18.42` from the `1e-8` probability floor, so the query gives retrieval zero task gradient while the selected set stays the same. With the mask off, the sixth case can contribute to the correct-class probability and the learning signal while it remains eligible. [Audit probe](nnknn_math_gradient_audit_2026-12-03.md#verification-and-implications-for-the-next-sweep)

## Glocal feature weighting

**Decision (updated December 4, 2026).** Apply `torch.softmax(raw_mixing, dim=-1)` to the per-case mixing parameters (`glocal_weights`) across the shared patterns on each forward pass. Apply Softplus to the shared feature weights (`feature_weights`) and divide each pattern by its own mean across features. Combine these mean-one patterns using the case's mixing proportions. Positivity and mean one are the constraints on the shared patterns. [Current glocal weighting implementation](../model/nnknn_model.py#L129)

**Rationale.** Softmax makes the mixing coefficients positive proportions that sum to `1` for each case. Equal starting logits assign `1/S` to each of `S` shared patterns. With one pattern, its proportion is fixed at `1` and the mixing gradient is zero. Softplus keeps the contributions to squared distance nonnegative. Combining mean-one patterns with coefficients that sum to `1` gives each case's effective feature weights a mean of `1`. The training objective determines how that fixed total weight is distributed across features. [Distance and its derivatives](nnknn_math_gradient_audit_2026-12-03.md#distance-and-its-derivatives)

**Initialization.** When using multiple patterns and features, initialize the shared feature patterns independently so each starts with its own relative feature profile after mean-one normalization. Identical initial patterns with uniform case mixtures give zero gradients to the mixing parameters and identical gradients to the shared patterns.

## Leave-one-out during training

**Decision.** Exclude a stored case if its stable ID matches the query's ID or its computed distance is below `1e-8`. Carry the original training row ID with each shuffled query. The published Table 1 benchmark uses its historical distance-only check. [Retrieval masks](../model/nnknn_model.py#L1128)

**Rationale.** The ID check blocks self-retrieval even when dropout gives the same row two different embeddings. The distance check also excludes distinct cases that are nearly identical in the learned representation. If all candidates meet either rule, the query has no eligible neighbors. [Leave-one-out audit](nnknn_math_gradient_audit_2026-12-03.md#training-feature-extraction-and-adaptation)

## Regression locality loss

**Decision.** Compute the squared excess-distance penalty in target units for tracked regression experiments. Use the MAD-based `sigma_y` to set the tolerance `eps_sigma_multiplier * sigma_y`. For each selected neighbor, square `max(0, abs(y_case - y_true) - tolerance)` and average those costs using the renormalized attention weights. [Current locality loss](../model/nnknn_model.py#L2285)

**Rationale.** Dividing by `sigma_y` before squaring amplifies the penalty by `1 / sigma_y²`. When MAD is zero, the `1e-6` floor can make ordinary target gaps dominate MSE. In target units, equally weighted gaps of `1` and `2` give a penalty of about `2.5` at negligible tolerance, contributing about `0.25` at `lambda_expdist=0.1`. The squared locality penalty and MSE now scale together when targets are rescaled. [Locality scale audit](nnknn_math_gradient_audit_2026-12-03.md#training-feature-extraction-and-adaptation)

## Classification loss

**Decision.** Replace the probability-floored class-mass loss with negative log-likelihood computed in log space. For each query with an eligible correct-class case, compute `log_attention = log_softmax(eligible_scores / tau)` over every eligible case. The loss is `-logsumexp(log_attention[same_class])`. [Current class-mass loss](../model/nnknn_model.py#L1510)

**Rationale.** The loss still rewards the total vote for the correct class. Computing it from the scores preserves the gradient when that vote is tiny. In the audit's two-case example at temperature `1`, the correct case scored `40` points below the wrong case. The floored loss gave a correct-case score gradient of about `-4.25e-10`. The log-space loss gives about `-1`. [Loss and attention derivatives](nnknn_math_gradient_audit_2026-12-03.md#loss-and-attention-derivatives)
