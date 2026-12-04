# NN-kNN math and technical audit

Discussion notes from December 3, 2026. See the [NN-kNN mathematics and gradient audit](nnknn_math_gradient_audit_2026-12-03.md) for the full findings and verification.

## Retrieval and attention

### Decisions

- Retire Entmax15 from the training workflow and use Softmax (`case_normalizer="softmax"`).
- Use every eligible case to compute attention and predictions in training, validation, and evaluation (`pre_topk_mask=False`).
- Use post-attention `top_k` selection for evaluation explanations and for the regression locality loss. For an explanation, select the `K` highest-attention eligible cases from the full attention vector that produced the prediction.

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

**Decision.** Compute the squared excess-distance penalty in target units for tracked regression experiments. Use the MAD-based `sigma_y` to set the tolerance `eps_sigma_multiplier * sigma_y`. In training and validation, select the `K` highest-attention cases from the full attention vector and renormalize their weights within that subset for the locality term. Square `max(0, abs(y_case - y_true) - tolerance)` for each selected case and take the weighted sum using those subset weights. [Current top-k selection](../model/nnknn_model.py#L1455), [current locality loss](../model/nnknn_model.py#L2285).

**Future directions.** Use squared excess distance as the sole locality term in the current core experiments. Defer KL (`lambda_kl`), coverage (`lambda_cover`), pairwise ranking (`lambda_pair`), entropy (`lambda_ent`), and signed balance (`lambda_balance`) to future research. Set their coefficients to `0` in the current core experiments.

**Locality schedule.** Set `locality_warmup_epochs=0` and `locality_ramp_epochs=0` for current core experiments. When locality is enabled, use a fixed `lambda_expdist` from the first epoch. Defer warm-up and ramp design to future work. When revisiting the ramp, resolve the `lambda_expdist` default consistently between the schedule and the loss to avoid a jump at full strength. [Current schedule](../model/nnknn_model.py#L1810).

**Rationale.** Dividing by `sigma_y` before squaring amplifies the penalty by `1 / sigma_y²`. When MAD is zero, the `1e-6` floor can make ordinary target gaps dominate MSE. In target units, equally weighted gaps of `1` and `2` give a penalty of about `2.5` at negligible tolerance, contributing about `0.25` at `lambda_expdist=0.1`. The squared locality penalty and MSE now scale together when targets are rescaled. [Locality scale audit](nnknn_math_gradient_audit_2026-12-03.md#training-feature-extraction-and-adaptation)

## Classification loss

**Decision.** Replace the probability-floored class-mass loss with negative log-likelihood computed in log space. For each query with an eligible correct-class case, compute `log_attention = log_softmax(eligible_scores / tau)` over every eligible case. The loss is `-logsumexp(log_attention[same_class])`. [Current class-mass loss](../model/nnknn_model.py#L1510)

**Rationale.** The loss still rewards the total vote for the correct class. Computing it from the scores preserves the gradient when that vote is tiny. In the audit's two-case example at temperature `1`, the correct case scored `40` points below the wrong case. The floored loss gave a correct-case score gradient of about `-4.25e-10`. The log-space loss gives about `-1`. [Loss and attention derivatives](nnknn_math_gradient_audit_2026-12-03.md#loss-and-attention-derivatives)

## Case-bias penalty

**Decision.** For tracked NN-kNN training, replace the explicit case-bias L2 penalty with centered L2 across the active stored cases. With `biases` denoting the active bias vector, the loss term is `lambda_case_bias * ((biases - biases.mean()) ** 2).mean()`. Use the existing Adam weight-decay settings, which default to `1e-5` and apply to the case biases as well.

**Rationale.** Centered L2 shrinks differences between case biases. With `bias_minus_distance` and Softmax, both attention and the centered penalty are invariant to a common shift in all case biases. Adam's coupled weight decay still acts on the absolute bias values, so a common starting bias can affect the optimizer updates. [Current optimizer](../model/common/core.py#L180)

## Regression target shape

**Priority and confidence.** High priority and high confidence.

**Decision.** In the regression path of `train_model`, validate that the training and validation targets each supply one scalar per query. Convert column targets `[N, 1]` to flat targets `[N]` before constructing the data loaders and case labels. Use the flat targets in both training stages, validation loss, and validation metrics so each prediction is paired with its own target. [Training loss](../model/nnknn_model.py#L2065), [validation loss and metrics](../model/nnknn_model.py#L1866).

**Evidence and verification.** Predictions shaped `[B]` and targets shaped `[B, 1]` currently broadcast to `[B, B]`, so each prediction is trained against the whole batch. The CPU probe reproduced a loss of `8` and gradients of `[2, -2]` for predictions `[2, -2]` against matching column targets. The flat targets gave loss `0` and gradients `[0, 0]`. Verify that the two supported target shapes give the same one-to-one loss, gradients, and validation metrics. The standard regression workflow already supplies flat targets. [Workflow preprocessing](../model/regression_workflow.py#L518).

## Adapter-only training mode

**Decision.** In every adapter-only phase of tracked sequential or alternating training, freeze the retrieval parameters and set the retrieval model, including its feature extractor, to evaluation mode. Train the adapter in training mode. For an attached adapter, put the retrieval model in eval mode first and then put the adapter itself in training mode. [Current supervised stage 2](../model/nnknn_model.py#L2134).

**Rationale.** Evaluation mode disables standard dropout and stops updates to BatchNorm running statistics in the feature extractor during adapter-only training. Freezing parameter gradients alone leaves those behaviors active in training mode.

**Training eligibility.** For training queries drawn from the case base, pass their stable IDs and the configured near-zero distance exclusion explicitly. The default distance exclusion depends on the retrieval model's training flag, so it must be passed explicitly when retrieval is in eval mode. [Current retrieval mask](../model/nnknn_model.py#L1129).
